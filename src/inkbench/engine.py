"""Single-stream inference. No app, disk or trace callbacks in benchmark timings."""

import contextlib
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import LOCAL, ROOT, host, policy
from .analysis import mismatch
from .display import Answer, answer_prefix, stop_reason
from .prompts import prompt_ids

ALLOCATOR_CACHE_BYTES = 64 * 1024**2
BACKENDS = ("lamq", "fast")
FAST_FORMAT = "inkling2-fast"
DRAFTERS = {
    "default": "mtp_4bit.safetensors",
    "specialist": "mtp_4bit_8p9gb_v2.safetensors",
    "none": None,
}


def fast_mode(mode):
    """Validate a FastModel mode name and return it without the `fast-` prefix.

    Accepts fast-serial, fast-m5 and fast-linear2..8. The drafter block size
    bound on linear widths is checked again at stream time."""
    if not mode.startswith("fast-"):
        raise ValueError(f"{mode!r} is not a FastModel mode")
    base = mode.removeprefix("fast-")
    if base in ("serial", "m5"):
        return base
    if base.startswith("linear") and base[6:].isdigit() and 2 <= int(base[6:]) <= 8:
        return base
    raise ValueError(
        f"unsupported FastModel mode {mode!r}: use fast-serial, fast-m5 or fast-linear2..8"
    )


def traced(mode):
    """Modes that record per-round traces: speculative policies other than the
    fixed-width linear decoders (never serial)."""
    if mode.startswith("fast-"):
        return mode == "fast-m5"
    base = mode.removeprefix("exact-")
    return base != "serial" and not base.startswith("linear")


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def write(f, x):
    print(json.dumps(x, separators=(",", ":")), file=f, flush=True)


def check_assets():
    lock = json.loads((ROOT / "artifacts.json").read_text())
    missing = []
    for k in ("weights", "drafter"):
        for name, (n, _) in lock[k]["files"].items():
            p = LOCAL / k / name
            if not p.exists() or p.stat().st_size != n:
                missing.append(name)
    if missing:
        raise RuntimeError(
            f"{len(missing)} assets unavailable. Finish scripts/fetch.py before inference."
        )
    if (
        host.capture("git", "-C", str(LOCAL / "upstream"), "rev-parse", "HEAD").strip()
        != lock["upstream"]
    ):
        raise RuntimeError("upstream revision mismatch")
    if host.capture(
        "git",
        "-C",
        str(LOCAL / "upstream"),
        "status",
        "--porcelain",
        "--untracked-files=no",
    ):
        raise RuntimeError("upstream code modified")
    return lock


@contextlib.contextmanager
def routing(log, *, exact=False):
    if log is None:
        yield
        return
    from unittest.mock import patch

    from runtime_mlx.inkling import model
    from runtime_mlx.inkling.model import PackedMoE

    old = PackedMoE._project_fast

    def record(self, h, x, eids, *a, **kw):
        if eids.size <= 256:
            log.append(eids)
        return old(self, h, x, eids, *a, **kw)

    # The private verifier consumes the combined router/plan result directly.
    # Record its assignment IDs only in a diagnostic process.
    project = model.sigmoid_top8_norm_and_plan_fast

    def route(*args, **kwargs):
        result = project(*args, **kwargs)
        log.append(result[0])
        return result

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(PackedMoE, "_project_fast", record))
        if exact:
            stack.enter_context(
                patch.object(model, "sigmoid_top8_norm_and_plan_fast", route)
            )
        yield


class Engine:
    require_ac = False
    backend = "lamq"
    fast_weights = None
    drafter_adapter = None
    serial_mode = "serial"

    def __init__(
        self,
        drafter="default",
        prefill_chunk=256,
        stock_head=False,
        *,
        fast_weights: Path | None = None,
        drafter_adapter: Path | None = None,
        backend: str = "lamq",
    ):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}")
        if fast_weights is not None:
            backend = "fast"
        if drafter not in DRAFTERS:
            raise ValueError(f"unknown drafter {drafter!r}")
        if drafter_adapter is not None and DRAFTERS[drafter] is None:
            raise ValueError("--drafter-adapter requires a drafter")
        fast_dir = None
        if backend == "fast":
            fast_dir = Path(fast_weights) if fast_weights else LOCAL / "weights_fast"
            if not (fast_dir / "meta.json").exists():
                raise FileNotFoundError(
                    f"FastModel weights missing: {fast_dir / 'meta.json'} not found. "
                    "Repack with inkbench.fast_repack or pass --weights-fast DIR."
                )
        adapter = None
        if drafter_adapter is not None:
            adapter_path = Path(drafter_adapter).expanduser()
            if not adapter_path.is_file():
                raise FileNotFoundError(f"drafter adapter not found: {adapter_path}")
            adapter = dict(
                path=str(adapter_path.resolve()), sha256=file_sha256(adapter_path)
            )
        check_assets()
        if (
            os.getenv("LAMQ_GLOBAL_KV", "fp16") != "fp16"
            or os.getenv("LAMQ_GLOBAL_KV_PLAN")
            or os.getenv("LAMQ_SHARED_LOOP_KV", "0") != "0"
        ):
            raise ValueError(
                "Exact runs require default full FP16 KV with independent loop states"
            )
        sys.path.insert(0, str(LOCAL / "upstream"))
        import mlx.core as mx
        from runtime_mlx.runtime import Runtime, _eos_ids

        self.mx = mx
        self.machine = host.identity()
        self.chunk = prefill_chunk
        self.drafter = drafter
        self.backend = backend
        self.fast_weights = fast_dir
        self.drafter_adapter = adapter
        self.serial_mode = "fast-serial" if backend == "fast" else "serial"
        draft = DRAFTERS[drafter]
        # Bound reusable buffers before constructing the packed layers. This
        # controls only MLX's process-local pool, independently of KV state.
        mx.set_cache_limit(ALLOCATOR_CACHE_BYTES)
        if backend == "fast":
            # Never construct the packed LAMQ model as well: both together
            # exceed the 16 GB unified memory budget.
            self.rt = self._load_fast(Runtime, fast_dir, draft)
        else:
            self.rt = Runtime.load(
                LOCAL / "weights",
                drafter=LOCAL / "drafter" / draft if draft else None,
                codec="full",
            )
        if adapter is not None:
            if self.rt.drafter is None:
                raise ValueError("--drafter-adapter requires a loaded drafter")
            from . import drafter_tune

            info = drafter_tune.apply_adapter(self.rt.drafter, adapter["path"])
            adapter["metadata"] = info.get("metadata", {})
        self.eos = _eos_ids(self.rt.tokenizer) or {200006}
        self.mx.synchronize()
        gc.collect()
        mx.clear_cache()
        self.head_rows = None
        if self.rt.drafter is not None and not stock_head:
            from . import shortlist
            from runtime_mlx.inkling.generate import _unwrap_model

            self.head_rows = shortlist.ROWS
            shortlist.build(
                _unwrap_model(self.rt.model).lm_head, self.rt.drafter.shortlist_ids
            )
            mx.clear_cache()
        key = [
            self.machine,
            drafter,
            self.chunk,
            ALLOCATOR_CACHE_BYTES,
            self.head_rows,
            {k: v for k, v in os.environ.items() if k.startswith(("LAMQ_", "MLX_"))},
        ]
        # Extend the device key only off the default path so existing LAMQ
        # calibration profiles and resumable sessions keep their keys.
        if backend != "lamq":
            key.append(dict(backend=backend, fast_weights=str(fast_dir)))
        if adapter is not None:
            key.append(dict(drafter_adapter=self.adapter_info()))
        self.token = digest(key)

    def adapter_info(self):
        if self.drafter_adapter is None:
            return None
        return dict(
            path=self.drafter_adapter["path"], sha256=self.drafter_adapter["sha256"]
        )

    @staticmethod
    def _load_fast(Runtime, fast_dir, draft):
        from mlx_lm.utils import load_tokenizer

        from .fast_model import FastModel

        weights = LOCAL / "weights"
        model = FastModel(fast_dir, original_weights_dir=weights, exact_rows=True)
        # Same tokenizer loader as runtime_mlx.inkling.load_inkling.
        tokenizer = load_tokenizer(weights)
        drafter = drafter_path = None
        if draft:
            from runtime_mlx.inkling import DSparkDrafterMLX, resolve_drafter_files

            drafter_path = LOCAL / "drafter" / draft
            w_path, cfg_path = resolve_drafter_files(
                drafter_path, fallback_config=weights / "config.json"
            )
            drafter = DSparkDrafterMLX(w_path, cfg_path)
        return Runtime(
            model,
            tokenizer,
            drafter=drafter,
            model_path=fast_dir,
            drafter_path=drafter_path,
            format_name=FAST_FORMAT,
        )

    def check_mode(self, mode):
        """Fail closed when a mode does not belong to the loaded backend.
        Returns the FastModel base mode, or None for packed LAMQ modes."""
        fast = mode.startswith("fast-")
        if self.backend == "fast" and not fast:
            raise ValueError(
                f"mode {mode!r} needs the packed LAMQ backend; FastModel runs fast-* modes"
            )
        if self.backend != "fast" and fast:
            raise ValueError(
                f"mode {mode!r} requires the FastModel backend (--weights-fast)"
            )
        if not fast:
            return None
        base = fast_mode(mode)
        if base != "serial" and self.rt.drafter is None:
            raise ValueError(f"{mode} requires a drafter")
        return base

    def target(self, mode):
        if self.check_mode(mode) is not None:
            return self.rt.model
        if not mode.startswith("exact-"):
            return self.rt.model
        from .exact import build, decoder, revision

        decoder(mode)
        if self.rt.drafter is None:
            raise ValueError("exact speculative modes require a drafter")
        if not hasattr(self, "_exact_model"):
            self.exact_revision = revision()
            self._exact_model = build(self.rt.model, self.mx)
        return self._exact_model

    def prefix_session(self, max_context=None):
        """A `PrefixSession` for multi-turn reuse (FastModel only), or None.

        Reuse reproduces a fresh prefill exactly: chunks <= 32 are bit-exact
        anywhere, larger chunks snapshot on the chunk grid. Packed LAMQ is not
        covered."""
        if self.backend != "fast" or not 1 <= self.chunk <= 256:
            return None
        from .prefix_cache import DEFAULT_MAX_CONTEXT, PrefixSession

        return PrefixSession(max_context=max_context or DEFAULT_MAX_CONTEXT)

    def stream(
        self,
        ids,
        n,
        mode,
        profile=None,
        trace=None,
        synthetic=None,
        *,
        prefix=None,
        copy_seed=None,
    ):
        """Token-chunk iterator for `ids`.

        `prefix` (from `prefix_session()`) and `copy_seed` (token sequences for
        the exact suffix-copy drafter) apply to FastModel modes only; the
        defaults leave every benchmark path unchanged."""
        from runtime_mlx.inkling.generate import (
            _unwrap_model,
            stream_dspark,
            stream_serial,
        )

        rt = self.rt
        target = self.target(mode)
        opts = dict(max_tokens=n, eos_ids=self.eos, prefill_chunk=self.chunk)
        if mode.startswith("fast-"):
            if prefix is not None and not prefix.admit(len(ids), n):
                prefix = None
            return self._stream_fast(
                mode, ids, opts, trace, synthetic, prefix=prefix, copy_seed=copy_seed
            )
        mode = mode.removeprefix("exact-")
        if mode == "serial":
            return stream_serial(rt.model, ids, **opts)
        if not rt.drafter:
            raise ValueError("mode requires a drafter")
        if mode.startswith("linear"):
            width = int(mode[6:])
            if not 2 <= width <= rt.drafter.block_size:
                raise ValueError("unsupported verification width")
            return stream_dspark(
                target,
                rt.drafter,
                ids,
                tree="linear",
                adaptive=False,
                ngram=False,
                draft_len=width,
                **opts,
            )
        if mode == "m5":
            from . import m5_decode

            return m5_decode.stream(
                target, rt.drafter, ids, trace=trace, enable_dual_tree=False, **opts
            )
        if mode == "upstream" and trace is None and synthetic is None:
            return stream_dspark(target, rt.drafter, ids, **opts)
        if mode not in (
            "upstream",
            "nocopy",
            "copy8",
            "calibrated",
            "adaptive",
            "skip",
        ):
            raise ValueError(mode)
        table = None
        if mode in ("calibrated", "adaptive"):
            if not profile or profile["device_key"] != self.token:
                raise ValueError("Missing or incompatible calibration")
            table = profile["table"]
        ctl = policy.Control(table, mode in ("skip", "adaptive"), trace, synthetic)
        ctl.copy_limit = 8 if mode == "copy8" else None
        return policy.patched()(
            _unwrap_model(target),
            rt.drafter,
            ids,
            max_tokens=n,
            eos=self.eos,
            th_state=None,
            prefill_chunk=self.chunk,
            control=ctl,
            enable_wide_copy=mode != "nocopy",
        )

    def _stream_fast(self, mode, ids, opts, trace, synthetic, *, prefix=None, copy_seed=None):
        from runtime_mlx.inkling.generate import stream_dspark, stream_serial

        rt = self.rt
        base = fast_mode(mode)
        if synthetic is not None:
            raise ValueError("synthetic drafts are only supported on packed LAMQ modes")
        if prefix is not None:
            opts = dict(opts, prompt_cache=prefix)
        if base == "serial":
            return stream_serial(rt.model, ids, **opts)
        if rt.drafter is None:
            raise ValueError(f"{mode} requires a drafter")
        if base == "m5":
            from . import m5_decode

            return m5_decode.stream(
                rt.model,
                rt.drafter,
                ids,
                trace=trace,
                shortlist_limit=m5_decode.FAST_SHORTLIST_LIMIT,
                linear_short=m5_decode.FAST_M5_LINEAR_SHORT,
                linear_long=m5_decode.FAST_M5_LINEAR_LONG,
                draft_ms=m5_decode.FAST_M5_DRAFT_MS,
                conf_scale=m5_decode.FAST_CONF_SCALE,
                dynamic_shortlist=True,
                enable_dual_tree=True,
                allow_d2=True,
                adaptive_curve=True,
                extra_copy_tokens=copy_seed,
                **opts,
            )
        width = int(base[6:])
        if not 2 <= width <= rt.drafter.block_size:
            raise ValueError("unsupported verification width")
        return stream_dspark(
            rt.model,
            rt.drafter,
            ids,
            tree="linear",
            adaptive=False,
            ngram=False,
            draft_len=width,
            **opts,
        )

    def run(
        self,
        text,
        mode=None,
        ctx=0,
        n=128,
        profile=None,
        diagnostic=False,
        events=None,
        echo=False,
        direct=False,
        route=False,
        synthetic=None,
    ):
        if mode is None:
            mode = self.serial_mode
        if n < 1:
            raise ValueError("max tokens must be positive")
        self.check_mode(mode)
        if route and mode.startswith("fast-"):
            raise ValueError("routing capture is only supported on packed LAMQ modes")
        from runtime_mlx.runtime import _IncrementalDecoder

        mx = self.mx
        if direct and (not echo or ctx):
            raise ValueError(
                "--direct is for interactive generation without context padding"
            )
        ids = prompt_ids(self.rt, text, ctx)
        if direct:
            ids = answer_prefix(ids)
        trace = [] if (diagnostic or events) and traced(mode) else None
        log = [] if route else None
        it = self.stream(ids, n, mode, profile, trace, synthetic)
        decoder = _IncrementalDecoder(self.rt.tokenizer) if echo or events else None
        answer = Answer(direct) if decoder else None
        first_answer = None
        if events:
            write(
                events,
                dict(
                    type="start",
                    prompt=text,
                    prompt_hash=digest(ids),
                    config=mode,
                    direct=direct,
                    max_tokens=n,
                ),
            )
        mx.synchronize()
        mx.reset_peak_memory()
        before = host.sample()
        host.check_ac(self.require_ac, before)
        if before["thermal"] == "critical":
            raise RuntimeError("critical thermal state")
        out = []
        first = None
        num_first = 0
        route_rows = []
        emitted = []
        with routing(log, exact=mode.startswith("exact-")):
            t0 = time.perf_counter()
            for chunk in it:
                if first is None:
                    mx.synchronize()
                    first = time.perf_counter()
                    num_first = len(chunk)
                out.extend(chunk)
                if decoder:
                    delta = decoder.push(answer.select(chunk))
                    if delta and first_answer is None:
                        first_answer = time.perf_counter() - t0
                    if echo and delta:
                        print(delta, end="", flush=True)
                    if events:
                        info = trace[-1] if trace else {}
                        write(
                            events,
                            dict(
                                type="chunk",
                                t=time.perf_counter() - t0,
                                text=delta,
                                ids=chunk,
                                memory_mb=mx.get_active_memory() / 1e6,
                                **info,
                            ),
                        )
                if log is not None:
                    emitted.append(len(chunk))
                    route_rows.append([a.reshape(-1).tolist() for a in log])
                    log.clear()
            mx.synchronize()
            end = time.perf_counter()
        after = host.sample()
        if first is None:
            raise ValueError("empty generation")
        elapsed = end - first
        tokens = len(out) - num_first
        speed = tokens / elapsed if elapsed > 0 else 0
        reason = stop_reason(out, self.eos, n)
        if decoder:
            tail = decoder.finalize()
            if tail and first_answer is None:
                first_answer = end - t0
            if echo:
                print(tail, flush=True)
            if events:
                write(
                    events,
                    dict(
                        type="end",
                        t=end - t0,
                        text=tail,
                        tps=speed,
                        answer_tokens=answer.count,
                        first_answer_s=first_answer,
                        stop=reason,
                    ),
                )
        flags = host.issues(before, after)
        row = dict(
            machine=self.machine,
            device_key=self.token,
            mode=mode,
            config=mode,
            drafter=self.drafter,
            prefill_chunk=self.chunk,
            allocator_cache_bytes=ALLOCATOR_CACHE_BYTES,
            draft_tile_rows=self.head_rows,
            profile_hash=digest(profile) if profile else None,
            prompt_hash=digest(ids),
            context=len(ids),
            max_tokens=n,
            ids=out,
            ids_hash=digest(out),
            ttft_s=first - t0,
            prompt_tps=len(ids) / (first - t0),
            decode_tokens=tokens,
            decode_s=elapsed,
            tps=speed,
            peak_mb=mx.get_peak_memory() / 1e6,
            before=before,
            after=after,
            issues=flags,
            valid=not flags and tokens > 0,
            diagnostic=bool(diagnostic or events or echo or route or synthetic),
        )
        if mode.startswith("exact-"):
            row["verifier_revision"] = self.exact_revision
        if self.backend != "lamq":
            row.update(backend=self.backend, fast_weights=str(self.fast_weights))
        if self.drafter_adapter is not None:
            row["drafter_adapter"] = self.adapter_info()
        if decoder:
            row.update(
                answer_tokens=answer.count, first_answer_s=first_answer, stop=reason
            )
        if diagnostic:
            row.update(rounds=trace, expert_routes=route_rows)
        if route:
            from runtime_mlx.inkling.generate import _unwrap_model

            from .diagnostics import traffic_estimate

            row["expert_routes"] = route_rows
            row["emitted"] = emitted
            row["traffic"] = traffic_estimate(_unwrap_model(self.rt.model), row)
        return row

    def verify(self, text, n=32):
        if self.backend != "lamq":
            raise ValueError("synthetic verification runs on packed LAMQ modes")
        return self._verify(text, n)

    def _verify(self, text, n):
        ref = self.run(text, n=n)["ids"]
        if len(ref) < 9:
            raise ValueError("synthetic verification requires a longer continuation")
        for j in [0, 1, 3, 5, None]:
            draft = ref[:7]
            if j is not None:
                draft[j + 1] = (draft[j + 1] + 1) % 100000
            if j == 5:  # Force a noncontiguous branch at the root.
                draft = [ref[0], (ref[1] + 1) % 100000, *ref[1:5]]
                parents = (-1, 0, 0, 2, 3, 4)
                expected = 4
            else:
                parents = None
                expected = 6 if j is None else j
            result = self.run(
                text, mode="upstream", n=n, diagnostic=True, synthetic=(draft, parents)
            )
            err = mismatch(ref, result["ids"])
            first = result["rounds"][0]
            yield dict(
                expected=expected,
                actual=first["accepted"],
                tree=bool(parents),
                difference=err,
                passed=err is None and first["accepted"] == expected,
            )
