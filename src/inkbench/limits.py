"""Context limits and sustained decoding on one resident model. Keep every attempt.

Both commands measure a selected decoder on the development split. The ladder retries each
length until one attempt passes every timing gate, and classifies each attempt by
whether this process read pages back or swap grew. Pageouts alone, which also occur
with the model idle, do not end the ladder. The soak
records every request through a thermal cycle. Exports omit prompts, token IDs and
absolute times.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from . import host
from .analysis import verifier_info
from .bench import read
from .engine import Engine, digest, write
from .prompts import suite
from .results import subset, trial_condition
from .study import REPLAY

LADDER = (512, 1024, 2048, 4096, 8192, 16384)
HEAVY_SWAPOUTS = 16384
WINDOW_S = 300


def pressure(row):
    """Classify flags: model paging outranks memory growth, which outranks background."""
    a, b = row["before"], row["after"]
    pa, pb = a["process"], b["process"]
    if pb["pageins"] > pa["pageins"] or pb["disk_read_bytes"] > pa["disk_read_bytes"]:
        return "model"
    if b["swap_mb"] > a["swap_mb"] or b["swapouts"] - a["swapouts"] > HEAVY_SWAPOUTS:
        return "growth"
    if row["issues"]:
        return "background"
    return None


def idle(seconds, **extra):
    a = host.sample()
    time.sleep(seconds)
    b = host.sample()
    return dict(
        stage="idle",
        seconds=b["at"] - a["at"],
        before=a,
        after=b,
        issues=host.issues(a, b),
        **extra,
    )


def cool():
    if host.thermal() in ("serious", "critical"):
        host.recover(60)


def load(f, kind, drafter, chunk, *, engine=None, **settings):
    """`engine` holds optional Engine keywords (backend, fast_weights,
    drafter_adapter); they are recorded only when supplied."""
    engine = {k: v for k, v in (engine or {}).items() if v not in (None, "lamq")}
    before = host.sample()
    require_ac = settings.get("require_ac", False)
    host.check_ac(require_ac, before)
    t = time.perf_counter()
    eng = Engine(drafter, chunk, **engine)
    seconds = time.perf_counter() - t
    if getattr(eng, "backend", "lamq") != "lamq":
        settings.update(backend=eng.backend, fast_weights=str(eng.fast_weights))
    if getattr(eng, "drafter_adapter", None) is not None:
        settings["drafter_adapter"] = eng.adapter_info()
    after = host.sample()
    write(
        f,
        dict(
            stage="load",
            kind=kind,
            seconds=seconds,
            before=before,
            after=after,
            issues=host.issues(before, after),
            machine=eng.machine,
            device_key=eng.token,
            drafter=drafter,
            chunk=chunk,
            recommended_bytes=eng.mx.device_info(eng.mx.gpu).get(
                "max_recommended_working_set_size"
            ),
            resident_mlx_bytes=eng.mx.get_active_memory(),
            **settings,
        ),
    )
    print("loaded", drafter, round(seconds, 2), host.issues(before, after), flush=True)
    eng.require_ac = require_ac
    host.check_ac(require_ac, after)
    return eng


def ladder(
    path,
    drafter="none",
    mode="serial",
    contexts=LADDER,
    tokens=64,
    attempts=3,
    settle=10,
    chunk=32,
    *,
    engine=None,
):
    """Stop after a length where every attempt paged this process or grew swap."""
    contexts = sorted(contexts)
    if tokens < 2 or attempts < 1 or settle < 0 or not contexts or contexts[0] < 1:
        raise ValueError("invalid ladder dimensions")
    text = suite("dev")[0][2]
    with Path(path).open("x") as f:
        eng = load(
            f,
            "ladder",
            drafter,
            chunk,
            engine=engine,
            mode=mode,
            contexts=contexts,
            tokens=tokens,
            attempts=attempts,
            settle=settle,
        )
        warm = eng.run(text, mode, contexts[0], 16)
        warm.update(stage="warmup", attempt=0)
        write(f, warm)
        for ctx in contexts:
            fits = False
            for attempt in range(attempts):
                cool()
                write(f, idle(settle, context=ctx, attempt=attempt))
                r = eng.run(text, mode, ctx, tokens)
                r.update(stage="ladder", attempt=attempt, pressure=pressure(r))
                write(f, r)
                print(
                    ctx,
                    attempt,
                    round(r["ttft_s"], 2),
                    round(r["tps"], 2),
                    round(r["peak_mb"]),
                    r["issues"],
                    r["pressure"],
                    flush=True,
                )
                fits |= r["pressure"] in (None, "background")
                if r["valid"]:
                    break
            if not fits:
                print("stop", ctx, "model paging or swap growth in every attempt")
                return


def soak(
    path,
    drafter="none",
    mode="serial",
    ctx=0,
    tokens=256,
    seconds=1200,
    cooldown=600,
    chunk=32,
    profile=None,
    *,
    require_ac=False,
    engine=None,
):
    """Repeat the terminal question after a cooldown. Stop only on a mismatch,
    critical thermals or sustained heavy swapping; flagged rows stay in the file."""
    if tokens < 2 or seconds < 1 or cooldown < 0 or ctx < 0:
        raise ValueError("invalid soak dimensions")
    host.check_ac(require_ac)
    out_path = Path(path)
    if out_path.exists():
        raise FileExistsError(out_path)
    # Cool down before loading the ~9 GB model so macOS does not evict resident
    # weight pages during a long idle window before request 0.
    a = host.sample()
    host.check_ac(require_ac, a)
    host.recover(cooldown, require_ac=require_ac)
    b = host.sample()
    host.check_ac(require_ac, b)
    cooled = dict(
        stage="cooldown",
        seconds=b["at"] - a["at"],
        before=a,
        after=b,
        issues=host.issues(a, b),
    )
    text = REPLAY[2]
    with out_path.open("x") as f:
        eng = load(
            f,
            "soak",
            drafter,
            chunk,
            engine=engine,
            mode=mode,
            context=ctx,
            tokens=tokens,
            duration_s=seconds,
            cooldown_s=cooldown,
            profile_hash=digest(profile) if profile else None,
            require_ac=require_ac,
        )
        write(f, cooled)
        serial = "fast-serial" if mode.startswith("fast-") else "serial"
        ref = eng.run(text, serial, ctx, tokens)
        ref.update(stage="reference")
        write(f, ref)
        host.check_ac(require_ac, ref["after"])
        if mode != serial:
            warm = eng.run(text, mode, ctx, tokens, profile)
            warm.update(stage="warmup")
            write(f, warm)
            host.check_ac(require_ac, warm["after"])
            if warm["ids"] != ref["ids"]:
                raise RuntimeError("warmup diverged from serial, skipping soak")
        start = time.perf_counter()
        heavy = 0
        index = 0
        while time.perf_counter() - start < seconds:
            r = eng.run(text, mode, ctx, tokens, profile)
            exact = r["ids"] == ref["ids"]
            r.update(
                stage="soak",
                index=index,
                start_s=r["before"]["monotonic"] - start,
                end_s=r["after"]["monotonic"] - start,
                exact=exact,
                pressure=pressure(r),
                valid=r["valid"] and exact,
            )
            write(f, r)
            host.check_ac(require_ac, r["after"])
            print(
                index,
                round(r["start_s"]),
                round(r["tps"], 2),
                r["after"]["thermal"],
                r["issues"],
                "match" if exact else "DIVERGED",
                flush=True,
            )
            index += 1
            delta = r["after"]["swapouts"] - r["before"]["swapouts"]
            heavy = heavy + 1 if delta > HEAVY_SWAPOUTS else 0
            if not exact or "critical" in r["issues"] or heavy >= 2:
                print("stop", "mismatch" if not exact else "pressure", flush=True)
                return


def rate(rows):
    seconds = sum(r["decode_s"] for r in rows)
    return sum(r["decode_tokens"] for r in rows) / seconds if seconds else None


def checked(row, meta):
    if (
        row["device_key"] != meta["device_key"]
        or row["diagnostic"]
        or digest(row["ids"]) != row["ids_hash"]
        or row["decode_tokens"] != len(row["ids"]) - 1
        or row["decode_s"] <= 0
        or row["ttft_s"] <= 0
        or row["prefill_chunk"] != meta["chunk"]
        or row["pressure"] != pressure(row)
    ):
        raise ValueError("incompatible measurement row")
    info = trial_condition(row)
    record = subset(
        row,
        "mode context max_tokens ids_hash prompt_hash ttft_s prompt_tps decode_tokens decode_s tps peak_mb pressure",
    )
    record.update(info, valid=row["valid"] and info.get("valid", True))
    return record


def idle_record(row):
    a, b = row["before"], row["after"]
    if host.issues(a, b) != row["issues"]:
        raise ValueError("host flags inconsistent with counters")
    from .results import condition

    return dict(**subset(row, "stage seconds"), **condition(row))


def ladder_report(path):
    meta, *rows = read(path)
    if meta.get("stage") != "load" or meta.get("kind") != "ladder":
        raise ValueError("expected ladder file")
    header = subset(
        meta,
        "machine drafter device_key chunk mode contexts tokens attempts settle recommended_bytes resident_mlx_bytes",
    )
    from .results import condition

    header.update(verifier_info(rows))
    header["load"] = dict(seconds=meta["seconds"], **condition(meta))
    attempts = []
    idles = []
    reference = {}
    for r in rows:
        if r["stage"] == "idle":
            idles.append(
                dict(context=r["context"], attempt=r["attempt"], **idle_record(r))
            )
            continue
        if r["stage"] == "warmup":
            continue
        if r["stage"] != "ladder" or r["mode"] != meta["mode"]:
            raise ValueError("unexpected ladder row")
        record = checked(r, meta)
        record["attempt"] = r["attempt"]
        if record["max_tokens"] != meta["tokens"]:
            raise ValueError("token cap changed")
        reference.setdefault(r["context"], r["ids_hash"])
        record["repeatable"] = reference[r["context"]] == r["ids_hash"]
        attempts.append(record)
    contexts = []
    for ctx in sorted({r["context"] for r in attempts}):
        group = [r for r in attempts if r["context"] == ctx]
        if [r["attempt"] for r in group] != list(range(len(group))):
            raise ValueError("missing ladder attempt")
        clean = [r for r in group if r["valid"]]
        kinds = Counter(r["pressure"] for r in group if r["pressure"])
        contexts.append(
            dict(
                context=ctx,
                attempts=len(group),
                clean=len(clean),
                fits=sum(r["pressure"] in (None, "background") for r in group),
                verdict="clean"
                if clean
                else "model paging"
                if kinds["model"]
                else "memory growth"
                if kinds["growth"]
                else "background only",
                pressure=dict(kinds),
                repeatable=all(r["repeatable"] for r in group),
                ttft_s=statistics.median(r["ttft_s"] for r in group),
                prompt_tps=statistics.median(r["prompt_tps"] for r in group),
                decode_tps_all=rate(group),
                decode_tps_clean=rate(clean),
                peak_mb=max(r["peak_mb"] for r in group),
                footprint_mb=max(max(r["process"]["footprint_bytes"]) for r in group)
                / 1e6,
            )
        )

    def largest(ok):
        found = None
        for c in contexts:
            if not ok(c):
                break
            found = c["context"]
        return found

    return dict(
        setup=header,
        largest_clean_context=largest(lambda c: c["clean"] > 0),
        largest_fit_context=largest(lambda c: c["fits"] > 0),
        contexts=contexts,
        attempts=attempts,
        idle=idles,
    )


def soak_report(path):
    meta, *rows = read(path)
    if meta.get("stage") != "load" or meta.get("kind") != "soak":
        raise ValueError("expected soak file")
    header = subset(
        meta,
        "machine drafter device_key chunk mode context tokens duration_s cooldown_s recommended_bytes resident_mlx_bytes",
    )
    from .results import condition

    header.update(verifier_info(rows))
    header["load"] = dict(seconds=meta["seconds"], **condition(meta))
    header["require_ac"] = meta.get("require_ac", False)
    if header["require_ac"]:
        host.check_ac(True, meta["before"], meta["after"])
    ref = None
    runs = []
    for r in rows:
        if header["require_ac"]:
            host.check_ac(True, r["before"], r["after"])
        if r["stage"] == "cooldown":
            header["cooldown"] = idle_record(r)
        elif r["stage"] == "reference":
            if r["mode"] != ("fast-serial" if str(meta.get("mode", "")).startswith("fast-") else "serial"):
                raise ValueError("reference must be serial")
            ref = r["ids_hash"]
            header["reference"] = checked(dict(r, pressure=pressure(r)), meta)
        elif r["stage"] == "soak":
            if r["mode"] != meta["mode"] or r["max_tokens"] != meta["tokens"]:
                raise ValueError("unexpected soak row")
            if r["exact"] != (r["ids_hash"] == ref) or r["index"] != len(runs):
                raise ValueError("corrupt soak row")
            record = checked(r, meta)
            record.update(
                index=r["index"],
                exact=r["exact"],
                start_s=r["start_s"],
                end_s=r["end_s"],
                thermal=[r["before"]["thermal"], r["after"]["thermal"]],
            )
            record["valid"] = record["valid"] and r["exact"]
            runs.append(record)
        elif r["stage"] != "warmup":
            raise ValueError("unexpected soak stage")
    if not runs or ref is None:
        raise ValueError("empty soak")
    windows = []
    span = runs[-1]["end_s"]
    for i in range(int(span // WINDOW_S) + 1):
        group = [r for r in runs if i * WINDOW_S <= r["start_s"] < (i + 1) * WINDOW_S]
        if not group:
            continue
        clean = [r for r in group if r["valid"]]
        windows.append(
            dict(
                start_s=i * WINDOW_S,
                runs=len(group),
                clean=len(clean),
                decode_tps_all=rate(group),
                decode_tps_clean=rate(clean),
                thermal=dict(Counter(t for r in group for t in r["thermal"])),
            )
        )
    clean = [r for r in runs if r["valid"]]
    hot = [r["start_s"] for r in runs if set(r["thermal"]) - {"nominal"}]
    busy = sum(r["ttft_s"] + r["decode_s"] for r in runs)
    first, last = windows[0]["decode_tps_all"], windows[-1]["decode_tps_all"]
    return dict(
        setup=header,
        summary=dict(
            runs=len(runs),
            exact=sum(r["exact"] for r in runs),
            clean=len(clean),
            pressure=dict(Counter(r["pressure"] for r in runs if r["pressure"])),
            elapsed_s=span,
            completed_window=span >= meta["duration_s"],
            inference_duty=busy / span,
            decode_tps_all=rate(runs),
            decode_tps_clean=rate(clean),
            median_run_tps=statistics.median(r["tps"] for r in runs),
            median_ttft_s=statistics.median(r["ttft_s"] for r in runs),
            last_over_first_window=last / first,
            first_non_nominal_s=min(hot, default=None),
            thermal=dict(Counter(t for r in runs for t in r["thermal"])),
        ),
        windows=windows,
        runs=runs,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["ladder", "soak"])
    p.add_argument("input", type=Path)
    args = p.parse_args()
    fn = ladder_report if args.kind == "ladder" else soak_report
    print(json.dumps(fn(args.input), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
