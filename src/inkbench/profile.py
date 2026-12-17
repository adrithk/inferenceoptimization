"""Independent attribution passes on a warmed, resident decoder."""

import re
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from . import host
from .engine import Engine, digest, write
from .study import REPLAY
from .timeline import Timeline, attribute, host_calls, split_ops


def gpu_samples(stop, values):
    while not stop.is_set():
        try:
            data = host.capture(
                "/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d1", "-w0"
            )
            m = re.search(r'"Device Utilization %"=(\d+)', data)
            if m:
                values.append(int(m[1]))
        except (OSError, RuntimeError):
            return
        stop.wait(0.25)


@contextmanager
def verification_shapes(model):
    """Read Python dimensions only, without materializing any MLX tensors."""
    from runtime_mlx.inkling.generate import _unwrap_model

    model = _unwrap_model(model)
    original = model._forward_core
    shapes = []

    def forward(ids, *args, **kwargs):
        width = len(ids) if isinstance(ids, (list, tuple)) else int(ids.size)
        shapes.append((width, kwargs.get("tree_spec") is not None))
        return original(ids, *args, **kwargs)

    with patch.object(model, "_forward_core", forward):
        yield shapes


def observe(eng, trace, mode, n, split=False, *, text=REPLAY[2], shapes=False):
    mx = eng.mx
    prompt = eng.rt.encode_prompt(text)
    before = host.sample()
    if before["thermal"] in ("serious", "critical"):
        raise RuntimeError("thermal stop")
    it = eng.stream(prompt, n, mode)
    mx.synchronize()
    mx.reset_peak_memory()
    trace.start()
    first = next(it)
    mx.synchronize()
    _, prefill = trace.stop()
    stop = threading.Event()
    gpu = []
    worker = threading.Thread(target=gpu_samples, args=(stop, gpu), daemon=True)
    if not split:
        worker.start()
    output = list(first)
    rounds = []
    try:
        with (
            host_calls(mx) as calls,
            split_ops(mx, trace) if split else nullcontext() as spans,
            verification_shapes(eng.target(mode))
            if shapes
            else nullcontext() as verified,
        ):
            trace.start()
            cpu = time.thread_time()
            for block in it:
                output.extend(block)
                rounds.append((len(block), time.perf_counter() - trace.t0))
            mx.synchronize()
            thread = time.thread_time() - cpu
            samples, decode = trace.stop()
    finally:
        stop.set()
        if not split:
            worker.join()
        it.close()
    after = host.sample()
    return dict(
        diagnostic=True,
        mode=mode,
        split=split,
        prompt_hash=digest(prompt),
        max_tokens=n,
        output_hash=digest(output),
        tokens=len(output),
        ids=output,
        context=len(prompt),
        prefill=prefill,
        decode=decode,
        thread_s=thread,
        host=calls,
        rounds=rounds,
        shapes=verified,
        device_pct=gpu,
        attribution=attribute(samples, spans) if split else None,
        peak_mb=mx.get_peak_memory() / 1e6,
        before=before,
        after=after,
        issues=host.issues(before, after),
        samples=samples,
    )


def profile(path, drafter, chunk, modes, n, reps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = Timeline()
    with path.open("x") as f:
        eng = Engine(drafter, chunk)
        write(
            f,
            dict(
                stage="load",
                diagnostic=True,
                machine=eng.machine,
                drafter=drafter,
                device_key=eng.token,
                chunk=chunk,
            ),
        )
        for mode in modes:
            r = eng.run(REPLAY[2], mode, n=min(32, n))
            print("warm", mode, r["issues"], flush=True)
        for rep in range(reps):
            for mode in modes if rep % 2 == 0 else reversed(modes):
                row = observe(eng, trace, mode, n)
                write(f, dict(row, rep=rep))
                print("normal", mode, row["decode"], row["issues"], flush=True)
        for mode in modes:
            row = observe(eng, trace, mode, min(16, n), True)
            write(f, dict(row, rep=0))
            print("split", mode, row["attribution"], row["issues"], flush=True)


def traffic(path, drafter, chunk, modes, n):
    """Capture logical packed-weight traffic with no profiling hooks in timed studies."""
    from .analysis import mismatch
    from .diagnostics import top_two

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        eng = Engine(drafter, chunk)
        write(
            f,
            dict(
                stage="load",
                diagnostic=True,
                machine=eng.machine,
                drafter=drafter,
                chunk=chunk,
            ),
        )
        ref = None
        gaps = {}
        for mode in dict.fromkeys(["serial", *modes]):
            if host.thermal() in ("serious", "critical"):
                raise RuntimeError("thermal stop")
            row = eng.run(REPLAY[2], mode, n=n, diagnostic=True, route=True)
            if ref is None:
                ref = row["ids"]
            diff = mismatch(ref, row["ids"])
            if diff:
                pos = diff["index"]
                if pos not in gaps and pos < len(ref):
                    gap = top_two(eng, eng.rt.encode_prompt(REPLAY[2]), ref[:pos])
                    gaps[pos] = dict(
                        margin=gap["margin"], reproduced=gap["top_ids"][0] == ref[pos]
                    )
                row["serial_gap"] = gaps.get(pos)
            row["first_difference"] = diff["index"] if diff else None
            write(f, row)
            print(
                mode,
                len(row["traffic"]),
                row["first_difference"],
                row["issues"],
                flush=True,
            )
