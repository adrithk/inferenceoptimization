"""Time each one-row correction during otherwise normal decoding.

The corrections are the diagnostic substitutions from projection_probe, entered after
prefill exactly as in the parity streams. Nothing is read back or hashed, so the decode
clock covers generation and the final synchronization only. These Python-level splits
are an upper bound on what a batch-invariant kernel must recover, not a production path.
"""

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from . import host
from .analysis import mismatch
from .bench import read
from .engine import Engine, digest, write
from .profile import verification_shapes
from .projection_probe import row_control
from .prompts import prompt_ids, suite
from .results import condition
from .stream_probe import ALL_INVARIANT, FULL, GROUPED, INVARIANT, ROTATED

FAMILIES = (*FULL, "attention")
CONDITIONS = (
    (),
    *((f,) for f in FAMILIES),
    ("invariant_experts",),
    ("grouped_experts",),
    ("invariant_dense",),
    ("invariant_head",),
    FULL,
    FAMILIES,
    INVARIANT,
    ALL_INVARIANT,
    GROUPED,
)

# The grouped-expert follow-up: native, both one-dispatch expert kernels, both full sets.
FOCUS = (
    (),
    ("invariant_experts",),
    ("grouped_experts",),
    ALL_INVARIANT,
    GROUPED,
    ROTATED,
)


def name(families):
    families = tuple(families)
    if not families:
        return "native"
    if families == FAMILIES:
        return "all seven"
    if families == INVARIANT:
        return "all seven, one-dispatch experts"
    if families == ALL_INVARIANT:
        return "one-dispatch projections, row messages and attention"
    if families == ROTATED:
        return "complete exact set"
    if families == GROUPED:
        return "one-dispatch projections, grouped experts"
    if families == FULL:
        return "six projections"
    return families[0]


def timed(engine, model, prompt, mode, tokens, families):
    mx = engine.mx
    if host.thermal() in ("serious", "critical"):
        host.recover(60, require_ac=engine.require_ac)
    mx.synchronize()
    before = host.sample()
    host.check_ac(engine.require_ac, before)
    stream = engine.stream(prompt, tokens, mode)
    try:
        t0 = time.perf_counter()
        output = list(next(stream))
        mx.synchronize()
        first = time.perf_counter()
        rounds = 0
        with (
            row_control(mx, model, families) as calls,
            verification_shapes(engine.rt.model) as shapes,
        ):
            for chunk in stream:
                output.extend(chunk)
                rounds += 1
            mx.synchronize()
            end = time.perf_counter()
    finally:
        stream.close()
    after = host.sample()
    issues = host.issues(before, after)
    return dict(
        output=output,
        ttft_s=first - t0,
        decode_s=end - first,
        decode_tokens=len(output) - 1,
        rounds=rounds,
        verifications=len(shapes),
        positions=sum(w for w, _ in shapes),
        calls=dict(calls),
        before=before,
        after=after,
        issues=issues,
    )


def collect(
    target,
    tokens=256,
    modes=("linear4", "upstream"),
    reps=1,
    chunk=32,
    conditions=CONDITIONS,
    *,
    require_ac=False,
):
    path = Path(target)
    if path.exists():
        raise FileExistsError(path)
    if tokens < 2 or reps < 1 or not modes or set(modes) - {"linear4", "upstream"}:
        raise ValueError("invalid overhead dimensions")
    path.parent.mkdir(parents=True, exist_ok=True)
    host.check_ac(require_ac)
    engine = Engine("default", chunk)
    engine.require_ac = require_ac
    from runtime_mlx.inkling.generate import _unwrap_model

    model = _unwrap_model(engine.rt.model)
    rng = random.Random(2612)
    with path.open("x") as out:
        write(
            out,
            dict(
                stage="load",
                require_ac=require_ac,
                diagnostic=True,
                machine=engine.machine,
                device_key=engine.token,
                drafter="default",
                chunk=chunk,
                tokens=tokens,
                modes=list(modes),
                reps=reps,
            ),
        )
        # One warm pass per decoder and correction so compilation stays outside the clock.
        warm = prompt_ids(engine.rt, suite("dev")[0][2], 0)
        for mode in modes:
            for families in conditions:
                row = timed(engine, model, warm, mode, 16, families)
                host.check_ac(require_ac, row["after"])
        for pid, category, text in suite("dev")[:3]:
            prompt = prompt_ids(engine.rt, text, 0)
            jobs = [("serial", ())] * 2 + [
                (m, f) for m in modes for f in conditions for _ in range(reps)
            ]
            rng.shuffle(jobs)
            ref = None
            for i, (mode, families) in enumerate(jobs):
                r = timed(engine, model, prompt, mode, tokens, families)
                if require_ac and r["after"]["power"] != host.AC:
                    write(out, dict(stage="interrupted", mode=mode, **condition(r)))
                    host.check_ac(True, r["after"])
                if mode == "serial" and ref is None:
                    ref = r["output"]
                elif ref is None:
                    ref = engine.run(text, "serial", 0, tokens)["ids"]
                diff = mismatch(ref, r["output"])
                expected = {f for f in families} if mode != "serial" else set()
                if set(r["calls"]) != expected:
                    raise RuntimeError(f"incomplete corrections {r['calls']}")
                row = dict(
                    prompt_id=pid,
                    category=category,
                    prompt_hash=digest(prompt),
                    context=len(prompt),
                    order=i,
                    mode=mode,
                    controls=list(families),
                    ids_hash=digest(r.pop("output")),
                    first_difference=diff["index"] if diff else None,
                    **r,
                )
                row["tps"] = row["decode_tokens"] / row["decode_s"]
                write(out, row)
                print(
                    pid,
                    mode,
                    name(families),
                    round(row["tps"], 2),
                    round(1000 * row["decode_s"] / row["rounds"], 1),
                    row["first_difference"],
                    row["issues"],
                    flush=True,
                )
                engine.mx.clear_cache()


def report(path):
    meta, *rows = read(path)
    if meta.get("stage") != "load" or not meta.get("diagnostic"):
        raise ValueError("expected overhead file")
    if meta.get("require_ac"):
        if not rows or any(r.get("stage") == "interrupted" for r in rows):
            raise ValueError("AC capture was interrupted")
        for r in rows:
            host.check_ac(True, r["before"], r["after"])
    trials = []
    refs = {}
    for r in rows:
        if r["decode_s"] <= 0 or r["rounds"] < 1 or r["decode_tokens"] < 1:
            raise ValueError("empty trial")
        if r["mode"] == "serial":
            refs.setdefault(r["prompt_id"], r["ids_hash"])
        record = {
            k: r[k]
            for k in (
                "prompt_id category context mode controls ids_hash first_difference "
                "ttft_s decode_s decode_tokens rounds verifications positions calls tps"
            ).split()
        }
        record.update(condition(r), ms_per_round=1000 * r["decode_s"] / r["rounds"])
        trials.append(record)
    for r in trials:
        if (r["first_difference"] is None) != (r["ids_hash"] == refs[r["prompt_id"]]):
            raise ValueError("first difference inconsistent with the serial hash")
    serial = [r for r in trials if r["mode"] == "serial"]
    groups = defaultdict(list)
    for r in trials:
        if r["mode"] != "serial":
            groups[r["mode"], name(r["controls"])].append(r)
    native = {
        (r["mode"], r["prompt_id"]): r
        for r in trials
        if r["mode"] != "serial" and not r["controls"]
    }
    serial_rate = sum(r["decode_tokens"] for r in serial) / sum(
        r["decode_s"] for r in serial
    )
    table = []
    for (mode, label), group in groups.items():
        rate = sum(r["decode_tokens"] for r in group) / sum(
            r["decode_s"] for r in group
        )
        ratios = [
            r["ms_per_round"] / native[mode, r["prompt_id"]]["ms_per_round"]
            for r in group
        ]
        table.append(
            dict(
                mode=mode,
                controls=label,
                trials=len(group),
                exact=sum(r["first_difference"] is None for r in group),
                flagged=sum(bool(r["issues"]) for r in group),
                decode_tps=rate,
                over_serial=rate / serial_rate,
                ms_per_round=statistics.mean(r["ms_per_round"] for r in group),
                round_time_vs_native=statistics.geometric_mean(ratios),
                tokens_per_round=sum(r["decode_tokens"] for r in group)
                / sum(r["rounds"] for r in group),
            )
        )
    return dict(
        setup=meta,
        serial=dict(
            trials=len(serial),
            decode_tps=serial_rate,
            flagged=sum(bool(r["issues"]) for r in serial),
            ms_per_token=1000 / serial_rate,
        ),
        corrections=table,
        trials=trials,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    print(json.dumps(report(p.parse_args().input), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
