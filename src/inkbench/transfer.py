"""Test the published per-round model on other prompts without refitting to them."""

import hashlib
import json
from pathlib import Path

from . import ROOT, host
from .bench import read
from .engine import Engine, write
from .profile import observe
from .prompts import suite
from .results import condition, subset
from .round_cost import align, errors_for, observations, shape
from .timeline import Timeline

MODES = ("linear4", "upstream")
FEATURES = ("shape_context", "unique", "units", "expert_bytes")
TRAIN = ROOT / "evidence/m5/rounds.csv"


def capture(path):
    """Measure timing first. Force expert selections to the host only in a second pass."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        trace = Timeline()
        eng = Engine("default", 32)
        write(
            f,
            {
                "diagnostic": True,
                "machine": eng.machine,
                "device_key": eng.token,
                "drafter": "default",
                "chunk": 32,
                "tokens": 128,
                "training_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
            },
        )
        tasks = suite("dev")[:3]
        for mode in MODES:
            eng.run(tasks[0][2], mode, n=16)
        pressure = 0
        for j, (pid, _, text) in enumerate(tasks):
            for mode in MODES if j % 2 == 0 else reversed(MODES):
                if host.thermal() in ("serious", "critical"):
                    raise RuntimeError("thermal stop")
                timed = observe(eng, trace, mode, 128, text=text, shapes=True)
                if host.thermal() in ("serious", "critical"):
                    raise RuntimeError("thermal stop")
                route = eng.run(text, mode, n=128, diagnostic=True, route=True)
                rows = list(align(route, timed))
                write(
                    f,
                    dict(
                        prompt_id=pid,
                        **subset(
                            timed,
                            "mode output_hash prompt_hash context tokens max_tokens decode",
                        ),
                        timing=condition(timed),
                        routing=condition(route),
                        rows=rows,
                    ),
                )
                print(
                    pid, mode, len(rows), timed["issues"], route["issues"], flush=True
                )
                for record in (timed, route):
                    pressure = (
                        pressure + 1
                        if record["after"]["swapouts"] - record["before"]["swapouts"]
                        > 16384
                        else 0
                    )
                    if pressure >= 2 or "critical" in record["issues"]:
                        raise RuntimeError("sustained pressure")


def score(train, groups):
    """Keep all arms on the same supported shapes. Pool absolute errors over rounds."""
    if not train or not groups:
        raise ValueError("missing training or transfer rows")
    shapes = sorted({shape(r) for r in train})

    def group_stats(group):
        test = [r for r in group if shape(r) in shapes]
        if not test:
            raise ValueError("no supported test shapes")
        return {
            "rounds": len(group),
            "scored": len(test),
            "mae_ms": {
                name: float(errors_for(train, test, name, shapes).mean())
                for name in FEATURES
            },
        }

    pooled = [r for g in groups.values() for r in g]
    return {
        "overall": group_stats(pooled),
        "by_prompt": {pid: group_stats(group) for pid, group in groups.items()},
    }


def report(path):
    meta, *passes = read(path)
    if meta["training_sha256"] != hashlib.sha256(TRAIN.read_bytes()).hexdigest():
        raise ValueError("training data changed")
    expected = {(task[0], mode) for task in suite("dev")[:3] for mode in MODES}
    if (
        len(passes) != len(expected)
        or {(r["prompt_id"], r["mode"]) for r in passes} != expected
    ):
        raise ValueError("incomplete transfer experiment")
    train = list(observations(TRAIN))
    prior = json.loads((ROOT / "evidence/m5/ac-default.json").read_text())
    if meta["device_key"] != prior["setup"]["device_key"]:
        raise ValueError("transfer uses different device settings")
    for record in passes:
        matches = [
            r
            for r in prior["observations"]
            if r["prompt_id"] == record["prompt_id"]
            and r["stage"] == "screen"
            and r["mode"] == record["mode"]
        ]
        if len(matches) != 2 or any(
            r["ids_hash"] != record["output_hash"]
            or r["prompt_hash"] != record["prompt_hash"]
            or r["max_tokens"] != record["max_tokens"]
            for r in matches
        ):
            raise ValueError("transfer does not reproduce the development outputs")
        ctx = record["context"]
        for i, r in enumerate(record["rows"]):
            if r["round"] != i or r["context"] != ctx or r["mode"] != record["mode"]:
                raise ValueError("mismatched round")
            ctx += r["committed"]
        if ctx - record["context"] != record["tokens"] - 1:
            raise ValueError("incomplete response")
    return {
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "training_sha256": meta["training_sha256"],
        "modes": {
            mode: score(
                [r for r in train if r["mode"] == mode],
                {p["prompt_id"]: p["rows"] for p in passes if p["mode"] == mode},
            )
            for mode in MODES
        },
    }
