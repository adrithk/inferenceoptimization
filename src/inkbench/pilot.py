"""One model load for correctness and memory checks. Never a benchmark."""

import json
import time
from pathlib import Path

from . import host
from .analysis import mismatch
from .diagnostics import top_two
from .engine import Engine, write
from .prompts import prompt_ids, suite


def report(row, reference):
    """A shareable record without prompt text, trajectories or host timestamps."""
    delta = {
        key: row["after"][key] - row["before"][key]
        for key in ("pageouts", "swapouts", "swapins", "swap_mb")
    }
    difference = mismatch(reference, row["ids"])
    return dict(
        mode=row["mode"],
        tokens=len(row["ids"]),
        ids_hash=row["ids_hash"],
        first_difference=difference["index"] if difference else None,
        peak_mlx_mb=round(row["peak_mb"], 1),
        vm_delta=delta,
        issues=row["issues"],
    )


def pilot(path, drafter, chunk, context, tokens):
    if tokens < 9 or drafter == "none":
        raise ValueError("pilot needs a drafter and at least nine tokens")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    text = suite("dev")[0][2]
    modes = ["serial", "upstream", "nocopy", "copy8", "linear3", "linear4"]
    initial = host.sample()
    engine = Engine(drafter, chunk)
    loaded = host.sample()
    summary = dict(
        purpose="Correctness and memory diagnostic only",
        machine=engine.machine,
        drafter=drafter,
        context=context,
        prompt_id=suite("dev")[0][0],
        max_tokens=tokens,
        prefill_chunk=chunk,
        draft_tile_rows=engine.head_rows,
        load_swap_delta_mb=loaded["swap_mb"] - initial["swap_mb"],
        runs=[],
    )
    with (path / "diagnostics.jsonl").open("x") as f:
        for mode in modes:
            row = engine.run(text, mode, context, tokens)
            row["diagnostic"] = True
            write(f, row)
            if mode == "serial":
                reference = row["ids"]
                summary.update(
                    prompt_hash=row["prompt_hash"],
                    context=row["context"],
                    allocator_cache_bytes=row["allocator_cache_bytes"],
                )
            record = report(row, reference)
            summary["runs"].append(record)
            print(mode, record, flush=True)
            if mode == "serial" and row["issues"]:
                time.sleep(5)
            if (
                mode != "serial"
                and "swapouts" in row["issues"]
                and "swap_mb" in row["issues"]
            ):
                raise RuntimeError("continued swap growth, stopping pilot")
        divergences = sorted({r["first_difference"] for r in summary["runs"]} - {None})
        ids = prompt_ids(engine.rt, text, context)
        summary["serial_replay"] = {
            str(i): top_two(engine, ids, reference[:i]) for i in divergences
        }
        summary["synthetic_passed"] = [
            row["passed"] for row in engine.verify(text, min(tokens, 16))
        ]
        trace = engine.run(
            text, "upstream", context, tokens, diagnostic=True, route=True
        )
        write(f, trace)
        summary["traced_rounds"] = len(trace["rounds"])
        summary["traced_matches_upstream"] = (
            trace["ids_hash"] == summary["runs"][1]["ids_hash"]
        )
    (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(path / "summary.json")
    if not all(summary["synthetic_passed"]) or not summary["traced_matches_upstream"]:
        raise RuntimeError("pilot correctness checks failed")
