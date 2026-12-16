"""Join separate routing and timing runs. Test additional features offline, by time block."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from .bench import read
from .diagnostics import route_rounds
from .results import timeline, traffic


def expert_counts(visits):
    """Each visit has its own dispatch groups, including repeated physical layers."""
    unique = units = 0
    for ids in visits:
        counts = Counter(ids)
        unique += len(counts)
        units += sum((count + 3) // 4 for count in counts.values())
    return unique, units


def align(route, trace):
    if (
        trace["split"]
        or route["mode"] != trace["mode"]
        or route["ids_hash"] != trace["output_hash"]
        or any(route[k] != trace[k] for k in ("prompt_hash", "context", "max_tokens"))
        or route["emitted"][1:] != [size for size, _ in trace["rounds"]]
    ):
        raise ValueError("timeline and routing decisions do not align")
    last = 0.0
    for i, (observed, block, timed) in enumerate(
        zip(route_rounds(route), route["traffic"], trace["rounds"], strict=True)
    ):
        ctx, n, visits = observed
        _, end = timed
        width = block["positions"]
        if (
            ctx != block["ctx"]
            or n != block["commits"]
            or not last < end <= trace["decode"]["wall_s"]
            or any(len(ids) != 8 * width for ids in visits)
        ):
            raise ValueError("bad timestamps or routing ledger")
        kind = "linear"
        if route["rounds"]:
            r = route["rounds"][i]
            if (r["positions"], r["ctx"]) != (width, ctx):
                raise ValueError("shape disagrees with routing ledger")
            kind = r["kind"]
        if trace.get("shapes") is not None and (
            len(trace["shapes"]) != len(trace["rounds"])
            or tuple(trace["shapes"][i]) != (width, kind == "tree")
        ):
            raise ValueError("timed verifier had a different width or topology")
        unique, units = expert_counts(visits)
        yield {
            "mode": route["mode"],
            "round": i,
            "context": ctx,
            "kind": kind,
            "positions": width,
            "committed": n,
            "unique": unique,
            "units": units,
            "expert_bytes": block["expert_bytes"]["grouped"],
            "ms": (end - last) * 1000,
        }
        last = end


def export(routing_path, timeline_path, output):
    routes, traces = traffic(routing_path), timeline(timeline_path)
    if any(
        routes["setup"][k] != traces["setup"][k]
        for k in ("machine", "chunk", "drafter")
    ):
        raise ValueError("diagnostics came from different setups")
    _, *raw = read(routing_path)
    rows = []
    for route in raw:
        if route["mode"] == "serial":
            # Async one-step lookahead breaks the link between yield and compute time.
            continue
        matches = [
            r for r in traces["passes"] if r["mode"] == route["mode"] and not r["split"]
        ]
        if len(matches) != 1 or route["device_key"] != traces["setup"]["device_key"]:
            raise ValueError("need one unsplit timeline per mode on the same device")
        rows.extend(align(route, matches[0]))
    if not rows:
        raise ValueError("no speculative observations")
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def observations(path):
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            d = {k: int(v) for k, v in row.items() if k not in ("mode", "kind", "ms")}
            d.update(ms=float(row["ms"]), mode=row["mode"], kind=row["kind"])
            if (
                not 0 < d["ms"] < math.inf
                or not 0 < d["committed"] <= d["positions"]
                or not 0 < d["unique"] <= d["units"] <= 48 * 8 * d["positions"]
                or d["expert_bytes"] <= 0
            ):
                raise ValueError("invalid observation")
            yield d


def shape(row):
    return row["kind"], row["positions"]


def errors_for(train, test, name, shapes):
    import numpy as np

    def design(items):
        # One intercept per shape, one shared context slope and at most
        # one extra feature. Scale bytes in GB for numerical conditioning.
        return np.array(
            [
                [float(shape(r) == s) for s in shapes]
                + [r["context"] / 256]
                + (
                    []
                    if name == "shape_context"
                    else [r[name] / (1e9 if name == "expert_bytes" else 1000)]
                )
                for r in items
            ]
        )

    coeff = np.linalg.lstsq(design(train), [r["ms"] for r in train], rcond=None)[0]
    return np.abs(design(test) @ coeff - [r["ms"] for r in test])


def evaluate(rows, folds=5):
    """Hold out contiguous rounds. Unseen shapes are excluded identically for all models."""
    if len(rows) < folds or folds < 2:
        raise ValueError("insufficient rows or folds")
    for i, r in enumerate(rows):
        if r["round"] != i or (
            i and r["context"] != rows[i - 1]["context"] + rows[i - 1]["committed"]
        ):
            raise ValueError("round IDs or contexts are not consecutive")
    features = ("shape_context", "unique", "units", "expert_bytes")
    errors = {name: [] for name in features}
    per_fold = {name: [] for name in features}
    for k in range(folds):
        start, stop = k * len(rows) // folds, (k + 1) * len(rows) // folds
        train = rows[:start] + rows[stop:]
        shapes = sorted({shape(r) for r in train})
        test = [r for r in rows[start:stop] if shape(r) in shapes]
        if not test:
            raise ValueError("no held-out shapes in training set")
        for name in features:
            err = errors_for(train, test, name, shapes)
            errors[name].extend(err.tolist())
            per_fold[name].append(float(err.mean()))
    return {
        "rounds": len(rows),
        "scored": len(errors["shape_context"]),
        "rounds_with_repeat_units": sum(r["units"] > r["unique"] for r in rows),
        "models": {
            name: {
                "mae_ms": statistics.mean(errs),
                "median_abs_ms": statistics.median(errs),
                "fold_mae_ms": per_fold[name],
            }
            for name, errs in errors.items()
        },
    }


def report(path):
    rows = list(observations(path))
    if not rows:
        raise ValueError("empty round file")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "modes": {
            mode: evaluate([r for r in rows if r["mode"] == mode])
            for mode in sorted({r["mode"] for r in rows})
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument(
        "--join", nargs=2, type=Path, metavar=("ROUTES_JSONL", "TIMELINE_JSONL")
    )
    args = p.parse_args()
    if args.join:
        export(*args.join, args.csv)
    print(json.dumps(report(args.csv), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
