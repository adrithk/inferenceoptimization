"""Test the predeclared 2×2 acceptance experiment using a frozen development replay."""

import argparse
import json
import math
import statistics as st
from collections import Counter

import numpy as np

from .bench import read
from .frontier_analysis import fit, predict, replay, validate


def node_inputs(options):
    """One feature vector per added node. Future routing and acceptance are unavailable."""
    x = []
    for rank, (a, b) in enumerate(zip(options, options[1:]), 1):
        p = b["expected"] - a["expected"]
        if not 0 <= p <= 1 or b["depth"] - a["depth"] not in (0, 1):
            raise ValueError("invalid nested draft sequence")
        p = min(1 - 1e-7, max(1e-7, p))
        x.append([1.0, math.log(p / (1 - p)), rank / 7, b["depth"] - a["depth"]])
    return np.asarray(x, dtype=float).reshape(-1, 4)


def labels(options):
    y = np.diff([o["advance"] for o in options])
    if not np.isin(y, [0, 1]).all():
        raise ValueError("a single draft node can only add zero or one committed token")
    return y


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def calibrate(grids):
    """Fit logistic calibration with weak L2 shrinkage toward the raw probabilities."""
    rows = [row for grid in grids for row in grid]
    x = np.vstack([node_inputs(row) for row in rows])
    y = np.concatenate([labels(row) for row in rows])
    if not y.size:
        raise ValueError("empty calibration")
    prior = np.asarray([0.0, 1.0, 0.0, 0.0])
    coef = prior.copy()
    for _ in range(40):
        p = sigmoid(x @ coef)
        hessian = (x.T * (p * (1 - p))) @ x + np.eye(len(coef))
        delta = np.linalg.solve(hessian, x.T @ (p - y) + coef - prior)
        coef -= delta
        if np.max(np.abs(delta)) < 1e-8:
            return coef
    raise ValueError("logistic calibration failed to converge")


def yields(grid, coef=None):
    """Only confidence and previously known geometry feed the decision."""
    if coef is None:
        return [np.asarray([o["expected"] for o in row]) for row in grid]
    return [
        np.r_[1.0, 1.0 + np.cumsum(sigmoid(node_inputs(row) @ coef))] for row in grid
    ]


def grouped(flat, grid):
    if len(flat) != sum(map(len, grid)):
        raise ValueError("one cost per action required")
    return np.split(flat, np.cumsum(list(map(len, grid)))[:-1])


def choose(expected, cost, charge=None):
    expected, cost = np.asarray(expected), np.asarray(cost)
    if (
        expected.ndim != 1
        or not expected.size
        or not np.isfinite(expected).all()
        or (charge is not None and (not math.isfinite(charge) or charge < 0))
    ):
        raise ValueError("invalid expected gain or charge")
    if cost.shape != expected.shape or np.any(cost <= 0) or not np.isfinite(cost).all():
        raise ValueError("invalid estimated costs")
    value = expected / cost if charge is None else expected - charge * cost
    return int(np.argmax(value))


def time_charge(gains, costs):
    """Maximize summed expected tokens / summed cost for equiprobable training prefixes."""
    rate = 0.0
    for _ in range(50):
        total = time = 0.0
        for values, ms in zip(gains, costs, strict=True):
            i = choose(values, ms, rate)
            total += values[i]
            time += ms[i]
        if time <= 0:
            raise ValueError("missing training costs")
        new = float(total / time)
        if abs(new - rate) < 1e-10:
            return new
        rate = new
    raise ValueError("training rate did not stabilize")


def walk(grid, decisions, outcome_costs):
    """After decisions have been frozen, follow only the actually reached prefixes."""
    if len(grid) != len(decisions) or len(grid) != len(outcome_costs):
        raise ValueError("incomplete schedule")
    i = 0
    time = 0.0
    counts = Counter()
    while i < len(grid):
        k = decisions[i]
        if not 0 <= k < len(grid[i]):
            raise ValueError("invalid action")
        advance = grid[i][k]["advance"]
        if not 1 <= advance <= min(k + 1, len(grid) - i):
            raise ValueError("invalid advance")
        duration = float(outcome_costs[i][k])
        if not 0 < duration < math.inf:
            raise ValueError("invalid duration")
        time += duration
        i += advance
        counts[str(k + 1)] += 1
    return dict(
        rounds=sum(counts.values()),
        widths=dict(sorted(counts.items())),
        vs_serial=len(grid) / time,
    )


def fold(data, pid):
    train = [d for name, d in data.items() if name != pid]
    grid = data[pid]["grid"]
    train_grid = [row for d in train for row in d["grid"]]
    train_options = [o for row in train_grid for o in row]
    options = [o for row in grid for o in row]
    examples = [o for d in train for o, _, _ in d["samples"]]
    times = np.array([ms / d["serial_ms"] for d in train for _, ms, _ in d["samples"]])
    shape = fit(examples, times, "shape")
    train_cost = grouped(predict(train_options, "shape", shape), train_grid)
    decision_cost = grouped(predict(options, "shape", shape), grid)
    coef = calibrate([d["grid"] for d in train])
    schedules = {}
    forecast = {}
    rates = {}
    for name, params in (("raw", None), ("calibrated", coef)):
        rates[name] = time_charge(yields(train_grid, params), train_cost)
        gains = yields(grid, params)
        forecast[name] = np.concatenate([np.diff(row) for row in gains])
        for kind, price in (("ratio", None), ("marginal", rates[name])):
            schedules[name + "_" + kind] = [
                choose(v, c, price) for v, c in zip(gains, decision_cost, strict=True)
            ]

    # Held-out labels and expert counts are used only for scoring, after selection.
    target = np.concatenate([labels(row) for row in grid])
    brier = {name: float(np.mean((p - target) ** 2)) for name, p in forecast.items()}
    prices = predict(options, "units", fit(examples, times, "units"))
    outcome_costs = grouped(prices, grid)
    base = replay(grid, prices, pid)
    fixed = base["fastest_reference"]
    upstream = base["ratio_vs_serial"]["upstream"]
    best = max(1.0, base["ratio_vs_serial"][fixed])
    policies = {}
    for name, decisions in schedules.items():
        row = walk(grid, decisions, outcome_costs)
        row.update(
            vs_upstream=row["vs_serial"] / upstream, vs_best=row["vs_serial"] / best
        )
        policies[name] = row
    return dict(
        nodes=len(target),
        brier=brier,
        logistic_coef=coef.tolist(),
        time_charge=rates,
        best_reference=fixed if best > 1 else "serial",
        policies=policies,
    )


def report(path):
    rows = list(read(path))
    data = validate(rows)
    folds = {pid: fold(data, pid) for pid in data}
    nodes = sum(f["nodes"] for f in folds.values())
    summary = {}
    for key in next(iter(folds.values()))["policies"]:
        r = [d["policies"][key] for d in folds.values()]
        rate = st.geometric_mean(x["vs_best"] for x in r)
        worst = min(x["vs_best"] for x in r)
        summary[key] = dict(
            vs_best=rate,
            worst_vs_best=worst,
            vs_upstream=st.geometric_mean(x["vs_upstream"] for x in r),
            advance=rate >= 1.05 and worst >= 1.0,
        )
    return dict(
        diagnostic=True,
        conditional=True,
        source_revision=rows[0]["verifier_revision"],
        nodes=nodes,
        brier={
            name: sum(p["nodes"] * p["brier"][name] for p in folds.values()) / nodes
            for name in ("raw", "calibrated")
        },
        summary=summary,
        prompts=folds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture")
    print(json.dumps(report(parser.parse_args().capture), indent=2, allow_nan=False))
