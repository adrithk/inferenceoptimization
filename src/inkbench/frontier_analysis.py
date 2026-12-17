"""Cross-prompt pricing and hindsight schedules for the exact M5 development replay."""

import math
import statistics as st
from collections import Counter, defaultdict

import numpy as np

from .analysis import oracle
from .bench import read
from .frontier import CAP, shape

MODELS = ("shape", "cheap", "distinct", "units")
FIXED = [f"fixed{w}" for w in range(1, CAP + 1)]


def validate(rows):
    """Require every serial prefix and every measured round, including exclusions."""
    meta, warm, *logs = rows
    if (
        meta["stage"] != "frontier"
        or meta["version"] != 1
        or not meta["diagnostic"]
        or meta["cap"] != CAP
        or warm["stage"] != "warmup"
        or meta["reps"] < 1
    ):
        raise ValueError("incompatible frontier log")
    prompts = meta["prompts"]
    if len(set(prompts)) != len(prompts) or len(prompts) < 3:
        raise ValueError("need at least three distinct development prompts")
    if len(logs) != (meta["reps"] + 2) * len(prompts):
        raise ValueError("incomplete log")
    result = {}
    for pid in prompts:
        ref, *measured, projection = [r for r in logs if r["prompt_id"] == pid]
        grid = projection["grid"]
        n = len(grid)
        if (
            ref["stage"] != "reference"
            or projection["stage"] != "projection"
            or n != ref["horizon"]
            or not n
            or n >= meta["tokens"]
            or not 0 < ref["decode_s"] < math.inf
            or len(measured) != meta["reps"]
        ):
            raise ValueError("incomplete reference or replay")
        for rep, r in enumerate(measured):
            if (
                r["stage"] != "mixed"
                or r["rep"] != rep
                or r["ids_hash"] != ref["ids_hash"]
            ):
                raise ValueError("inexact measured stream")
        samples, lost = [], 0
        seen = set()
        for i, options in enumerate(grid):
            if (
                len(options) != min(n - i, CAP)
                or sum(o["upstream"] for o in options) != 1
            ):
                raise ValueError("incomplete prefix")
            for w, o in enumerate(options, 1):
                d = o["depth"]
                if (
                    o["width"] != w
                    or o["shape"] != shape(w, None if d == w - 1 else True)
                    or not int(w > 1) <= d < w
                    or not 1 <= o["advance"] <= d + 1
                    or not 1 <= o["expected"] <= w
                    or not 384 <= o["distinct"] <= o["units"] <= 384 * w
                    or not 0 <= o["repeats"] < w
                    or not 0 <= o["pairs"] <= w * (w - 1) // 2
                    or not 0 <= o["unmatched"] <= meta["reps"]
                ):
                    raise ValueError("inconsistent subtree")
                lost += o["unmatched"]
                for rep, ms, draft in o["samples"]:
                    if (
                        (i, rep) in seen
                        or not 0 <= rep < meta["reps"]
                        or not 0 < draft < ms < math.inf
                    ):
                        raise ValueError("inconsistent timing sample")
                    seen.add((i, rep))
                    samples.append((o, ms, draft))
        if len(samples) + lost != sum(r["rounds"] for r in measured):
            raise ValueError("missing timing records")
        serial_ms = ref["decode_s"] * 1000 / n
        result[pid] = dict(grid=grid, samples=samples, lost=lost, serial_ms=serial_ms)
    return result


def design(rows, model):
    """Width indicators, branch geometry, then optional information about proposed tokens."""
    if model not in MODELS:
        raise ValueError(model)
    matrix = []
    for o in rows:
        w = o["width"]
        features = [float(i == w) for i in range(1, CAP + 1)]
        features.extend([float(o["shape"] == "tree"), w - 1 - o["depth"]])
        if model == "cheap":
            features.extend([o["expected"], o["repeats"], o["pairs"]])
        elif model != "shape":
            features.append(o[model] / 384)
        matrix.append(features)
    return np.asarray(matrix)


def fit(rows, y, model):
    """Robust linear fit. Do not select the minimum of noisy observed durations."""
    if {o["width"] for o in rows} != set(range(1, CAP + 1)):
        raise ValueError("training set does not cover every width")
    x = design(rows, model)
    weights = np.ones(len(rows))
    for _ in range(8):
        xt = x.T * weights
        coef = np.linalg.solve(xt @ x + 0.001 * np.eye(x.shape[1]), xt @ y)
        error = np.abs(x @ coef - y)
        scale = 1.4826 * np.median(error)
        weights = np.minimum(1, 1.345 * max(1e-7, scale) / np.maximum(error, 1e-8))
    return coef


def predict(rows, model, coef):
    result = design(rows, model) @ coef
    if not (np.isfinite(result).all() and (result > 0).all()):
        raise ValueError("invalid cost extrapolation")
    return result


def replay(grid, costs, name, selectors=None, *, inspect=False):
    """Prices are in units of serial decode time, one entry per feasible edge."""
    if len(costs) != sum(map(len, grid)):
        raise ValueError("missing prices")
    horizon = len(grid)
    edges = []
    offset = []
    for i, options in enumerate(grid):
        offset.append(len(edges))
        for o in options:
            j = i + o["advance"]
            edges.append(
                dict(
                    prefix=i,
                    advance=j - i,
                    action=o["width"],
                    state_hash=(name, i),
                    next_state_hash=(name, j),
                    elapsed_s=float(costs[len(edges)]),
                )
            )
    best = oracle(edges, horizon, decisions=inspect)
    elapsed = {"oracle": best["elapsed_s"]}
    steps = {"oracle": len(best["path"])}
    selectors = {"confidence": costs, **(selectors or {})}

    def choice(rule, i):
        options = grid[i]
        if rule == "upstream":
            return next(k for k, o in enumerate(options) if o["upstream"])
        if rule in selectors:
            return max(
                range(len(options)),
                key=lambda k: options[k]["expected"] / selectors[rule][offset[i] + k],
            )
        return min(int(rule[5:]), len(options)) - 1

    if inspect:
        return [
            dict(
                upstream=choice("upstream", i) + 1,
                shape=choice("shape_policy", i) + 1,
                oracle=best["actions"][i],
                choices=[
                    [
                        round(o["expected"], 2),
                        o["advance"],
                        o["units"],
                        round(float(costs[offset[i] + k]), 4),
                        o["shape"] == "tree",
                    ]
                    for k, o in enumerate(options)
                ],
            )
            for i, options in enumerate(grid)
        ]
    for rule in [*FIXED, "upstream", *selectors]:
        i, total, count = 0, 0.0, 0
        while i < horizon:
            options = grid[i]
            k = choice(rule, i)
            total += costs[offset[i] + k]
            count += 1
            i += options[k]["advance"]
        elapsed[rule], steps[rule] = float(total), count
    reference = min([*FIXED, "upstream"], key=elapsed.get)
    return dict(
        fastest_reference=reference,
        ratio_vs_serial={k: horizon / v for k, v in elapsed.items()},
        ratio_vs_strongest={
            k: min(horizon, elapsed[reference]) / v for k, v in elapsed.items()
        },
        oracle_vs_reference=elapsed[reference] / elapsed["oracle"],
        widths=dict(sorted(Counter(str(x["action"]) for x in best["path"]).items())),
        rounds=steps,
    )


def score(data, *, inspect=False):
    """Hold out entire development prompts. Only the price model sees future routes."""
    errors = defaultdict(list)
    predictions = defaultdict(list)
    route_errors = defaultdict(list)
    per_prompt = {}
    for pid, test in data.items():
        train = [v for k, v in data.items() if k != pid]
        rows = [o for d in train for o, _, _ in d["samples"]]
        y = np.array([ms / d["serial_ms"] for d in train for _, ms, _ in d["samples"]])
        examples = [o for o, _, _ in test["samples"]]
        target = np.array([ms for _, ms, _ in test["samples"]])
        scales = test["serial_ms"]
        candidates = [o for opts in test["grid"] for o in opts]
        entry = dict(
            prefixes=len(test["grid"]),
            actions=len(candidates),
            aligned=len(examples),
            unmatched=test["lost"],
            serial_ms=scales,
            timing_mae_ms={},
            prices={},
        )
        per_prompt[pid] = entry
        prices = {}
        for model in MODELS:
            coef = fit(rows, y, model)
            err = np.abs(predict(examples, model, coef) * scales - target)
            errors[model].extend(err.tolist())
            entry["timing_mae_ms"][model] = float(err.mean())
            prices[model] = predict(candidates, model, coef)
        # Keep the cost of each action fixed when comparing live selectors
        # to one with access to the as-yet-unobserved expert assignments.
        selectors = {m + "_policy": prices[m] for m in ("shape", "cheap")}
        if inspect:
            per_prompt[pid] = replay(
                test["grid"], prices["units"], pid, selectors, inspect=True
            )
            continue
        for model, costs in prices.items():
            replayed = replay(test["grid"], costs, pid, selectors)
            predictions[model].append(replayed)
            entry["prices"][model] = replayed
        # Compare what a selector can infer about the number of work units
        # before verification. Use all projected alternatives on training prompts.
        all_train = [o for d in train for opts in d["grid"] for o in opts]
        for model in ("shape", "cheap"):
            coef = fit(all_train, np.array([o["units"] for o in all_train]), model)
            estimates = predict(candidates, model, coef)
            actual = [o["units"] for o in candidates]
            route_errors[model].extend(np.abs(estimates - actual).tolist())

    if inspect:
        return per_prompt
    summary = {}
    for model, values in predictions.items():
        summary[model] = dict(
            mae_ms=st.mean(errors[model]),
            median_abs_error_ms=st.median(errors[model]),
            oracle_vs_reference=st.geometric_mean(
                r["oracle_vs_reference"] for r in values
            ),
            **{
                group: {
                    key: st.geometric_mean(r[group][key] for r in values)
                    for key in (
                        "oracle",
                        "confidence",
                        "shape_policy",
                        "cheap_policy",
                        "upstream",
                        *FIXED,
                    )
                }
                for group in ("ratio_vs_serial", "ratio_vs_strongest")
            },
        )
    return dict(
        price_models=summary,
        unit_prediction_mae={m: st.mean(values) for m, values in route_errors.items()},
        prompts=per_prompt,
    )


def report(path):
    rows = list(read(path))
    data = validate(rows)
    timed = [r for r in rows if r["stage"] in ("reference", "mixed")]
    by_width = defaultdict(list)
    for d in data.values():
        for o, ms, draft in d["samples"]:
            by_width[o["width"]].append((ms, draft))
    return dict(
        diagnostic=True,
        conditional_on="one-row draft history, ranked top 1-8 without suffix copy",
        meta=rows[0],
        timed_streams=len(timed),
        flagged=sum(bool(r["issues"]) for r in timed),
        flags=dict(Counter(k for r in timed for k in r["issues"])),
        thermal=dict(Counter(r["thermal"][-1] for r in timed)),
        power=sorted({r["power"] for r in timed}),
        aligned=sum(len(d["samples"]) for d in data.values()),
        unmatched=sum(d["lost"] for d in data.values()),
        by_width={
            str(w): dict(
                rounds=len(v),
                median_ms=st.median(a for a, b in v),
                median_proposal_ms=st.median(b for a, b in v),
            )
            for w, v in sorted(by_width.items())
        },
        **score(data),
    )
