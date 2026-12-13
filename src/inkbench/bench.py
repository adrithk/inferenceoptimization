"""Sequential trials, randomized within each pair. Resumption requires identical settings."""

import json
import random
import statistics
import time
from pathlib import Path

from . import host
from .analysis import mismatch
from .engine import digest, write
from .prompts import suite


def read(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def startup(engine, args):
    """Record initial residency separately. Never retry a failed measured row."""
    row = engine.run(suite("dev")[0][2], ctx=min(args.contexts), n=8)
    row.update(diagnostic=True, stage="startup")
    with Path(args.out).with_suffix(".startup.jsonl").open("a") as f:
        write(f, row)
    if row["issues"]:
        print("Startup excluded", row["issues"], flush=True)
        time.sleep(5)


def bench(engine, args, profile):
    split = args.suite
    tasks = suite("dev" if split != "held" else "held")
    if split == "smoke":
        tasks = tasks[:1]
    if split == "aa":
        args.modes = ["upstream", "upstream"]
        args.reps = max(20, args.reps)
        tasks = tasks[:3]
    if split == "sweep":
        args.modes = [
            "serial",
            "upstream",
            "linear2",
            "linear3",
            "linear4",
            "linear6",
            "linear8",
        ]
    if split == "held" and (args.reps < 5 or len(args.modes) != 2):
        raise ValueError("held requires exactly two modes and >=5 repetitions")
    if args.limit:
        if split == "held":
            raise ValueError("cannot filter the held-out suite")
        tasks = tasks[: args.limit]
    profiles = (
        profile if any(m in ("calibrated", "adaptive") for m in args.modes) else None
    )
    key = digest(
        [
            tasks,
            engine.token,
            args.contexts,
            args.reps,
            args.modes,
            args.tokens,
            profiles,
            split,
        ]
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        past = list(read(path))
        if any(r.get("session") != key for r in past):
            raise ValueError("changed experiment, choose a new --out")
        for r in past:
            if not r["valid"]:
                raise ValueError(
                    "invalid previous trial, preserve evidence and use a fresh output"
                )
            done.add((r["rep"], r["context"], r["prompt_id"], r["config"]))
    startup(engine, args)
    rng = random.Random(1954)
    if args.cold:
        host.recover()
    warmed = set()
    refs = {}
    with path.open("a") as f:
        for rep in range(args.reps):
            jobs = [(ctx, t) for ctx in args.contexts for t in tasks]
            rng.shuffle(jobs)
            for ctx, (pid, cat, text) in jobs:
                ix = list(enumerate(args.modes))
                if len(ix) == 2:
                    if (int(digest([pid, ctx])[:8], 16) + rep) % 2:
                        ix.reverse()
                else:
                    rng.shuffle(ix)
                for i, mode in ix:
                    label = mode if split != "aa" else ("A", "B")[i]
                    if (rep, ctx, pid, label) in done:
                        continue
                    if host.thermal() in ("serious", "critical"):
                        host.recover()
                    if (ctx, pid) not in refs:
                        ref = engine.run(text, ctx=ctx, n=args.tokens)
                        if not ref["valid"]:
                            raise RuntimeError(
                                "Unstable serial reference: " + str(ref["issues"])
                            )
                        refs[ctx, pid] = ref["ids"]
                    if (ctx, mode) not in warmed:
                        warm = engine.run(text, mode, ctx, args.tokens, profile)
                        warmed.add((ctx, mode))
                        if not warm["valid"]:
                            raise RuntimeError(
                                "Unstable warmup: " + str(warm["issues"])
                            )
                    row = engine.run(text, mode, ctx, args.tokens, profile)
                    diff = mismatch(refs[ctx, pid], row["ids"])
                    row.update(
                        config=label,
                        prompt_id=pid,
                        category=cat,
                        session=key,
                        rep=rep,
                        difference=diff,
                        valid=row["valid"] and diff is None,
                        order=[m for _, m in ix],
                    )
                    if diff:
                        from .diagnostics import top_two
                        from .prompts import prompt_ids

                        row["serial_gap"] = top_two(
                            engine, prompt_ids(engine.rt, text, ctx), diff["prefix"]
                        )
                    write(f, row)
                    print(
                        pid,
                        ctx,
                        rep,
                        label,
                        round(row["tps"], 2),
                        "match" if diff is None else "DIVERGED",
                        row["issues"],
                        flush=True,
                    )
                    if row["issues"]:
                        raise RuntimeError("pressure or power change. Timings invalid.")
                    if diff and split in ("aa", "held"):
                        raise RuntimeError("failed serial parity")


def feasibility(engine, args):
    question = suite("dev")[0][2]
    startup(engine, args)
    for mode in args.modes:
        for ctx in sorted(args.contexts):
            r = engine.run(question, mode, ctx, args.tokens)
            yield r
            if not r["valid"]:
                return


def soak(engine, args, profile):
    text = suite("dev")[0][2]
    ctx = args.contexts[0]
    startup(engine, args)
    reference = engine.run(text, ctx=ctx, n=args.tokens)
    if not reference["valid"]:
        raise ValueError("unstable reference")
    engine.run(text, args.mode, ctx, args.tokens, profile)
    host.recover()
    start = time.monotonic()
    while time.monotonic() - start < args.seconds:
        row = engine.run(text, args.mode, ctx, args.tokens, profile)
        row["wall_s"] = time.monotonic() - start
        row["valid"] &= row["ids"] == reference["ids"]
        yield row
        if not row["valid"]:
            break


def rank(rows):
    """Select best development config by geometric mean across matched prompts."""
    import math
    from collections import defaultdict

    obs = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if int(r["prompt_id"].split("-")[-1]) >= 3:
            raise ValueError("never tune on held-out rows")
        name = r["drafter"] + "/" + r["mode"]
        key = r["context"], r["prompt_id"], r["rep"]
        obs[r["category"]][name][key] = r
    winners = {}
    for cat, configs in obs.items():
        keys = set().union(*(set(x) for x in configs.values()))
        rates = {}
        for name, data in configs.items():
            if set(data) != keys or not all(x["valid"] for x in data.values()):
                continue
            rates[name] = math.exp(
                statistics.mean(math.log(x["tps"]) for x in data.values())
            )
        winners[cat] = dict(
            rates=rates, winner=max(rates, key=rates.get) if rates else None
        )
    return winners
