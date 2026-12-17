"""Bounded development screen on one resident model. Keep every trial."""

import random
import time
from pathlib import Path

from . import host
from .analysis import mismatch
from .engine import Engine, write
from .exact import METHODS
from .prompts import suite

MODES = ("serial", "upstream", "linear2", "linear3", "linear4", "linear6", "linear8")
ALLOWED = set(MODES) | {"exact-" + name for name in METHODS}
REPLAY = ("explain", "prose", "Explain how black holes work.")


def schedule(reps, modes=MODES):
    rng = random.Random(5123)
    tasks = suite("dev")[:3]
    for rep in range(reps):
        rng.shuffle(tasks)
        for task in tasks:
            order = list(modes)
            rng.shuffle(order)
            for mode in order:
                yield rep, task, mode


def collect(
    path,
    drafter="default",
    stock=False,
    reps=2,
    tokens=32,
    chunk=32,
    modes=MODES,
    aa=4,
    replay=2,
    contexts=(),
    long_modes=("linear4", "serial"),
    idle_seconds=0,
    *,
    require_ac=False,
):
    if (
        (tokens < 2 or min(chunk, reps) < 1 or any(ctx < 1 for ctx in contexts))
        or min(aa, replay) < 0
        or idle_seconds < 0
    ):
        raise ValueError("invalid study dimensions")
    if drafter == "none" and (stock or set(modes) | set(long_modes) != {"serial"}):
        raise ValueError("without a drafter use serial only and omit --stock-head")
    if len(set(modes)) != len(modes) or not set(modes) <= ALLOWED or not modes:
        raise ValueError("use distinct baseline modes")
    if (
        len(set(long_modes)) != len(long_modes)
        or not set(long_modes) <= ALLOWED
        or not long_modes
    ):
        raise ValueError("use distinct long replay modes")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    host.check_ac(require_ac)
    with path.open("x") as f:

        def idle(stage):
            a = host.sample()
            time.sleep(idle_seconds)
            b = host.sample()
            return dict(
                stage=stage,
                seconds=b["at"] - a["at"],
                before=a,
                after=b,
                issues=host.issues(a, b),
            )

        unloaded = idle("unloaded") if idle_seconds else None
        before = host.sample()
        host.check_ac(require_ac, before)
        t = time.perf_counter()
        eng = Engine(drafter, chunk, stock_head=stock)
        eng.require_ac = require_ac
        load = time.perf_counter() - t
        after = host.sample()
        write(
            f,
            dict(
                stage="load",
                require_ac=require_ac,
                seconds=load,
                before=before,
                after=after,
                issues=host.issues(before, after),
                machine=eng.machine,
                device_key=eng.token,
                drafter=drafter,
                stock_head=stock,
                chunk=chunk,
                reps=reps,
                tokens=tokens,
                modes=modes,
                aa=aa,
                replay=replay,
                contexts=contexts,
                long_modes=long_modes,
                idle_seconds=idle_seconds,
                recommended_bytes=eng.mx.device_info(eng.mx.gpu).get(
                    "max_recommended_working_set_size"
                ),
                resident_mlx_bytes=eng.mx.get_active_memory(),
            ),
        )
        if unloaded:
            write(f, unloaded)
        host.check_ac(require_ac, after)
        print("loaded", drafter, round(load, 2), host.issues(before, after), flush=True)
        refs = {}
        heavy = 0

        def trial(stage, task, mode, n, rep=0, ctx=0):
            nonlocal heavy
            pid, category, text = task
            if host.thermal() in ("serious", "critical"):
                raise RuntimeError("thermal stop")
            r = eng.run(text, mode, ctx, n)
            key = (r["prompt_hash"], n)
            if mode == "serial":
                refs.setdefault(key, r["ids"])
            diff = mismatch(refs[key], r["ids"]) if key in refs else None
            r.update(
                stage=stage,
                prompt_id=pid,
                category=category,
                rep=rep,
                reference=key in refs,
                difference=diff,
            )
            r["valid"] &= (
                stage in ("screen", "repeat", "aa") and key in refs and diff is None
            )
            write(f, r)
            host.check_ac(require_ac, r["after"])
            print(
                stage,
                rep,
                pid,
                mode,
                round(r["tps"], 2),
                r["issues"],
                diff["index"] if diff else "-",
                r["after"]["thermal"],
                flush=True,
            )
            # Bound disruption if macOS keeps evicting large amounts after startup.
            delta = r["after"]["swapouts"] - r["before"]["swapouts"]
            heavy = heavy + 1 if delta > 16384 else 0
            if heavy >= 2 or "critical" in r["issues"]:
                raise RuntimeError("sustained pressure")
            return r

        trial("cold", REPLAY, "linear4" if "linear4" in modes else modes[0], 32)
        time.sleep(5)
        for mode in modes:
            trial("warmup", REPLAY, mode, 16)
        if idle_seconds:
            write(f, idle("resident"))
        for task in suite("dev")[:3]:
            trial("reference", task, "serial", tokens)
        for pair in range(aa):
            for arm in range(2):
                trial("aa", suite("dev")[pair % 3], "serial", tokens, 2 * pair + arm)
        for rep, task, mode in schedule(reps, modes):
            trial("screen", task, mode, tokens, rep)
        if replay:
            trial("reference", REPLAY, "serial", 256)
            for rep in range(replay):
                for mode in long_modes if rep % 2 == 0 else reversed(long_modes):
                    trial("repeat", REPLAY, mode, 256, rep)
        for mode in (
            "serial",
            "upstream",
            "linear4",
            *(m for m in modes if m.startswith("exact-")),
        ):
            if mode not in modes:
                continue
            for ctx in contexts:
                r = trial("fit", suite("dev")[0], mode, tokens, ctx=ctx)
                if r["issues"]:
                    break
