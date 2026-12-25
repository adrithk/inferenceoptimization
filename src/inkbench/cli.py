import argparse
import json
import sys
from pathlib import Path

from . import LOCAL, ROOT, analysis, bench, host, policy
from .engine import Engine, fast_mode, write
from .prompts import suite

# Commands that construct the Engine with the CLI's backend options.
FAST_INTERACTIVE_CHUNK = 128


def _fast_prefill_available() -> bool:
    from .fast_model import nax_available

    return nax_available()


FAST_COMMANDS = ("generate", "chat", "agent", "serve", "benchmark", "feasibility", "profile", "soak", "limits")


def dump(x):
    print(json.dumps(x, indent=2, default=str))


def main():
    try:
        return _main()
    except host.PowerError as error:
        raise SystemExit(str(error)) from None


def _main():
    parser = argparse.ArgumentParser(
        description="Inkling on the M5 Air. Use generate for text and benchmark for timings."
    )
    parser.add_argument(
        "command",
        choices="status study limits overhead invariant timeline traffic divergence projections parity transfer frontier chat agent serve pilot generate verify profile probes calibrate benchmark feasibility compare replay autotune soak demo bandwidth groups packed shortlist".split(),
    )
    parser.add_argument(
        "--prompt",
        default="Write an efficient stable priority queue in Python. Explain your implementation.",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="serial, upstream, nocopy, copy8, linear2..8, skip, calibrated, adaptive, exact-linear4, exact-upstream, exact-m5; FastModel: fast-serial, fast-m5, fast-linear2..8",
    )
    parser.add_argument(
        "--weights-fast",
        type=Path,
        default=None,
        help="FastModel weights directory (default .local/weights_fast when a fast-* mode is selected)",
    )
    parser.add_argument(
        "--drafter-adapter",
        type=Path,
        default=None,
        help="Distilled drafter adapter .safetensors from inkbench.drafter_tune",
    )
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--aa-pairs", type=int, default=4)
    parser.add_argument("--long-modes", nargs="+")
    parser.add_argument(
        "--idle-seconds",
        type=int,
        default=0,
        help="Study: idle VM samples before load and after warmup. Limits: settle before each attempt (default 10).",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=3,
        help="Limits only. Retries per context when every flag is system-wide.",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=600,
        help="Soak only. Idle seconds before the timed window, then wait for nominal.",
    )
    parser.add_argument("--long-reps", type=int, default=2)
    parser.add_argument(
        "--drafter", choices=["none", "default", "specialist"], default="default"
    )
    parser.add_argument(
        "--stock-head",
        action="store_true",
        help="Use the original lazy drafter head builder",
    )
    parser.add_argument("--chunk", type=int)
    parser.add_argument(
        "--history-tokens",
        type=int,
        default=None,
        help="Chat/agent/serve input budget including the current message (default 2048 chat, 6144 agent/serve)",
    )
    parser.add_argument(
        "--suite", choices=["smoke", "dev", "sweep", "aa", "held"], default="smoke"
    )
    parser.add_argument("--context", "--contexts", nargs="+", dest="contexts", type=int)
    parser.add_argument(
        "--grouped",
        action="store_true",
        help="parity/overhead: only the grouped-expert correction and its comparisons",
    )
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Generate or chat. Prefill the answer header to start directly in the text channel.",
    )
    parser.add_argument("--routes", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument(
        "--require-ac",
        action="store_true",
        help="Run a soak, study, overhead capture or benchmark only while on AC.",
    )
    parser.add_argument("--seconds", type=int, default=1200)
    parser.add_argument("--base", default="serial")
    parser.add_argument("--candidate", default="upstream")
    parser.add_argument("--input", nargs="+", type=Path)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Serve: local bind address (default 127.0.0.1)",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="Agent: workspace root directory (default current working directory)",
    )
    parser.add_argument(
        "--effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
        default="low",
        help="Agent/serve: Inkling reasoning effort (default low)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=64,
        help="Agent: max tool-calling steps per user request (default 64; 0 = no limit)",
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Agent: prompt + reply token window; replies have no fixed cap and "
        "may use whatever room is left (default 10240). Raising it uses more RAM.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Agent: auto-approve file edits and shell commands",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="Agent: stream model thinking tokens to stderr",
    )
    a = parser.parse_args()
    cmd = a.command
    prompt_explicit = any(x == "--prompt" or x.startswith("--prompt=") for x in sys.argv[1:])
    a.agent_prompt = a.prompt if (cmd == "agent" and prompt_explicit) else None
    if a.port is None:
        a.port = 8080 if cmd == "serve" else 8787
    if a.history_tokens is None:
        a.history_tokens = 8192 if cmd == "agent" else (6144 if cmd == "serve" else 2048)
    if cmd in ("agent", "serve") and a.mode is None:
        fast_dir = a.weights_fast or (LOCAL / "weights_fast")
        if (fast_dir / "meta.json").exists():
            a.mode = "fast-serial" if a.drafter == "none" else "fast-m5"
        else:
            a.mode = "serial" if a.drafter == "none" else "exact-m5"
    if a.require_ac and (
        cmd not in ("soak", "overhead", "benchmark", "study") or a.input
    ):
        parser.error(
            "--require-ac applies to soak, overhead, benchmark and study captures"
        )
    if a.idle_seconds < 0 or (a.idle_seconds and cmd not in ("study", "limits")):
        parser.error(
            "--idle-seconds requires study or limits and a nonnegative integer"
        )
    exact = [
        m
        for m in [a.mode, *(a.modes or []), *(a.long_modes or [])]
        if m and m.startswith("exact-")
    ]
    if exact:
        from .exact import decoder

        try:
            for m in exact:
                decoder(m)
        except ValueError as error:
            parser.error(str(error))
        if a.drafter == "none":
            parser.error("exact speculative verification requires a drafter")
    requested = [m for m in [a.mode, *(a.modes or []), *(a.long_modes or [])] if m]
    fast = [m for m in requested if m.startswith("fast-")]
    use_fast = bool(fast) or a.weights_fast is not None
    if use_fast:
        if len(fast) != len(requested):
            parser.error(
                "cannot mix fast-* FastModel modes with packed LAMQ modes in one invocation"
            )
        try:
            for m in fast:
                fast_mode(m)
        except ValueError as error:
            parser.error(str(error))
        if a.drafter == "none" and any(m != "fast-serial" for m in fast):
            parser.error("fast-m5 and fast-linear* require a drafter")
        if cmd not in FAST_COMMANDS:
            parser.error("fast-* modes support " + ", ".join(FAST_COMMANDS))
        if cmd == "benchmark" and a.suite in ("aa", "sweep"):
            parser.error("fast-* benchmarks use --suite smoke, dev or held")
        if a.routes:
            parser.error("routing capture is only supported on packed LAMQ modes")
    if a.drafter_adapter is not None:
        if a.drafter == "none":
            parser.error("--drafter-adapter requires a drafter")
        if cmd not in FAST_COMMANDS:
            parser.error("--drafter-adapter supports " + ", ".join(FAST_COMMANDS))
    engine_options = dict(
        backend="fast" if use_fast else "lamq",
        fast_weights=a.weights_fast,
        drafter_adapter=a.drafter_adapter,
    )
    if a.chunk is None:
        a.chunk = (
            32
            if exact
            or use_fast
            or cmd
            in (
                "chat",
                "agent",
                "serve",
                "study",
                "timeline",
                "traffic",
                "transfer",
                "frontier",
                "limits",
                "soak",
                "parity",
                "overhead",
            )
            else 256
        )
        if use_fast and not exact and cmd in ("agent", "serve") and _fast_prefill_available():
            # Interactive FastModel prefill runs on the M5 neural accelerators in
            # 128-token chunks (~2.3x the 32-token path; 256 exceeds the 10.5 GB
            # peak budget at 3.5K context); benchmarks stay at 32.
            a.chunk = FAST_INTERACTIVE_CHUNK
    if a.mode is None:
        a.mode = "linear4" if cmd == "chat" and a.drafter != "none" else "serial"
        if use_fast:
            a.mode = "fast-" + a.mode
    if cmd in ("chat", "agent", "serve") and (a.contexts or a.out or a.history_tokens < 1):
        parser.error(
            f"{cmd} uses in-memory history and a positive --history-tokens limit"
        )
    if a.max_context is not None and (cmd != "agent" or a.max_context < 2048):
        parser.error("--max-context applies to agent and must be at least 2048")
    if a.direct and (cmd not in ("generate", "chat") or a.contexts):
        parser.error("--direct requires generate or chat without --context")
    if cmd == "frontier":
        from .frontier import collect

        if a.input:
            if len(a.input) != 1 or a.out:
                parser.error("frontier takes exactly one log to score")
            from .frontier_analysis import report

            return dump(report(a.input[0]))
        if (
            not a.out
            or a.contexts
            or a.modes
            or a.chunk != 32
            or a.stock_head
            or a.drafter != "default"
            or a.suite not in ("dev", "smoke")
        ):
            parser.error(
                "frontier requires --out NEW_FILE and native development prompts with the default drafter"
            )
        return collect(
            a.out,
            3 if a.limit is None else a.limit,
            128 if a.tokens is None else a.tokens,
            2 if a.reps is None else a.reps,
        )
    if cmd == "transfer":
        from .transfer import capture, report

        if bool(a.input) == bool(a.out) or (a.input and len(a.input) != 1):
            parser.error(
                "transfer expects --out NEW_JSONL to capture or --input JSONL to score"
            )
        if (
            a.contexts
            or a.tokens
            or a.reps
            or a.modes
            or a.chunk != 32
            or a.drafter != "default"
            or a.stock_head
        ):
            parser.error("transfer uses the frozen 128-token default-drafter protocol")
        if a.input:
            return dump(report(a.input[0]))
        return capture(a.out)
    if cmd == "parity" and not a.input and a.suite == "dev":
        from .stream_probe import suite_run

        if (
            not a.out
            or a.drafter == "none"
            or a.stock_head
            or (a.contexts and len(a.contexts) != 1)
        ):
            parser.error(
                "parity --suite dev requires --out NEW_FILE, one context and a tiled drafter"
            )
        if a.grouped and exact:
            parser.error("--grouped is for native decoders only")
        from .stream_probe import GROUPED, ROTATED

        return suite_run(
            a.out,
            a.tokens or 256,
            a.modes or ("linear4", "upstream"),
            drafter=a.drafter,
            chunk=a.chunk,
            sets=((), GROUPED, ROTATED) if a.grouped else None,
            context=(a.contexts or [0])[0],
            limit=3 if a.limit is None else a.limit,
        )
    if cmd == "overhead":
        from . import overhead

        if a.input:
            return dump(overhead.report(a.input[0]))
        if not a.out or a.drafter != "default":
            parser.error("overhead requires --out NEW_FILE or --input FILE")
        return overhead.collect(
            a.out,
            a.tokens or 256,
            a.modes or ("linear4", "upstream"),
            a.reps or 1,
            a.chunk,
            overhead.FOCUS if a.grouped else overhead.CONDITIONS,
            require_ac=a.require_ac,
        )
    if cmd in ("divergence", "projections", "parity"):
        if cmd == "divergence":
            from .divergence import run
        elif cmd == "parity":
            from .stream_probe import run
        else:
            from .projection_probe import run

        if not a.input or len(a.input) != 1 or not a.out:
            parser.error(f"{cmd} requires --input ROUTING_JSONL --out NEW_FILE")
        return run(a.input[0], a.out)
    if cmd in ("limits", "soak"):
        from . import limits

        if not a.out or a.stock_head or a.attempts < 1 or a.cooldown < 0:
            parser.error(f"{cmd} requires --out NEW_FILE and the tiled head")
        if a.drafter == "none" and a.mode not in ("serial", "fast-serial"):
            parser.error("without a drafter use --mode serial")
        if cmd == "limits":
            return limits.ladder(
                a.out,
                a.drafter,
                a.mode,
                a.contexts or limits.LADDER,
                a.tokens or 64,
                a.attempts,
                a.idle_seconds or 10,
                a.chunk,
                engine=engine_options,
            )
        if a.contexts and len(a.contexts) != 1:
            parser.error("soak uses one --context (0 keeps the native prompt length)")
        return limits.soak(
            a.out,
            a.drafter,
            a.mode,
            (a.contexts or [0])[0],
            a.tokens or 256,
            a.seconds,
            a.cooldown,
            a.chunk,
            json.loads(a.profile.read_text()) if a.profile else None,
            require_ac=a.require_ac,
            engine=engine_options,
        )
    if cmd in ("study", "timeline", "traffic"):
        from . import study

        if not a.out or (cmd != "study" and a.drafter == "none"):
            parser.error("supply --out NEW_FILE and a drafter for timeline or traffic")
        if (
            a.tokens is not None
            and a.tokens < 2
            or a.reps is not None
            and a.reps < 1
            or a.chunk < 1
        ):
            parser.error(
                "expected at least two tokens, a positive chunk and positive repetitions"
            )
        if cmd == "study":
            serial_only = a.drafter == "none"
            return study.collect(
                a.out,
                a.drafter,
                a.stock_head,
                a.reps or 2,
                a.tokens or 32,
                a.chunk,
                a.modes or (["serial"] if serial_only else study.MODES),
                a.aa_pairs,
                a.long_reps,
                a.contexts or (),
                a.long_modes or (["serial"] if serial_only else ["linear4", "serial"]),
                a.idle_seconds,
                require_ac=a.require_ac,
            )
        if cmd == "traffic":
            from .profile import traffic

            if a.contexts or a.stock_head or a.reps:
                parser.error("traffic runs a single native-length, tiled-head replay")
            return traffic(
                a.out,
                a.drafter,
                a.chunk,
                a.modes or ["serial", "linear4", "upstream"],
                a.tokens or 256,
            )
        from .profile import profile as capture_timeline

        if a.contexts or a.stock_head:
            parser.error("timeline uses the native prompt length and tiled head")
        return capture_timeline(
            a.out,
            a.drafter,
            a.chunk,
            a.modes or ["serial", "linear4", "upstream"],
            a.tokens or 256,
            a.reps or 1,
        )
    if not a.modes and use_fast:
        a.modes = ["fast-serial"] + (["fast-m5"] if a.drafter != "none" else [])
    a.modes = a.modes or ["serial", "upstream"]
    if cmd == "pilot":
        from .pilot import pilot

        if a.stock_head:
            parser.error("pilot uses the tiled draft head")
        if not a.out or len(a.contexts or [128]) != 1:
            parser.error("pilot requires --out NEW_DIRECTORY and one context")
        return pilot(
            a.out, a.drafter, a.chunk, (a.contexts or [128])[0], a.tokens or 32
        )
    if cmd == "status":
        lock = json.loads((ROOT / "artifacts.json").read_text())
        sizes = [
            (LOCAL / k / f, n)
            for k in ("weights", "drafter")
            for f, (n, _) in lock[k]["files"].items()
        ]
        ready = sum(p.exists() and p.stat().st_size == n for p, n in sizes)
        present = sum(
            (p if p.exists() else Path(str(p) + ".part")).stat().st_size
            for p, n in sizes
            if p.exists() or Path(str(p) + ".part").exists()
        )
        dump(
            dict(
                files=len(sizes),
                complete=ready,
                bytes_on_disk=present,
                bytes_needed=sum(n for _, n in sizes),
                runtime=(LOCAL / "upstream/runtime_mlx").exists(),
            )
        )
        return
    if cmd in ("replay", "compare", "autotune"):
        if not a.input:
            parser.error("provide --input JSONL file(s)")
        rows = [r for path in a.input for r in bench.read(path)]
        if cmd == "compare":
            result = analysis.summarize(rows, a.base, a.candidate)
        elif cmd == "autotune":
            result = bench.rank(rows)
        else:
            if not a.tokens:
                parser.error("specify --tokens for the fixed oracle horizon")
            result = analysis.oracle(rows, a.tokens)
        dump(result)
        return
    if cmd == "shortlist":
        from .shortlist import measure

        dump(measure())
        return
    if cmd == "invariant":
        from .invariant import dense_measure, measure

        reps = a.reps if a.reps is not None else 11
        dump(dense_measure(reps=reps) if a.modes == ["dense"] else measure(reps=reps))
        return
    if cmd == "packed":
        from .packed import measure

        dump(measure(reps=a.reps if a.reps is not None else 21))
        return
    if cmd in ("groups", "bandwidth"):
        if cmd == "groups":
            from .group_probe import measure
        else:
            from .bandwidth import measure
        dump(measure())
        return
    if cmd == "demo":
        from .demo import serve

        return serve(a.input, a.port)
    if not a.contexts:
        if cmd == "feasibility":
            a.contexts = [128, 512, 2048, 4096, 8192, 16384]
        elif cmd == "benchmark" and a.suite == "held":
            a.contexts = [512, 2048, 4096]
        elif cmd in ("benchmark", "calibrate", "profile"):
            a.contexts = [512]
        else:
            a.contexts = [0]
    # Agent: no --tokens means no fixed reply cap (bounded by --max-context).
    a.agent_tokens = a.tokens
    if a.tokens is None:
        a.tokens = (
            4096
            if cmd in ("agent", "serve")
            else 256
            if cmd in ("feasibility", "generate", "chat") or a.suite == "held"
            else 8
            if cmd == "probes"
            else 64
        )
    if a.reps is None:
        a.reps = 5 if a.suite == "held" else 1
    if min(a.tokens, a.reps, a.seconds) < 1 or min(a.contexts) < 0:
        parser.error("invalid experiment dimensions")
    a.out = a.out or ROOT / "runs" / (
        cmd + (".json" if cmd == "calibrate" else ".jsonl")
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    profile = json.loads(a.profile.read_text()) if a.profile else None
    if cmd in ("generate", "chat", "agent", "serve") and sys.stderr.isatty():
        print("Loading Inkling…", file=sys.stderr)
    host.check_ac(a.require_ac)
    engine = Engine(
        a.drafter,
        a.chunk,
        stock_head=a.stock_head,
        backend=engine_options["backend"],
        fast_weights=engine_options["fast_weights"],
        drafter_adapter=engine_options["drafter_adapter"],
    )
    engine.require_ac = a.require_ac
    if cmd == "chat":
        from .chat import chat

        return chat(engine, a, profile)
    if cmd == "agent":
        from .agent import run_agent

        return run_agent(engine, a)
    if cmd == "serve":
        from .server import serve

        return serve(engine, a)
    if cmd == "probes":
        from .diagnostics import probes

        with a.out.open("x") as f:
            for row in probes(engine, a.prompt, a.tokens, a.reps, a.contexts[0]):
                write(f, row)
        return
    if cmd == "benchmark":
        return bench.bench(engine, a, profile)
    if cmd == "verify":
        checks = list(engine.verify(a.prompt))
        dump(checks)
        if not all(r["passed"] for r in checks):
            raise SystemExit(1)
    if cmd == "generate":
        if sys.stderr.isatty():
            print("Generating…", file=sys.stderr)
        with a.out.open("w") as f:
            r = engine.run(
                a.prompt,
                a.mode,
                a.contexts[0],
                a.tokens,
                profile,
                events=f,
                echo=True,
                direct=a.direct,
            )
        if r["stop"] == "limit":
            print(
                f"Reached --tokens {a.tokens}. The answer may be incomplete.",
                file=sys.stderr,
            )
        if not r["answer_tokens"]:
            print(
                "No answer text yet. Increase --tokens or try --direct.",
                file=sys.stderr,
            )
        first = r["first_answer_s"]
        visible = f", first answer {first:.2f}s" if first is not None else ""
        print(
            f"Interactive {r['tps']:.2f} tok/s, TTFT {r['ttft_s']:.2f}s{visible}. "
            f"{r['answer_tokens']} answer tokens / {len(r['ids'])} total. {a.out}",
            file=sys.stderr,
        )
        if r["issues"]:
            print("Timing warning – " + ", ".join(r["issues"]), file=sys.stderr)
    if cmd in ("feasibility", "profile"):
        if cmd == "profile":
            engine.run(a.prompt, a.mode, a.contexts[0], a.tokens, profile)
            rows = (
                engine.run(
                    a.prompt,
                    a.mode,
                    c,
                    a.tokens,
                    profile,
                    diagnostic=True,
                    route=a.routes,
                )
                for c in a.contexts
            )
        else:
            rows = bench.feasibility(engine, a)
        with a.out.open("x") as f:
            for r in rows:
                write(f, r)
                print(r["mode"], r["context"], r["tps"], r["issues"], flush=True)
                if not r["valid"]:
                    raise SystemExit(1)
    if cmd == "calibrate":
        records = []
        with a.out.with_suffix(".rounds.jsonl").open("x") as f:
            for c in a.contexts:
                engine.run(a.prompt, "upstream", c, a.tokens)
                for _, _, text in suite("dev")[: a.limit]:
                    ref = engine.run(text, "serial", c, a.tokens)
                    r = engine.run(text, "upstream", c, a.tokens, diagnostic=True)
                    if not r["valid"] or not ref["valid"] or ref["ids"] != r["ids"]:
                        raise RuntimeError("unclean calibration or divergent IDs")
                    write(f, r)
                    records.extend(r["rounds"])
        calibration = policy.calibrate(records)
        calibration["device_key"] = engine.token
        a.out.write_text(json.dumps(calibration, indent=2))
        dump(calibration)


if __name__ == "__main__":
    main()
