"""Prefix KV-cache reuse (`inkbench.prefix_cache`).

CPU: session bookkeeping against a token-history fake model, agent / server
wiring and `CopySeed`. Metal (INK_METAL_TEST=1): greedy parity on the pinned
runtime's miniature model, and on the real FastModel checkpoint when
`.local/weights_fast` is present: a multi-turn conversation through a
`PrefixSession` must emit exactly the token IDs of fresh full prefills.
"""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".local" / "upstream"))

from inkbench.prefix_cache import PrefixSession, common_prefix  # noqa: E402

METAL = os.environ.get("INK_METAL_TEST") == "1"


# ---------------------------------------------------------------------------
# A deterministic stand-in model: the "KV state" is the token history itself.
# ---------------------------------------------------------------------------


class _Arr:
    """Minimal `out[0, -1]` container for the fake model's argmax output."""

    def __init__(self, v):
        self.v = v

    def __getitem__(self, idx):
        return self


class FakeCache:
    def __init__(self):
        self.tokens: list[int] = []
        self.chunks: list[int] = []
        self.closed = False
        self._spec_recording = False

    @property
    def seq_len(self):
        return len(self.tokens)

    @property
    def state(self):
        return []

    def clone(self):
        c = FakeCache()
        c.tokens = list(self.tokens)
        c.chunks = list(self.chunks)
        return c

    def close(self):
        self.closed = True


class FakeModel:
    """`next = hash(history)`; taps record absolute positions."""

    def __init__(self):
        self.forwarded = 0

    def make_cache(self):
        return FakeCache()

    @staticmethod
    def next_token(history):
        h = hashlib.sha256(",".join(map(str, history)).encode()).digest()
        return int.from_bytes(h[:2], "little")

    def _fwd(self, ids, cache=None, tap_visits=()):
        cache = cache if cache is not None else FakeCache()
        start = cache.seq_len
        cache.tokens.extend(int(t) for t in ids)
        cache.chunks.append(len(ids))
        self.forwarded += len(ids)
        out = _Arr(self.next_token(cache.tokens))
        if tap_visits:
            return out, cache, list(range(start, cache.seq_len))
        return out, cache

    forward_argmax = forward_prefill_chunk = _fwd


class FakeDrafter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.positions: list[int] = []
        self.ctx_k, self.ctx_v, self.f_rnn = [], [], None

    @property
    def ctx_len(self):
        return len(self.positions)

    def push_context(self, taps, start_pos):
        assert start_pos == len(self.positions), (start_pos, len(self.positions))
        self.positions.extend(taps)

    def context_state(self):
        return list(self.positions)

    def restore_context(self, st):
        self.positions = list(st)


def fake_generate(m, session, ids, n, drafter=None):
    """Greedy decode like the real decoders; offers the live cache at the end."""
    if session is None:
        cache = m.make_cache()
        if drafter is not None:
            drafter.reset()
        out, cache, taps = m.forward_argmax(ids, cache=cache, tap_visits=(1,))
        start = 0
    else:
        out, cache, taps, start, _ = session.prefill(
            m, ids, ordered=False, prefill_chunk=4, tap_visits=(1,), drafter=drafter
        )
    if drafter is not None:
        drafter.push_context(taps, start_pos=start)
    emitted = [out.v]
    while len(emitted) < n:
        out, cache, taps = m.forward_argmax([emitted[-1]], cache=cache, tap_visits=(1,))
        if drafter is not None:
            drafter.push_context(taps, start_pos=cache.seq_len - 1)
        emitted.append(out.v)
    if session is not None:
        session.offer_live([*ids, *emitted[:-1]], cache, drafter)
    return emitted


class PrefixSessionBookkeeping(unittest.TestCase):
    def setUp(self):
        self.m = FakeModel()
        self.d = FakeDrafter()

    def fresh(self, ids, n=6):
        return fake_generate(FakeModel(), None, ids, n, FakeDrafter())

    def test_common_prefix(self):
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(common_prefix([], [1]), 0)
        self.assertEqual(common_prefix([5, 6], [5, 6]), 2)

    def test_snapshot_extension_retry_and_divergence(self):
        s = PrefixSession(min_tokens=4)
        p1 = list(range(100, 140))
        self.assertEqual(fake_generate(self.m, s, p1, 6, self.d), self.fresh(p1))
        self.assertEqual(s.last_source, None)
        self.assertEqual(len(s), 1)
        self.assertTrue(s.has_live)

        # Next step re-renders history: shares the whole prompt, not the output.
        p2 = p1 + [7, 7, 7] + list(range(300, 320))
        before = self.m.forwarded
        self.assertEqual(fake_generate(self.m, s, p2, 6, self.d), self.fresh(p2))
        self.assertEqual((s.last_source, s.last_reused), ("snapshot", len(p1) - 1))
        # Only the new tokens (+ the old prompt's last token) and 5 decode steps ran.
        self.assertEqual(self.m.forwarded - before, len(p2) - (len(p1) - 1) + 5)
        self.assertEqual(len(s), 1, "the p2 snapshot supersedes p1's")

        # Identical retry re-runs one token.
        self.assertEqual(fake_generate(self.m, s, p2, 6, self.d), self.fresh(p2))
        self.assertEqual((s.last_source, s.last_reused), ("snapshot", len(p2) - 1))

        # Divergence inside the stored prefix: fresh prefill, no corruption.
        p3 = p1[:10] + [9] * 30
        self.assertEqual(fake_generate(self.m, s, p3, 6, self.d), self.fresh(p3))
        self.assertIsNone(s.last_source)
        self.assertEqual(len(s), 2, "an unrelated prompt keeps the older snapshot")

        # The p2 snapshot survived p3 and was not mutated.
        self.assertEqual(fake_generate(self.m, s, p2, 6, self.d), self.fresh(p2))
        self.assertEqual(s.last_source, "snapshot")

    def test_live_continuation(self):
        s = PrefixSession(min_tokens=4)
        p1 = list(range(500, 540))
        g1 = fake_generate(self.m, s, p1, 8, self.d)
        p2 = p1 + g1 + [1, 2, 3]
        before = self.m.forwarded
        self.assertEqual(fake_generate(self.m, s, p2, 6, self.d), self.fresh(p2))
        self.assertEqual((s.last_source, s.last_reused), ("live", len(p1) + len(g1) - 1))
        self.assertEqual(self.m.forwarded - before, 4 + 5)
        # The drafter context was restored to the live state, then extended.
        self.assertEqual(self.d.positions, list(range(len(p2) + 5)))

    def test_live_refused_when_inconsistent(self):
        s = PrefixSession(min_tokens=4)
        p1 = list(range(40))
        fake_generate(self.m, s, p1, 3, self.d)
        c = FakeCache()
        c.tokens = list(range(10))
        self.assertFalse(s.offer_live(list(range(11)), c), "length mismatch")
        c._spec_recording = True
        self.assertFalse(s.offer_live(list(range(10)), c), "mid-verify")
        c._spec_recording = False
        lagging = FakeDrafter()
        self.assertFalse(s.offer_live(list(range(10)), c, lagging), "drafter lags")

    def test_budget_clear_small_prompts_and_owner_change(self):
        s = PrefixSession(min_tokens=16, max_context=100)
        p1 = list(range(40))
        fake_generate(self.m, s, p1, 3, self.d)
        self.assertEqual(len(s), 1)
        self.assertFalse(s.admit(60, 50))
        self.assertEqual(len(s), 0)
        self.assertFalse(s.has_live)
        self.assertTrue(s.admit(60, 40))

        small = [1, 2, 3]
        self.assertEqual(fake_generate(self.m, s, small, 4, self.d), self.fresh(small, 4))
        self.assertEqual(len(s), 0, "tiny prompts are not snapshotted")

        fake_generate(self.m, s, p1, 3, self.d)
        other = FakeModel()
        fake_generate(other, s, p1, 3, self.d)
        self.assertIsNone(s.last_source, "a different model never reuses state")

    def test_large_chunks_snapshot_on_the_chunk_grid(self):
        s = PrefixSession(min_tokens=4)
        short = list(range(100, 150))  # 50 tokens < one 64-token chunk: nothing to snapshot
        s.prefill(self.m, short, ordered=False, prefill_chunk=64, tap_visits=(1,), drafter=self.d)
        self.assertEqual(len(s), 0)
        p1 = list(range(100, 300))  # 200 tokens, chunk 64 -> snapshot at 192
        cache = s.prefill(self.m, p1, ordered=False, prefill_chunk=64, tap_visits=(1,), drafter=self.d)[1]
        self.assertEqual(len(s._snaps[0]["tokens"]), 192)
        self.assertEqual(cache.chunks, [64, 64, 64, 8], "fresh prefill on the absolute grid")
        self.assertFalse(s.offer_live(p1, cache, None), "no live cache with large chunks")
        p2 = p1 + list(range(900, 1000))
        cache = s.prefill(self.m, p2, ordered=False, prefill_chunk=64, tap_visits=(1,), drafter=self.d)[1]
        self.assertEqual((s.last_source, s.last_reused), ("snapshot", 192))
        self.assertEqual(cache.chunks, [64, 64, 64, 64, 44], "reuse keeps the absolute grid")
        self.assertEqual(len(s._snaps[0]["tokens"]), 256)

    def test_drafter_presence_must_match(self):
        s = PrefixSession(min_tokens=4)
        p1 = list(range(40))
        fake_generate(self.m, s, p1, 3, self.d)
        p2 = p1 + [1, 2, 3, 4]
        self.assertEqual(fake_generate(self.m, s, p2, 3, None), self.fresh(p2, 3))
        self.assertIsNone(s.last_source)

    def test_max_entries_lru(self):
        s = PrefixSession(min_tokens=4, max_entries=2)
        a, b, c = list(range(40)), list(range(100, 140)), list(range(200, 240))
        for p in (a, b, c):
            fake_generate(self.m, s, p, 2, self.d)
        self.assertEqual(len(s), 2)
        fake_generate(self.m, s, a + [1], 2, self.d)
        self.assertIsNone(s.last_source, "the oldest snapshot was evicted")
        fake_generate(self.m, s, c + [1], 2, self.d)
        self.assertEqual(s.last_source, "snapshot")

    def test_unspillable_cache_falls_back_to_ram(self):
        s = PrefixSession(min_tokens=4, ram_limit=0)  # every snapshot "needs" disk
        p1 = list(range(40))
        fake_generate(self.m, s, p1, 3, self.d)
        self.assertEqual(s.stats["spilled"], 0)
        self.assertIsNotNone(s._snaps[0]["cache"])
        p2 = p1 + [5, 6, 7]
        self.assertEqual(fake_generate(self.m, s, p2, 4, self.d), self.fresh(p2, 4))
        self.assertEqual(s.last_source, "snapshot")
        self.assertTrue(PrefixSession(), "an empty session is truthy")

    def test_clear_closes_everything(self):
        s = PrefixSession(min_tokens=4)
        fake_generate(self.m, s, list(range(40)), 3, self.d)
        snap = s._snaps[0]["cache"]
        live = s._live["cache"]
        s.clear()
        self.assertTrue(snap.closed and live.closed)
        self.assertEqual(len(s), 0)
        self.assertFalse(s.has_live)


# ---------------------------------------------------------------------------
# Agent / server wiring (CPU, scripted engine)
# ---------------------------------------------------------------------------


class _Session:
    def __init__(self):
        self.cleared = 0
        self.last_source = "snapshot"
        self.last_reused = 11

    def clear(self):
        self.cleared += 1

    close = clear


class PrefixWiring(unittest.TestCase):
    def test_engine_prefix_session_only_for_fast_backend(self):
        from inkbench.engine import Engine

        e = object.__new__(Engine)
        e.backend, e.chunk = "lamq", 32
        self.assertIsNone(e.prefix_session())
        e.backend, e.chunk = "fast", 512
        self.assertIsNone(e.prefix_session())
        for chunk in (32, 256):
            e.backend, e.chunk = "fast", chunk
            self.assertIsInstance(e.prefix_session(), PrefixSession)

    def test_cli_interactive_chunk_default(self):
        from unittest import mock

        from inkbench import cli
        from test_fast_engine import CliValidation

        class Stop(Exception):
            pass

        def interactive(*argv):
            with (
                mock.patch("sys.argv", ["inkling", *argv]),
                mock.patch.object(cli, "Engine", side_effect=Stop) as model,
                mock.patch.object(cli.host, "check_ac"),
                self.assertRaises(Stop),
            ):
                cli.main()
            return model.call_args

        helper = CliValidation()
        for avail, want in ((True, cli.FAST_INTERACTIVE_CHUNK), (False, 32)):
            with mock.patch.object(cli, "_fast_prefill_available", return_value=avail):
                for cmd in ("agent", "serve"):
                    call = interactive(cmd, "--weights-fast", "/w", "--mode", "fast-m5")
                    self.assertEqual(call.args[1], want, (cmd, avail))
                call = helper.engine_call("benchmark", "--weights-fast", "/w")
                self.assertEqual(call.args[1], 32)
                call = interactive("agent", "--weights-fast", "/w", "--mode", "fast-m5", "--chunk", "64")
                self.assertEqual(call.args[1], 64)

    def test_cli_agent_has_no_default_reply_cap(self):
        from types import SimpleNamespace
        from unittest import mock

        from inkbench import agent, cli

        seen = {}

        def fake_run(engine, args):
            seen["tokens"] = getattr(args, "agent_tokens", args.tokens) or 0

        for argv, want in ((["agent"], 0), (["agent", "--tokens", "900"], 900)):
            with (
                mock.patch("sys.argv", ["inkling", *argv, "--weights-fast", "/w", "--mode", "fast-m5"]),
                mock.patch.object(cli, "Engine", return_value=SimpleNamespace(require_ac=False)),
                mock.patch.object(cli.host, "check_ac"),
                mock.patch.object(agent, "run_agent", side_effect=fake_run),
            ):
                cli.main()
            self.assertEqual(seen["tokens"], want, argv)

    def test_agent_turn_passes_session_and_seed(self):
        from inkbench import agent
        from test_agent_server import TOK_END_SAMPLING, FakeEngine, visible

        calls = []

        class Engine(FakeEngine):
            def stream(self, ids, n, mode, **kw):
                calls.append(kw)
                return super().stream(ids, n, mode)

        eng = Engine()
        eng.script = visible("done") + [TOK_END_SAMPLING]
        sess = _Session()
        with tempfile.TemporaryDirectory() as td:
            tools = agent.WorkspaceTools(Path(td))
            seed = agent.CopySeed(eng.rt.tokenizer)
            agent.run_agent_turn(
                eng, tools, [{"role": "user", "content": "hi"}], mode="fast-m5",
                prefix=sess, copy_seed=seed,
            )
        self.assertIs(calls[0]["prefix"], sess)
        self.assertIsNone(calls[0]["copy_seed"])

    def test_reply_budget_uses_context_window(self):
        from inkbench import agent

        self.assertEqual(agent.reply_budget(3000, 0, 10240), 7240)
        self.assertEqual(agent.reply_budget(3000, 4096, 10240), 4096)
        self.assertEqual(agent.reply_budget(9000, 4096, 10240), 1240)
        self.assertEqual(agent.reply_budget(10200, 0, 10240), agent.MIN_REPLY_TOKENS)
        self.assertEqual(agent.reply_budget(3000, 100, 0), 100)
        self.assertEqual(agent.reply_budget(3000, 0, 0), 4096)

    def test_agent_turn_reply_fills_context_window(self):
        from inkbench import agent
        from test_agent_server import TOK_END_SAMPLING, FakeEngine, visible

        budgets = []

        class Engine(FakeEngine):
            def stream(self, ids, n, mode, **kw):
                budgets.append((len(ids), n))
                return super().stream(ids, n, mode)

        eng = Engine()
        eng.script = visible("done") + [TOK_END_SAMPLING]
        with tempfile.TemporaryDirectory() as td:
            agent.run_agent_turn(
                eng, agent.WorkspaceTools(Path(td)), [{"role": "user", "content": "hi"}],
                mode="fast-m5", max_tokens=0, context_tokens=10240,
            )
        n_prompt, n = budgets[0]
        self.assertEqual(n_prompt + n, 10240)
        self.assertGreater(n, 4096)

    def test_thinking_cap_closes_block_and_continues(self):
        from inkbench import agent
        from test_agent_server import TOK_END_SAMPLING, TOK_MODEL, TOK_THINKING, FakeEngine, b

        prompts = []

        class Engine(FakeEngine):
            def stream(self, ids, n, mode, **kw):
                prompts.append(list(ids))
                if len(prompts) == 1:
                    self.script = [TOK_MODEL, TOK_THINKING, *b("".join(f"idea {i}; " for i in range(600)))]
                else:
                    self.script = [agent.TOK_TEXT, *b("built it"), agent.TOK_END, TOK_END_SAMPLING]
                return super().stream(ids, n, mode)

        eng = Engine()
        with tempfile.TemporaryDirectory() as td:
            hist = agent.run_agent_turn(
                eng, agent.WorkspaceTools(Path(td)), [{"role": "user", "content": "go"}],
                mode="fast-m5", max_tokens=0, context_tokens=10240, effort="minimal",
            )
        self.assertEqual(len(prompts), 2)
        first, second = prompts
        self.assertEqual(second[-2:], [agent.TOK_END, agent.TOK_MODEL])
        self.assertEqual(second[: len(first)], first)
        n_think = len(second) - len(first) - 4  # model, thinking, end, model
        self.assertGreaterEqual(n_think, agent.think_budget("minimal"))
        self.assertLess(n_think, agent.think_budget("minimal") + eng.chunk_size)
        self.assertEqual(hist[-1], {"role": "assistant", "content": "built it"})

    def test_copy_seed_tracks_written_files(self):
        from inkbench import agent
        from test_agent_server import ByteTokenizer

        with tempfile.TemporaryDirectory() as td:
            tools = agent.WorkspaceTools(Path(td))
            (Path(td) / "a.py").write_text('print("hi")\n')
            (Path(td) / "b.txt").write_text("plain")
            seed = agent.CopySeed(ByteTokenizer(), max_files=1)
            seed.note_file(tools, "a.py")
            seqs = seed.sequences()
            self.assertEqual(len(seqs), 2, "raw and JSON-escaped forms")
            self.assertEqual(bytes(seqs[0]), b'print("hi")\n')
            self.assertEqual(bytes(seqs[1]), b'print(\\"hi\\")\\n')
            seed.note_file(tools, "b.txt")
            self.assertEqual(seed.sequences(), [list(b"plain")], "LRU by file count")
            seed.note_file(tools, "../outside")
            seed.note_file(tools, "missing.txt")
            seed.note_file(tools, None)
            self.assertEqual(len(seed.sequences()), 1)
            seed.clear()
            self.assertIsNone(seed.sequences())

    def test_write_tools_refuse_history_placeholders(self):
        from inkbench import agent

        with tempfile.TemporaryDirectory() as td:
            tools = agent.WorkspaceTools(Path(td), auto_approve_edits=True)
            (Path(td) / "index.html").write_text("<html>real</html>")
            for marker in (
                "<690 bytes written to disk; use read_file to inspect>",
                agent.compaction_placeholder(690),
            ):
                out = tools.write_file("index.html", marker)
                self.assertTrue(out.startswith("Error: refused"), out)
                out = tools.edit_file("index.html", "real", f"x {marker} y")
                self.assertTrue(out.startswith("Error: refused"), out)
            self.assertEqual((Path(td) / "index.html").read_text(), "<html>real</html>")
            self.assertTrue(tools.write_file("index.html", "<p>new</p>").startswith("Updated"))

    def test_agent_step_limit_and_unlimited(self):
        from inkbench import agent
        from test_agent_server import FakeEngine, tool

        for limit, want in ((3, 3), (0, 20)):
            eng = FakeEngine()
            eng.script = tool("list_files", {"path": "."})
            calls = {"n": 0}
            real = eng.stream

            def stream(ids, n, mode, _real=real, _eng=eng):
                calls["n"] += 1
                if calls["n"] >= 20:  # finally answer without a tool call
                    _eng.script = [ord(c) for c in "done"]
                return _real(ids, n, mode)

            eng.stream = stream
            with tempfile.TemporaryDirectory() as td:
                agent.run_agent_turn(
                    eng, agent.WorkspaceTools(Path(td)), [{"role": "user", "content": "go"}],
                    mode="fast-m5", max_steps=limit,
                )
            self.assertEqual(calls["n"], want, limit)

    def test_server_reports_cached_tokens(self):
        from inkbench import server
        from test_agent_server import TOK_END_SAMPLING, FakeEngine, visible

        class Engine(FakeEngine):
            def stream(self, ids, n, mode, **kw):
                self.kw = kw
                return super().stream(ids, n, mode)

        eng = Engine()
        eng.script = visible("ok") + [TOK_END_SAMPLING]
        sess = _Session()
        gen = server._Generation(eng, [1, 2, 3], max_tokens=8, mode="fast-m5", stops=[], prefix=sess)
        list(gen.run())
        self.assertIs(eng.kw["prefix"], sess)
        self.assertEqual(gen.usage()["prompt_tokens_details"], {"cached_tokens": 11})
        plain = server._Generation(eng, [1, 2, 3], max_tokens=8, mode="fast-m5", stops=[])
        list(plain.run())
        self.assertNotIn("prompt_tokens_details", plain.usage())

        srv = server.create_server(eng, mode="fast-m5", port=0, quiet=True)
        try:
            self.assertIsNone(srv.prefix, "engines without prefix_session get none")
        finally:
            srv.server_close()


# ---------------------------------------------------------------------------
# Metal: miniature model (pinned runtime test fixture)
# ---------------------------------------------------------------------------


@unittest.skipUnless(METAL, "set INK_METAL_TEST=1 to run Metal prefix-cache parity")
class MiniModelPrefixParity(unittest.TestCase):
    def test_serial_multi_turn_parity(self):
        import numpy as np
        from runtime_mlx.inkling.generate import stream_serial
        from runtime_mlx.test_inkling import Inkling2LoopPackedMLX as Model
        from runtime_mlx.test_inkling import build_mini_packed_dir

        with tempfile.TemporaryDirectory() as td:
            build_mini_packed_dir(Path(td))
            model = Model(Path(td))
            rng = np.random.default_rng(5)
            p1 = [int(x) for x in rng.integers(1, 500, size=23)]

            def gen(p, sess=None, chunk=4):
                return [
                    t
                    for c in stream_serial(
                        model, p, max_tokens=10, eos_ids=(), prefill_chunk=chunk, prompt_cache=sess
                    )
                    for t in c
                ]

            sess = PrefixSession(min_tokens=4)
            g1 = gen(p1, sess)
            self.assertEqual(g1, gen(p1))
            p2 = p1 + g1[:3] + [int(x) for x in rng.integers(1, 500, size=11)]
            self.assertEqual(gen(p2, sess), gen(p2))
            self.assertEqual(sess.last_reused, len(p1) - 1)
            p3 = p2 + [int(x) for x in rng.integers(1, 500, size=6)]
            self.assertEqual(gen(p3, sess), gen(p3))
            self.assertEqual(sess.last_reused, len(p2) - 1)

            # Snapshots spilled to disk (no RAM headroom) restore exactly too.
            disk = PrefixSession(min_tokens=4, ram_limit=0)
            self.assertEqual(gen(p1, disk), gen(p1))
            self.assertEqual(disk.stats["spilled"], 1)
            spill_dir = disk._spill_dir
            self.assertEqual(len(os.listdir(spill_dir)), 1)
            self.assertEqual(gen(p2, disk), gen(p2))
            self.assertEqual((disk.last_source, disk.last_reused), ("snapshot", len(p1) - 1))
            self.assertEqual(gen(p3, disk), gen(p3))
            self.assertEqual(len(os.listdir(spill_dir)), 1, "consumed snapshots are deleted")
            disk.close()
            self.assertFalse(os.path.exists(spill_dir))


# ---------------------------------------------------------------------------
# Metal: real FastModel checkpoint
# ---------------------------------------------------------------------------

FAST_DIR = ROOT / ".local" / "weights_fast"


@unittest.skipUnless(
    METAL and (FAST_DIR / "meta.json").exists(),
    "set INK_METAL_TEST=1 with .local/weights_fast to run FastModel prefix parity",
)
class FastModelPrefixParity(unittest.TestCase):
    """Agent-shaped turns through a PrefixSession equal fresh full prefills."""

    @classmethod
    def setUpClass(cls):
        from inkbench.engine import Engine

        cls.engine = Engine("default", 32, fast_weights=FAST_DIR)

    @classmethod
    def tearDownClass(cls):
        import gc

        import mlx.core as mx

        cls.engine = None
        gc.collect()
        mx.clear_cache()

    def gen(self, ids, mode, n, prefix=None):
        kw = {} if prefix is None else dict(prefix=prefix)
        return [int(t) for c in self.engine.stream(ids, n, mode, **kw) for t in c]

    def setUp(self):
        self.engine.chunk = 32

    def conversation(self, mode, ram_limit="default"):
        from inkbench.agent import CODING_TOOLS_SCHEMA, DEFAULT_SYSTEM_PROMPT, encode_agent_messages

        tok = self.engine.rt.tokenizer

        def enc(msgs):
            return encode_agent_messages(tok, msgs, tools=CODING_TOOLS_SCHEMA, reasoning_effort="low")

        msgs = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT + "\nWorkspace root: /work"},
            {"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."},
        ]
        sess = self.engine.prefix_session()
        if ram_limit != "default":
            sess.ram_limit = ram_limit
        chunk = self.engine.chunk
        p1 = enc(msgs)
        g1 = self.gen(p1, mode, 48, sess)
        self.assertEqual(g1, self.gen(p1, mode, 48), f"{mode}: turn 1")
        self.assertIsNone(sess.last_source)
        snap1 = len(p1) - 1 if chunk <= 32 else ((len(p1) - 1) // chunk) * chunk

        msgs += [
            {"role": "assistant", "content": tok.decode(g1, skip_special_tokens=True)},
            {"role": "user", "content": "Now add type hints and a docstring."},
        ]
        p2 = enc(msgs)
        self.assertEqual(common_prefix(p1, p2), len(p1))
        g2 = self.gen(p2, mode, 48, sess)
        self.assertEqual((sess.last_source, sess.last_reused), ("snapshot", snap1))
        self.assertEqual(g2, self.gen(p2, mode, 48), f"{mode}: snapshot turn")

        # Exact continuation of the generated tokens reuses the live cache
        # (chunks <= 32 only; larger chunks fall back to the grid snapshot).
        p3 = p2 + g2 + tok.encode(" Thanks.")
        g3 = self.gen(p3, mode, 32, sess)
        if mode == "fast-m5" and chunk <= 32:
            self.assertEqual(sess.last_source, "live")
            self.assertEqual(sess.last_reused, len(p2) + len(g2) - 1)
        elif chunk > 32:
            self.assertEqual(sess.last_source, "snapshot")
            self.assertEqual(sess.last_reused % chunk, 0)
        self.assertEqual(g3, self.gen(p3, mode, 32), f"{mode}: continuation turn")
        sess.close()
        return p3

    def test_fast_m5_multi_turn_parity(self):
        self.conversation("fast-m5")

    def test_fast_serial_multi_turn_parity(self):
        self.conversation("fast-serial")

    def test_spilled_snapshot_parity(self):
        self.conversation("fast-m5", ram_limit=0)

    def test_large_chunk_nax_prefill_parity(self):
        from inkbench.fast_model import nax_available

        if not nax_available():
            self.skipTest("256-token prefill chunks use the M5 neural accelerators")
        self.engine.chunk = 256
        p3 = self.conversation("fast-m5")
        # Speculative decode stays bit-exact to serial on a NAX-prefilled cache.
        self.assertEqual(self.gen(p3, "fast-m5", 64), self.gen(p3, "fast-serial", 64))


if __name__ == "__main__":
    unittest.main()
