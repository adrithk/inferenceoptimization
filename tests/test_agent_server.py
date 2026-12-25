"""CPU-only tests for the Inkling agent protocol, workspace tools, and OpenAI server.

No GPU/Metal or model weights are required: a byte-level fake tokenizer and a
scripted fake engine stand in for the real runtime.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from inkbench.agent import (
    TOK_END,
    TOK_END_SAMPLING,
    TOK_INVOKE_JSON,
    TOK_MODEL,
    TOK_TEXT,
    TOK_THINKING,
    FIRST_SPECIAL,
    InklingStreamParser,
    ParsedToolCall,
    ParsedTurn,
    WorkspaceTools,
    fit_agent_messages,
    normalize_messages_for_template,
)
from inkbench.server import StopFilter, create_server


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class ByteTokenizer:
    """Token id == UTF-8 byte value; ids >= FIRST_SPECIAL are special tokens."""

    def __init__(self):
        self.last_template_kwargs: dict | None = None

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=True) -> str:
        data = bytes(i for i in ids if i < 256)
        return data.decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, **kwargs):
        self.last_template_kwargs = dict(kwargs)
        payload = json.dumps(
            {
                "messages": messages,
                "tools": kwargs.get("tools"),
                "effort": kwargs.get("reasoning_effort"),
            },
            sort_keys=True,
        )
        return self.encode(payload)


def b(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def thinking(text: str) -> list[int]:
    return [TOK_MODEL, TOK_THINKING, *b(text), TOK_END]


def visible(text: str) -> list[int]:
    return [TOK_MODEL, TOK_TEXT, *b(text), TOK_END]


def tool(name: str, args: dict) -> list[int]:
    body = json.dumps({"name": name, "args": args})
    return [TOK_MODEL, *b(name), TOK_INVOKE_JSON, *b(body), TOK_END]


class FakeEngine:
    """Scripted stand-in for `Engine.stream(ids, n, mode)` yielding token chunks."""

    def __init__(self, chunk_size: int = 3):
        self.rt = SimpleNamespace(tokenizer=ByteTokenizer())
        self.eos = {TOK_END_SAMPLING}
        self.script: list[int] = []
        self.chunk_size = chunk_size
        self.consumed = 0
        self.calls: list[tuple[int, int, str]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def stream(self, ids, n, mode):
        self.calls.append((len(ids), n, mode))
        self.consumed = 0
        out = self.script[:n]
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            for i in range(0, len(out), self.chunk_size):
                chunk = out[i : i + self.chunk_size]
                self.consumed += len(chunk)
                yield chunk
        finally:
            with self._lock:
                self.active -= 1


def parse_all(token_ids: list[int], chunk_size: int | None) -> tuple[list, ParsedTurn]:
    parser = InklingStreamParser(ByteTokenizer(), call_id_prefix="call_test")
    events: list = []
    size = chunk_size or max(len(token_ids), 1)
    for i in range(0, len(token_ids), size):
        events.extend(parser.feed(token_ids[i : i + size]))
    tail, turn = parser.finish()
    events.extend(tail)
    return events, turn


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class AgentProtocolTests(unittest.TestCase):
    SCRIPT = (
        thinking("Need to inspect the file first.")
        + visible("I'll read both files.")
        + tool("read_file", {"path": "src/a.py", "start_line": 1})
        + tool("grep_search", {"pattern": "def main", "path": "."})
        + [TOK_END_SAMPLING]
    )

    def test_parse_thinking_text_and_parallel_tool_calls(self):
        events, turn = parse_all(self.SCRIPT, None)
        self.assertEqual(turn.thinking, "Need to inspect the file first.")
        self.assertEqual(turn.text, "I'll read both files.")
        self.assertEqual(
            turn.tool_calls,
            [
                ParsedToolCall(
                    id="call_test_0",
                    name="read_file",
                    arguments={"path": "src/a.py", "start_line": 1},
                    raw_arguments=json.dumps({"name": "read_file", "args": {"path": "src/a.py", "start_line": 1}}),
                ),
                ParsedToolCall(
                    id="call_test_1",
                    name="grep_search",
                    arguments={"pattern": "def main", "path": "."},
                    raw_arguments=json.dumps({"name": "grep_search", "args": {"pattern": "def main", "path": "."}}),
                ),
            ],
        )
        kinds = [k for k, _ in events]
        self.assertEqual(kinds.count("tool_call"), 2)
        self.assertLess(kinds.index("thinking"), kinds.index("text"))
        self.assertLess(kinds.index("text"), kinds.index("tool_call"))

    def test_single_tool_call_to_openai(self):
        _, turn = parse_all(tool("list_files", {"path": "."}) + [TOK_END_SAMPLING], 1)
        self.assertEqual(len(turn.tool_calls), 1)
        oa = turn.tool_calls[0].to_openai()
        self.assertEqual(oa["type"], "function")
        self.assertEqual(oa["function"]["name"], "list_files")
        self.assertEqual(json.loads(oa["function"]["arguments"]), {"path": "."})
        self.assertEqual(turn.text, "")
        self.assertEqual(turn.thinking, "")

    def test_chunking_invariance(self):
        _, full = parse_all(self.SCRIPT, None)
        for size in (1, 2, 3, 7):
            with self.subTest(chunk=size):
                events, turn = parse_all(self.SCRIPT, size)
                self.assertEqual(turn, full)
                self.assertEqual("".join(p for k, p in events if k == "text"), full.text)
                self.assertEqual("".join(p for k, p in events if k == "thinking"), full.thinking)

    def test_utf8_split_across_chunks(self):
        text = "héllo € 日本 🚀!"
        events, turn = parse_all(visible(text), 1)
        deltas = [p for k, p in events if k == "text"]
        for d in deltas:
            self.assertNotIn("�", d)
        self.assertEqual("".join(deltas), text)
        self.assertEqual(turn.text, text)
        self.assertGreater(len(deltas), 3)  # really incremental

    def test_fallback_without_header(self):
        events, turn = parse_all(b("plain answer") + [TOK_END_SAMPLING], 3)
        self.assertEqual(turn.text, "plain answer")
        self.assertEqual("".join(p for k, p in events if k == "text"), "plain answer")
        self.assertEqual(turn.tool_calls, [])

    def test_special_tokens_never_leak(self):
        events, turn = parse_all(visible("ok") + [FIRST_SPECIAL + 5] + [TOK_END_SAMPLING], 1)
        self.assertEqual(turn.text, "ok")

    def test_active_tool_progress_and_thinking_cutoff_recovery(self):
        from inkbench.agent import InklingStreamParser, run_agent_turn

        tok = ByteTokenizer()
        p = InklingStreamParser(tok)
        self.assertIsNone(p.active_tool)
        p.feed([TOK_MODEL] + b("write_file") + [TOK_INVOKE_JSON] + b('{"name":"write_file"'))
        self.assertEqual(p.active_tool, ("write_file", len(b('{"name":"write_file"'))))
        p.feed(b(',"args":{"path":"a.txt","content":"hi"}}') + [TOK_END])
        self.assertIsNone(p.active_tool)

        # Simulate step 1 hitting max_tokens inside <thinking>, followed by auto-retry with effort='none'
        with tempfile.TemporaryDirectory() as tmp:
            eng = FakeEngine(chunk_size=4)
            scripts = [
                [TOK_MODEL, TOK_THINKING] + b("long unfinished plan " * 8),  # truncated at max_tokens=100
                tool("write_file", {"path": "hi.txt", "content": "hello"}) + [TOK_END_SAMPLING],
                visible("Created hi.txt.") + [TOK_END_SAMPLING],
            ]
            efforts = []
            orig_apply = eng.rt.tokenizer.apply_chat_template

            def track_apply(*a, **kw):
                efforts.append(kw.get("reasoning_effort"))
                return orig_apply(*a, **kw)

            eng.rt.tokenizer.apply_chat_template = track_apply
            call_i = {"n": 0}

            def scripted_stream(ids, max_tokens, mode):
                eng.script = scripts[min(call_i["n"], len(scripts) - 1)]
                call_i["n"] += 1
                yield from FakeEngine.stream(eng, ids, max_tokens, mode)

            eng.stream = scripted_stream
            ws = WorkspaceTools(Path(tmp), auto_approve_edits=True)
            hist = [{"role": "system", "content": "sys"}, {"role": "user", "content": "make hi.txt"}]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                out = run_agent_turn(eng, ws, hist, mode="fast-m5", max_tokens=100, effort="low")
            self.assertEqual(efforts[:3], ["low", "none", "low"])
            self.assertEqual((Path(tmp) / "hi.txt").read_text(), "hello")
            self.assertEqual(out[-1]["content"], "Created hi.txt.")

    def test_repetition_loop_detector(self):
        from inkbench.agent import _has_repetition_loop

        phrase = list(range(10, 30))
        self.assertFalse(_has_repetition_loop(phrase * 2))
        self.assertTrue(_has_repetition_loop([1, 2, 3] + phrase * 3))
        self.assertFalse(_has_repetition_loop([1, 2, 3] + phrase * 2 + list(range(10, 29)) + [99]))

    def test_normalize_messages_for_template(self):
        msgs = [
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    },
                    {"type": "function", "function": {"name": "list_files", "arguments": ""}},
                    {"function": {"name": "x", "arguments": "not json"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "data"},
        ]
        out = normalize_messages_for_template(msgs)
        self.assertEqual(out[0], {"role": "system", "content": "Be terse."})
        self.assertEqual(out[2]["content"], "")
        tcs = out[2]["tool_calls"]
        self.assertEqual(tcs[0]["function"]["arguments"], {"path": "a.py"})
        self.assertEqual(tcs[1]["function"]["arguments"], {})
        self.assertEqual(tcs[1]["id"], "call_1")  # generated from index
        self.assertEqual(tcs[2]["function"]["arguments"], {"_raw": "not json"})
        self.assertEqual(out[3]["tool_call_id"], "call_1")
        self.assertEqual(out[3]["name"], "read_file")
        # Input must not be mutated.
        self.assertIsInstance(msgs[2]["tool_calls"][0]["function"]["arguments"], str)

    @staticmethod
    def _char_encode(msgs):
        return [0] * sum(len(str(m.get("content") or "")) for m in msgs)

    def _history(self):
        return [
            {"role": "system", "content": "S" * 100},
            {"role": "user", "content": "u" * 50},
            {"role": "assistant", "content": "a" * 10},
            {"role": "tool", "content": "T" * 5000},
            {"role": "assistant", "content": "b" * 10},
            {"role": "user", "content": "v" * 30},
            {"role": "assistant", "content": "c" * 10},
            {"role": "tool", "content": "R" * 5000},
            {"role": "user", "content": "LATEST"},
        ]

    def test_fit_fits_without_changes(self):
        msgs = self._history()
        out, ids, dropped = fit_agent_messages(msgs, self._char_encode, 100_000)
        self.assertEqual(out, msgs)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(ids), sum(len(m["content"]) for m in msgs))

    def test_fit_truncates_old_tool_output_first(self):
        msgs = self._history()
        out, ids, dropped = fit_agent_messages(msgs, self._char_encode, 6400)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(out), len(msgs))
        self.assertIn("truncated", out[3]["content"])
        self.assertLess(len(out[3]["content"]), 1200)
        self.assertEqual(out[7]["content"], "R" * 5000)  # recent tool output untouched
        self.assertLessEqual(len(ids), 6400)
        self.assertEqual(msgs[3]["content"], "T" * 5000)  # caller's list not mutated

    def test_fit_drops_oldest_turns_keeping_system_and_latest(self):
        msgs = self._history()
        out, ids, dropped = fit_agent_messages(msgs, self._char_encode, 5300)
        self.assertGreaterEqual(dropped, 1)
        self.assertEqual(out[0], msgs[0])
        self.assertEqual(out[-1], msgs[-1])
        self.assertNotIn(msgs[1], out)  # oldest user turn gone
        self.assertIn(msgs[5], out)  # newer user turn kept
        self.assertLessEqual(len(ids), 5300)

    def test_fit_raises_when_impossible(self):
        msgs = [{"role": "system", "content": "S" * 500}, {"role": "user", "content": "x" * 5000}]
        with self.assertRaises(ValueError):
            fit_agent_messages(msgs, self._char_encode, 100)

    def test_fit_drops_atomic_intra_turn_steps_without_orphans(self):
        msgs = [
            {"role": "system", "content": "S" * 100},
            {"role": "user", "content": "fix file"},
            {"role": "assistant", "content": "a1", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "X" * 1000},
            {"role": "assistant", "content": "a2", "tool_calls": [{"id": "c2", "function": {"name": "read_file", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "Y" * 1000},
            {"role": "assistant", "content": "a3", "tool_calls": [{"id": "c3", "function": {"name": "read_file", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c3", "name": "read_file", "content": "Z" * 1000},
        ]
        # Budget forces dropping step 1 (and step 2 for headroom) while keeping latest step intact
        # and NEVER leaving an orphaned 'tool' message immediately after 'user'.
        out, ids, dropped = fit_agent_messages(msgs, self._char_encode, 2500)
        self.assertGreaterEqual(dropped, 1)
        self.assertLessEqual(len(ids), 2500)
        self.assertEqual([m["role"] for m in out[:2]], ["system", "user"])
        for i in range(2, len(out)):
            if out[i]["role"] == "tool":
                self.assertIn(out[i - 1]["role"], ("assistant", "tool"))
        self.assertEqual(out[-1]["content"], "Z" * 1000)

    def test_duplicate_readonly_tool_dedup_and_loop_guard(self):
        from inkbench.agent import WorkspaceTools, run_agent_turn

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.txt").write_text("line1\nline2\n")
            eng = FakeEngine(chunk_size=4)
            # Repeat the exact same read_file call 6 times -> should dedup & exit early!
            eng.script = tool("read_file", {"path": "a.txt"}) + [TOK_END_SAMPLING]
            ws = WorkspaceTools(Path(tmp), auto_approve_edits=True)
            hist = [{"role": "system", "content": "sys"}, {"role": "user", "content": "edit a.txt"}]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                out = run_agent_turn(eng, ws, hist, mode="fast-m5", max_tokens=100, max_steps=20)
            tool_msgs = [m for m in out if m["role"] == "tool"]
            # Stops at dup_reads == 5 (1 real read + 5 deduped = 6 steps, NOT 20!).
            self.assertEqual(len(tool_msgs), 6)
            self.assertIn("line1", tool_msgs[0]["content"])
            for m in tool_msgs[1:]:
                self.assertIn("Already ran read_file", m["content"])


# ---------------------------------------------------------------------------
# Workspace tools
# ---------------------------------------------------------------------------


class WorkspaceToolsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "ws"
        self.root.mkdir()
        (self.root / "src").mkdir()
        (self.root / "src" / "main.py").write_text("def main():\n    return 1\n\nprint(main())\n")
        (self.root / "README.md").write_text("hello\nworld\n")
        for ignored in (".git", "node_modules", "__pycache__"):
            (self.root / ignored).mkdir()
            (self.root / ignored / "junk.txt").write_text("def main(): secret\n")
        (self.base / "outside.txt").write_text("outside\n")
        self.answers: list[str] = []
        self.prompts: list[str] = []
        self.tools = WorkspaceTools(self.root, confirm_fn=self._confirm)
        self._stderr = contextlib.redirect_stderr(io.StringIO())
        self._stderr.__enter__()

    def tearDown(self):
        self._stderr.__exit__(None, None, None)
        self._tmp.cleanup()

    def _confirm(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else "n"

    # list_files
    def test_list_files_skips_ignored_dirs(self):
        out = self.tools.list_files(".")
        lines = out.splitlines()
        self.assertIn("src/", lines)
        self.assertIn("src/main.py", lines)
        self.assertIn("README.md", lines)
        for bad in (".git", "node_modules", "__pycache__", "junk.txt"):
            self.assertNotIn(bad, out)
        self.assertEqual(self.tools.execute("list_files", {"path": "src"}), "src/main.py")

    # read_file
    def test_read_file_line_ranges(self):
        out = self.tools.read_file("src/main.py", start_line=2, end_line=3)
        self.assertIn("(lines 2-3 of 4)", out)
        self.assertIn("    2 |     return 1", out)
        self.assertNotIn("def main", out)
        self.assertIn("exceeds total lines", self.tools.read_file("src/main.py", start_line=99))
        full = self.tools.execute("read_file", {"path": "README.md"})
        self.assertIn("    1 | hello", full)
        self.assertIn("    2 | world", full)
        import re

        # Clean line-boundary truncation with accurate end line in header.
        big = "\n".join(f"line_{i:03d}_" + "x" * 120 for i in range(1, 151)) + "\n"
        (self.root / "big.txt").write_text(big)
        trunc = self.tools.read_file("big.txt", start_line=1, end_line=150)
        self.assertLessEqual(len(trunc), self.tools.MAX_OUTPUT_CHARS)
        self.assertIn("start_line=", trunc)
        # Header must NOT falsely claim lines 1-150 when truncated earlier!
        self.assertNotIn("(lines 1-150 of 150)", trunc)
        m = re.search(r"\(lines 1-(\d+) of 150\)", trunc)
        self.assertIsNotNone(m)
        actual_end = int(m.group(1))
        self.assertIn(f"start_line={actual_end + 1}", trunc)
        self.assertIn(f"{actual_end:5d} | line_{actual_end:03d}_", trunc)

    def test_read_file_binary_and_directory(self):
        (self.root / "blob.bin").write_bytes(b"\x00\x01\x02binary")
        self.assertIn("binary", self.tools.read_file("blob.bin"))
        self.assertIn("is a directory", self.tools.read_file("src"))
        self.assertIn("Path not found", self.tools.execute("read_file", {"path": "nope.txt"}))
        self.assertIn("missing required argument", self.tools.execute("read_file", {}))

    # grep_search
    def test_grep_regex_literal_and_cap(self):
        out = self.tools.grep_search(r"def \w+\(")
        self.assertIn("src/main.py:1: def main():", out)
        self.assertNotIn("junk.txt", out)  # ignored dirs not searched

        (self.root / "parens.txt").write_text("call foo(\n")
        lit = self.tools.grep_search("foo(")  # invalid regex -> literal fallback
        self.assertIn("parens.txt:1: call foo(", lit)

        (self.root / "many.txt").write_text("match\n" * 10)
        capped = self.tools.grep_search("match", path="many.txt", max_results=3)
        self.assertEqual(sum(1 for ln in capped.splitlines() if ln.startswith("many.txt:")), 3)
        self.assertIn("capped at 3", capped)
        self.assertIn("No matches", self.tools.grep_search("zzz_not_here"))

    # edit_file
    def test_edit_file_approved(self):
        self.answers = ["y"]
        out = self.tools.edit_file("src/main.py", "return 1", "return 2")
        self.assertEqual(out, "Edited src/main.py successfully.")
        self.assertIn("return 2", (self.root / "src" / "main.py").read_text())

    def test_edit_file_declined(self):
        self.answers = ["n"]
        out = self.tools.edit_file("src/main.py", "return 1", "return 2")
        self.assertIn("declined", out)
        self.assertIn("return 1", (self.root / "src" / "main.py").read_text())

    def test_edit_file_auto_approve_all(self):
        self.answers = ["a"]
        self.tools.edit_file("README.md", "hello", "HELLO")
        self.assertTrue(self.tools.auto_approve_edits)
        out = self.tools.edit_file("README.md", "world", "WORLD")  # no prompt needed
        self.assertIn("successfully", out)
        self.assertEqual(len(self.prompts), 1)
        self.assertEqual((self.root / "README.md").read_text(), "HELLO\nWORLD\n")

    def test_edit_file_missing_and_ambiguous(self):
        self.assertIn("not found", self.tools.edit_file("README.md", "absent", "x"))
        (self.root / "dup.txt").write_text("x = 1\nx = 1\n")
        self.assertIn("matched 2 places", self.tools.edit_file("dup.txt", "x = 1", "y"))
        self.assertIn("non-empty", self.tools.edit_file("dup.txt", "", "y"))
        self.assertEqual(self.prompts, [])  # never asked for approval

    # write_file
    def test_write_file_create_overwrite_decline(self):
        self.answers = ["y"]
        out = self.tools.write_file("deep/nested/new.txt", "abc")
        self.assertIn("Created deep/nested/new.txt", out)
        self.assertEqual((self.root / "deep/nested/new.txt").read_text(), "abc")

        self.answers = ["y"]
        out = self.tools.write_file("README.md", "replaced\n")
        self.assertIn("Updated README.md", out)
        self.assertEqual((self.root / "README.md").read_text(), "replaced\n")

        self.answers = ["n"]
        out = self.tools.write_file("declined.txt", "nope")
        self.assertIn("declined", out)
        self.assertFalse((self.root / "declined.txt").exists())

    # run_command
    def test_run_command_approved_and_declined(self):
        self.answers = ["y"]
        out = self.tools.run_command("echo hello-inkling")
        self.assertTrue(out.startswith("exit_code=0"))
        self.assertIn("hello-inkling", out)

        self.answers = ["n"]
        out = self.tools.run_command("touch should_not_exist.txt")
        self.assertEqual(out, "User declined running command.")
        self.assertFalse((self.root / "should_not_exist.txt").exists())

    # path traversal
    def test_path_traversal_guard_every_file_tool(self):
        self.answers = ["y"] * 20  # even if approved, must never escape
        abs_outside = str(self.base / "outside.txt")
        for bad in ("../outside.txt", abs_outside, "src/../../outside.txt"):
            calls = {
                "list_files": {"path": bad},
                "read_file": {"path": bad},
                "grep_search": {"pattern": "outside", "path": bad},
                "edit_file": {"path": bad, "old_text": "outside", "new_text": "pwned"},
                "write_file": {"path": bad, "content": "pwned"},
            }
            for name, args in calls.items():
                with self.subTest(path=bad, tool=name):
                    out = self.tools.execute(name, args)
                    self.assertTrue(out.startswith(f"Error in {name}:"), out)
                    self.assertIn("outside workspace", out)
            with self.subTest(path=bad, direct=True):
                with self.assertRaises(ValueError):
                    self.tools.read_file(bad)
                with self.assertRaises(ValueError):
                    self.tools.write_file(bad, "pwned")
        self.assertEqual((self.base / "outside.txt").read_text(), "outside\n")
        self.assertEqual(self.prompts, [])


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP server
# ---------------------------------------------------------------------------


class OpenAIServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import socket

        cls.engine = FakeEngine(chunk_size=3)
        try:
            cls.server = create_server(cls.engine, mode="fast-m5", host="127.0.0.1", port=0, quiet=True)
        except PermissionError:
            raise unittest.SkipTest("requires local socket bind")
        port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                pass
        except PermissionError:
            cls.server.shutdown()
            cls.server.server_close()
            cls.thread.join(timeout=2)
            raise unittest.SkipTest("requires local socket connect")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _request(self, method: str, path: str, body=None, raw: bytes | None = None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers), err.read().decode("utf-8")

    def _json(self, method, path, body=None, raw=None):
        status, headers, text = self._request(method, path, body, raw)
        return status, headers, (json.loads(text) if text else None)

    def _sse(self, body):
        status, headers, text = self._request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/event-stream"))
        self.assertEqual(headers["Cache-Control"], "no-cache")
        events = []
        for block in text.split("\n\n"):
            if not block.strip():
                continue
            self.assertTrue(block.startswith("data: "), block)
            events.append(block[len("data: ") :])
        self.assertEqual(events[-1], "[DONE]")
        return [json.loads(e) for e in events[:-1]]

    # -- GET --------------------------------------------------------------

    def test_health(self):
        status, headers, body = self._json("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "model": "inkling-2-mini", "mode": "fast-m5"})
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")

    def test_models(self):
        for path in ("/v1/models", "/models"):
            status, _, body = self._json("GET", path)
            self.assertEqual(status, 200)
            self.assertEqual(body["object"], "list")
            self.assertEqual(body["data"][0]["id"], "inkling-2-mini")
            self.assertEqual(body["data"][0]["mode"], "fast-m5")

    def test_options_preflight_and_404(self):
        status, headers, _ = self._request("OPTIONS", "/v1/chat/completions")
        self.assertEqual(status, 204)
        self.assertEqual(headers["Access-Control-Allow-Methods"], "GET, POST, OPTIONS")
        self.assertEqual(headers["Access-Control-Allow-Headers"], "*")
        status, _, body = self._json("GET", "/v1/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", body)

    # -- POST non-streaming -----------------------------------------------

    def test_chat_non_stream_tool_calls(self):
        self.engine.script = (
            thinking("Plan: read then grep.")
            + tool("read_file", {"path": "a.py"})
            + tool("grep_search", {"pattern": "TODO"})
            + [TOK_END_SAMPLING]
        )
        tools_spec = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        status, _, body = self._json(
            "POST",
            "/v1/chat/completions",
            {
                "model": "my-alias",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "fix it"}]}],
                "tools": tools_spec,
                "reasoning_effort": "medium",
                "max_tokens": 4096,
            },
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(body["object"], "chat.completion")
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertEqual(body["model"], "my-alias")
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertEqual(msg["role"], "assistant")
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["reasoning_content"], "Plan: read then grep.")
        self.assertEqual(len(msg["tool_calls"]), 2)
        tc0 = msg["tool_calls"][0]
        self.assertEqual(tc0["type"], "function")
        self.assertEqual(tc0["function"]["name"], "read_file")
        self.assertIsInstance(tc0["function"]["arguments"], str)
        self.assertEqual(json.loads(tc0["function"]["arguments"]), {"path": "a.py"})
        self.assertEqual(json.loads(msg["tool_calls"][1]["function"]["arguments"]), {"pattern": "TODO"})
        self.assertNotEqual(tc0["id"], msg["tool_calls"][1]["id"])

        prompt_len, n, mode = self.engine.calls[-1]
        self.assertEqual(mode, "fast-m5")
        self.assertEqual(n, 4096)
        self.assertEqual(
            body["usage"],
            {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(self.engine.script),
                "total_tokens": prompt_len + len(self.engine.script),
            },
        )
        kwargs = self.engine.rt.tokenizer.last_template_kwargs
        self.assertEqual(kwargs["reasoning_effort"], "medium")
        self.assertEqual(kwargs["tools"], tools_spec)

    def test_chat_non_stream_text_length_and_defaults(self):
        self.engine.script = visible("a fairly long answer that will be cut") + [TOK_END_SAMPLING]
        status, _, body = self._json(
            "POST",
            "/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "reasoning_effort": "bogus"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["model"], "inkling-2-mini")
        self.assertEqual(body["choices"][0]["finish_reason"], "length")
        self.assertEqual(body["usage"]["completion_tokens"], 8)
        self.assertEqual(body["choices"][0]["message"]["content"], "a fair")
        self.assertNotIn("tool_calls", body["choices"][0]["message"])
        self.assertEqual(self.engine.rt.tokenizer.last_template_kwargs["reasoning_effort"], "low")

        self.engine.script = visible("done") + [TOK_END_SAMPLING]
        status, _, body = self._json("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["choices"][0]["message"]["content"], "done")
        self.assertNotIn("reasoning_content", body["choices"][0]["message"])
        self.assertEqual(self.engine.calls[-1][1], 4096)  # default_max_tokens

    def test_chat_stop_string_trims_and_halts(self):
        text = "Hello world STOP and lots of extra text that should never be generated"
        self.engine.script = visible(text) + [TOK_END_SAMPLING]
        status, _, body = self._json(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stop": "STOP"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello world ")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertLess(self.engine.consumed, len(self.engine.script))  # stopped consuming early
        self.assertEqual(body["usage"]["completion_tokens"], self.engine.consumed)

        events = self._sse(
            {"messages": [{"role": "user", "content": "hi"}], "stop": ["zzz", "STOP"], "stream": True}
        )
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
        self.assertEqual(content, "Hello world ")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_stop_filter_holds_partial_prefix(self):
        f = StopFilter(["</end>"])
        self.assertEqual(f.push("abc</"), "abc")
        self.assertEqual(f.push("e"), "")
        self.assertEqual(f.push("x more"), "</ex more")
        self.assertEqual(f.push("tail</end>gone"), "tail")
        self.assertTrue(f.hit)
        self.assertEqual(f.push("ignored"), "")
        self.assertEqual(f.text, "abc</ex moretail")

    # -- POST streaming ---------------------------------------------------

    def test_chat_stream_with_usage(self):
        self.engine.script = (
            thinking("think ü")
            + visible("Let me check. ✓")
            + tool("read_file", {"path": "ü.py"})
            + [TOK_END_SAMPLING]
        )
        events = self._sse(
            {
                "messages": [{"role": "user", "content": "go"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
        first = events[0]
        self.assertEqual(first["object"], "chat.completion.chunk")
        self.assertEqual(first["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual(len({e["id"] for e in events}), 1)

        choice_events = [e for e in events if e["choices"]]
        deltas = [e["choices"][0]["delta"] for e in choice_events]
        reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
        content = "".join(d.get("content", "") for d in deltas)
        self.assertEqual(reasoning, "think ü")
        self.assertEqual(content, "Let me check. ✓")
        self.assertNotIn("�", reasoning + content)

        tc_deltas = [tc for d in deltas for tc in d.get("tool_calls", [])]
        self.assertEqual(len(tc_deltas), 1)
        self.assertEqual(tc_deltas[0]["index"], 0)
        self.assertEqual(tc_deltas[0]["type"], "function")
        self.assertEqual(tc_deltas[0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(tc_deltas[0]["function"]["arguments"]), {"path": "ü.py"})

        final = choice_events[-1]["choices"][0]
        self.assertEqual(final["delta"], {})
        self.assertEqual(final["finish_reason"], "tool_calls")
        for e in choice_events[:-1]:
            self.assertIsNone(e["choices"][0]["finish_reason"])

        usage_event = events[-1]
        self.assertEqual(usage_event["choices"], [])
        prompt_len = self.engine.calls[-1][0]
        self.assertEqual(
            usage_event["usage"],
            {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(self.engine.script),
                "total_tokens": prompt_len + len(self.engine.script),
            },
        )

    def test_chat_stream_without_usage(self):
        self.engine.script = visible("hi") + [TOK_END_SAMPLING]
        events = self._sse({"messages": [{"role": "user", "content": "x"}], "stream": True})
        self.assertTrue(all(e["choices"] for e in events))
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    # -- errors -----------------------------------------------------------

    def test_bad_payloads(self):
        cases = [
            (b"{not json", "Invalid JSON"),
            (b"[1, 2]", "JSON object"),
            (json.dumps({"model": "x"}).encode(), "messages"),
            (json.dumps({"messages": []}).encode(), "messages"),
            (json.dumps({"messages": [{"role": "user", "content": "x"}], "stop": 5}).encode(), "stop"),
        ]
        for raw, needle in cases:
            with self.subTest(raw=raw):
                status, headers, body = self._json("POST", "/v1/chat/completions", raw=raw)
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["type"], "invalid_request_error")
                self.assertIn(needle, body["error"]["message"])
                self.assertEqual(headers["Access-Control-Allow-Origin"], "*")

    def test_prompt_over_budget_is_400(self):
        srv = self.server
        old = srv.history_tokens
        srv.history_tokens = 10
        try:
            status, _, body = self._json(
                "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x" * 2000}]}
            )
        finally:
            srv.history_tokens = old
        self.assertEqual(status, 400)
        self.assertIn("exceeds", body["error"]["message"])

    def test_concurrent_requests_are_serialized(self):
        self.engine.script = visible("parallel " * 20) + [TOK_END_SAMPLING]
        self.engine.max_active = 0
        results: list[int] = []

        def hit():
            status, _, _ = self._json("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
            results.append(status)

        threads = [threading.Thread(target=hit) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(results, [200] * 4)
        self.assertEqual(self.engine.max_active, 1)


if __name__ == "__main__":
    unittest.main()
