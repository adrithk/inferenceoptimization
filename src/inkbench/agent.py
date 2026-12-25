"""Native Inkling-2-Mini tool-calling protocol and interactive terminal coding agent.

Inkling-2-Mini's `chat_template.jinja` natively supports OpenAI-style function
definitions (`tools=...`), configurable `reasoning_effort`, and dedicated
special tokens for thinking, visible text, and structured JSON tool invocations:
  - `<|message_model|><|content_thinking|>...<|end_message|>`
  - `<|message_model|><|content_text|>...<|end_message|>`
  - `<|message_model|><tool_name><|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>`
  - `<|content_model_end_sampling|>` (EOS)

`InklingStreamParser` parses those channels incrementally across arbitrary
speculative token chunks, and `run_agent` wraps a resident `Engine` (defaulting
to `fast-m5`) in a safe, workspace-scoped coding loop.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

# Exact special token IDs from `.local/weights/tokenizer_config.json`.
TOK_USER = 200000
TOK_MODEL = 200001
TOK_SYSTEM = 200002
TOK_TOOL = 200003
TOK_TEXT = 200004
TOK_IMAGE = 200005
TOK_END_SAMPLING = 200006
TOK_THINKING = 200008
TOK_END = 200010
TOK_TOOL_ERROR = 200022
TOK_XML = 200024
TOK_INVOKE_JSON = 200049
TOK_INVOKE_TEXT = 200057
FIRST_SPECIAL = 199998

EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh")

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".local",
        "dist",
        "build",
        ".next",
        ".cache",
    }
)

DEFAULT_SYSTEM_PROMPT = """You are Inkling, a fast local coding agent running directly on the user's Mac.
You have tools to inspect, search, edit, write files, and run terminal commands inside the user's workspace.

Guidelines:
- Keep internal thinking concise and take action promptly by calling tools.
- Always read relevant existing files before editing them.
- Prefer targeted `edit_file` changes over rewriting entire files with `write_file`.
- When building a larger app or game, split it cleanly into modular files (e.g., `index.html`, `style.css`, `app.js`) and write one file per tool call so each call stays compact and complete.
- After editing code, run relevant tests or checks with `run_command` when appropriate.
- Keep final responses concise, accurate, and grounded in what you actually created or read.
- Never fabricate file contents or command results."""


# ---------------------------------------------------------------------------
# Native Inkling-2-Mini Message Encoding & Streaming Token Parser
# ---------------------------------------------------------------------------


def _parse_json_object(raw: Any) -> dict[str, Any]:
    """Canonicalize tool call arguments into a Python dict (required by Inkling's jinja)."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"_value": parsed}
        except json.JSONDecodeError:
            return {"_raw": text}
    return {"_value": raw}


# History compaction replaces large `write_file` payloads already on disk with a
# short marker. Models sometimes copy that marker back as file content, which
# would clobber the file, so the tools refuse any content containing one.
_PLACEHOLDER_RE = re.compile(
    r"<\d+ bytes written to disk; use read_file to inspect>"
    r"|\[omitted from history: \d+ bytes already saved to disk[^\]]*\]"
)
PLACEHOLDER_REFUSAL = (
    "Error: refused to write {path}: the content contains a history placeholder "
    "(an earlier write omitted from the conversation), not real file contents. "
    "The file on disk still holds that earlier version: call read_file on it if "
    "you need it, then send the complete real contents."
)


def compaction_placeholder(n_bytes: int) -> str:
    return f"[omitted from history: {n_bytes} bytes already saved to disk; call read_file to view]"


def is_compaction_placeholder(text: Any) -> bool:
    return isinstance(text, str) and _PLACEHOLDER_RE.search(text) is not None


def normalize_messages_for_template(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert OpenAI-style messages into the exact schema Inkling's jinja expects.

    Key requirement from `chat_template.jinja`:
    `assistant.tool_calls[i].function.arguments` MUST be a parsed dict, NOT a JSON string.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        if role == "developer":
            role = "system"
        clean: dict[str, Any] = {"role": role}
        if msg.get("name"):
            clean["name"] = str(msg["name"])
        if msg.get("tool_call_id"):
            clean["tool_call_id"] = str(msg["tool_call_id"])
        if msg.get("reasoning_content"):
            clean["reasoning_content"] = str(msg["reasoning_content"])

        content = msg.get("content")
        if content is None:
            clean["content"] = ""
        elif isinstance(content, (str, list)):
            clean["content"] = content
        else:
            clean["content"] = str(content)

        raw_tcs = msg.get("tool_calls")
        if role == "assistant" and raw_tcs:
            norm_tcs = []
            for idx, tc in enumerate(raw_tcs):
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or tc.get("name") or "")
                fn_args = _parse_json_object(fn.get("arguments", tc.get("arguments")))
                norm_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args},
                    }
                )
            clean["tool_calls"] = norm_tcs
        out.append(clean)
    return out


def encode_agent_messages(
    tokenizer,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: str | float | None = "low",
) -> list[int]:
    """Encode messages + optional OpenAI tool specs using Inkling's native chat template."""
    norm = normalize_messages_for_template(messages)
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
    }
    if tools:
        kwargs["tools"] = list(tools)
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort

    try:
        encoded = tokenizer.apply_chat_template(norm, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        if not tools:
            kwargs.pop("tools", None)
        encoded = tokenizer.apply_chat_template(norm, **kwargs)

    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif isinstance(encoded, str):
        encoded = tokenizer.encode(encoded)
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def fit_agent_messages(
    messages: Sequence[dict[str, Any]],
    encode_fn: Callable[[Sequence[dict[str, Any]]], list[int]],
    budget: int,
) -> tuple[list[dict[str, Any]], list[int], int]:
    """Keep `messages` within `budget` tokens while preserving the system prompt & latest turn.

    Strategy:
    1. Try full history first.
    2. If over budget, truncate large historical `tool` outputs (except the latest 2 messages).
    3. If still over budget, drop oldest non-system conversational turns until it fits.
    """
    msgs = [dict(m) for m in messages]
    ids = encode_fn(msgs)
    if len(ids) <= budget:
        return msgs, ids, 0

    # Pass 1: compact older tool results before dropping turns.
    if len(msgs) > 3:
        compacted = [dict(m) for m in msgs]
        changed = False
        for i in range(len(compacted) - 2):
            if compacted[i].get("role") == "tool" and isinstance(compacted[i].get("content"), str):
                text = compacted[i]["content"]
                if len(text) > 1200:
                    compacted[i]["content"] = (
                        text[:600] + "\n... [earlier tool output truncated to fit context] ...\n" + text[-400:]
                    )
                    changed = True
        if changed:
            ids = encode_fn(compacted)
            if len(ids) <= budget:
                return compacted, ids, 0
            msgs = compacted

    # Pass 2: drop oldest non-system turns cleanly (keeping assistant+tool groups intact).
    sys_prefix = []
    rest = list(msgs)
    while rest and rest[0].get("role") == "system":
        sys_prefix.append(rest.pop(0))

    dropped = 0
    intra_target = max(1, int(budget * 0.78))
    while len(rest) > 1:
        # Remove the oldest turn (user turn + any following assistant/tool messages before next user).
        cut = 1
        while cut < len(rest) and rest[cut].get("role") != "user":
            cut += 1
        if cut >= len(rest):
            # Only one user turn left — drop the oldest atomic (assistant + its tool results)
            # step inside it so tool messages are never orphaned from their assistant call.
            end = 2
            while end < len(rest) and rest[end].get("role") == "tool":
                end += 1
            if end < len(rest):
                del rest[1:end]
                dropped += 1
            else:
                break
            cand = [*sys_prefix, *rest]
            ids = encode_fn(cand)
            # Leave ~22% headroom on intra-turn compaction so subsequent steps stay prefix-cached.
            if len(ids) <= intra_target:
                return cand, ids, dropped
            if len(ids) <= budget:
                # Check if another atomic step can be dropped while keeping the latest step.
                nxt_end = 2
                while nxt_end < len(rest) and rest[nxt_end].get("role") == "tool":
                    nxt_end += 1
                if nxt_end >= len(rest):
                    return cand, ids, dropped
                continue
        else:
            rest = rest[cut:]
            dropped += 1
            cand = [*sys_prefix, *rest]
            ids = encode_fn(cand)
            if len(ids) <= budget:
                return cand, ids, dropped

    # Last resort: truncate the newest tool/user payload if a single message exceeds budget.
    cand = [*sys_prefix, *rest]
    ids = encode_fn(cand)
    if len(ids) > budget and cand:
        last = dict(cand[-1])
        if isinstance(last.get("content"), str) and len(last["content"]) > 400:
            ratio = max(0.15, (budget * 0.8) / max(len(ids), 1))
            keep = max(256, int(len(last["content"]) * ratio))
            last["content"] = last["content"][:keep] + "\n... [truncated to fit input budget]"
            cand[-1] = last
            ids = encode_fn(cand)
    if len(ids) > budget:
        raise ValueError(
            f"Current prompt ({len(ids)} tokens) exceeds --history-tokens budget ({budget})."
        )
    return cand, ids, dropped


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class ParsedTurn:
    thinking: str = ""
    text: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)


class InklingStreamParser:
    """Incremental parser for Inkling-2-Mini native output channels.

    Handles arbitrary chunk boundaries from speculative decoding (`fast-m5`, `exact-m5`,
    or `serial`). Call `feed(token_ids)` for each yielded chunk and `finish()` at end
    of generation. Returns a list of `(event_type, payload)` events:
      - `("thinking", str)` — incremental thinking text delta
      - `("text", str)` — incremental visible assistant text delta
      - `("tool_call", ParsedToolCall)` — completed native tool invocation
    """

    def __init__(self, tokenizer, *, call_id_prefix: str | None = None):
        self.tokenizer = tokenizer
        self._prefix = call_id_prefix or f"call_{uuid.uuid4().hex[:8]}"
        self._call_seq = 0

        self._state = "idle"  # idle | header | thinking | text | tool_json | tool_text
        self._header_ids: list[int] = []
        self._think_ids: list[int] = []
        self._think_emitted = 0
        self._text_ids: list[int] = []
        self._text_emitted = 0
        self._tool_ids: list[int] = []

        self.thinking_parts: list[str] = []
        self.text_parts: list[str] = []
        self.tool_calls: list[ParsedToolCall] = []

    def _decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def _flush_channel(self, events: list[tuple[str, Any]]) -> None:
        if self._state == "thinking":
            full = self._decode(self._think_ids)
            if len(full) > self._think_emitted:
                delta = full[self._think_emitted :]
                self._think_emitted = len(full)
                events.append(("thinking", delta))
            if full:
                self.thinking_parts.append(full)
            self._think_ids.clear()
            self._think_emitted = 0
        elif self._state == "text":
            full = self._decode(self._text_ids)
            if len(full) > self._text_emitted:
                delta = full[self._text_emitted :]
                self._text_emitted = len(full)
                events.append(("text", delta))
            if full:
                self.text_parts.append(full)
            self._text_ids.clear()
            self._text_emitted = 0
        elif self._state in ("tool_json", "tool_text"):
            raw = self._decode(self._tool_ids).strip()
            header_name = self._decode(self._header_ids).strip()
            tc = self._build_tool_call(header_name, raw)
            if tc is not None:
                self.tool_calls.append(tc)
                events.append(("tool_call", tc))
            self._tool_ids.clear()
        self._header_ids.clear()
        self._state = "idle"

    def _build_tool_call(self, header_name: str, raw: str) -> ParsedToolCall | None:
        name = header_name
        args: dict[str, Any] = {}
        if raw:
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    if isinstance(obj.get("name"), str) and obj["name"]:
                        name = obj["name"]
                    if "args" in obj:
                        args = _parse_json_object(obj["args"])
                    elif "arguments" in obj:
                        args = _parse_json_object(obj["arguments"])
                    else:
                        args = {k: v for k, v in obj.items() if k != "name"}
                else:
                    args = {"_value": obj}
            except json.JSONDecodeError:
                args = {"_raw": raw}
        if not name:
            return None
        tc = ParsedToolCall(
            id=f"{self._prefix}_{self._call_seq}",
            name=name,
            arguments=args,
            raw_arguments=raw,
        )
        self._call_seq += 1
        return tc

    def _emit_incremental(self, events: list[tuple[str, Any]]) -> None:
        if self._state == "thinking" and self._think_ids:
            full = self._decode(self._think_ids)
            # Avoid emitting a trailing replacement char from a split multi-byte UTF-8 sequence.
            safe_len = len(full) - 1 if full.endswith("\ufffd") else len(full)
            if safe_len > self._think_emitted:
                events.append(("thinking", full[self._think_emitted : safe_len]))
                self._think_emitted = safe_len
        elif self._state == "text" and self._text_ids:
            full = self._decode(self._text_ids)
            safe_len = len(full) - 1 if full.endswith("\ufffd") else len(full)
            if safe_len > self._text_emitted:
                events.append(("text", full[self._text_emitted : safe_len]))
                self._text_emitted = safe_len

    def feed(self, chunk: Sequence[int]) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        for raw_tok in chunk:
            tok = int(raw_tok)
            if tok == TOK_MODEL:
                if self._state != "idle":
                    self._flush_channel(events)
                self._state = "header"
                self._header_ids.clear()
            elif tok == TOK_THINKING:
                if self._state not in ("idle", "header"):
                    self._flush_channel(events)
                self._state = "thinking"
                self._think_ids.clear()
                self._think_emitted = 0
            elif tok == TOK_TEXT:
                if self._state not in ("idle", "header"):
                    self._flush_channel(events)
                self._state = "text"
                self._text_ids.clear()
                self._text_emitted = 0
            elif tok == TOK_INVOKE_JSON:
                self._state = "tool_json"
                self._tool_ids.clear()
            elif tok == TOK_INVOKE_TEXT:
                self._state = "tool_text"
                self._tool_ids.clear()
            elif tok in (TOK_END, TOK_END_SAMPLING) or tok >= FIRST_SPECIAL:
                if self._state != "idle":
                    self._flush_channel(events)
            else:
                if self._state == "header":
                    self._header_ids.append(tok)
                elif self._state == "thinking":
                    self._think_ids.append(tok)
                elif self._state == "text":
                    self._text_ids.append(tok)
                elif self._state in ("tool_json", "tool_text"):
                    self._tool_ids.append(tok)
                else:
                    # Fallback if generation started directly in text channel.
                    self._state = "text"
                    self._text_ids.append(tok)
        self._emit_incremental(events)
        return events

    @property
    def active_tool(self) -> tuple[str, int] | None:
        if self._state in ("tool_json", "tool_text"):
            name = self._decode(self._header_ids).strip() or "tool"
            return name, len(self._tool_ids)
        return None

    def finish(self) -> tuple[list[tuple[str, Any]], ParsedTurn]:
        events: list[tuple[str, Any]] = []
        if self._state != "idle":
            self._flush_channel(events)
        return events, ParsedTurn(
            thinking="\n".join(self.thinking_parts),
            text="".join(self.text_parts),
            tool_calls=list(self.tool_calls),
        )


# ---------------------------------------------------------------------------
# Workspace-Scoped Safe Coding Tools
# ---------------------------------------------------------------------------

CODING_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders inside the workspace (skips .git, .venv, node_modules, build artifacts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path from workspace root (default '.').",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum recursion depth (default 3, max 6).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a text file in the workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "start_line": {
                        "type": "integer",
                        "description": "1-based first line to read (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based last line to read inclusive (default start_line + 249).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a text or regex pattern across workspace files and return matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal substring to search for."},
                    "path": {
                        "type": "string",
                        "description": "Relative file or directory to search (default '.').",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matches to return (default 50).",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to an existing file."},
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace (must match uniquely).",
                    },
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or replace the full contents of a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full text contents to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace root (e.g. pytest, git status, build) and return exit code + output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 60, max 300).",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


class WorkspaceTools:
    """Safe, workspace-confined tool executor with interactive approval prompts."""

    MAX_OUTPUT_CHARS = 8000

    def __init__(
        self,
        workdir: Path,
        *,
        auto_approve_edits: bool = False,
        auto_approve_commands: bool = False,
        confirm_fn: Callable[[str], str] | None = None,
    ):
        self.root = Path(workdir).resolve()
        self.auto_approve_edits = bool(auto_approve_edits)
        self.auto_approve_commands = bool(auto_approve_commands)
        self._confirm_fn = confirm_fn

    def resolve_path(self, rel: str, *, allow_missing: bool = False) -> Path:
        raw = str(rel or ".").strip() or "."
        p = Path(raw)
        cand = (p if p.is_absolute() else (self.root / p)).resolve()
        try:
            cand.relative_to(self.root)
        except ValueError:
            raise ValueError(
                f"Path '{rel}' resolves outside workspace root '{self.root}'."
            ) from None
        if not allow_missing and not cand.exists():
            raise FileNotFoundError(f"Path not found: {rel}")
        return cand

    def _ask(self, prompt: str, *, kind: str) -> bool:
        if kind == "edit" and self.auto_approve_edits:
            return True
        if kind == "command" and self.auto_approve_commands:
            return True
        if self._confirm_fn is not None:
            ans = self._confirm_fn(prompt).strip().lower()
        elif sys.stdin.isatty():
            ans = input(prompt).strip().lower()
        else:
            return False
        if ans in ("a", "all"):
            if kind == "edit":
                self.auto_approve_edits = True
            return True
        return ans in ("y", "yes")

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if "_raw" in arguments and len(arguments) == 1:
            return (
                f"Error: invalid or truncated JSON arguments for {name}. "
                "If writing a large file, split the code into smaller modular files "
                "(e.g. index.html, style.css, app.js) and write one file per call."
            )
        try:
            if name == "list_files":
                return self.list_files(
                    path=arguments.get("path", "."),
                    max_depth=int(arguments.get("max_depth", 3)),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(arguments["path"]),
                    start_line=int(arguments.get("start_line", 1)),
                    end_line=(
                        int(arguments["end_line"])
                        if arguments.get("end_line") is not None
                        else None
                    ),
                )
            if name == "grep_search":
                return self.grep_search(
                    pattern=str(arguments["pattern"]),
                    path=str(arguments.get("path", ".")),
                    max_results=int(arguments.get("max_results", 50)),
                )
            if name == "edit_file":
                return self.edit_file(
                    path=str(arguments["path"]),
                    old_text=str(arguments["old_text"]),
                    new_text=str(arguments["new_text"]),
                )
            if name == "write_file":
                return self.write_file(
                    path=str(arguments["path"]),
                    content=str(arguments["content"]),
                )
            if name == "run_command":
                return self.run_command(
                    command=str(arguments["command"]),
                    timeout=int(arguments.get("timeout", 60)),
                )
            return f"Error: unknown tool '{name}'."
        except KeyError as exc:
            return f"Error: missing required argument {exc} for tool '{name}'."
        except Exception as exc:
            return f"Error in {name}: {exc}"

    def list_files(self, path: str = ".", max_depth: int = 3) -> str:
        base = self.resolve_path(path)
        max_depth = max(1, min(int(max_depth), 6))
        if base.is_file():
            return str(base.relative_to(self.root))
        lines: list[str] = []
        limit = 200

        def walk(cur: Path, depth: int) -> None:
            if len(lines) >= limit or depth > max_depth:
                return
            try:
                entries = sorted(
                    cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
                )
            except PermissionError:
                return
            for entry in entries:
                if len(lines) >= limit:
                    return
                if entry.name in IGNORED_DIRS:
                    continue
                rel = entry.relative_to(self.root).as_posix()
                if entry.is_dir():
                    lines.append(rel + "/")
                    if depth < max_depth:
                        walk(entry, depth + 1)
                else:
                    lines.append(rel)

        walk(base, 1)
        if not lines:
            return "(empty directory)"
        suffix = f"\n... (truncated at {limit} entries)" if len(lines) >= limit else ""
        return "\n".join(lines) + suffix

    def read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None
    ) -> str:
        target = self.resolve_path(path)
        if target.is_dir():
            return f"Error: '{path}' is a directory; use list_files instead."
        raw = target.read_bytes()
        if b"\x00" in raw[:4096]:
            return f"Error: '{path}' appears to be a binary file ({len(raw)} bytes)."
        lines = raw.decode("utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = min(total, start + 249 if end_line is None else int(end_line))
        if total == 0:
            return f"{path} (0 lines, empty file)"
        if start > total:
            return f"{path}: start_line={start} exceeds total lines ({total})."
        # Stop cleanly on a line boundary so the header always matches the actual
        # lines returned (never chop mid-line or claim unread lines were shown).
        budget = max(self.MAX_OUTPUT_CHARS - 160, 512)
        numbered: list[str] = []
        used = 0
        actual_end = start - 1
        for i in range(start, end + 1):
            row = f"{i:5d} | {lines[i - 1]}"
            if numbered and used + len(row) + 1 > budget:
                break
            numbered.append(row)
            used += len(row) + 1
            actual_end = i
        header = f"{path} (lines {start}-{actual_end} of {total}):"
        text = header + "\n" + "\n".join(numbered)
        if actual_end < end:
            text += (
                f"\n... [truncated at char limit; call read_file(path={path!r}, "
                f"start_line={actual_end + 1}) to read further]"
            )
        elif len(text) > self.MAX_OUTPUT_CHARS:
            text = text[: self.MAX_OUTPUT_CHARS] + "\n... [output truncated]"
        return text

    def grep_search(
        self, pattern: str, path: str = ".", max_results: int = 50
    ) -> str:
        base = self.resolve_path(path)
        max_results = max(1, min(int(max_results), 200))
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))

        hits: list[str] = []

        def scan_file(fp: Path) -> None:
            if len(hits) >= max_results:
                return
            try:
                if fp.stat().st_size > 2_000_000:
                    return
                raw = fp.read_bytes()
            except OSError:
                return
            if b"\x00" in raw[:2048]:
                return
            rel = fp.relative_to(self.root).as_posix()
            for lineno, line in enumerate(
                raw.decode("utf-8", errors="replace").splitlines(), 1
            ):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line[:240]}")
                    if len(hits) >= max_results:
                        return

        if base.is_file():
            scan_file(base)
        else:
            for cur_root, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
                for fn in sorted(filenames):
                    scan_file(Path(cur_root) / fn)
                    if len(hits) >= max_results:
                        break
                if len(hits) >= max_results:
                    break

        if not hits:
            return f"No matches for pattern {pattern!r} in {path}."
        out = "\n".join(hits)
        if len(hits) >= max_results:
            out += f"\n... (capped at {max_results} matches)"
        if len(out) > self.MAX_OUTPUT_CHARS:
            out = out[: self.MAX_OUTPUT_CHARS] + "\n... [output truncated]"
        return out

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        if is_compaction_placeholder(new_text):
            return PLACEHOLDER_REFUSAL.format(path=path)
        target = self.resolve_path(path)
        if not old_text:
            return "Error: old_text must be non-empty."
        before = target.read_text(encoding="utf-8", errors="replace")
        count = before.count(old_text)
        if count == 0:
            return f"Error: old_text not found in {path}. Read the file again and match whitespace exactly."
        if count > 1:
            return (
                f"Error: old_text matched {count} places in {path}; include more surrounding context so it matches uniquely."
            )
        after = before.replace(old_text, new_text, 1)
        diff = "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=2,
            )
        )
        _print_diff(diff)
        if not self._ask(f"Apply edit to {path}? [y/N/a(ll edits)] ", kind="edit"):
            return f"User declined edit to {path}."
        target.write_text(after, encoding="utf-8")
        return f"Edited {path} successfully."

    def write_file(self, path: str, content: str) -> str:
        if is_compaction_placeholder(content):
            return PLACEHOLDER_REFUSAL.format(path=path)
        target = self.resolve_path(path, allow_missing=True)
        existed = target.exists()
        if existed:
            before = target.read_text(encoding="utf-8", errors="replace")
            diff = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    content.splitlines(keepends=True),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                    n=2,
                )
            )
            _print_diff(diff or f"(no changes to {path})\n")
            prompt = f"Overwrite {path} ({len(content)} bytes)? [y/N/a(ll edits)] "
        else:
            preview = "\n".join(content.splitlines()[:20])
            print(f"\033[32m+++ new file {path} ({len(content.splitlines())} lines)\033[0m", file=sys.stderr)
            if preview:
                print(preview, file=sys.stderr)
            prompt = f"Create {path} ({len(content)} bytes)? [y/N/a(ll edits)] "
        if not self._ask(prompt, kind="edit"):
            return f"User declined writing {path}."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"{'Updated' if existed else 'Created'} {path} ({len(content)} bytes)."

    def run_command(self, command: str, timeout: int = 60) -> str:
        timeout = max(1, min(int(timeout), 300))
        print(f"\033[33m$ {command}\033[0m  (in {self.root})", file=sys.stderr)
        if not self._ask("Run this command? [y/N] ", kind="command"):
            return "User declined running command."
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {timeout}s."
        out = ""
        if proc.stdout:
            out += proc.stdout
        if proc.stderr:
            if out and not out.endswith("\n"):
                out += "\n"
            out += proc.stderr
        if len(out) > self.MAX_OUTPUT_CHARS:
            out = out[:4000] + "\n... [output truncated] ...\n" + out[-3500:]
        return f"exit_code={proc.returncode}\n{out or '(no output)'}"


def _print_diff(diff: str) -> None:
    lines = diff.splitlines()
    for line in lines[:80]:
        if line.startswith("+") and not line.startswith("+++"):
            print(f"\033[32m{line}\033[0m", file=sys.stderr)
        elif line.startswith("-") and not line.startswith("---"):
            print(f"\033[31m{line}\033[0m", file=sys.stderr)
        elif line.startswith("@@"):
            print(f"\033[36m{line}\033[0m", file=sys.stderr)
        else:
            print(line, file=sys.stderr)
    if len(lines) > 80:
        print(f"... ({len(lines) - 80} more diff lines)", file=sys.stderr)


# ---------------------------------------------------------------------------
# Interactive Terminal Coding Agent Loop
# ---------------------------------------------------------------------------


def _format_tool_call(tc: ParsedToolCall) -> str:
    parts = []
    for k, v in tc.arguments.items():
        s = repr(v)
        if len(s) > 70:
            s = s[:67] + "..."
        parts.append(f"{k}={s}")
    return f"{tc.name}({', '.join(parts)})"


def _has_repetition_loop(ids: Sequence[int], *, min_p: int = 12, max_p: int = 80, repeats: int = 3) -> bool:
    """Return True if the tail of `ids` is an exact `repeats`x loop of length `min_p..max_p`."""
    n = len(ids)
    limit = min(max_p, n // repeats)
    if limit < min_p:
        return False
    for p in range(min_p, limit + 1):
        tail = ids[n - p : n]
        if all(ids[n - (k + 1) * p : n - k * p] == tail for k in range(1, repeats)):
            return True
    return False


class CopySeed:
    """Token sequences of files the agent wrote or edited, for the exact
    suffix-copy drafter (`Engine.stream(copy_seed=...)`).

    History compacts large `write_file` payloads, so later edits of those files
    have nothing to copy from in the prompt. Each file is seeded both as raw
    text (quoted in prose or code blocks) and JSON-escaped (inside tool-call
    arguments). Every copied draft is verified by the target model, so seeding
    can only change speed, never output."""

    def __init__(self, tokenizer, *, max_files: int = 8, max_tokens: int = 24576):
        self.tokenizer = tokenizer
        self.max_files = max_files
        self.max_tokens = max_tokens
        self._files: dict[str, list[list[int]]] = {}

    def clear(self) -> None:
        self._files.clear()

    def note_file(self, tools: "WorkspaceTools", path: Any) -> None:
        if not isinstance(path, str) or not path:
            return
        try:
            fp = tools.resolve_path(path)
            if fp.stat().st_size > 256_000:
                return
            text = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError, PermissionError):
            return
        escaped = json.dumps(text, ensure_ascii=False)[1:-1]
        seqs = [list(self.tokenizer.encode(text))]
        if escaped != text:
            seqs.append(list(self.tokenizer.encode(escaped)))
        self._files.pop(path, None)
        self._files[path] = seqs
        while len(self._files) > self.max_files or (
            len(self._files) > 1 and self._total() > self.max_tokens
        ):
            self._files.pop(next(iter(self._files)))

    def _total(self) -> int:
        return sum(len(q) for seqs in self._files.values() for q in seqs)

    def sequences(self) -> list[list[int]] | None:
        out = [q for seqs in self._files.values() for q in seqs]
        return out or None


MIN_REPLY_TOKENS = 256
# Thinking tokens per step before the agent closes the thinking block and has
# the model act on its plan (the quantized model can deliberate for 8K+
# tokens without writing anything).
THINK_BUDGET = {"none": 512, "minimal": 512, "low": 1536, "medium": 2560, "high": 4096, "xhigh": 6144}


def think_budget(effort) -> int:
    return THINK_BUDGET.get(str(effort), 2560)

DEFAULT_AGENT_CONTEXT = 10240


def reply_budget(n_prompt: int, max_tokens: int, context_tokens: int) -> int:
    """Tokens one agent step may generate.

    A fixed `max_tokens > 0` applies as is unless a context window is set;
    with `context_tokens > 0` the reply is clamped to the room left in it
    (never below MIN_REPLY_TOKENS)."""
    if context_tokens <= 0:
        return max_tokens if max_tokens > 0 else 4096
    room = max(context_tokens - n_prompt, MIN_REPLY_TOKENS)
    return min(max_tokens, room) if max_tokens > 0 else room


def run_agent_turn(
    engine,
    tools: WorkspaceTools,
    history: list[dict[str, Any]],
    *,
    mode: str,
    max_tokens: int = 4096,
    history_tokens: int = 6144,
    context_tokens: int = 0,
    effort: str = "low",
    max_steps: int = 64,
    show_thinking: bool = False,
    prefix=None,
    copy_seed: "CopySeed | None" = None,
) -> list[dict[str, Any]]:
    """Execute one full multi-step coding-agent turn (model -> tools -> ... -> final answer).

    `prefix` (from `engine.prefix_session()`) carries prefilled KV across steps
    and turns so each step prefills only the messages it adds. `copy_seed`
    feeds files the agent wrote or edited to the exact suffix-copy drafter.

    `max_tokens <= 0` means no fixed reply cap: each step may generate until
    the prompt plus reply reach `context_tokens` (the memory-bounded window).
    A positive `context_tokens` also clamps an explicit `max_tokens`."""
    tok = engine.rt.tokenizer
    eos_ids = {int(x) for x in getattr(engine, "eos", (TOK_END_SAMPLING,))} | {TOK_END_SAMPLING}

    messages = list(history)
    step_effort: str = effort
    think_cut_retried = False
    seen_reads: set[tuple[str, str]] = set()
    dup_reads = 0

    step = 0
    while max_steps <= 0 or step < max_steps:
        step += 1
        def encode(msgs, _eff=step_effort):
            return encode_agent_messages(
                tok, msgs, tools=CODING_TOOLS_SCHEMA, reasoning_effort=_eff
            )

        messages, ids, dropped = fit_agent_messages(messages, encode, history_tokens)
        if dropped:
            if prefix is not None:
                prefix.clear()
            print(
                f"\033[2m[context compacted: dropped {dropped} older turn(s)]\033[0m",
                file=sys.stderr,
            )

        step_max = reply_budget(len(ids), max_tokens, context_tokens)
        parser = InklingStreamParser(tok)
        t_start = time.perf_counter()
        t_first = None
        n_gen = 0
        gen_ids: list[int] = []
        saw_eos = False
        hit_loop = False
        saw_think = False
        think_open = False
        text_started = False
        tool_status_shown = False
        last_tool_print = 0.0

        think_cap = think_budget(step_effort)
        think_count = 0
        in_think = False
        think_capped = False
        try:
            seg_ids, seg_max = ids, step_max
            while True:
                if seg_ids is ids and prefix is not None:
                    stream = engine.stream(
                        ids,
                        step_max,
                        mode,
                        prefix=prefix,
                        copy_seed=copy_seed.sequences() if copy_seed is not None else None,
                    )
                else:
                    # The capped-thinking continuation runs without the session:
                    # its snapshot would replace the one the next step reuses.
                    stream = engine.stream(seg_ids, seg_max, mode)
                cap_now = False
                try:
                    for chunk in stream:
                        if not chunk:
                            continue
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunk_ints = [int(t) for t in chunk]
                        n_gen += len(chunk_ints)
                        gen_ids.extend(chunk_ints)
                        if any(t in eos_ids for t in chunk_ints):
                            saw_eos = True
                        for t in chunk_ints:
                            if t == TOK_THINKING:
                                in_think = True
                            elif t in (TOK_END, TOK_MODEL, TOK_TEXT, TOK_END_SAMPLING):
                                in_think = False
                            elif in_think:
                                think_count += 1
                        for ev, payload in parser.feed(chunk_ints):
                            if ev == "thinking":
                                if show_thinking:
                                    if not think_open:
                                        print("\033[2m<thinking>\n", end="", file=sys.stderr, flush=True)
                                        think_open = True
                                    print(payload, end="", file=sys.stderr, flush=True)
                                elif not saw_think:
                                    print("\033[2mthinking...\033[0m", end="", file=sys.stderr, flush=True)
                                    saw_think = True
                            elif ev == "text":
                                if think_open:
                                    print("\n</thinking>\033[0m\n", end="", file=sys.stderr, flush=True)
                                    think_open = False
                                elif (saw_think or tool_status_shown) and not text_started:
                                    print("\r\033[K", end="", file=sys.stderr, flush=True)
                                    tool_status_shown = False
                                text_started = True
                                print(payload, end="", flush=True)
                            elif ev == "tool_call" and tool_status_shown:
                                print("\r\033[K", end="", file=sys.stderr, flush=True)
                                tool_status_shown = False
                        active = parser.active_tool
                        if active is not None:
                            now = time.perf_counter()
                            if think_open:
                                print("\n</thinking>\033[0m", file=sys.stderr, flush=True)
                                think_open = False
                            if (not tool_status_shown) or (now - last_tool_print >= 0.2):
                                tname, ttoks = active
                                print(
                                    f"\r\033[K\033[36mpreparing {tname}...\033[0m \033[2m({ttoks} tokens)\033[0m",
                                    end="",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                tool_status_shown = True
                                last_tool_print = now
                        if _has_repetition_loop(gen_ids):
                            hit_loop = True
                            break
                        if (
                            think_cap > 0
                            and in_think
                            and not think_capped
                            and think_count >= think_cap
                            and n_gen + MIN_REPLY_TOKENS < step_max
                        ):
                            cap_now = True
                            break
                finally:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        close()
                if not cap_now:
                    break
                # Thinking ran past its budget: close the thinking block the way
                # the chat template does and let the model act on its plan.
                think_capped = True
                in_think = False
                tail = [TOK_END, TOK_MODEL]
                for ev, payload in parser.feed(tail):
                    if ev == "thinking" and show_thinking:
                        print(payload, end="", file=sys.stderr, flush=True)
                gen_ids.extend(tail)
                if think_open:
                    print("\n</thinking>\033[0m", file=sys.stderr, flush=True)
                    think_open = False
                elif saw_think:
                    print("\r\033[K", end="", file=sys.stderr, flush=True)
                print(
                    f"\033[2m[thinking capped at {think_cap} tokens; acting on the plan]\033[0m",
                    file=sys.stderr,
                    flush=True,
                )
                seg_ids = [*ids, *gen_ids]
                seg_max = step_max - n_gen
            rem_events, turn = parser.finish()
            for ev, payload in rem_events:
                if ev == "thinking" and show_thinking:
                    print(payload, end="", file=sys.stderr, flush=True)
                elif ev == "text":
                    if think_open:
                        print("\n</thinking>\033[0m\n", end="", file=sys.stderr, flush=True)
                        think_open = False
                    elif (saw_think or tool_status_shown) and not text_started:
                        print("\r\033[K", end="", file=sys.stderr, flush=True)
                        tool_status_shown = False
                    text_started = True
                    print(payload, end="", flush=True)
        except KeyboardInterrupt:
            print("\n\033[33m[interrupted]\033[0m", file=sys.stderr)
            return messages

        if think_open:
            print("\n</thinking>\033[0m", file=sys.stderr)
        elif (saw_think or tool_status_shown) and not text_started:
            print("\r\033[K", end="", file=sys.stderr, flush=True)
        if text_started:
            print(flush=True)

        t_end = time.perf_counter()
        ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
        dec_s = max(t_end - (t_first or t_start), 1e-6)
        tps = max(n_gen - 1, 0) / dec_s if n_gen > 1 else (n_gen / dec_s)
        hit_limit = n_gen >= step_max and not saw_eos
        limit_name = (
            f"--tokens {max_tokens}"
            if 0 < max_tokens and (context_tokens <= 0 or step_max == max_tokens)
            else f"{context_tokens}-token context window"
        )
        lim_note = " · REPETITION LOOP" if hit_loop else (" · HIT TOKEN LIMIT" if hit_limit else "")
        prefix_note = ""
        if prefix is not None and prefix.last_source is not None:
            prefix_note = f" ({prefix.last_reused} cached)"
        print(
            f"\033[2m[{mode} · {tps:.1f} tok/s · TTFT {ttft:.2f}s · {len(ids)} in{prefix_note} / {n_gen} out{lim_note}]\033[0m",
            file=sys.stderr,
        )

        # If the model got stuck in a greedy repetition loop or spent the entire
        # token budget inside <thinking> with no answer/tool call, auto-recover
        # once with thinking disabled so it immediately executes the tools.
        if (hit_loop or hit_limit) and not turn.tool_calls and (hit_loop or not turn.text.strip()):
            if not think_cut_retried:
                think_cut_retried = True
                step_effort = "none"
                reason = "repetition loop" if hit_loop else f"{limit_name} while thinking"
                print(
                    f"\033[33m[broke out of {reason} — retrying directly with effort=none]\033[0m",
                    file=sys.stderr,
                )
                continue
            print(
                f"\033[33m[stopped ({'repetition loop' if hit_loop else f'{limit_name} limit'}); try /clear or /effort minimal]\033[0m",
                file=sys.stderr,
            )
            return messages

        step_effort = effort
        # Omit stale reasoning_content from multi-step history so subsequent
        # steps don't re-prefill old thinking blocks.
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn.text}
        if turn.tool_calls:
            assistant_msg["tool_calls"] = [tc.to_openai() for tc in turn.tool_calls]
        messages.append(assistant_msg)

        if not turn.tool_calls:
            if hit_limit:
                print(
                    f"\033[33m[reached {limit_name} limit; type 'continue' to keep going]\033[0m",
                    file=sys.stderr,
                )
            return messages

        mutated_this_step = False
        for idx, tc in enumerate(turn.tool_calls):
            print(f"\033[36m▸ {_format_tool_call(tc)}\033[0m", file=sys.stderr)
            is_readonly = tc.name in ("read_file", "grep_search")
            sig = (tc.name, json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False))
            if is_readonly and sig in seen_reads:
                dup_reads += 1
                result = (
                    f"Already ran {tc.name} with these exact arguments earlier in this turn "
                    "(workspace unchanged). Do not re-read — proceed directly to edit_file, "
                    "write_file, run_command, or your final answer."
                )
            else:
                result = tools.execute(tc.name, tc.arguments)
                if is_readonly:
                    seen_reads.add(sig)
                else:
                    seen_reads.clear()
                    dup_reads = 0
                    mutated_this_step = True
            if copy_seed is not None and tc.name in ("write_file", "edit_file"):
                copy_seed.note_file(tools, tc.arguments.get("path"))
            first_line = (result.splitlines() or [""])[0][:120]
            print(
                f"\033[2m  ↳ {first_line} ({len(result)} chars)\033[0m",
                file=sys.stderr,
            )
            # Compact large successful write_file payloads in history so later
            # steps stay fast (file is on disk and readable via read_file).
            if (
                tc.name == "write_file"
                and (result.startswith("Created ") or result.startswith("Updated "))
                and isinstance(tc.arguments.get("content"), str)
                and len(tc.arguments["content"]) > 600
            ):
                compact_args = {
                    "path": tc.arguments.get("path", ""),
                    "content": compaction_placeholder(len(tc.arguments["content"])),
                }
                assistant_msg["tool_calls"][idx] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(compact_args, ensure_ascii=False),
                    },
                }
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": result,
                }
            )
        if not mutated_this_step and dup_reads >= 3:
            if dup_reads >= 5:
                print(
                    "\033[33m[stopped repeated read/search loop without edits; try a narrower prompt or /effort minimal]\033[0m",
                    file=sys.stderr,
                )
                return messages
            step_effort = "none"

    print(
        f"\033[33m[stopped after max_steps={max_steps}; ask me to continue if needed]\033[0m",
        file=sys.stderr,
    )
    return messages


def run_agent(engine, args) -> None:
    """Interactive (or one-shot `--prompt`) coding agent CLI."""
    workdir = Path(args.workdir).resolve()
    tools = WorkspaceTools(
        workdir,
        auto_approve_edits=bool(args.yes),
        auto_approve_commands=bool(args.yes),
    )
    effort = args.effort
    show_thinking = bool(args.show_thinking)
    max_tokens = getattr(args, "agent_tokens", args.tokens) or 0
    context_tokens = getattr(args, "max_context", None) or DEFAULT_AGENT_CONTEXT
    history_tokens = (
        args.history_tokens
        if getattr(args, "history_tokens", None) not in (None, 2048)
        else min(8192, context_tokens - 1536)
    )
    history_tokens = max(min(history_tokens, context_tokens - 1024), 1024)
    max_steps = args.max_steps

    sys_msg = {
        "role": "system",
        "content": f"{DEFAULT_SYSTEM_PROMPT}\nWorkspace root: {workdir}",
    }
    history: list[dict[str, Any]] = [sys_msg]

    # Quick warmup so Metal pipelines & DynamicShortlist are hot before turn 1.
    print(
        f"Loading & warming {args.mode} in {workdir} (effort={effort}, {_limit_label(max_tokens, context_tokens)})...",
        file=sys.stderr,
    )
    warm_ids = encode_agent_messages(
        engine.rt.tokenizer,
        [sys_msg, {"role": "user", "content": "hi"}],
        tools=CODING_TOOLS_SCHEMA,
        reasoning_effort="none",
    )
    for _ in engine.stream(warm_ids, 4, args.mode):
        pass

    make_session = getattr(engine, "prefix_session", None)
    prefix = make_session(max_context=context_tokens) if callable(make_session) else None
    copy_seed = CopySeed(engine.rt.tokenizer) if prefix is not None else None
    try:
        _agent_loop(
            engine, args, tools, history, sys_msg, workdir,
            effort=effort, show_thinking=show_thinking, max_tokens=max_tokens,
            history_tokens=history_tokens, context_tokens=context_tokens, max_steps=max_steps,
            prefix=prefix, copy_seed=copy_seed,
        )
    finally:
        if prefix is not None:
            prefix.close()


def _limit_label(max_tokens: int, context_tokens: int) -> str:
    window = f"{context_tokens}-token context" if context_tokens > 0 else "no context cap"
    if max_tokens > 0:
        return f"replies <= {max_tokens} tokens, {window}"
    return f"no reply cap, {window}"


def _agent_loop(
    engine, args, tools, history, sys_msg, workdir, *, effort, show_thinking, max_tokens,
    history_tokens, max_steps, prefix, copy_seed, context_tokens=0,
) -> None:
    """One-shot `--prompt` turn or the interactive REPL of `run_agent`."""
    if getattr(args, "agent_prompt", None):
        history.append({"role": "user", "content": args.agent_prompt})
        run_agent_turn(
            engine,
            tools,
            history,
            mode=args.mode,
            max_tokens=max_tokens,
            history_tokens=history_tokens,
            context_tokens=context_tokens,
            effort=effort,
            max_steps=max_steps,
            show_thinking=show_thinking,
            prefix=prefix,
            copy_seed=copy_seed,
        )
        return

    print(
        f"Inkling Coding Agent ready ({args.mode}, workdir={workdir}, {_limit_label(max_tokens, context_tokens)}).\n"
        "Commands: /clear  /effort none|minimal|low|medium|high  /tokens N|off  /thinking  /yes  /quit",
        file=sys.stderr,
    )
    while True:
        try:
            prompt = input("\nYou › " if sys.stdin.isatty() else "").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not prompt:
            continue
        if prompt in ("/quit", "/exit"):
            break
        if prompt == "/clear":
            history = [sys_msg]
            if prefix is not None:
                prefix.clear()
            if copy_seed is not None:
                copy_seed.clear()
            print("Conversation cleared.", file=sys.stderr)
            continue
        if prompt == "/thinking":
            show_thinking = not show_thinking
            print(f"show_thinking = {show_thinking}", file=sys.stderr)
            continue
        if prompt == "/yes":
            tools.auto_approve_edits = not tools.auto_approve_edits
            print(
                f"auto_approve_edits = {tools.auto_approve_edits} "
                "(shell commands still prompt; use /yes-all to approve both)",
                file=sys.stderr,
            )
            continue
        if prompt == "/yes-all":
            nxt = not (tools.auto_approve_edits and tools.auto_approve_commands)
            tools.auto_approve_edits = nxt
            tools.auto_approve_commands = nxt
            print(
                f"auto_approve_edits = {nxt}, auto_approve_commands = {nxt}",
                file=sys.stderr,
            )
            continue
        if prompt.startswith("/tokens"):
            parts = prompt.split()
            if len(parts) == 2 and parts[1].lower() in ("off", "0", "auto"):
                max_tokens = 0
                print(_limit_label(max_tokens, context_tokens), file=sys.stderr)
            elif len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= 64:
                max_tokens = int(parts[1])
                print(_limit_label(max_tokens, context_tokens), file=sys.stderr)
            else:
                print(
                    f"Usage: /tokens <N>|off (current: {_limit_label(max_tokens, context_tokens)})",
                    file=sys.stderr,
                )
            continue
        if prompt.startswith("/effort"):
            parts = prompt.split()
            if len(parts) == 2 and parts[1] in EFFORT_CHOICES:
                effort = parts[1]
                print(f"effort = {effort}", file=sys.stderr)
            else:
                print(f"Usage: /effort {'|'.join(EFFORT_CHOICES)}", file=sys.stderr)
            continue

        history.append({"role": "user", "content": prompt})
        history = run_agent_turn(
            engine,
            tools,
            history,
            mode=args.mode,
            max_tokens=max_tokens,
            history_tokens=history_tokens,
            context_tokens=context_tokens,
            effort=effort,
            max_steps=max_steps,
            show_thinking=show_thinking,
            prefix=prefix,
            copy_seed=copy_seed,
        )
