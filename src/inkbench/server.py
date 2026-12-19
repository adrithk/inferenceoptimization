"""Zero-dependency local OpenAI-compatible HTTP API for Inkling-2-Mini.

Exposes a resident `Engine` (`fast-m5`, `exact-m5`, or `serial`) to coding agents
and OpenAI SDK clients (OpenCode, Cline, Roo Code, Aider, Continue.dev, ...):

  GET  /health
  GET  /v1/models              (alias: /models)
  POST /v1/chat/completions    (alias: /chat/completions), streaming or not

Only the Python standard library is used. A single `threading.Lock` serializes
generations so the Metal GPU never runs two decodes concurrently.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Iterable, Sequence

from .agent import (
    EFFORT_CHOICES,
    TOK_END_SAMPLING,
    InklingStreamParser,
    ParsedTurn,
    encode_agent_messages,
    fit_agent_messages,
)

MODEL_ID = "inkling-2-mini"

_CORS_HEADERS = (
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Headers", "*"),
    ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
)


class RequestError(Exception):
    """Client error mapped to an OpenAI-style error envelope."""

    def __init__(self, message: str, *, status: int = 400, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.param = param


def _error_body(message: str, *, kind: str = "invalid_request_error", param: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "param": param, "code": None}}


# ---------------------------------------------------------------------------
# Request parsing helpers
# ---------------------------------------------------------------------------


def _resolve_effort(raw: Any, default: str | float) -> str | float:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if 0.0 <= val <= 0.99 else default
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in EFFORT_CHOICES:
            return text
        try:
            val = float(text)
        except ValueError:
            return default
        return val if 0.0 <= val <= 0.99 else default
    return default


def _resolve_max_tokens(body: dict[str, Any], default: int) -> int:
    raw = body.get("max_completion_tokens")
    if raw is None:
        raw = body.get("max_tokens")
    if raw is None or isinstance(raw, bool):
        return max(1, int(default))
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        raise RequestError("max_tokens must be an integer.", param="max_tokens") from None


def _resolve_stop(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list) and all(isinstance(s, str) for s in raw):
        return [s for s in raw if s]
    raise RequestError("stop must be a string or a list of strings.", param="stop")


def _flatten_content(content: Any) -> Any:
    """Collapse OpenAI content-part arrays (`[{"type": "text", "text": ...}]`) into a string."""
    if not isinstance(content, list):
        return content
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            if isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif part.get("type") in ("image_url", "input_image", "image"):
                parts.append("[image omitted]")
    return "\n".join(parts)


def _clean_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise RequestError("'messages' must be a non-empty list.", param="messages")
    out: list[dict[str, Any]] = []
    for i, msg in enumerate(raw):
        if not isinstance(msg, dict):
            raise RequestError(f"messages[{i}] must be an object.", param="messages")
        clean = dict(msg)
        clean["content"] = _flatten_content(msg.get("content"))
        out.append(clean)
    return out


# ---------------------------------------------------------------------------
# Stop-sequence filter for the visible text channel
# ---------------------------------------------------------------------------


class StopFilter:
    """Incrementally trims visible text at the first stop sequence.

    Holds back only the trailing characters that could still begin a stop
    sequence, so streamed deltas never leak a partial stop string.
    """

    def __init__(self, stops: Sequence[str]):
        self.stops = [s for s in stops if s]
        self.hit = False
        self._buf = ""
        self.emitted: list[str] = []

    def push(self, delta: str) -> str:
        if self.hit or not delta:
            return ""
        self._buf += delta
        if not self.stops:
            out, self._buf = self._buf, ""
            return self._emit(out)
        cut = -1
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (cut == -1 or idx < cut):
                cut = idx
        if cut != -1:
            out = self._buf[:cut]
            self._buf = ""
            self.hit = True
            return self._emit(out)
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self._buf)), hold, -1):
                if self._buf.endswith(s[:k]):
                    hold = k
                    break
        out = self._buf[: len(self._buf) - hold]
        self._buf = self._buf[len(self._buf) - hold :]
        return self._emit(out)

    def flush(self) -> str:
        if self.hit:
            return ""
        out, self._buf = self._buf, ""
        return self._emit(out)

    def _emit(self, text: str) -> str:
        if text:
            self.emitted.append(text)
        return text

    @property
    def text(self) -> str:
        return "".join(self.emitted)


# ---------------------------------------------------------------------------
# Generation core (shared by streaming and non-streaming paths)
# ---------------------------------------------------------------------------


class _Generation:
    """Runs one engine stream through the parser + stop filter, yielding OpenAI deltas."""

    def __init__(
        self,
        engine,
        ids: list[int],
        *,
        max_tokens: int,
        mode: str,
        stops: Sequence[str],
        prefix=None,
    ):
        self.engine = engine
        self.ids = ids
        self.prefix = prefix
        self.max_tokens = max_tokens
        self.mode = mode
        self.parser = InklingStreamParser(engine.rt.tokenizer)
        self.filter = StopFilter(stops)
        eos = getattr(engine, "eos", None) or {TOK_END_SAMPLING}
        self.eos = {int(t) for t in eos} | {TOK_END_SAMPLING}
        self.n_gen = 0
        self.saw_eos = False
        self.turn = ParsedTurn()
        self.tool_calls: list[Any] = []
        self.t_start = time.perf_counter()
        self.t_first: float | None = None
        self.t_end: float | None = None

    def _deltas(self, events: Iterable[tuple[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev, payload in events:
            if ev == "thinking":
                if payload and not self.filter.hit:
                    out.append({"reasoning_content": payload})
            elif ev == "text":
                visible = self.filter.push(payload)
                if visible:
                    out.append({"content": visible})
            elif ev == "tool_call":
                if self.filter.hit:
                    continue
                idx = len(self.tool_calls)
                self.tool_calls.append(payload)
                out.append(
                    {
                        "tool_calls": [
                            {
                                "index": idx,
                                "id": payload.id,
                                "type": "function",
                                "function": {
                                    "name": payload.name,
                                    "arguments": json.dumps(payload.arguments, ensure_ascii=False),
                                },
                            }
                        ]
                    }
                )
        return out

    def run(self):
        """Yield OpenAI `delta` dicts until EOS, `max_tokens`, or a stop sequence."""
        if self.prefix is not None:
            stream = self.engine.stream(self.ids, self.max_tokens, self.mode, prefix=self.prefix)
        else:
            stream = self.engine.stream(self.ids, self.max_tokens, self.mode)
        try:
            for chunk in stream:
                if not chunk:
                    continue
                if self.t_first is None:
                    self.t_first = time.perf_counter()
                chunk = [int(t) for t in chunk]
                self.n_gen += len(chunk)
                if any(t in self.eos for t in chunk):
                    self.saw_eos = True
                yield from self._deltas(self.parser.feed(chunk))
                if self.filter.hit:
                    break
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        events, self.turn = self.parser.finish()
        yield from self._deltas(events)
        tail = self.filter.flush()
        if tail:
            yield {"content": tail}
        self.t_end = time.perf_counter()

    @property
    def text(self) -> str:
        return self.filter.text

    @property
    def finish_reason(self) -> str:
        if self.tool_calls:
            return "tool_calls"
        if self.filter.hit or self.saw_eos:
            return "stop"
        return "length" if self.n_gen >= self.max_tokens else "stop"

    @property
    def cached_tokens(self) -> int:
        p = self.prefix
        return int(p.last_reused) if p is not None and p.last_source is not None else 0

    def usage(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "prompt_tokens": len(self.ids),
            "completion_tokens": self.n_gen,
            "total_tokens": len(self.ids) + self.n_gen,
        }
        if self.prefix is not None:
            out["prompt_tokens_details"] = {"cached_tokens": self.cached_tokens}
        return out

    def stats(self) -> tuple[float, float]:
        end = self.t_end or time.perf_counter()
        ttft = (self.t_first or end) - self.t_start
        dec_s = max(end - (self.t_first or self.t_start), 1e-6)
        tps = (self.n_gen - 1) / dec_s if self.n_gen > 1 else self.n_gen / dec_s
        return tps, ttft


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class _InklingServer(HTTPServer):
    # Single-threaded server: MLX `@mx.compile` kernels bind to the thread that
    # created/warmed the model (main thread), and Metal GPU inference is strictly
    # serialized anyway. The OS listen backlog queues concurrent HTTP clients.
    allow_reuse_address = True
    request_queue_size = 16

    engine: Any
    mode: str
    default_max_tokens: int
    history_tokens: int
    default_effort: str | float
    quiet: bool
    gen_lock: threading.Lock
    # One prefix KV session shared by every request (guarded by `gen_lock`):
    # consecutive turns of a client's conversation reuse its prefilled prompt.
    prefix: Any


class InklingRequestHandler(BaseHTTPRequestHandler):
    server: _InklingServer
    server_version = "InklingServer/1.0"
    protocol_version = "HTTP/1.0"

    # -- plumbing ---------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return  # replaced by concise telemetry in `_log`

    def _log(self, line: str) -> None:
        if not self.server.quiet:
            print(line, file=sys.stderr, flush=True)

    def _send_cors(self) -> None:
        for k, v in _CORS_HEADERS:
            self.send_header(k, v)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, *, param: str | None = None) -> None:
        kind = "invalid_request_error" if status < 500 else "server_error"
        if status == 404:
            kind = "not_found_error"
        self._send_json(status, _error_body(message, kind=kind, param=param))

    def _path(self) -> str:
        path = self.path.split("?", 1)[0].rstrip("/")
        return path or "/"

    # -- verbs ------------------------------------------------------------

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self._path()
        try:
            if path == "/health":
                self._send_json(200, {"status": "ok", "model": MODEL_ID, "mode": self.server.mode})
            elif path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": MODEL_ID,
                                "object": "model",
                                "created": 0,
                                "owned_by": "inkbench",
                                "mode": self.server.mode,
                            }
                        ],
                    },
                )
            elif path in ("/v1/models/" + MODEL_ID, "/models/" + MODEL_ID):
                self._send_json(
                    200,
                    {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "inkbench", "mode": self.server.mode},
                )
            else:
                self._send_error_json(404, f"Unknown endpoint: GET {path}")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:  # noqa: N802
        path = self._path()
        try:
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._drain_body()
                self._send_error_json(404, f"Unknown endpoint: POST {path}")
                return
            self._chat_completions(path)
        except (BrokenPipeError, ConnectionResetError):
            self._log(f"POST {path} client disconnected")

    def _drain_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(length) if length > 0 else b""

    # -- chat completions -------------------------------------------------

    def _chat_completions(self, path: str) -> None:
        srv = self.server
        raw = self._drain_body()
        try:
            try:
                body = json.loads(raw.decode("utf-8")) if raw else None
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RequestError(f"Invalid JSON body: {exc}") from None
            if not isinstance(body, dict):
                raise RequestError("Request body must be a JSON object.")

            messages = _clean_messages(body.get("messages"))
            tools = body.get("tools") or None
            if tools is not None and not isinstance(tools, list):
                raise RequestError("'tools' must be a list.", param="tools")
            if body.get("tool_choice") == "none":
                tools = None
            max_tokens = _resolve_max_tokens(body, srv.default_max_tokens)
            effort = _resolve_effort(body.get("reasoning_effort"), srv.default_effort)
            stops = _resolve_stop(body.get("stop"))
            stream = bool(body.get("stream", False))
            stream_opts = body.get("stream_options") or {}
            include_usage = bool(isinstance(stream_opts, dict) and stream_opts.get("include_usage"))
            model = body.get("model") if isinstance(body.get("model"), str) and body.get("model") else MODEL_ID

            tokenizer = srv.engine.rt.tokenizer

            def encode(msgs):
                return encode_agent_messages(tokenizer, msgs, tools=tools, reasoning_effort=effort)

            try:
                _, ids, dropped = fit_agent_messages(messages, encode, srv.history_tokens)
            except ValueError as exc:
                raise RequestError(str(exc), param="messages") from None
        except RequestError as exc:
            self._send_error_json(exc.status, str(exc), param=exc.param)
            self._log(f"POST {path} 400 {exc}")
            return

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        gen = _Generation(
            srv.engine, ids, max_tokens=max_tokens, mode=srv.mode, stops=stops,
            prefix=getattr(srv, "prefix", None),
        )

        with srv.gen_lock:
            if stream:
                self._stream_response(gen, completion_id, created, model, include_usage)
            else:
                try:
                    for _ in gen.run():
                        pass
                except Exception as exc:  # engine failure -> 500 envelope
                    self._send_error_json(500, f"Generation failed: {exc}")
                    self._log(f"POST {path} 500 {exc!r}")
                    return
                self._send_json(200, self._completion_body(gen, completion_id, created, model))

        tps, ttft = gen.stats()
        compacted = f" dropped={dropped}" if dropped else ""
        if gen.cached_tokens:
            compacted += f" cached={gen.cached_tokens}"
        self._log(
            f"POST {path} stream={str(stream).lower()} {tps:.1f} tok/s TTFT {ttft:.2f}s "
            f"{len(ids)} in / {gen.n_gen} out finish={gen.finish_reason} "
            f"tools={len(gen.tool_calls)} effort={effort}{compacted}"
        )

    @staticmethod
    def _completion_body(gen: _Generation, cid: str, created: int, model: str) -> dict[str, Any]:
        turn = gen.turn
        tool_calls = [tc.to_openai() for tc in gen.tool_calls]
        text = gen.text
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None if (tool_calls and text == "") else text,
        }
        if turn.thinking:
            message["reasoning_content"] = turn.thinking
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": gen.finish_reason}],
            "usage": gen.usage(),
        }

    def _stream_response(
        self, gen: _Generation, cid: str, created: int, model: str, include_usage: bool
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_cors()
        self.end_headers()
        self.close_connection = True

        def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
            obj = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
            }
            obj.update(extra)
            return obj

        def send(obj: Any) -> None:
            data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        send(chunk({"role": "assistant", "content": ""}))
        deltas = gen.run()
        try:
            for delta in deltas:
                send(chunk(delta))
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as exc:
            # Headers are already sent; surface the failure in-band then end the stream.
            send({"error": {"message": f"Generation failed: {exc}", "type": "server_error"}})
            send("[DONE]")
            return
        finally:
            # On client disconnect this stops consuming `engine.stream` immediately.
            deltas.close()
        send(chunk({}, gen.finish_reason))
        if include_usage:
            send(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": gen.usage(),
                }
            )
        send("[DONE]")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_server(
    engine,
    *,
    mode: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    default_max_tokens: int = 4096,
    history_tokens: int = 6144,
    default_effort: str = "low",
    quiet: bool = False,
    prefix_cache: bool = True,
) -> HTTPServer:
    """Bind (but do not start) an OpenAI-compatible server around a resident engine."""
    srv = _InklingServer((host, port), InklingRequestHandler)
    srv.engine = engine
    srv.mode = mode
    srv.default_max_tokens = max(1, int(default_max_tokens))
    srv.history_tokens = int(history_tokens)
    srv.default_effort = _resolve_effort(default_effort, "low")
    srv.quiet = bool(quiet)
    srv.gen_lock = threading.Lock()
    make_session = getattr(engine, "prefix_session", None)
    srv.prefix = make_session() if callable(make_session) and prefix_cache else None
    return srv


def serve(engine, args) -> None:
    """CLI entry point: warm the engine, bind, print client config, and serve forever."""
    mode = args.mode
    effort = getattr(args, "effort", None) or "low"
    if not getattr(args, "cold", False):
        print(f"Warming {mode}...", file=sys.stderr, flush=True)
        warm_ids = encode_agent_messages(
            engine.rt.tokenizer,
            [{"role": "user", "content": "hi"}],
            reasoning_effort="none",
        )
        for _ in engine.stream(warm_ids, 4, mode):
            pass

    host = getattr(args, "host", None) or "127.0.0.1"
    port = getattr(args, "port", None) or 8080
    srv = create_server(
        engine,
        mode=mode,
        host=host,
        port=port,
        default_max_tokens=getattr(args, "tokens", None) or 4096,
        history_tokens=args.history_tokens,
        default_effort=effort,
    )
    bound_host, bound_port = srv.server_address[:2]
    shown_host = "127.0.0.1" if bound_host in ("0.0.0.0", "") else bound_host
    base = f"http://{shown_host}:{bound_port}/v1"
    print(
        f"Inkling OpenAI-compatible server ({mode}, effort={effort}) listening on {base}\n"
        f"  export OPENAI_BASE_URL={base}\n"
        f"  export OPENAI_API_KEY=local   # any non-empty value\n"
        f"  model: {MODEL_ID}\n"
        f"  curl {base}/chat/completions -H 'Content-Type: application/json' "
        f"-d '{{\"model\":\"{MODEL_ID}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}'\n"
        "Press Ctrl+C to stop.",
        file=sys.stderr,
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", file=sys.stderr)
    finally:
        if srv.prefix is not None:
            srv.prefix.close()
        srv.server_close()
