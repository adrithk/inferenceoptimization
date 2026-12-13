"""Stand-alone measurements report or loopback-only race from JSONL streams."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import ROOT


def report():
    bundle = {
        k: json.loads((ROOT / "evidence" / f"{k}.json").read_text())
        for k in ("bandwidth", "groups_vector", "groups_scalar", "groups_mixed")
    }
    return (
        Path(__file__)
        .with_name("report.html")
        .read_text()
        .replace("/*RESULTS*/null", json.dumps(bundle).replace("</", "<\\/"))
    )


def events(path):
    if not path.exists():
        return []
    with path.open("rb") as f:
        result = [
            json.loads(line) for line in f if line.endswith(b"\n") and line.strip()
        ]
    if result and result[0].get("type") != "start":
        raise ValueError("Expected a generation event stream")
    return result


def serve(paths, port):
    if paths and len(paths) != 2:
        raise ValueError("Supply baseline and candidate event files")
    page = (
        report()
        .replace(
            "const raceMode=false", "const raceMode=" + ("true" if paths else "false")
        )
        .encode()
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get("Host") not in (
                "127.0.0.1:" + str(self.server.server_port),
                "localhost:" + str(self.server.server_port),
            ):
                return self.send_error(403)
            if self.path == "/":
                content = page
                mime = "text/html"
            elif self.path == "/race" and paths:
                streams = [events(p) for p in paths]
                if all(streams) and any(
                    streams[0][0][k] != streams[1][0][k]
                    for k in ("prompt_hash", "max_tokens")
                ):
                    return self.send_error(409, "Mismatched prompts or limits")
                content = json.dumps(streams).encode()
                mime = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    (ROOT / "evidence/index.html").write_text(report())
