"""Stand-alone measurements report or loopback-only race from JSONL streams."""

import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import ROOT


def model_results():
    """Build the offline explorer solely from the published measurement tables."""
    directory = ROOT / "evidence/m5"

    def load(name):
        return json.loads((directory / (name + ".json")).read_text())

    parity = {}
    for drafter in ("default", "specialist"):
        study = load("ac-" + drafter)
        records = study["observations"]
        observations = [r for r in records if r["stage"] in ("screen", "repeat")]
        speculative = [
            r for r in observations if r["stage"] == "screen" and r["mode"] != "serial"
        ]
        matrix = {}
        for row in observations:
            column = matrix.setdefault(row["mode"], {})
            diff = row["first_difference"]
            value = diff + 1 if diff is not None else None
            if column.setdefault(row["prompt_id"], value) != value:
                raise ValueError("inconsistent repeated mismatch positions")
        parity[drafter] = {
            "matrix": matrix,
            "speculative": len(speculative),
            "match": sum(row["first_difference"] is None for row in speculative),
            "eligible": sum(row["valid"] for row in observations),
            "total": len(observations),
            "reps": study["setup"]["reps"],
        }
    margins = {}
    for item in load("divergence")["passes"]:
        cells = {**item["cells"], **item["mixed_block"]}
        margins[item["mode"]] = {
            "index": item["first_difference"] + 1,
            "scores": {k: c["serial_minus_speculative"] for k, c in cells.items()},
        }
    traces = load("timeline")["passes"]
    gpu = {}
    for trace in traces:
        item = gpu.setdefault(trace["mode"], {})
        if trace["split"]:
            times = trace["attribution"]["gpu_ms"]
            item["operators"] = {
                k: 100 * v / sum(times.values()) for k, v in times.items()
            }
        else:
            item.update(coverage=trace["decode"]["coverage"], windows=trace["windows"])

    scores = load("transfer")["modes"]
    with (directory / "rounds.csv").open(newline="") as f:
        known = {(r["mode"], r["kind"], int(r["positions"])) for r in csv.DictReader(f)}
    with (directory / "transfer.jsonl").open() as f:
        next(f)
        for line in f:
            source = json.loads(line)
            mode = source["mode"]
            rows = scores[mode].setdefault("points", {})
            rows[source["prompt_id"]] = [
                [r[k] for k in ("units", "ms", "round", "positions", "committed")]
                for r in source["rows"]
                if (mode, r["kind"], r["positions"]) in known
            ]
    return {
        "parity": parity,
        "margins": margins,
        "gpu": gpu,
        "scores": scores,
        "copy": load("bandwidth"),
    }


def report():
    bundle = {
        k: json.loads((ROOT / "evidence" / f"{k}.json").read_text())
        for k in ("bandwidth", "groups_vector", "groups_scalar", "groups_mixed")
    }
    bundle["model"] = model_results()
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
