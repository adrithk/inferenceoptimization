"""Stand-alone measurements report or loopback-only race from JSONL streams."""

import csv
import json
import statistics
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import ROOT
from .results import rate, stability


def score_replay(path, traffic):
    """Condense a checked stream comparison without including raw score digests."""
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    refs = {r["mode"]: r for r in traffic["passes"]}
    if (
        header["reference_hash"] != refs["serial"]["ids_hash"]
        or header["prompt_hash"] != refs["serial"]["prompt_hash"]
    ):
        raise ValueError("different replay and routing reference")
    groups = {}
    for r in rows:
        key = r["mode"]
        controls = r["controls"]
        arm = (
            "native"
            if not controls
            else "attention"
            if "attention" in controls
            else "projections"
        )
        score_equal = r["scores_hash"] == header["scores_hash"]
        i = r["first_difference"]
        n = r["score_rows_compared"]
        if (
            arm in groups.setdefault(key, {})
            or not r["diagnostic"]
            or r["tokens"] != header["tokens"]
            or n != (r["tokens"] - 1 if i is None else i)
            or (r["ids_hash"] == header["reference_hash"]) != (i is None)
            or (arm == "native" and r["ids_hash"] != refs[key]["ids_hash"])
            or not 0 <= r["unequal_rows"] <= n
            or score_equal != (r["unequal_rows"] == 0 and i is None)
        ):
            raise ValueError("inconsistent stream evidence")
        groups[key][arm] = dict(
            first_difference=None if i is None else i + 1,
            compared=n,
            equal=n - r["unequal_rows"],
            trees=r["trees"],
            nonprefix=r["nonprefix_paths"],
        )
    if set(groups) != {"upstream", "linear4"} or any(
        set(v) != {"native", "projections", "attention"} for v in groups.values()
    ):
        raise ValueError("missing stream controls")
    return dict(modes=groups, tokens=header["tokens"], vocabulary=header["vocabulary"])


def schedule_results(directory):
    """Inspect all legal actions, including prefixes skipped by each policy."""
    from .bench import read
    from .frontier_analysis import score, validate

    data = validate(list(read(directory / "frontier.jsonl")))
    schedules = score(data, inspect=True)
    summary = json.loads((directory / "frontier.json").read_text())
    result = {}
    for key, steps in schedules.items():
        prices = summary["prompts"][key]["prices"]["units"]
        rates = prices["ratio_vs_serial"]
        policies = {}
        for rule, field in (
            ("upstream", "upstream"),
            ("shape", "shape_policy"),
            ("oracle", "oracle"),
        ):
            start = rounds = 0
            total = 0.0
            while start < len(steps):
                step = steps[start]
                _, n, _, cost, _ = step["choices"][step[rule] - 1]
                total += cost
                start += n
                rounds += 1
            if (
                start != len(steps)
                or rounds != prices["rounds"][field]
                or abs(len(steps) / total - rates[field]) > 0.0001
            ):
                raise ValueError("replay does not reproduce the published schedule")
            policies[rule] = dict(
                rounds=rounds, relative=round(rates[field] / rates["upstream"], 5)
            )
        result[key] = dict(steps=steps, policies=policies)
    return result


def verifier_results(directory):
    """Expose paired kernel samples and verify the separate whole-stream results."""
    from .bench import read
    from .regression import matches

    def data(name):
        return json.loads((directory / f"{name}.json").read_text())

    def sample(row, a, b, group):
        times = row["samples_us"]
        if (
            not times[a]
            or len(times[a]) != len(times[b])
            or min(*times[a], *times[b]) <= 0
        ):
            raise ValueError("invalid paired measurements")
        return {
            "group": group,
            "median": [statistics.median(times[k]) for k in (a, b)],
            "pairs": list(zip(times[a], times[b], strict=True)),
        }

    dense, gates, attention = (
        data(k) for k in ("dense-tile", "matvec", "attention-grid")
    )
    panels = {"dense": {}, "gates": {}, "attention": {}}
    for c in dense["cases"]:
        label = "QKV" if c["kind"] == "qkv" else "Output"
        key = f"Layer {c['layer']} · {label}"
        panels["dense"][key] = [
            sample(row, "pairs", "tile", int(width))
            for width, row in c["timings"].items()
        ]
    labels = {
        "router": "Router",
        "single": "MLP gate",
        "shared": "Shared QKV gates",
        "split": "Separate QKV gates",
    }
    for c in gates["timings"]:
        key = f"Layer {c['layer']} · {labels[c['kind']]}"
        panels["gates"].setdefault(key, []).append(
            sample(c, "rows", "batched", c["width"])
        )
    for c in attention["cases"]:
        if c["fallback"]:
            continue
        key = f"{c['width']} positions · {c['shape']}" + (
            " · sliding" if c["sliding"] else ""
        )
        panels["attention"].setdefault(key, []).append(
            sample(c, "rows", "grid", c["history"])
        )
    setup, *streams = read(directory / "regression-dense.jsonl")
    refs = {
        r["prompt_id"]: r
        for r in read(directory / "parity-engine.jsonl")
        if r.get("kind") == "reference"
    }
    expected = {(pid, mode) for pid in refs for mode in setup["modes"]}
    if (
        not expected
        or len(streams) != len(expected)
        or {(r["prompt_id"], r["mode"]) for r in streams} != expected
        or setup["verifier_revision"] != dense["verifier_revision"]
        or not all(matches(refs[r["prompt_id"]], r, r["score_rows"]) for r in streams)
    ):
        raise ValueError("missing combined verifier evidence")
    return dict(
        panels=panels, streams=len(streams), rows=sum(r["score_rows"] for r in streams)
    )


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
    panel = load("ac-serial")
    replay = [r for r in panel["observations"] if r["stage"] == "repeat"]
    if len(replay) != panel["setup"]["replay"] or not all(r["valid"] for r in replay):
        raise ValueError("missing qualifying serial replay")
    repeatability = stability(directory / "ac-serial.json")
    return {
        "scheduler": schedule_results(directory),
        "verifier": verifier_results(directory),
        "parity": parity,
        "sequence": score_replay(directory / "parity.jsonl", load("traffic")),
        "baseline": dict(
            rate=rate(replay),
            ttft=statistics.median(r["ttft_s"] for r in replay),
            trials=len(replay),
            stability={
                k: repeatability[k]
                for k in (
                    "eligible",
                    "scheduled",
                    "median_gap_fraction",
                    "max_gap_fraction",
                )
            },
        ),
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
