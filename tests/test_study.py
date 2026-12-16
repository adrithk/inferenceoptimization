import unittest
from collections import Counter

from inkbench.chat import fit
from inkbench.study import MODES, schedule
from inkbench.timeline import intervals, attribute


class StudyTests(unittest.TestCase):
    def test_balanced_screen(self):
        tasks = list(schedule(2))
        self.assertEqual(tasks, list(schedule(2)))
        self.assertEqual(len(tasks), 42)
        self.assertEqual(Counter(mode for _, _, mode in tasks), {k: 6 for k in MODES})
        self.assertEqual(len({(i, t[0], mode) for i, t, mode in tasks}), 42)
        self.assertTrue(all(t[0].endswith("-0") for _, t, _ in tasks))

    def test_command_union(self):
        rows = [(0, 0.1, 0.4), (0.2, 0.3, 0.5), (0.6, 0.7, 1.1)]
        summary = intervals(rows, 1)
        self.assertAlmostEqual(summary["coverage"], 0.7)
        self.assertAlmostEqual(summary["gap_max_ms"], 200)
        with self.assertRaises(RuntimeError):
            intervals([], 1)
        with self.assertRaises(ValueError):
            intervals([(0, 1, 0)], 1)

    def test_attribution(self):
        rows = [(0, 0.1, 0.2), (0.2, 0.3, 0.5), (0.6, 0.7, 1.1)]
        result = attribute(rows, [(0, 0.1, "head"), (0.5, 1.2, "gate_up")])
        self.assertAlmostEqual(result["gpu_ms"]["other"], 200)
        self.assertAlmostEqual(result["gpu_ms"]["gate_up"], 400)

    def test_chat_keeps_whole_turns(self):
        history = [
            dict(role=k, content=v) for k, v in zip(["user", "assistant"] * 2, "abcd")
        ]

        def enc(messages):
            return [m["content"] for m in messages]

        messages, ids, removed = fit(history, "e", enc, 3)
        self.assertEqual(removed, 1)
        self.assertEqual(ids, ["c", "d", "e"])
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(len(history), 4)
        with self.assertRaises(ValueError):
            fit(history, "e", enc, 0)


class RoutingTests(unittest.TestCase):
    def test_serial_lookahead(self):
        from inkbench.diagnostics import route_rounds

        step = [[0] * 8] * 48
        row = dict(expert_routes=[[], step + step, []], emitted=[1, 1, 1], context=19)
        self.assertEqual(list(route_rounds(row)), [(19, 1, step), (20, 1, step)])
        row["emitted"] = [1, 1]
        with self.assertRaises(ValueError):
            list(route_rounds(row))

    def test_variable_commits(self):
        from inkbench.diagnostics import route_rounds

        step = [[0] * 32] * 48
        row = dict(expert_routes=[[], step, step], emitted=[1, 3, 2], context=19)
        self.assertEqual(list(route_rounds(row)), [(19, 3, step), (22, 2, step)])

    def test_round_window(self):
        from inkbench.results import windows

        x = windows([(1, i / 10) for i in range(1, 31)] + [(4, 3.1), (2, 3.2)])
        self.assertEqual(x["first_32"]["tokens"], 34)
        self.assertEqual(x["later"]["tokens"], 2)
        self.assertAlmostEqual(x["later"]["mean_round_ms"], 100)

    def test_evidence(self):
        from inkbench import ROOT
        import json

        base = ROOT / "evidence/m5"
        for filename in ("default", "specialist"):
            data = json.loads((base / f"{filename}.json").read_text())
            rows = [r for r in data["observations"] if r["stage"] == "screen"]
            self.assertEqual(len(rows), 42)
            for mode, rec in data["screen"].items():
                arm = [r for r in rows if r["mode"] == mode]
                self.assertEqual(len(arm), 6)
                self.assertEqual(sum(r["valid"] for r in arm), rec["clean_exact"])
                self.assertTrue(
                    all(
                        not r["valid"]
                        or (r["first_difference"] is None and not r["issues"])
                        for r in arm
                    )
                )
                if rec["clean_exact"] < 6:
                    self.assertIsNone(rec["matched_tps"])

    def test_matched_routing_and_timeline(self):
        from inkbench import ROOT
        import json

        base = ROOT / "evidence/m5"
        routes = json.loads((base / "traffic.json").read_text())["passes"]
        traces = json.loads((base / "timeline.json").read_text())["passes"]
        full = {r["mode"]: r for r in traces if not r["split"]}
        self.assertEqual(set(full), {r["mode"] for r in routes})
        for row in routes:
            trace = full[row["mode"]]
            self.assertEqual(row["ids_hash"], trace["output_hash"])
            self.assertEqual(row["prompt_hash"], trace["prompt_hash"])
            for window in ("first_32", "later"):
                t = trace["windows"][window]
                r = row["windows"][window]
                self.assertEqual(t["tokens"], r["tokens"])
                self.assertEqual(t["rounds"], r["rounds"])
            total = row["windows"]["all"]
            self.assertEqual(total["tokens"], trace["tokens"] - 1)
            expert = total["expert_bytes"]
            self.assertTrue(
                0 < expert["unique"] <= expert["grouped"] <= expert["naive"]
            )
            self.assertAlmostEqual(
                total["bytes_per_token"],
                (total["dense_and_head"] + total["kv"] + expert["grouped"])
                / total["tokens"],
            )
            if row["first_difference"] is not None:
                self.assertTrue(row["serial_gap"]["reproduced"])

    def test_long_screen_exactness(self):
        import json
        from inkbench import ROOT

        data = json.loads((ROOT / "evidence/m5/ac-default.json").read_text())
        rows = data["observations"]
        screen = [r for r in rows if r["stage"] == "screen"]
        self.assertEqual(len(screen), 42)
        self.assertTrue(all(r["decode_tokens"] == 127 for r in screen))
        self.assertEqual(
            sum(
                r["first_difference"] is None and r["mode"] != "serial" for r in screen
            ),
            8,
        )
        self.assertEqual(sum(r["valid"] for r in screen), 1)
        for mode in MODES:
            for pid in ("code-0", "prose-0", "reasoning-0"):
                trials = [
                    r for r in screen if r["mode"] == mode and r["prompt_id"] == pid
                ]
                self.assertEqual({r["rep"] for r in trials}, {0, 1})
                self.assertEqual(len({r["ids_hash"] for r in trials}), 1)
            replay = [r for r in rows if r["mode"] == mode and r["stage"] == "repeat"]
            self.assertEqual(len(replay), 1)
            self.assertEqual(replay[0]["first_difference"] is None, mode == "serial")
            self.assertFalse(replay[0]["valid"])

    def test_ac_specialist_control(self):
        import json
        from inkbench import ROOT

        def cases(drafter):
            src = ROOT / f"evidence/m5/ac-{drafter}.json"
            return {
                (r["mode"], r["prompt_id"]): r
                for r in json.loads(src.read_text())["observations"]
                if r["stage"] in ("screen", "repeat")
            }

        a, b = cases("default"), cases("specialist")
        self.assertEqual(len(a), 28)
        self.assertEqual(a.keys(), b.keys())
        changed = {key for key, r in a.items() if r["ids_hash"] != b[key]["ids_hash"]}
        self.assertEqual(
            changed, {("upstream", pid) for pid in ("code-0", "prose-0", "explain")}
        )
        upstream = b["upstream", "explain"]
        self.assertEqual(upstream["issues"], [])
        self.assertEqual(upstream["first_difference"], 185)
        self.assertFalse(upstream["valid"])


class StabilityTests(unittest.TestCase):
    def test_no_eligible_pairs(self):
        from inkbench import ROOT
        from inkbench.results import stability

        result = stability(ROOT / "evidence/m5/serial-only.json")
        self.assertEqual(result["scheduled"], 6)
        self.assertEqual(result["eligible"], 0)
        self.assertIsNone(result["median_gap_fraction"])
        self.assertIsNone(result["max_gap_fraction"])
        self.assertIsNone(result["clean_pairs_tps"])

    def test_whole_pair_exclusions_and_integrity(self):
        import json
        import tempfile
        from pathlib import Path
        from inkbench import ROOT
        from inkbench.results import stability

        source = ROOT / "evidence/m5/default.json"
        trial = json.loads(source.read_text())
        result = stability(source)
        self.assertEqual(result["eligible"], 2)
        self.assertGreater(result["max_gap_fraction"], 0)
        groups = [p for p in result["pairs"] if p["eligible"]]
        self.assertEqual(len(groups), 2)
        index = 2 * groups[0]["pair"]
        a, b = [r for r in trial["observations"] if r["stage"] == "aa"][
            index : index + 2
        ]
        expected = (
            max(a["decode_s"], b["decode_s"]) / min(a["decode_s"], b["decode_s"]) - 1
        )
        self.assertAlmostEqual(groups[0]["gap_fraction"], expected)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "public.json"
            a["decode_s"], b["decode_s"] = b["decode_s"], a["decode_s"]
            path.write_text(json.dumps(trial))
            self.assertEqual(stability(path), result)
            b["ids_hash"] = "changed"
            path.write_text(json.dumps(trial))
            with self.assertRaisesRegex(ValueError, "unmatched"):
                stability(path)
            b["ids_hash"] = a["ids_hash"]
            b.update(issues=["pageouts"], valid=False)
            path.write_text(json.dumps(trial))
            result = stability(path)
            self.assertEqual(result["eligible"], 1)
            self.assertIsNone(result["pairs"][index // 2]["gap_fraction"])
            b["prompt_hash"] = "different"
            path.write_text(json.dumps(trial))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                stability(path)

    def test_resident_ac_serial(self):
        import json
        from inkbench import ROOT
        from inkbench.results import rate, stability

        base = ROOT / "evidence/m5"
        path = base / "ac-serial.json"
        result = stability(path)
        self.assertEqual(result["scheduled"], 9)
        self.assertEqual(
            result["clean_pairs_by_prompt"],
            {"code-0": 3, "reasoning-0": 2, "prose-0": 2},
        )
        self.assertEqual(round(100 * result["median_gap_fraction"], 2), 0.35)
        self.assertEqual(round(100 * result["max_gap_fraction"], 2), 0.64)
        panel = json.loads(path.read_text())
        self.assertEqual(panel["setup"]["drafter"], "none")
        ref = json.loads((base / "traffic.json").read_text())["passes"][0]
        rows = [r for r in panel["observations"] if r["stage"] == "repeat"]
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertTrue(r["valid"])
            self.assertEqual(r["issues"], [])
            self.assertEqual(r["ids_hash"], ref["ids_hash"])
            self.assertEqual(r["prompt_hash"], ref["prompt_hash"])
            self.assertEqual(r["decode_tokens"], 255)
        self.assertEqual(round(rate(rows), 2), 20.88)
