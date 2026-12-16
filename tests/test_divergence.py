import unittest

import numpy as np

from inkbench.divergence import accepted_nodes, compare, locate


class DivergenceTests(unittest.TestCase):
    def test_boundaries_and_bonus(self):
        row = dict(emitted=[1, 2, 3], ids=[4, 5, 6, 7, 8, 9])
        for i, expected in [
            (1, (1, 0, 0)),
            (2, (1, 1, 0)),
            (3, (3, 0, 1)),
            (5, (3, 2, 1)),
        ]:
            self.assertEqual(locate(dict(row, first_difference=i)), expected)
        for i in (0, 6, None):
            with self.assertRaises(ValueError):
                locate(dict(row, first_difference=i))

    def test_ancestry(self):
        self.assertEqual(
            accepted_nodes([5, 6, 7, 8], [-1, 0, 0, 2], [5, 7, 8]), [0, 2, 3]
        )
        for draft, parents, path in (
            ([1, 2], [-1, 0], [3]),
            ([1, 2], [-1, 1], [1]),
            ([1, 2, 2], [-1, 0, 0], [1, 2]),
            ([1, 2, 3], [-1, 0, 1], [1, 3]),
        ):
            with self.assertRaises(ValueError):
                accepted_nodes(draft, parents, path)

    def test_expert_set_ignores_order(self):
        base = dict(hidden=np.zeros((3, 2)), routes=np.array([[1, 2], [1, 2]]))
        variant = dict(
            hidden=np.array([[0, 0], [3, 3], [0, 0]]),
            routes=np.array([[2, 1], [1, 3]]),
            logits=np.array([5.0, 2.0, 3.0]),
            single_head=np.array([1.0, 2.0, 3.0]),
            predictions=[7, 6],
        )
        data = compare(variant, base, np.array([6, 4, 5]), None, 5, 6, [7])
        self.assertEqual(data["winner"], "speculative")
        self.assertTrue(data["earlier_decisions_match"])
        self.assertEqual(data["single_head_winner"], "serial")
        self.assertEqual(data["first_changed_tap"], 1)
        self.assertEqual(data["changed_expert_visits"], [1])
        self.assertAlmostEqual(data["serial_minus_speculative"], -2.0)

    def test_replay_matches_routing_artifact(self):
        import json
        from inkbench import ROOT

        base = ROOT / "evidence/m5"
        routes = json.loads((base / "traffic.json").read_text())["passes"]
        probes = json.loads((base / "divergence.json").read_text())["passes"]
        candidates = {r["mode"]: r for r in routes if r["first_difference"] is not None}
        self.assertEqual(set(candidates), {p["mode"] for p in probes})
        for probe in probes:
            source = candidates[probe["mode"]]
            self.assertEqual(source["ids_hash"], probe["output_hash"])
            self.assertEqual(routes[0]["ids_hash"], probe["reference_hash"])
            self.assertEqual(source["first_difference"], probe["first_difference"])
            cells = probe["cells"]
            self.assertEqual(cells["serial_step"]["winner"], "serial")
            self.assertEqual(cells["speculative_block"]["winner"], "speculative")
            for cell in cells.values():
                self.assertTrue(cell["earlier_decisions_match"])
                self.assertEqual(len(cell["hidden_rms_difference"]), 49)
                self.assertEqual(
                    cell["winner"] == "serial", cell["serial_minus_speculative"] > 0
                )


class CacheTests(unittest.TestCase):
    def snapshot(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            seq_len=2,
            kv_len=[2],
            kv_start=[0],
            l18_state=None,
            kv_f16=[np.zeros((2, 1, 4, 8))],
            conv_states=[[np.zeros((1, 3, 8)) for _ in range(4)]],
        )

    def test_cache_ignores_unused_capacity_and_separates_state(self):
        from inkbench.cache_probe import cache_delta, hybrid

        a, b = self.snapshot(), self.snapshot()
        b.kv_f16[0][:, :, 2:, :] = np.nan
        b.conv_states[0][1][0, 0, 3] = 1
        summary = cache_delta(a, b)
        self.assertEqual(summary["kv"]["changed"], 0)
        self.assertEqual(summary["conv"]["changed"], 1)
        b.kv_f16[0][1, 0, 1, 5] = 0.5
        summary = cache_delta(a, hybrid(b, a))
        self.assertEqual(summary["kv"]["changed"], 1)
        self.assertEqual(summary["conv"]["changed"], 0)
        self.assertEqual(cache_delta(a, b)["conv"]["changed"], 1)

    def test_different_layouts_fail(self):
        from inkbench.cache_probe import cache_delta

        a, b = self.snapshot(), self.snapshot()
        b.kv_len[0] = 1
        with self.assertRaises(ValueError):
            cache_delta(a, b)
        with self.assertRaises(ValueError):
            cache_delta(b, b)

    def test_measured_prefill_and_trim(self):
        import json
        from inkbench import ROOT

        passes = json.loads((ROOT / "evidence/m5/divergence.json").read_text())[
            "passes"
        ]
        for record in passes:
            origin = record["origin"]
            for name in ("kv", "conv"):
                self.assertEqual(origin["prefill"][name]["changed"], 0)
                self.assertGreater(origin["after_full_acceptance"][name]["changed"], 0)
                self.assertEqual(origin["rollback"][name]["changed"], 0)
            self.assertTrue(
                all(
                    c["earlier_decisions_match"] for c in record["mixed_block"].values()
                )
            )
            self.assertEqual(origin["anchor_first_layer"]["embedding"]["changed"], 0)
            self.assertGreater(origin["anchor_first_layer"]["out"]["changed"], 0)


class ProjectionTests(unittest.TestCase):
    def test_accepted_block_controls(self):
        import json
        from inkbench import ROOT
        from inkbench.projection_probe import variants

        base = ROOT / "evidence/m5"
        captured = json.loads((base / "divergence.json").read_text())["passes"]
        evidence = json.loads((base / "projections.json").read_text())
        origin = {p["mode"]: p["origin"] for p in captured}
        self.assertEqual(set(origin), {p["mode"] for p in evidence["passes"]})
        self.assertEqual(len(variants()), 8)
        for trial in evidence["passes"]:
            results = trial["variants"]
            self.assertEqual(
                set(results), {"+".join(v) or "native" for v in variants()}
            )
            self.assertEqual(trial["width"], origin[trial["mode"]]["positions"])
            self.assertEqual(
                results["native"]["states"],
                origin[trial["mode"]]["after_full_acceptance"],
            )
            for control in variants():
                item = results["+".join(control) or "native"]
                self.assertEqual(item["visits"], {name: 48 for name in control})
                counts = item["different_values_by_tap"]
                self.assertEqual(len(counts), 49)
                self.assertEqual(item["hidden"]["changed"], sum(counts))
                self.assertEqual(
                    item["first_changed_tap"],
                    next((i for i, v in enumerate(counts) if v), None),
                )
                self.assertTrue(item["greedy_matches"])
            full = results["qkv+out+experts"]
            self.assertGreater(full["raw_logits"]["changed"], 0)
            if trial["width"] == 4:
                self.assertIsNone(full["first_changed_tap"])
                for name in ("kv", "conv"):
                    self.assertEqual(full["states"][name]["changed"], 0)
            else:
                self.assertEqual(full["first_changed_tap"], 19)
                self.assertGreater(full["states"]["kv"]["changed"], 0)

    def test_router_messages_and_head(self):
        import json
        from inkbench import ROOT
        from inkbench.projection_probe import router_deltas

        source = ROOT / "evidence/m5/projections.json"
        passes = json.loads(source.read_text())["passes"]
        for trial in passes:
            prefix = "qkv+out+experts"
            checks = trial["controls"]
            control = checks[prefix + "+router+messages+head"]
            self.assertEqual(
                control["visits"],
                {
                    name: 1 if name == "head" else 48
                    for name in (*prefix.split("+"), "router", "messages", "head")
                },
            )
            for d in (
                control["hidden"],
                control["raw_logits"],
                *control["states"].values(),
            ):
                self.assertEqual(d["changed"], 0)
                self.assertEqual(d["max_abs"], 0)
            for item in checks.values():
                self.assertTrue(item["greedy_matches"])
            head = checks[prefix + "+head"]
            self.assertEqual(head["states"], trial["variants"][prefix]["states"])
            self.assertEqual(
                checks[prefix + "+router"]["states"],
                checks[prefix + "+router+head"]["states"],
            )
            diffs = control["router_changed_rows"]
            self.assertFalse(any(x["expert_ids"]["changed"] for x in diffs))
            if trial["width"] == 4:
                self.assertEqual(head["raw_logits"]["changed"], 0)
            else:
                self.assertEqual(
                    checks[prefix + "+router+head"]["first_changed_tap"], 39
                )
                self.assertEqual(
                    checks[prefix + "+messages+head"]["first_changed_tap"], 19
                )
                self.assertEqual(
                    [
                        (d["visit"], d["row"], d["weights"]["changed"])
                        for d in diffs
                        if d["weights"]["changed"]
                    ],
                    [(17, 4, 8)],
                )
                self.assertEqual(control["message_changes"][-1]["visit"], 38)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            router_deltas([], 6)
