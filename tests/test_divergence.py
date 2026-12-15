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
