import json
import unittest

from inkbench import ROOT
from inkbench.round_cost import align, evaluate, expert_counts, observations, report


class RoundCosts(unittest.TestCase):
    def test_separate_visits(self):
        self.assertEqual(expert_counts([[1] * 4, [1] * 4]), (2, 2))
        self.assertEqual(expert_counts([[1] * 5 + [2] * 3, [1] * 4]), (3, 4))

    def test_reject_unmatched_rounds(self):
        route = {
            "mode": "linear4",
            "ids_hash": "out",
            "prompt_hash": "test",
            "context": 20,
            "max_tokens": 4,
            "emitted": [1, 2, 1],
        }
        trace = {
            "split": False,
            "mode": "linear4",
            "output_hash": "out",
            "prompt_hash": "test",
            "context": 20,
            "max_tokens": 4,
            "rounds": [(1, 0.1), (2, 0.2)],
        }
        with self.assertRaisesRegex(ValueError, "align"):
            list(align(route, trace))

    def test_predictable_signal(self):
        rows = []
        for i in range(30):
            n = 8 if i % 3 else 12
            rows.append(
                {
                    "kind": "linear",
                    "positions": 4,
                    "committed": 1,
                    "context": 90 + i,
                    "unique": n,
                    "units": n,
                    "expert_bytes": n * 100,
                    "ms": 40 + n * 4,
                    "round": i,
                }
            )
        summary = evaluate(rows)
        self.assertEqual(summary["scored"], 30)
        self.assertGreater(summary["models"]["shape_context"]["mae_ms"], 4)
        self.assertAlmostEqual(summary["models"]["unique"]["mae_ms"], 0)
        rows[-1]["context"] += 1
        with self.assertRaisesRegex(ValueError, "consecutive"):
            evaluate(rows)

    def test_export_can_be_recomputed_from_public_data(self):
        root = ROOT / "evidence/m5"
        path = root / "rounds.csv"
        actual = report(path)
        expected = json.loads((root / "round-costs.json").read_text())
        self.assertEqual(actual["sha256"], expected["sha256"])
        self.assertEqual(len(list(observations(path))), 262)
        for mode, rec in expected["modes"].items():
            result = actual["modes"][mode]
            for k in ("rounds", "scored", "rounds_with_repeat_units"):
                self.assertEqual(result[k], rec[k])
            for feature, metrics in rec["models"].items():
                self.assertAlmostEqual(
                    result["models"][feature]["mae_ms"], metrics["mae_ms"]
                )
