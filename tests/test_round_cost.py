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

    def test_transfer_uses_frozen_shapes(self):
        from inkbench.transfer import score

        train = [
            {
                "kind": "linear",
                "positions": 4,
                "context": i,
                "unique": 5,
                "units": 5,
                "expert_bytes": 100,
                "ms": 10 + i,
            }
            for i in range(20)
        ]
        tests = [
            dict(train[0], ms=15),
            dict(train[1], ms=17),
            dict(train[2], positions=8, ms=999),
        ]
        data = score(train, {"a": tests[:1], "b": tests[1:]})
        self.assertEqual(data["overall"]["rounds"], 3)
        self.assertEqual(data["overall"]["scored"], 2)
        self.assertAlmostEqual(data["overall"]["mae_ms"]["shape_context"], 5.5)
        with self.assertRaises(ValueError):
            score(train, {"c": tests[-1:]})

    def test_verifier_shape_mismatch_is_caught(self):
        route = {
            "mode": "linear4",
            "ids_hash": "out",
            "prompt_hash": "test",
            "context": 19,
            "max_tokens": 3,
            "emitted": [1, 2],
            "rounds": None,
            "expert_routes": [[], [[1] * 32] * 48],
            "traffic": [
                {
                    "positions": 4,
                    "commits": 2,
                    "ctx": 19,
                    "expert_bytes": {"grouped": 123},
                }
            ],
        }
        trace = {
            "mode": "linear4",
            "prompt_hash": "test",
            "context": 19,
            "max_tokens": 3,
            "split": False,
            "output_hash": "out",
            "rounds": [(2, 0.1)],
            "decode": {"wall_s": 0.11},
            "shapes": [(4, False)],
        }
        self.assertEqual(list(align(route, trace))[0]["units"], 48 * 8)
        trace["shapes"] = [(4, True)]
        with self.assertRaisesRegex(ValueError, "topology"):
            list(align(route, trace))
        trace["shapes"] = [(3, False)]
        with self.assertRaisesRegex(ValueError, "width"):
            list(align(route, trace))

    def test_transfer_artifact(self):
        from inkbench.transfer import report as transfer_report

        root = ROOT / "evidence/m5"
        actual = transfer_report(root / "transfer.jsonl")
        published = json.loads((root / "transfer.json").read_text())
        self.assertEqual(actual["sha256"], published["sha256"])
        self.assertEqual(actual["training_sha256"], published["training_sha256"])
        for mode, count in (("linear4", 159), ("upstream", 141)):
            summary = actual["modes"][mode]
            self.assertEqual(summary["overall"]["scored"], count)
            self.assertEqual(
                set(summary["by_prompt"]), {"code-0", "reasoning-0", "prose-0"}
            )
            for key, value in published["modes"][mode]["overall"]["mae_ms"].items():
                self.assertAlmostEqual(summary["overall"]["mae_ms"][key], value)
