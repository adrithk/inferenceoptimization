import itertools
import json
import unittest

import numpy as np

from inkbench import ROOT, marginal as m


class MarginalTests(unittest.TestCase):
    def test_charge_on_uniform_prefixes_agrees_with_exhaustive_search(self):
        rng = np.random.default_rng(129)
        choices = [range(k) for k in (3, 2, 2, 1)]
        for _ in range(12):
            values = [rng.uniform(1, 4, len(row)) for row in choices]
            costs = [rng.uniform(1, 5, len(row)) for row in choices]
            optimum = max(
                sum(values[j][i] for j, i in enumerate(path))
                / sum(costs[j][i] for j, i in enumerate(path))
                for path in itertools.product(*choices)
            )
            self.assertAlmostEqual(m.time_charge(values, costs), optimum)

    def test_different_objectives(self):
        self.assertEqual(m.choose([1, 1.8], [2, 3]), 1)
        self.assertEqual(m.choose([1, 1.8], [2, 3], charge=1), 0)
        for gains, costs in (([], []), ([1], [2, 3]), ([np.nan], [1]), ([1], [0])):
            with self.assertRaises(ValueError):
                m.choose(gains, costs)
        with self.assertRaises(ValueError):
            m.choose([1], [1], np.inf)
        with self.assertRaises(ValueError):
            m.time_charge([[1]], [[1], [1]])

    def test_features_ignore_future_outcomes(self):
        row = [
            dict(expected=1, depth=0, advance=1, units=100),
            dict(expected=1.8, depth=1, advance=2, units=150),
            dict(expected=2.0, depth=1, advance=2, units=220),
        ]
        changed = [dict(o, advance=-1, units=-1, distinct=0, samples=[]) for o in row]
        coef = m.calibrate([[row]])
        for weights in (None, coef):
            np.testing.assert_array_equal(
                m.yields([row], weights), m.yields([changed], weights)
            )
        np.testing.assert_array_equal(m.labels(row), [1, 0])
        with self.assertRaises(ValueError):
            m.labels([row[0], dict(row[1], advance=3)])
        with self.assertRaises(ValueError):
            m.node_inputs([row[0], dict(row[1], expected=3)])
        with self.assertRaises(ValueError):
            m.node_inputs([row[0], dict(row[1], depth=2)])

    def test_charge_only_for_visited_prefixes(self):
        grid = [[dict(advance=1), dict(advance=2)], [dict(advance=1)]]
        prices = [[1, 1.5], [10]]
        r = m.walk(grid, [1, 0], prices)
        self.assertEqual(r["widths"], {"2": 1})
        self.assertAlmostEqual(r["vs_serial"], 2 / 1.5)
        for choices in ([2, 0], [0]):
            with self.assertRaises(ValueError):
                m.walk(grid, choices, prices)
        with self.assertRaises(ValueError):
            m.walk(grid, [0, 0], [[1, 2], [np.inf]])

    def test_replay_reproduces_original_policy_and_decision(self):
        base = ROOT / "evidence/m5"
        r = m.report(base / "frontier.jsonl")
        prior = json.loads((base / "frontier.json").read_text())
        published = json.loads((base / "marginal.json").read_text())
        self.assertEqual(r["source_revision"], published["source_revision"])
        self.assertEqual(r["nodes"], 2583)
        self.assertEqual(len(r["summary"]), 4)
        self.assertAlmostEqual(
            r["summary"]["raw_ratio"]["vs_best"],
            prior["price_models"]["units"]["ratio_vs_strongest"]["shape_policy"],
        )
        for name, score in r["brier"].items():
            self.assertAlmostEqual(score, published["brier"][name])
        for name, policy in r["summary"].items():
            self.assertFalse(policy["advance"])
            for metric in ("worst_vs_best", "vs_best", "vs_upstream"):
                self.assertAlmostEqual(
                    policy[metric], published["summary"][name][metric]
                )
