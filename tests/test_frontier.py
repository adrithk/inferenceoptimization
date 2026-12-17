import random
import unittest

import numpy as np

from inkbench import LOCAL
from inkbench.forest import Forest, path_for
from inkbench.frontier import CAP, Mixed, alternatives, counts
from inkbench.round_cost import expert_counts


class ForestTests(unittest.TestCase):
    # Breadth-first rank differs from probability rank at the second root child.
    def setUp(self):
        self.args = (
            9,
            [10, 20, 11, 12, 21, 22, 23],
            [0, 0, 1, 3, 2, 5, 6],
            [0.8, 0.52, 0.6, 0.58, 0.48, 0.42, 0.33],
        )
        self.f = Forest(*self.args)
        self.routes = np.tile(np.arange(8, dtype=np.uint32), (48, CAP, 1))

    def test_nonprefix_and_ancestor_order(self):
        self.assertEqual(self.f.select(4), ([9, 10, 11, 12], None, [0, 1, 3, 4]))
        self.assertEqual(
            self.f.select(5), ([9, 10, 20, 11, 12], (-1, 0, 0, 1, 3), [0, 1, 2, 3, 4])
        )
        self.assertEqual(
            path_for(*self.f.select(5)[:2], [20, 11, 21, 12, 13]), ([0, 2], [20, 21])
        )
        self.assertEqual(
            path_for([9, 10, 11], None, [10, 11, 12]), ([0, 1, 2], [10, 11, 12])
        )
        self.assertEqual(path_for([9, 10, 11], None, [90, 11, 12]), ([0], [90]))
        for par, p in [([1], [0.4]), ([0, 1], [0.4, 0.5]), ([0], [float("nan")])]:
            with self.assertRaises(ValueError):
                Forest(0, list(range(len(par))), par, p)
        for width in (0, 9):
            with self.assertRaises(ValueError):
                self.f.select(width)

    def test_projected_choices_verify_and_join_by_subtree(self):
        ids, par, _ = self.f.select(5)
        out, tree, order = self.f.select(8)
        pred = {9: 20, 10: 11, 20: 21, 11: 12, 12: 13, 21: 22, 22: 23, 23: 24}
        predictions = [pred[t] for t in out]
        self.assertEqual(path_for(out, tree, predictions)[1], [20, 21, 22, 23, 24])
        proposals = [(0, (ids, par, 2, 50, 5)), (1, ([99, *ids[1:]], par, 2, 60, 4))]
        args = self.f, predictions, self.routes, [20, 21, 22, 23, 24, 25, 26, 27]
        opts = alternatives(*args, proposals, (ids, par))
        self.assertEqual([o["advance"] for o in opts], [1, 1, 1, 1, 2, 3, 4, 5])
        self.assertEqual([o["units"] for o in opts], [384] * 4 + [768] * 4)
        self.assertEqual(opts[4]["unmatched"], 1)
        self.assertEqual(opts[4]["samples"], [[0, 50, 5]])
        self.assertTrue(opts[4]["upstream"])
        with self.assertRaisesRegex(RuntimeError, "acceptance"):
            alternatives(*args, [(0, (ids, par, 1, 50, 5))], (ids, par))
        with self.assertRaisesRegex(RuntimeError, "serial"):
            alternatives(self.f, predictions, self.routes, [0], [], ([9], None))
        end = alternatives(self.f, predictions, self.routes, [20], [], ([9], None))
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]["advance"], 1)

    def test_count_preserves_layer_visits(self):
        rng = np.random.default_rng(22)
        routes = np.stack(
            [rng.choice(128, 8, replace=False) for _ in range(48 * 8)]
        ).reshape(48, 8, 8)
        for sel in ([0], [0, 3, 2, 7], list(range(8))):
            rows = routes[:, sel, :].reshape(48, -1).tolist()
            self.assertEqual(counts(routes, sel), expert_counts(rows))
        routes[0, 0, 0] = 128
        with self.assertRaises(ValueError):
            counts(routes, [0])

    def test_random_schedule_and_end_cap(self):
        a, b = Mixed(4), Mixed(4)
        for _ in range(3):
            lengths = []
            for _ in range(CAP):
                r = a.select(None, *self.args, max_T=CAP)
                self.assertEqual(r, b.select(None, *self.args, max_T=CAP))
                lengths.append(len(r[0]))
            self.assertEqual(sorted(lengths), list(range(1, CAP + 1)))
        self.assertEqual(a.select(None, *self.args, max_T=1), ([9], None))

    @unittest.skipUnless(
        (LOCAL / "upstream/runtime_mlx/inkling_codec.py").exists(),
        "requires pinned codec",
    )
    def test_same_order_as_upstream_with_ties(self):
        from runtime_mlx.inkling_codec import select_optimal_eagle2_subtree

        rng = random.Random(902)
        for _ in range(20):
            p = [1.0]
            parents = []
            for i in range(1, 20):
                parent = rng.randrange(i)
                parents.append(parent)
                p.append(p[parent] * rng.choice((1.0, 0.5, 0.25)))
            args = 5, list(range(1, 20)), parents, p[1:]
            f = Forest(*args)
            for w in range(1, 9):
                # Equal latency and positive masses force every requested cap.
                ref = select_optimal_eagle2_subtree(
                    *args,
                    verify_ms=dict.fromkeys(range(1, 9), 10),
                    tree_ovh_ms=0,
                    max_T=w,
                )
                self.assertEqual(f.select(w)[:2], ref)


class ReplayTests(unittest.TestCase):
    def test_knowing_lengths_and_knowing_costs_are_different(self):
        from inkbench.frontier_analysis import replay

        def opt(w, accepted, predicted):
            return dict(width=w, advance=accepted, expected=predicted, upstream=w == 1)

        grid = [
            [opt(1, 1, 1), opt(2, 1, 1.9), opt(3, 3, 2.1)],
            [opt(1, 1, 1), opt(2, 2, 1.5)],
            [opt(1, 1, 1)],
        ]
        prices = [1, 1.1, 1.6, 1, 1.5, 1]
        r = replay(grid, prices, "test", {"other": [1, 2, 1.6, 1, 1.5, 1]})
        self.assertAlmostEqual(r["ratio_vs_serial"]["upstream"], 1.0)
        self.assertEqual(r["widths"], {"3": 1})
        self.assertAlmostEqual(r["ratio_vs_serial"]["oracle"], 3 / 1.6)
        self.assertAlmostEqual(r["ratio_vs_serial"]["confidence"], 3 / 3.1)
        self.assertAlmostEqual(r["ratio_vs_serial"]["other"], 3 / 1.6)
        self.assertEqual(r["fastest_reference"], "fixed3")
        self.assertEqual(r["oracle_vs_reference"], 1.0)
        with self.assertRaises(ValueError):
            replay(grid, prices[:-1], "test")

    def test_log_integrity_and_preverification_features(self):
        from inkbench import ROOT
        from inkbench.bench import read
        from inkbench.frontier_analysis import design, validate

        rows = list(read(ROOT / "evidence/m5/frontier.jsonl"))
        data = validate(rows)
        o = data["code-0"]["grid"][0][-1]
        hidden = dict(o, advance=0, distinct=-1, units=-1, samples=[], upstream=False)
        for m in ("shape", "cheap"):
            np.testing.assert_array_equal(design([o], m), design([hidden], m))
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        old = rows[3]["ids_hash"]
        rows[3]["ids_hash"] = "changed"
        with self.assertRaises(ValueError):
            validate(rows)
        rows[3]["ids_hash"] = old
        o["advance"] = 9
        with self.assertRaises(ValueError):
            validate(rows)

    def test_published_replay(self):
        import json
        from inkbench import ROOT
        from inkbench.frontier_analysis import report

        base = ROOT / "evidence/m5/frontier.json"
        old = json.loads(base.read_text())
        new = report(base.with_suffix(".jsonl"))
        self.assertEqual(new["aligned"] + new["unmatched"], 318)
        self.assertEqual(new["aligned"], 306)
        self.assertEqual(new["flagged"], new["timed_streams"])
        self.assertEqual(sum(p["actions"] for p in new["prompts"].values()), 2964)
        for m, p in new["price_models"].items():
            self.assertAlmostEqual(p["mae_ms"], old["price_models"][m]["mae_ms"])
            self.assertGreaterEqual(p["oracle_vs_reference"], 1)
            for name, value in p["ratio_vs_serial"].items():
                self.assertAlmostEqual(
                    value, old["price_models"][m]["ratio_vs_serial"][name]
                )
                self.assertLessEqual(value, p["ratio_vs_serial"]["oracle"] + 1e-8)
