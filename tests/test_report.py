import unittest

from inkbench import ROOT
from inkbench.demo import model_results, report


class OfflineReport(unittest.TestCase):
    def test_asset_matches_published_data(self):
        page = report()
        self.assertEqual(page, (ROOT / "evidence/index.html").read_text())
        for key in ("rounds", "parity", "verifier", "scheduler", "gpu", "kernels"):
            self.assertIn(f'data-page="{key}"', page)
        for private in ("/Users/", '"ids":', '"prompt":', '"before":{'):
            self.assertNotIn(private, page)
        self.assertNotIn("/*RESULTS*/null", page)

    def test_verifier_samples_and_medians(self):
        import statistics

        data = model_results()["verifier"]
        self.assertEqual((data["streams"], data["rows"]), (6, 1530))
        panels = data["panels"]
        self.assertEqual(
            {k: sum(map(len, v.values())) for k, v in panels.items()},
            {"dense": 130, "gates": 20, "attention": 19},
        )
        for family, options in panels.items():
            for measurements in options.values():
                self.assertEqual(
                    len(set(r["group"] for r in measurements)), len(measurements)
                )
                for m in measurements:
                    self.assertEqual(len(m["pairs"]), 9 if family == "dense" else 11)
                    self.assertEqual(
                        m["median"],
                        [statistics.median(v) for v in zip(*m["pairs"], strict=True)],
                    )
        for family, name, group, ratio in (
            ("dense", "Layer 6 · QKV", 4, 1.47),
            ("attention", "8 positions · tree", 4096, 2.9),
            ("gates", "Layer 10 · MLP gate", 4, 2.37),
        ):
            row = next(r for r in panels[family][name] if r["group"] == group)
            a, b = row["median"]
            self.assertEqual(round(a / b, 2), ratio)

    def test_scheduler_uses_all_prefixes_and_reproduces_costs(self):
        data = model_results()["scheduler"]
        self.assertEqual(set(data), {"code-0", "reasoning-0", "prose-0"})
        for prompt in data.values():
            rows = prompt["steps"]
            self.assertEqual(len(rows), 127)
            for i, point in enumerate(rows):
                self.assertEqual(len(point["choices"]), min(8, 127 - i))
                for key in prompt["policies"]:
                    self.assertIn(point[key], range(1, len(point["choices"]) + 1))
            self.assertEqual(prompt["policies"]["upstream"]["relative"], 1)
            self.assertGreater(prompt["policies"]["oracle"]["relative"], 1)

    def test_plot_filters_align_with_scoring_population(self):
        data = model_results()
        for mode, report_data in data["scores"].items():
            points = report_data["points"]
            self.assertEqual(
                sum(map(len, points.values())), report_data["overall"]["scored"]
            )
            for key, group in points.items():
                self.assertEqual(len(group), report_data["by_prompt"][key]["scored"])
                self.assertTrue(all(0 < r[4] <= r[3] for r in group))
            self.assertAlmostEqual(sum(data["gpu"][mode]["operators"].values()), 100)
        self.assertEqual(data["parity"]["default"]["matrix"]["upstream"]["explain"], 24)
        self.assertEqual(
            data["parity"]["specialist"]["matrix"]["upstream"]["explain"], 186
        )

    def test_parity_and_repeatability(self):
        data = model_results()
        modes = data["sequence"]["modes"]
        self.assertEqual(modes["upstream"]["attention"]["nonprefix"], 14)
        self.assertEqual(modes["linear4"]["projections"]["equal"], 236)
        self.assertEqual(modes["upstream"]["native"]["first_difference"], 24)
        self.assertEqual(round(data["baseline"]["rate"], 2), 20.88)
        self.assertEqual(data["baseline"]["stability"]["eligible"], 7)
