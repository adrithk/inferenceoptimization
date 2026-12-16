import unittest

from inkbench import ROOT
from inkbench.demo import model_results, report


class OfflineReport(unittest.TestCase):
    def test_asset_matches_published_data(self):
        page = report()
        self.assertEqual(page, (ROOT / "evidence/index.html").read_text())
        for key in ("rounds", "parity", "gpu", "kernels"):
            self.assertIn(f'data-page="{key}"', page)
        for private in ("/Users/", '"ids":', '"prompt":', '"before":{'):
            self.assertNotIn(private, page)
        self.assertNotIn("/*RESULTS*/null", page)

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
