import json
import unittest
from inkbench import ROOT
from inkbench.shortlist import rebase
from inkbench.pilot import report


class Tiling(unittest.TestCase):
    def test_rebase_preserves_tables_and_strides(self):
        dims = [7, 2051, 8, 40, 10, 333, 10000, 6]
        self.assertEqual(rebase(dims, 2048, 3), [7, 3, 8, 16424, 2058, 333, 0, 6])
        for pos, count in ((2048, 4), (-1, 1), (1, 0)):
            with self.assertRaises(ValueError):
                rebase(dims, pos, count)

    def test_committed_results(self):
        data = json.loads((ROOT / "evidence/shortlist.json").read_text())
        for case in data["results"].values():
            ref, tile = case["upstream"], case["tiled"]
            for key in ("hashes", "rows", "bits"):
                self.assertEqual(ref[key], tile[key])
            self.assertLess(tile["extra_mlx_bytes"], ref["extra_mlx_bytes"])

    def test_pilot_excludes_private_fields(self):
        vm = dict(pageouts=1, swapouts=2, swapins=3, swap_mb=4, at=123)
        data = report(
            dict(
                before=vm,
                after=vm,
                mode="test",
                ids=[1, 2],
                ids_hash="hash",
                peak_mb=1,
                issues=[],
            ),
            [1, 3],
        )
        self.assertEqual(data["first_difference"], 1)
        self.assertNotIn("ids", data)
        self.assertNotIn("at", data["vm_delta"])
