import unittest

import numpy as np

from inkbench.stream_probe import accepted_rows, fingerprint


class StreamProbeTests(unittest.TestCase):
    def test_shapes_and_branch_recovery(self):
        self.assertEqual(accepted_rows(1, 1, False, []), [0])
        self.assertEqual(accepted_rows(6, 2, False, []), [0, 1])
        self.assertEqual(accepted_rows(6, 3, True, [([0, 2, 5], 6)]), [0, 2, 5])
        for bad in (
            [],
            [([1, 2, 3], 6)],
            [([0, 2, 2], 6)],
            [([0, 1, 2], 7)],
            [([0, 2, 6], 6)],
            [([0, 3, 2], 6)],
            [([0, 3], 6)],
        ):
            with self.assertRaises(ValueError):
                accepted_rows(6, 3, True, bad)
        for bad in (0, 7):
            with self.assertRaises(ValueError):
                accepted_rows(6, bad, False, [])

    def test_hashing_strided_logits_and_checks(self):
        base = np.array([1.0, 2.0, 0.0], dtype=np.float32)
        other = np.arange(6, dtype=np.float32)
        other[::2] = base
        self.assertEqual(fingerprint(base), fingerprint(other[::2]))
        self.assertNotEqual(fingerprint(base), fingerprint(base.astype(np.float16)))
        other[-2] = -0.0
        self.assertNotEqual(fingerprint(base), fingerprint(other[::2]))
        for bad in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                fingerprint(bad)

    def test_attention_uses_ancestor_path_in_order(self):
        from inkbench.projection_probe import attention_paths

        self.assertEqual(attention_paths(3), [[0], [0, 1], [0, 1, 2]])
        self.assertEqual(
            attention_paths(5, [0, 1, 1, 2, 2], [1, 3, 5, 11, 21]),
            [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 4]],
        )
        for depths, masks in (
            (None, [1]),
            ([0], None),
            ([0, 1, 2], [1, 3, 5]),
            ([0, 1, 1], [1, 3, 3]),
            ([0, 1, 1], [1, 3, 13]),
            ([0, 1, 1, 2], [1, 3, 5, 12]),
            ([0, 1, 2, 2], [1, 3, 7, 13]),
        ):
            with self.assertRaises(ValueError):
                attention_paths(len(depths or masks), depths, masks)

    def test_full_reference_and_controls(self):
        from inkbench import ROOT
        from inkbench.bench import read
        from inkbench.stream_probe import FULL

        meta, *rows = read(ROOT / "evidence/m5/parity.jsonl")
        self.assertEqual(len(rows), 6)
        self.assertEqual(meta["vocabulary"] * (meta["tokens"] - 1), 51_014_790)
        for item in rows:
            controls = item["controls"]
            count = item["rounds"] - item["widths"].get("1", 0)
            self.assertEqual(sum(item["widths"].values()), item["rounds"])
            self.assertEqual(
                item["calls"],
                {name: count * (1 if name == "head" else 48) for name in controls},
            )
            if "attention" in controls:
                self.assertEqual(controls, [*FULL, "attention"])
                self.assertEqual(item["ids_hash"], meta["reference_hash"])
                self.assertEqual(item["scores_hash"], meta["scores_hash"])
                self.assertIsNone(item["first_difference"])
                self.assertIsNone(item["first_unequal_row"])
                self.assertEqual(item["score_rows_compared"], 255)
                self.assertEqual(item["unequal_rows"], 0)
                self.assertGreater(item["fewer_commits_than_positions"], 0)
                if item["mode"] == "upstream":
                    self.assertEqual(item["trees"], 26)
                    self.assertEqual(item["nonprefix_paths"], 14)
            else:
                start = item["first_unequal_row"]
                self.assertEqual(
                    start + item["unequal_rows"] - 1, item["score_rows_compared"]
                )
