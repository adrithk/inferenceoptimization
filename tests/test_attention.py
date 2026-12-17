import json
import os
import statistics
import unittest

from inkbench import ROOT
from inkbench.attention import ancestry, partitions
from inkbench.attention_probe import CASES, layout


class AttentionTests(unittest.TestCase):
    def test_ancestor_offsets(self):
        self.assertIsNone(ancestry(layout(4, "chain")))
        self.assertEqual(
            ancestry(layout(4, "tree")),
            [
                0,
                0,
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                0,
                1,
                0,
                2,
                0,
                0,
                2,
                0,
                1,
                3,
                0,
            ],
        )
        with self.assertRaises(ValueError):
            ancestry((None, None, [0, 2, 1]))
        for width in (3, 5, 8, 16, 32):
            paths = layout(width, "tree")
            index = ancestry(paths)
            for i, path in enumerate(paths):
                offset = i * (width + 1)
                self.assertEqual(
                    index[offset + 1 : offset + 2 + index[offset]],
                    path or list(range(i + 1)),
                )

    def test_serial_split_boundaries(self):
        for cutoff, below, above in (
            (256, 0, 4),
            (2048, 4, 8),
            (8192, 8, 16),
            (32768, 16, 32),
            (131072, 32, 64),
        ):
            self.assertEqual(partitions(cutoff - 1, False), below)
            self.assertEqual(partitions(cutoff, False), above)
            self.assertEqual(partitions(cutoff, True), 4)
        self.assertEqual(partitions(255, True), 0)

    def test_measurement_coverage(self):
        run = json.loads((ROOT / "evidence/m5/attention-grid.json").read_text())
        self.assertTrue(run["diagnostic"])
        self.assertEqual(len(run["cases"]), len(CASES))
        for c, expected in zip(run["cases"], CASES, strict=True):
            self.assertEqual(
                tuple(c[k] for k in ("history", "start", "sliding", "width", "shape")),
                expected,
            )
            self.assertTrue(c["equal"])
            self.assertEqual(c["elements"], expected[3] * 3072)
            n, start, slide, w, shape = expected
            fall = partitions(n + 1, slide) != partitions(n + w, slide)
            self.assertEqual(c["fallback"], fall)
            copies = 0 if fall else sum(p is not None for p in layout(w, shape))
            self.assertEqual(c["prefix_copy_bytes_avoided"], 4096 * n * copies)
            if fall:
                self.assertNotIn("samples_us", c)
            else:
                for arm in ("grid", "rows"):
                    times = c["samples_us"][arm]
                    self.assertEqual(len(times), run["reps"])
                    self.assertEqual(statistics.median(times), c["median_us"][arm])

    def test_integrated_attention_preserves_paths_and_scores(self):
        from inkbench.bench import read

        root = ROOT / "evidence/m5"
        old = list(read(root / "parity-engine.jsonl"))
        new = list(read(root / "parity-grid.jsonl"))
        revision = json.loads((root / "attention-grid.json").read_text())[
            "verifier_revision"
        ]
        self.assertEqual(old[0], new[0])
        for a, b in zip(old[1:], new[1:], strict=True):
            for key in (
                "prompt_id",
                "prompt_hash",
                "mode",
                "reference_hash",
                "ordinary_ids_hash",
                "ids_hash",
                "scores_hash",
                "score_rows_compared",
                "rounds",
                "trees",
                "nonprefix_paths",
                "widths",
            ):
                self.assertEqual(a.get(key), b.get(key))
            if b["kind"] == "stream":
                self.assertEqual(b["verifier_revision"], revision)
                self.assertEqual(b["unequal_rows"], 0)

    @unittest.skipUnless(os.getenv("INK_METAL_TEST") == "1", "requires Metal")
    def test_metal_serial_equivalence(self):
        from inkbench.attention_probe import measure

        cases = measure(reps=0)["cases"]
        self.assertEqual(len(cases), len(CASES))
        self.assertTrue(all(c["equal"] for c in cases))
