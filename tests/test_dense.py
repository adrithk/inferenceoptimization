import json
import os
import statistics
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkbench import ROOT, dense, dense_probe, invariant


class DenseTests(unittest.TestCase):
    def test_geometry_and_fallback(self):
        for width in range(3, 33):
            tile = dense.tile_size(width)
            self.assertEqual(tile, 4 if width <= 4 else 8)
        for width in (1, 2, 33):
            with self.assertRaises(ValueError):
                dense.tile_size(width)
        with self.assertRaises(ValueError):
            dense.vector(6, 2048, 8, 4, 16, 1)
        with self.assertRaises(ValueError):
            dense.vector(6, 2304, 8, 4, 8, 2)
        for differs in (
            {},
            {"total_out": 200058},
            {"_matrix_luts": True},
            {"_use_evolved": False},
            {"n": 256},
        ):
            stage = SimpleNamespace(
                **dict(
                    dict(_use_evolved=True, _matrix_luts=False, total_out=2304, n=3072),
                    **differs,
                )
            )
            self.assertEqual(dense.eligible(stage), not differs)
            width = 8 if differs else 2
            with patch("inkbench.dense.dense_rows") as fallback:
                dense.project(stage, None, width)
                fallback.assert_called_once_with(stage, None, width)

    def test_measured_cases(self):
        run = json.loads((ROOT / "evidence/m5/dense-tile.json").read_text())
        self.assertTrue(run["diagnostic"])
        self.assertEqual(run["widths"], list(range(3, 33)))
        self.assertEqual(len(run["cases"]), 26)
        all_stages = run["cases"] + run["skipped"]
        self.assertEqual(len(all_stages), 48)
        self.assertEqual(
            {(c["layer"], c["kind"]) for c in all_stages},
            {(i, kind) for i in range(24) for kind in ("qkv", "out")},
        )
        for c in run["cases"]:
            self.assertTrue(c["equal"])
            outputs = 8576 if c["kind"] == "qkv" else 2304
            self.assertEqual(c["elements"], outputs * sum(dense_probe.WIDTHS))
            self.assertEqual(set(map(int, c["timings"])), set(dense_probe.TIMED))
            for row in c["timings"].values():
                for name in ("pairs", "tile"):
                    values = row["samples_us"][name]
                    self.assertEqual(len(values), run["reps"])
                    self.assertGreater(min(values), 0)
                    self.assertAlmostEqual(
                        row["median_us"][name], statistics.median(values)
                    )
        self.assertEqual(run["summary"], dense_probe.summarize(run["cases"]))

    @unittest.skipUnless(os.getenv("INK_METAL_TEST") == "1", "requires Metal")
    def test_metal_multi_matrix_and_tail(self):
        import mlx.core as mx
        from runtime_mlx.inkling import fast_kernels as fk

        rng = np.random.default_rng(44)
        for n in (2304, 3072):
            items = [
                dict(
                    fmt="lm8",
                    m=m,
                    codes=rng.integers(256, size=(m, n), dtype=np.uint8),
                    levels=rng.normal(size=256).astype(np.float16),
                    scales=rng.normal(size=m).astype(np.float16),
                )
                for m in (7, 5)
            ]
            stage = fk.DenseStage(items, n, fk.build_fast_luts({}))
            self.assertTrue(dense.eligible(stage))
            x = mx.array(rng.normal(size=(2, 32, n)).astype(np.float16))
            expected = mx.concatenate(
                [
                    invariant.dense_rows(stage, mx.contiguous(x[:, i : i + 1]), 1)
                    for i in range(32)
                ]
            )
            self.assertTrue(mx.all(mx.isfinite(expected)).item())
            for w in dense_probe.WIDTHS:
                actual = dense.project(stage, mx.contiguous(x[:, :w]), w)
                self.assertTrue(invariant.same_bits(mx, expected[:w], actual), (n, w))
