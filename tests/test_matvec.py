import hashlib
import json
import os
import statistics as st
import unittest
from unittest.mock import patch

import numpy as np

from inkbench import ROOT
from inkbench.bench import read
from inkbench.exact import matvec, message_gate
from inkbench.matvec_probe import GATES, TIMED, WIDTHS, activations, compare, reference
from inkbench.regression import SOURCE, matches, references
from inkbench.stream_probe import check_stream

DATA = ROOT / "evidence/m5"


class MatvecTests(unittest.TestCase):
    def test_broadcast_keeps_group_and_position_separate(self):
        rng = np.random.default_rng(3)
        for groups in (1, 3):
            w = rng.integers(-7, 7, size=(groups, 16, 23))
            for width in WIDTHS:
                h = rng.integers(-7, 7, size=(groups, width, 23))
                for hidden, weight in ((h[0], w[0]), (h[0], w), (h, w)):
                    expected = hidden @ weight.swapaxes(-1, -2)
                    np.testing.assert_array_equal(matvec(hidden, weight), expected)

    def test_coverage(self):
        run = json.loads((DATA / "matvec.json").read_text())
        self.assertTrue(run["diagnostic"])
        self.assertEqual(run["widths"], list(range(2, 33)))
        counts = dict(router=128, single=4608, shared=13824, split=13824)
        self.assertEqual(set(run["coverage"]), set(counts))
        for kind, check in run["coverage"].items():
            layers = range(24) if kind == "router" else range(6, 18)
            self.assertEqual(check["layers"], list(layers))
            self.assertTrue(check["equal"])
            self.assertEqual(
                check["elements"], len(layers) * sum(WIDTHS) * counts[kind]
            )
        self.assertEqual(
            {(r["kind"], r["width"]) for r in run["timings"]},
            {(k, w) for k in counts for w in TIMED},
        )
        for r in run["timings"]:
            self.assertEqual(r["layer"], 10)
            for key in ("rows", "batched"):
                samples = r["samples_us"][key]
                self.assertEqual(len(samples), run["reps"])
                self.assertGreater(min(samples), 0)
                self.assertEqual(st.median(samples), r["median_us"][key])

    @unittest.skipUnless(os.getenv("INK_METAL_TEST") == "1", "requires Metal")
    def test_matvec_bits_including_strided_weights(self):
        import mlx.core as mx

        mx.random.seed(729)
        gate = message_gate(mx)
        for kind in ("router", *GATES):
            if kind == "router":
                weights = (mx.random.normal((128, 2304)).astype(mx.float16),)
                opt = matvec
            else:
                groups = () if kind == "single" else (3,)
                # Leave the two slices strided so the tests also cover a shared backing array.
                d = mx.random.normal((*groups, 64, 4608)).astype(mx.bfloat16)
                fm = mx.random.normal((*groups, 4608, 64)).astype(mx.bfloat16)
                weights = (d[..., :2304], d[..., 2304:], fm)
                opt = gate
            for width in (2, 3, 4, 8, 13, 16, 32):
                args = (*activations(mx, kind, width), *weights)
                self.assertGreater(compare(mx, (reference(mx, kind), opt), args), 0)


class RegressionTests(unittest.TestCase):
    def test_matching_requires_scores_ids_and_count(self):
        _, prompts = references(SOURCE)
        ref = prompts[0][0]
        fields = dict(
            tokens=ref["tokens"],
            ids_hash=ref["reference_hash"],
            scores_hash=ref["scores_hash"],
        )
        n = ref["tokens"] - 1
        self.assertTrue(matches(ref, fields, n))
        self.assertFalse(matches(ref, fields, n - 1))
        for field in fields:
            self.assertFalse(matches(ref, dict(fields, **{field: None}), n))

    def test_fresh_parity_comparison_preserves_first_mismatch(self):
        row = dict(ids=[1, 2, 3, 4])
        with patch(
            "inkbench.stream_probe.observe",
            return_value=({}, row["ids"], ["a", "b", "c"]),
        ):
            result = check_stream(
                None, None, [], [1, 2, 5, 6], [], ["a", "x", "y"], row, ()
            )
            self.assertEqual(result["first_difference"], 2)
            self.assertEqual(result["score_rows_compared"], 2)
            self.assertEqual(result["unequal_rows"], 1)
            self.assertEqual(result["first_unequal_row"], 2)
            with self.assertRaises(RuntimeError):
                check_stream(None, None, [], [1], [], [], dict(ids=[1]), ())

    def test_integrated_regression(self):
        for label, measurement in (("matvec", "matvec"), ("dense", "dense-tile")):
            with self.subTest(label=label):
                self.check_integrated_regression(label, measurement)

    def check_integrated_regression(self, label, measurement):
        meta, prompts = references(SOURCE)
        run, *streams = read(DATA / f"regression-{label}.jsonl")
        self.assertEqual(
            run["reference_sha256"], hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        )
        self.assertEqual(run["device_key"], meta["setup"]["device_key"])
        probe = json.loads((DATA / f"{measurement}.json").read_text())
        self.assertEqual(run["verifier_revision"], probe["verifier_revision"])
        old = [r for r in read(SOURCE) if r.get("kind") == "stream"]
        refs = {r["prompt_id"]: r for r, _ in prompts}
        self.assertEqual(len(streams), 6)
        for row, prior in zip(streams, old, strict=True):
            self.assertTrue(row["equal"])
            self.assertTrue(matches(refs[row["prompt_id"]], row, row["score_rows"]))
            for key in (
                "mode",
                "prompt_id",
                "rounds",
                "trees",
                "widths",
                "nonprefix_paths",
            ):
                self.assertEqual(row[key], prior[key])
