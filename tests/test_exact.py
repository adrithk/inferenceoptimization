import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkbench.engine import Engine
from inkbench.exact import Verification, causal_paths, decoder
from inkbench.invariant import bind_operations


class ExactTests(unittest.TestCase):
    def test_padded_prompt_matches(self):
        from inkbench import ROOT
        from inkbench.bench import read

        meta, ref, *modes = read(ROOT / "evidence/m5/parity-engine-1280.jsonl")
        self.assertEqual(meta["requested_context"], ref["context"])
        self.assertEqual(ref["context"], 1280)
        self.assertEqual([r["mode"] for r in modes], ["exact-linear4", "exact-upstream"])
        for r in modes:
            self.assertEqual(r["ordinary_ids_hash"], ref["reference_hash"])
            self.assertEqual(r["ids_hash"], ref["reference_hash"])
            self.assertEqual(r["scores_hash"], ref["scores_hash"])
            self.assertEqual(r["score_rows_compared"], 63)
            self.assertEqual(r["unequal_rows"], 0)
            self.assertTrue(r["issues"])

    def test_engine_matches_independent_serial_runs(self):
        from inkbench import ROOT
        from inkbench.bench import read

        root = ROOT / "evidence/m5"
        old = {
            r["prompt_id"]: r
            for r in read(root / "parity-dev-rotated.jsonl")
            if r.get("kind") == "reference"
        }
        meta, *rows = read(root / "parity-engine.jsonl")
        self.assertEqual(meta["modes"], ["exact-linear4", "exact-upstream"])
        self.assertEqual(len(old), 3)
        self.assertEqual(len(rows), 9)
        for pid, prior in old.items():
            ref, linear, tree = [r for r in rows if r["prompt_id"] == pid]
            for k in ("reference_hash", "scores_hash", "prompt_hash", "context"):
                self.assertEqual(prior[k], ref[k])
            for r, mode in zip((linear, tree), meta["modes"], strict=True):
                self.assertEqual(r["mode"], mode)
                self.assertEqual(r["controls"], [])
                self.assertEqual(r["calls"], {})
                self.assertEqual(r["ordinary_ids_hash"], ref["reference_hash"])
                self.assertEqual(r["ids_hash"], ref["reference_hash"])
                self.assertEqual(r["scores_hash"], ref["scores_hash"])
                self.assertEqual(r["tokens"], 256)
                self.assertEqual(r["score_rows_compared"], 255)
                self.assertEqual(r["unequal_rows"], 0)
                self.assertIsNone(r["first_difference"])
                self.assertTrue(r["diagnostic"])
            self.assertGreater(tree["nonprefix_paths"], 0)

    def test_local_bindings_preserve_global_and_defaults(self):
        offset = 4

        def original(x=0, *, dt=1):
            return np.add(x, dt) + offset

        private = bind_operations(original, np=SimpleNamespace(add=lambda x, y: x - y))
        self.assertEqual(private(), 3)
        self.assertEqual(original(), 5)
        with self.assertRaises(RuntimeError):
            bind_operations(original, unrelated=0)

    def test_target_shares_one_private_verifier(self):
        e = object.__new__(Engine)
        e.rt = SimpleNamespace(model=object(), drafter=object())
        e.mx = object()
        self.assertEqual(decoder("exact-linear4"), "linear4")
        self.assertEqual(decoder("upstream"), "upstream")
        with patch("inkbench.exact.build", return_value=object()) as factory:
            self.assertIs(e.target("serial"), e.rt.model)
            for mode in ("exact-serial", "exact-unknown", "exact-linear9"):
                with self.assertRaises(ValueError):
                    e.target(mode)
            self.assertIs(e.target("exact-upstream"), e.target("exact-linear4"))
            factory.assert_called_once_with(e.rt.model, e.mx)
            self.assertIs(e.target("upstream"), e.rt.model)
            e.rt.drafter = None
            with self.assertRaises(ValueError):
                e.target("exact-upstream")

    def test_paths(self):
        self.assertEqual(causal_paths(4, None), (None,) * 4)
        tree = dict(parents=(-1, 0, 0, 2), paths=[[0], [0, 1], [0, 2], [0, 2, 3]])
        self.assertEqual(causal_paths(4, tree), (None, None, [0, 2], [0, 2, 3]))
        for width, spec in (
            (1, None),
            (33, None),
            (4, dict(tree, parents=(-1, 0, 2, 2))),
            (4, dict(tree, paths=[])),
            (3, tree),
        ):
            with self.assertRaises(ValueError):
                causal_paths(width, spec)

    def test_sliding_cache_tree(self):
        # A nonzero physical start must not enter the indices used for gathering.
        v = object.__new__(Verification)
        v.mx = np
        v.paths = (None, None, [0, 2], [0, 2, 3])
        seen = []

        def attend(q, kv, rel, proj, x, sinks, width, count, start, pos, cap, sliding):
            self.assertEqual(cap, kv.shape[2])
            self.assertEqual(width, 1)
            self.assertTrue(sliding)
            seen.append((start, pos, kv[0, 0, 1024:count, 0].tolist()))
            return q

        v.attention = attend
        kv = np.zeros((2, 8, 1030, 128), np.float16)
        kv[0, 0, 1024:1028, 0] = [11, 12, 13, 14]
        x = np.arange(8).reshape(4, 2)
        args = (x, kv, x, None, x, None, 4, 1028, 512, 1536, 1030)
        np.testing.assert_array_equal(v.attend(*args, True), x)
        self.assertEqual(
            seen,
            [
                (512, 1536, [11]),
                (512, 1537, [11, 12]),
                (512, 1537, [11, 13]),
                (512, 1538, [11, 13, 14]),
            ],
        )
        with self.assertRaises(ValueError):
            v.attend(*args, False)
        with self.assertRaises(ValueError):
            v.attend(*args, True, kv_fp8=True)

    def test_prefill_is_native_cleanup_on_exception(self):
        v = object.__new__(Verification)
        v.paths = ()
        v.native = SimpleNamespace(_forward_core_fast=lambda *a, **kw: "native")

        def verify(*args, **kw):
            self.assertEqual(v.paths, (None,) * 3)
            raise RuntimeError("intentional")

        v.block = SimpleNamespace(_forward_core_fast=verify)
        self.assertEqual(v.run([1, 2, 3], None, all_logits=False), "native")
        self.assertEqual(v.run([1], None, all_logits=True), "native")
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            v.run([1, 2, 3], None, all_logits=True)
        self.assertEqual(v.paths, ())

    def test_stage_sg8_accepts_contiguous_without_copy_and_legacy_transposed(self):
        from inkbench.exact import _stage

        seen = []
        orig = SimpleNamespace(n_mats=5, n=16)
        fake_mx = SimpleNamespace(contiguous=lambda arr: np.ascontiguousarray(arr))
        with patch("inkbench.exact.projection.project", side_effect=lambda s, x, T: seen.append((x, T)) or x):
            stage = _stage(orig, fake_mx)
            direct = np.arange(5 * 6 * 16, dtype=np.float16).reshape(5 * 6, 16)
            out = stage.matmul_rotated_sg8_f16(direct, T=6, rb=1, sg=8, ntg=160)
            self.assertIs(out, direct)
            self.assertEqual(seen[-1][1], 6)

            transposed = np.zeros((5, 16, 8), dtype=np.float16)
            transposed[:, :, :6] = direct.reshape(5, 6, 16).transpose(0, 2, 1)
            out2 = stage.matmul_rotated_sg8_f16(transposed, T=6)
            np.testing.assert_array_equal(out2.reshape(-1), direct.reshape(-1))

            with self.assertRaises(ValueError):
                stage.matmul_rotated_sg8_f16(direct, T=9)
            with self.assertRaises(ValueError):
                stage.matmul_rotated_sg8_f16(np.zeros((5, 16, 4), dtype=np.float16), T=4)

    def test_m5_decode_selection_and_shortlist(self):
        from inkbench import m5_decode

        self.assertEqual(decoder("exact-m5"), "m5")
        # Very low step-1 prob falls back to serial T=1.
        self.assertEqual(m5_decode.select_linear_length([0.1, 0.9, 0.9], 100), 1)
        # Near-certain chain selects full available length up to max_T.
        self.assertEqual(
            m5_decode.select_linear_length([0.99] * 7, 100, max_T=8), 8
        )
        # Moderate probabilities stop at the M5-Air break-even width instead of over-drafting.
        self.assertIn(
            m5_decode.select_linear_length([0.75, 0.50, 0.20, 0.10], 100), (2, 3)
        )
        self.assertEqual(m5_decode.draft_depth(0.30, 8, 8), 3)
        self.assertEqual(m5_decode.draft_depth(0.60, 8, 8), 5)
        self.assertEqual(m5_decode.draft_depth(0.85, 8, 8), 7)
        self.assertEqual(m5_decode.COPY_MAX_T, 16)
        self.assertEqual(m5_decode.SHORTLIST_LIMIT, 16384)
        sl = m5_decode.shortlist_subset(
            SimpleNamespace(shortlist_ids=np.arange(32768, dtype=np.int32)), limit=16384
        )
        self.assertEqual(sl.shape, (16384,))
        self.assertIsNone(m5_decode.shortlist_subset(SimpleNamespace(shortlist_ids=None)))
