"""Integration tests using the pinned upstream loop and the real Metal backend.
Run with INK_METAL_TEST=1. No multi-GB weights required for the state-machine fixture."""

import os
import unittest
from types import SimpleNamespace


@unittest.skipUnless(os.getenv("INK_METAL_TEST") == "1", "requires a Metal session")
class MetalLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        from inkbench import policy

        cls.mx = mx
        cls.stream = staticmethod(policy.patched())

    def run_fixture(self, proposal, expected, limit=12, eos=(), skip=False):
        from inkbench.policy import Control

        mx = self.mx

        class Cache:
            seq_len = 0

            def begin_spec_verify(self):
                self.old = self.seq_len

            def commit_tree_verify(self, path, n):
                self.commit_spec_verify(len(path), n)

            def commit_spec_verify(self, k, n):
                assert self.seq_len == self.old + n
                self.seq_len = self.old + k

        class Target:
            embed = None
            lm_head = SimpleNamespace(
                nb=5, get_draft_head_batched_topk_probs=lambda **kw: None
            )

            def make_cache(self):
                return Cache()

            def forward_argmax(self, ids, cache, **kw):
                if isinstance(ids, list):
                    ids = mx.array(ids)
                cache.seq_len += ids.size
                return (ids + 1).reshape(1, -1), cache, ids

            forward_all_argmax = forward_argmax

        class Draft:
            target_layer_ids = (5, 23, 41, 48)
            block_size = 8

            def reset(self):
                self.taps = []

            def push_context(self, taps, start_pos):
                assert len(self.taps) == start_pos
                self.taps += taps.tolist()
                self.f_rnn = mx.array([start_pos])

            def propose_eagle2_forest_gpu(self, *a, **k):
                return mx.array([500]), mx.array([0]), mx.array([0.95])

        d = Draft()
        ctl = Control(trace=[], synthetic=proposal, skip=skip)
        ids = [
            t
            for chunk in self.stream(
                Target(),
                d,
                [0],
                max_tokens=limit,
                eos=set(eos),
                th_state=None,
                control=ctl,
                enable_wide_copy=False,
            )
            for t in chunk
        ]
        self.assertEqual(ids, list(range(1, 1 + min(limit, min(eos, default=limit)))))
        self.assertEqual(d.taps, list(range(len(ids))))
        if expected is not None:
            self.assertEqual(ctl.trace[0]["accepted"], expected)
        if skip:
            self.assertTrue(any(r["skip"] for r in ctl.trace))

    def test_noncontiguous_branch(self):
        self.run_fixture(([1, 500, 2, 3, 4], (-1, 0, 0, 2, 3)), 3)

    def test_midblock_eos(self):
        self.run_fixture(([1, 2, 3, 4], None), 3, eos=(3,))

    def test_linear(self):
        for j in range(5):
            draft = [1, 2, 3, 4, 5]
            if j < 4:
                draft[1 + j] = 500
            self.run_fixture((draft, None), j)

    def test_skip_recovery(self):
        self.run_fixture(None, 0, skip=True)

    def test_single_token(self):
        self.run_fixture(None, None, limit=1)
