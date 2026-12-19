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

    def test_m5_select_proposal_linear_and_forks(self):
        from inkbench import m5_decode as md

        F3, F4 = md.F3_PARENTS, md.F4_PARENTS
        self.assertEqual((F3, F4), ((-1, 0, 0), (-1, 0, 1, 0)))
        # Without forks the choice is exactly select_linear_length across L1..L8.
        grid = (
            [0.10, 0.10, 0.10],
            [0.40, 0.30, 0.20],
            [0.65, 0.55, 0.45, 0.35],
            [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65],
            [0.99] * 7,
            [0.50],
        )
        widths = set()
        for ctx in (0, 40, 250, 700, 1500):
            for probs in grid:
                for mt in (1, 2, 3, 5, 8):
                    ref = md.select_linear_length(probs, ctx, max_T=mt)
                    got = md.select_proposal(probs, 0.4, ctx, enable_fork=False, max_T=mt)
                    self.assertEqual(got, ("serial" if ref == 1 else "linear", ref, None))
                    widths.add(ref)
        self.assertTrue({1, 2, 8} <= widths)
        # A zero runner-up probability disables forks even when enabled.
        for probs in grid:
            self.assertEqual(
                md.select_proposal(probs, 0.0, 100)[1], md.select_linear_length(probs, 100)
            )
        self.assertEqual(md.select_proposal([0.15, 0.10, 0.10], 0.10, 100), ("serial", 1, None))
        # Uncertain step 1 with weak step 2 -> F3; with strong step 2 -> DFS F4.
        self.assertEqual(md.select_proposal([0.45, 0.25, 0.20], 0.40, 100), ("tree", 3, F3))
        self.assertEqual(md.select_proposal([0.45, 0.90, 0.20], 0.40, 100), ("tree", 4, F4))
        # max_T bounds the tree width (F4 needs 4 positions, F3 needs 3).
        self.assertEqual(md.select_proposal([0.45, 0.70, 0.20], 0.40, 100, max_T=3), ("tree", 3, F3))
        self.assertEqual(md.select_proposal([0.45, 0.90, 0.20], 0.40, 100, max_T=2), ("linear", 2, None))
        # F4 needs a step-2 draft token.
        self.assertNotEqual(md.select_proposal([0.45], 0.40, 100)[0], "tree")
        # Confident chains stay linear; enable_fork=False never returns a tree.
        self.assertEqual(md.select_proposal([0.95] * 5, 0.03, 100), ("linear", 6, None))
        self.assertEqual(
            md.select_proposal([0.45, 0.25, 0.20], 0.40, 100, enable_fork=False)[0], "linear"
        )
        # q2 is clamped to 1 - q1, so a bogus runner-up cannot beat L2.
        self.assertEqual(md.select_proposal([1.0, 0.05], 0.90, 100), ("linear", 2, None))
        # A large tree overhead removes the fork.
        self.assertNotEqual(
            md.select_proposal([0.45, 0.25, 0.20], 0.40, 100, delta_tree=50.0)[0], "tree"
        )

    def test_m5_select_proposal_custom_cost_tables(self):
        from inkbench import m5_decode as md

        probs = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
        # Passing the default tables explicitly is identical to the defaults.
        for ctx in (0, 300, 900):
            self.assertEqual(
                md.select_proposal(
                    probs, 0.2, ctx,
                    linear_short=md.M5_AIR_LINEAR_SHORT, linear_long=md.M5_AIR_LINEAR_LONG,
                ),
                md.select_proposal(probs, 0.2, ctx),
            )
        # Flat verify cost makes every extra position free -> deepest block.
        flat = {t: 50.0 for t in range(1, 9)}
        self.assertEqual(md.select_proposal(probs, 0.0, 100, linear_short=flat), ("linear", 8, None))
        # Very steep cost forces serial.
        steep = {t: 10.0 + 100.0 * (t - 1) for t in range(1, 9)}
        self.assertEqual(md.select_proposal(probs, 0.3, 100, linear_short=steep), ("serial", 1, None))
        # The width cap follows the table: only T<=4 is calibrated.
        short4 = {1: 40.0, 2: 41.0, 3: 42.0, 4: 43.0}
        self.assertEqual(md.select_proposal(probs, 0.0, 100, linear_short=short4), ("linear", 4, None))
        # linear_long applies at long context only; a custom short table alone is context-free.
        long_steep = {t: 10.0 + 100.0 * (t - 1) for t in range(1, 9)}
        self.assertEqual(
            md.select_proposal(probs, 0.0, 0, linear_short=flat, linear_long=long_steep)[1], 8
        )
        self.assertEqual(
            md.select_proposal(probs, 0.0, 5000, linear_short=flat, linear_long=long_steep)[1], 1
        )
        self.assertEqual(md.select_proposal(probs, 0.0, 5000, linear_short=flat)[1], 8)
        # Cheap tree positions favour the F4 fork on an uncertain step 1.
        cheap4 = {1: 45.0, 2: 46.0, 3: 47.0, 4: 48.0, 5: 200.0, 6: 300.0, 7: 400.0, 8: 500.0}
        self.assertEqual(
            md.select_proposal([0.45, 0.90, 0.20, 0.2], 0.40, 100, linear_short=cheap4),
            ("tree", 4, md.F4_PARENTS),
        )

    def test_m5_tree_draft_accept_and_commit(self):
        from inkbench import m5_decode as md

        anc, t1, d2, t2 = 7, 11, 12, 21
        draft_all = [anc, t1, d2, 13]
        self.assertEqual(md.tree_draft(md.F3_PARENTS, draft_all, t2), [anc, t1, t2])
        self.assertEqual(md.tree_draft(md.F4_PARENTS, draft_all, t2), [anc, t1, d2, t2])
        with self.assertRaises(ValueError):
            md.tree_draft((-1, 0), draft_all, t2)

        f4 = [anc, t1, d2, t2]
        children = ([1, 3], [2], [], [])  # make_tree_spec children for F4
        # Target agrees with top1 and d2 -> contiguous path, bonus from node 2.
        path, raw = md.tree_accept([t1, d2, 99, 55], f4, children)
        self.assertEqual((path, raw), ([0, 1, 2], [t1, d2, 99]))
        self.assertEqual(md.tree_commit(path, len(raw)), ([0, 1, 2], None))
        # Target picks the runner-up -> branch path [0, 3], bonus from node 3.
        path, raw = md.tree_accept([t2, 98, 97, 42], f4, children)
        self.assertEqual((path, raw), ([0, 3], [t2, 42]))
        self.assertEqual(md.tree_commit(path, len(raw)), ([0, 3], [0, 3]))
        # Top1 accepted but d2 rejected.
        path, raw = md.tree_accept([t1, 77, 0, 0], f4, children)
        self.assertEqual((path, raw), ([0, 1], [t1, 77]))
        # Nothing accepted -> anchor only, one corrected token.
        path, raw = md.tree_accept([5, 0, 0, 0], f4, children)
        self.assertEqual((path, raw), ([0], [5]))
        self.assertEqual(md.tree_commit(path, 1), ([0], None))
        # EOS/max_tokens truncation shortens the committed path.
        self.assertEqual(md.tree_commit([0, 3], 1), ([0], None))
        self.assertEqual(md.tree_commit([0, 1, 2], 2), ([0, 1], None))
        # F3: the runner-up branch is node 2.
        path, raw = md.tree_accept([t2, 0, 33], [anc, t1, t2], ([1, 2], [], []))
        self.assertEqual((path, raw), ([0, 2], [t2, 33]))
        self.assertEqual(md.tree_commit(path, 2), ([0, 2], [0, 2]))


def _children(parents):
    out = [[] for _ in parents]
    for n, p in enumerate(parents):
        if n:
            out[p].append(n)
    return out


def _node_paths(parents):
    paths = []
    for n, p in enumerate(parents):
        paths.append([0] if n == 0 else paths[p] + [n])
    return paths


class _MockFastHead:
    """Host-only stand-in for `FastLMHead.extract_shortlist_rows` (numpy rows)."""

    def __init__(self, vocab_size=100, dedupe=False):
        self.vocab_size = vocab_size
        self.calls = []
        self.dedupe = dedupe

    def extract_shortlist_rows(self, ids, bits=4, gs=128):
        ids = np.asarray(ids, dtype=np.int32)
        self.calls.append((ids.copy(), bits, gs))
        if self.dedupe:
            ids = np.unique(ids)
        wq = np.repeat(ids[:, None], 3, axis=1).astype(np.uint32)
        sc = ids[:, None].astype(np.float32) * 0.5
        bi = -ids[:, None].astype(np.float32)
        return wq, sc, bi, ids.copy()


class DualTreeTests(unittest.TestCase):
    def test_dual_tree_parents_catalog(self):
        from inkbench import m5_decode as md

        expected = {
            (1, 1): (-1, 0, 0),
            (2, 1): (-1, 0, 1, 0),
            (3, 1): (-1, 0, 1, 2, 0),
            (2, 2): (-1, 0, 1, 0, 3),
            (4, 1): (-1, 0, 1, 2, 3, 0),
            (3, 2): (-1, 0, 1, 2, 0, 4),
            (4, 2): (-1, 0, 1, 2, 3, 0, 5),
            (3, 3): (-1, 0, 1, 2, 0, 4, 5),
            (5, 2): (-1, 0, 1, 2, 3, 4, 0, 6),
            (4, 3): (-1, 0, 1, 2, 3, 0, 5, 6),
        }
        self.assertEqual(set(md.DUAL_TREE_SHAPES), set(expected))
        self.assertEqual(len(md.DUAL_TREE_SHAPES), 10)
        self.assertEqual(md.dual_tree_parents(1, 1), md.F3_PARENTS)
        self.assertEqual(md.dual_tree_parents(2, 1), md.F4_PARENTS)
        widths = set()
        all_parents = set()
        for (la, lb), ref in expected.items():
            p = md.dual_tree_parents(la, lb)
            self.assertEqual(p, ref)
            self.assertEqual(len(p), 1 + la + lb)
            self.assertEqual(p[0], -1)
            for i in range(1, len(p)):
                self.assertTrue(0 <= p[i] < i)
            # Exactly two root children: a1 (node 1) and b1 (node la + 1).
            self.assertEqual(_children(p)[0], [1, la + 1])
            depth = [len(path) - 1 for path in _node_paths(p)]
            self.assertEqual(max(depth[1 : la + 1]), la)
            self.assertEqual(max(depth[la + 1 :]), lb)
            widths.add(len(p))
            all_parents.add(p)
        self.assertEqual(widths, set(range(3, 9)))
        self.assertEqual(len(all_parents), 10)
        for bad in ((0, 1), (1, 0), (0, 0)):
            with self.assertRaises(ValueError):
                md.dual_tree_parents(*bad)

    def test_dual_tree_draft_matches_parents(self):
        from inkbench import m5_decode as md

        a_toks = [7, 11, 12, 13, 14, 15]
        b_toks = [21, 22, 23, 24, 25]
        self.assertEqual(md.dual_tree_draft(2, 2, a_toks, b_toks), [7, 11, 12, 21, 22])
        for la, lb in md.DUAL_TREE_SHAPES:
            draft = md.dual_tree_draft(la, lb, a_toks, b_toks)
            parents = md.dual_tree_parents(la, lb)
            self.assertEqual(len(draft), len(parents))
            for path in _node_paths(parents):
                toks = [draft[n] for n in path[1:]]
                self.assertIn(toks, [a_toks[1 : 1 + len(toks)], b_toks[: len(toks)]])
            # F3/F4 equal the legacy single-rollout tree_draft.
            if (la, lb) == (1, 1):
                self.assertEqual(draft, md.tree_draft(md.F3_PARENTS, a_toks, b_toks[0]))
            if (la, lb) == (2, 1):
                self.assertEqual(draft, md.tree_draft(md.F4_PARENTS, a_toks, b_toks[0]))
        with self.assertRaises(ValueError):
            md.dual_tree_draft(6, 1, a_toks, b_toks)
        with self.assertRaises(ValueError):
            md.dual_tree_draft(1, 6, a_toks, b_toks)

    def test_dual_tree_accept_commit_exact_greedy(self):
        from inkbench import m5_decode as md

        anc = 7
        a_toks = [anc, 101, 102, 103, 104, 105]
        b_toks = [201, 202, 203, 204, 205]
        for la, lb in ((2, 2), (3, 2), (4, 2), (4, 3)):
            parents = md.dual_tree_parents(la, lb)
            draft = md.dual_tree_draft(la, lb, a_toks, b_toks)
            children = _children(parents)
            paths = _node_paths(parents)
            scenarios = []
            for k in range(0, la + 1):
                scenarios.append(("A", k, a_toks[1 : 1 + k]))
            for k in range(1, lb + 1):
                scenarios.append(("B", k, b_toks[:k]))
            for branch, k, accepted in scenarios:
                # Serial greedy ground truth: accepted prefix, then a bonus token.
                truth = list(accepted) + [900 + k] + [950, 951]

                def oracle(prefix):
                    n = len(prefix)
                    return truth[n] if prefix == truth[:n] else 800 + n

                preds = [oracle([draft[n] for n in p[1:]]) for p in paths]
                path, raw = md.tree_accept(preds, draft, children)
                self.assertEqual(raw, truth[: k + 1], (la, lb, branch, k))
                self.assertEqual(len(path), k + 1)
                if branch == "B":
                    want_path = [0] + [la + j for j in range(1, k + 1)]
                else:
                    want_path = list(range(k + 1))
                self.assertEqual(path, want_path)
                commit, gather = md.tree_commit(path, len(raw))
                self.assertEqual(commit, want_path)
                if branch == "B":
                    self.assertEqual(gather, want_path)
                else:
                    self.assertIsNone(gather)
                # EOS / max_tokens truncation keeps a causal prefix of the path.
                for n_emit in range(1, len(raw) + 1):
                    c, g = md.tree_commit(path, n_emit)
                    self.assertEqual(c, path[:n_emit])
                    self.assertEqual(g, None if c == list(range(len(c))) else c)

    def test_select_proposal_b_probs_compat(self):
        from inkbench import m5_decode as md

        grid = (
            [0.10, 0.10, 0.10],
            [0.40, 0.30, 0.20],
            [0.45, 0.25, 0.20],
            [0.45, 0.90, 0.20],
            [0.65, 0.55, 0.45, 0.35],
            [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65],
            [0.50],
        )
        for ctx in (0, 250, 1500):
            for probs in grid:
                for mt in (1, 2, 3, 5, 8):
                    for t2 in (0.0, 0.2, 0.4):
                        self.assertEqual(
                            md.select_proposal(probs, t2, ctx, max_T=mt, b_probs=None),
                            md.select_proposal(probs, t2, ctx, max_T=mt),
                        )
                    # Forks disabled: b_probs never changes the linear choice.
                    self.assertEqual(
                        md.select_proposal(
                            probs, 0.4, ctx, max_T=mt, enable_fork=False, b_probs=[0.4, 0.9]
                        ),
                        md.select_proposal(probs, 0.4, ctx, max_T=mt, enable_fork=False),
                    )
                    # A zero runner-up disables the dual path.
                    self.assertEqual(
                        md.select_proposal(probs, 0.0, ctx, max_T=mt, b_probs=[0.0, 0.9]),
                        md.select_proposal(probs, 0.0, ctx, max_T=mt),
                    )
                    # Width never exceeds max_T.
                    got = md.select_proposal(probs, 0.4, ctx, max_T=mt, b_probs=[0.4, 0.9, 0.9])
                    self.assertLessEqual(got[1], max(1, mt))
        # Step-1-only runner-up reproduces F3 / F4 exactly.
        F3, F4 = md.F3_PARENTS, md.F4_PARENTS
        self.assertEqual(md.select_proposal([0.45, 0.25, 0.20], 0.0, 100, b_probs=[0.40]), ("tree", 3, F3))
        self.assertEqual(md.select_proposal([0.45, 0.90, 0.20], 0.0, 100, b_probs=[0.40]), ("tree", 4, F4))
        self.assertEqual(
            md.select_proposal([0.45, 0.25, 0.20], 0.40, 100, b_probs=[0.40]),
            md.select_proposal([0.45, 0.25, 0.20], 0.40, 100),
        )

    def test_select_proposal_dual_shapes(self):
        from inkbench import m5_decode as md

        # Frozen copy of the measured FastModel curve (the module constants get recalibrated).
        fast_curve = {1: 24.41, 2: 30.08, 3: 34.30, 4: 39.07, 5: 43.22, 6: 48.58, 7: 55.04, 8: 60.98}
        fast = dict(linear_short=fast_curve, draft_ms=2.8)
        P = md.dual_tree_parents
        # Strong runner-up with a strong continuation -> 2-2 at d=2.
        self.assertEqual(
            md.select_proposal([0.5, 0.9], 0.0, 100, b_probs=[0.45, 0.9], **fast),
            ("tree", 5, P(2, 2)),
        )
        # Without the continuation (or with a weak one) the B branch stays depth 1.
        self.assertEqual(
            md.select_proposal([0.5, 0.9], 0.0, 100, b_probs=[0.45], **fast),
            ("tree", 4, md.F4_PARENTS),
        )
        self.assertEqual(
            md.select_proposal([0.5, 0.9], 0.0, 100, b_probs=[0.45, 0.05], **fast),
            ("tree", 4, md.F4_PARENTS),
        )
        # d=3 rollout -> 3-2.
        self.assertEqual(
            md.select_proposal([0.5, 0.9, 0.9], 0.0, 100, b_probs=[0.45, 0.99], **fast),
            ("tree", 6, P(3, 2)),
        )
        # Nearly flat verify cost up to width 7 -> widest admissible 4-2.
        flat7 = {t: 40.0 + 0.1 * t for t in range(1, 8)}
        flat7[8] = 500.0
        self.assertEqual(
            md.select_proposal(
                [0.5, 0.9, 0.9, 0.9], 0.0, 100, b_probs=[0.45, 0.9], linear_short=flat7
            ),
            ("tree", 7, P(4, 2)),
        )
        # max_T bounds the tree width; enable_fork=False never forks.
        self.assertEqual(
            md.select_proposal([0.5, 0.9], 0.0, 100, b_probs=[0.45, 0.9], max_T=4, **fast),
            ("tree", 4, md.F4_PARENTS),
        )
        self.assertEqual(
            md.select_proposal(
                [0.5, 0.9, 0.9, 0.9], 0.0, 100, b_probs=[0.45, 0.9], linear_short=flat7, max_T=5
            )[1],
            5,
        )
        self.assertEqual(
            md.select_proposal(
                [0.5, 0.9], 0.0, 100, b_probs=[0.45, 0.9], enable_fork=False, **fast
            ),
            ("linear", 3, None),
        )
        # Dual trees are not limited by len(step_probs) + 1: d=1 still allows F3.
        self.assertEqual(
            md.select_proposal([0.5], 0.0, 100, b_probs=[0.45], linear_short=flat7)[:2],
            ("tree", 3),
        )

    def test_draft_depth_allow_d2(self):
        from inkbench import m5_decode as md

        for ema, d in ((0.10, 2), (0.30, 2), (0.35, 3), (0.45, 3), (0.52, 5), (0.60, 5), (0.72, 7), (0.90, 7)):
            self.assertEqual(md.draft_depth(ema, 8, 8, allow_d2=True), d, ema)
        for ema, d in ((0.10, 3), (0.30, 3), (0.45, 5), (0.60, 5), (0.72, 7), (0.90, 7)):
            self.assertEqual(md.draft_depth(ema, 8, 8), d, ema)
        self.assertEqual(md.draft_depth(0.90, 3, 8, allow_d2=True), 2)
        self.assertEqual(md.draft_depth(0.90, 8, 4, allow_d2=True), 3)
        self.assertEqual(md.draft_depth(0.10, 8, 2, allow_d2=True), 1)

    def test_dynamic_shortlist_fixed_shape(self):
        from inkbench import m5_decode as md

        self.assertEqual(
            (md.DYN_BASE_LIMIT, md.DYN_EXTRA_CAP, md.DYN_SHORTLIST_GS, md.DYN_SHORTLIST_BITS),
            (12288, 512, 128, 4),
        )
        head = _MockFastHead(vocab_size=100)
        base = np.array([5, 3, 5, 7, -1, 150, 9, 3, 11], dtype=np.int32)
        sl = md.DynamicShortlist(head, base, base_limit=4, dyn_cap=3)
        self.assertEqual(sl.base_ids.tolist(), [5, 3, 7, 9])
        self.assertEqual(sl.base_set, frozenset({3, 5, 7, 9}))
        self.assertEqual((sl.n_rows, sl.bits, sl.gs), (7, 4, 128))
        self.assertTrue(all(c[1:] == (4, 128) for c in head.calls))

        def check(valid_ids):
            wq, sc, bi, order, valid_n = sl.tensors
            for arr in (wq, sc, bi, order):
                self.assertEqual(arr.shape[0], sl.n_rows)
            self.assertEqual(int(valid_n[0]), sl.valid_n)
            self.assertEqual(valid_n.dtype, np.int32)
            self.assertEqual(sl.valid_n, len(valid_ids))
            self.assertEqual(order[: sl.valid_n].tolist(), valid_ids)
            # Pad slots repeat base_ids[0] and are masked by valid_n.
            self.assertTrue(all(int(t) == 5 for t in order[sl.valid_n :]))
            np.testing.assert_array_equal(wq[:, 0], order)
            self.assertEqual(len(set(order[: sl.valid_n].tolist())), sl.valid_n)

        check([5, 3, 7, 9])
        sl.reset([3, 20, 20, 21, 200, -4, 5])
        self.assertEqual(sl.dyn_list, [20, 21])
        check([5, 3, 7, 9, 20, 21])
        n_calls = len(head.calls)
        # Known / out-of-range tokens add nothing and rebuild nothing.
        self.assertFalse(sl.ingest([20, 9, 100, -1]))
        self.assertEqual(len(head.calls), n_calls)
        # Novel tokens fill the tail up to dyn_cap, then saturate.
        self.assertTrue(sl.ingest([22, 23]))
        self.assertEqual(sl.dyn_list, [20, 21, 22])
        self.assertEqual(len(head.calls), n_calls + 1)
        self.assertEqual(head.calls[-1][0].shape, (3,))
        check([5, 3, 7, 9, 20, 21, 22])
        self.assertFalse(sl.ingest([50]))
        self.assertNotIn(50, sl.known)
        check([5, 3, 7, 9, 20, 21, 22])
        # A new prompt resets the tail; the base slab is reused from the head cache.
        sl.reset([])
        check([5, 3, 7, 9])
        sl2 = md.DynamicShortlist(head, base, base_limit=4, dyn_cap=3)
        base_calls = [c for c in head.calls if c[0].shape == (4,)]
        self.assertEqual(len(base_calls), 1)
        self.assertEqual(len(head._inkbench_dyn_base_cache), 1)
        sl2.reset([60, 61, 62, 63])
        self.assertEqual(sl2.dyn_list, [60, 61, 62])
        self.assertEqual(sl2.valid_n, 7)
        self.assertEqual(sl2.tensors[3].tolist(), [5, 3, 7, 9, 60, 61, 62])
        # Different gs is a different cached base slab.
        md.DynamicShortlist(head, base, base_limit=4, dyn_cap=3, gs=64)
        self.assertEqual(len(head._inkbench_dyn_base_cache), 2)
        # Row-count mismatches (e.g. a deduplicating extractor) are rejected.
        with self.assertRaises(ValueError):
            md.DynamicShortlist(_MockFastHead(dedupe=True), base, base_limit=4, dyn_cap=3)
        with self.assertRaises(ValueError):
            md.DynamicShortlist(_MockFastHead(), np.array([-1, 500]), base_limit=4)

    def test_adaptive_verify_cost(self):
        from inkbench import m5_decode as md

        cm = md.AdaptiveVerifyCost(md.FAST_M5_LINEAR_SHORT, md.FAST_M5_LINEAR_LONG, draft_ms=2.8, max_T=8)
        self.assertEqual(cm.effective_max_T(), 8)
        self.assertAlmostEqual(cm.short[1], md.FAST_M5_LINEAR_SHORT[1])
        # Nominal observations keep effective_max_T at 8 and curve near nominal
        for w in (2, 3, 4, 3):
            cm.observe(w, 64, md.FAST_M5_LINEAR_SHORT[w], 2.5)
        self.assertEqual(cm.effective_max_T(), 8)
        self.assertLess(abs(cm.short[4] - md.FAST_M5_LINEAR_SHORT[4]), 2.0)
        # Fair-thermal observations (T=4 slows ~1.45x, T=5 slows ~1.55x) adapt curve & cap max_T to 5
        for _ in range(8):
            cm.observe(4, 64, md.FAST_M5_LINEAR_SHORT[4] * 1.45, 3.4)
            cm.observe(5, 64, md.FAST_M5_LINEAR_SHORT[5] * 1.55, 3.4)
        self.assertEqual(cm.effective_max_T(), 5)
        self.assertGreater(cm.short[4], md.FAST_M5_LINEAR_SHORT[4] * 1.30)
        self.assertGreater(cm.short[5], cm.short[4] + 4.9)
        self.assertGreater(cm.draft_ms, 2.9)
        # Out-of-table widths (e.g. suffix-copy T=16) and non-positive timings are ignored safely
        snap = dict(cm.short)
        cm.observe(16, 64, 150.0, 0.0)
        cm.observe(2, 64, 0.0, 0.0)
        self.assertEqual(cm.short, snap)
