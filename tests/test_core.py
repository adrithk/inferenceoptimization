import ast
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from inkbench import LOCAL, ROOT, bench, demo, host, policy
from inkbench import analysis as a
from inkbench.prompts import prompt_ids, suite


class Cases(unittest.TestCase):
    def test_traffic_boundaries(self):
        for n, g in ((4, 1), (5, 2), (8, 2), (9, 3)):
            self.assertEqual(
                a.traffic([1] * n, {1: 200}),
                dict(unique=200, grouped=200 * g, naive=n * 200),
            )

    def test_amdahl(self):
        self.assertAlmostEqual(a.amdahl(0.08, 2), 1 / 0.96)
        with self.assertRaises(ValueError):
            a.amdahl(-1)

    def test_oracle(self):
        def edge(start, step, cost):
            return dict(
                prefix=start,
                advance=step,
                action="a",
                elapsed_s=cost,
                state_hash=str(start),
                next_state_hash=str(start + step),
            )

        rows = [edge(0, 1, 1), edge(0, 2, 1.3), edge(1, 2, 0.75), edge(2, 1, 1)]
        self.assertEqual(a.oracle(rows, 3)["elapsed_s"], 1.75)
        rows[2]["state_hash"] = "wrong"
        with self.assertRaises(ValueError):
            a.oracle(rows, 3)
        with self.assertRaises(ValueError):
            a.oracle([], 3)

    def rows(self):
        return [
            dict(
                prompt_id=p,
                category=c,
                context=ctx,
                rep=rep,
                config=cfg,
                decode_tokens=10,
                decode_s=t,
                valid=True,
                ids_hash="same",
                prompt_hash=p,
            )
            for c in ("P", "C")
            for p in ("1", "2", "3")
            for ctx in (256, 512)
            for rep in range(3)
            for cfg, t in [("A", 2), ("B", 1 if c == "P" else 2)]
        ]

    def test_prompt_clusters(self):
        r = a.summarize(self.rows(), "A", "B", 200)
        self.assertAlmostEqual(r["speedup"], math.sqrt(2))
        self.assertEqual(r["n_prompts"], 6)
        self.assertEqual(r["n_pairs"], 36)

    def test_exact_source_fingerprint(self):
        rows = self.rows()
        for r in rows:
            if r["config"] == "B":
                r.update(mode="exact-upstream", verifier_revision="a" * 64)
        result = a.summarize(iter(rows), "A", "B", 20)
        self.assertEqual(result["verifier_revision"], "a" * 64)
        for invalid in ("b" * 64, "?", None):
            rows[-1]["verifier_revision"] = invalid
            with self.assertRaisesRegex(ValueError, "verifier revision"):
                a.summarize(rows, "A", "B", 20)

    def test_fail_closed(self):
        for mod in (
            dict(valid=False),
            dict(ids_hash="new"),
            dict(issues=["swapouts"]),
            dict(diagnostic=True),
            dict(decode_s=0),
        ):
            rows = self.rows()
            rows[0].update(mod)
            with self.assertRaises(ValueError):
                a.summarize(rows, "A", "B")
        for rows in (self.rows()[1:], self.rows() * 2):
            with self.assertRaises(ValueError):
                a.summarize(rows, "A", "B")

    def test_comparison(self):
        self.assertEqual(a.mismatch([1, 2], [1, 2]), None)
        self.assertEqual(a.mismatch([1], [1, 2])["got"], [2])
        self.assertEqual(a.mismatch([2, 3], [1, 2])["index"], 0)

    def test_swap(self):
        s = dict(
            swap_mb=1000,
            swapouts=98,
            swapins=1,
            pageouts=9,
            thermal="nominal",
            power="A",
        )
        self.assertEqual(host.issues(s, s), [])
        self.assertIn("swapouts", host.issues(s, dict(s, swapouts=99)))

    def test_cooldown(self):
        c = policy.Control(skip=True, trace=[])
        for i in range(3):
            self.assertFalse(c.before(i))
            c.record("linear", 4, 0, 1, 0, 0.1, 0.2)
        self.assertEqual([c.before(i) for i in range(5)], [True] * 4 + [False])
        self.assertEqual(policy.calibrate(c.trace)["table"]["0"]["linear4"], 200)

    def test_selector(self):
        for prices, expected in [
            ({"serial1": 1, "tree3": 0.01}, ([8, 4, 5], (-1, 0, 0))),
            ({"serial1": 0.01, "tree3": 2}, ([8], None)),
        ]:
            out = policy.choose(
                {"0": prices},
                0,
                8,
                [4, 5],
                [0, 0],
                [0.6, 0.35],
                3,
                None,
                dict(verify_ms={1: 1, 2: 3, 3: 4}, draft_ms=1, tree_ovh_ms=0),
            )
            self.assertEqual(out, expected)

    def test_controlled_draft(self):
        c = policy.Control(synthetic=([2, 3, 4], None))
        self.assertEqual(c.select(None, 2, [], [], []), ([2, 3, 4], None))
        self.assertIsNone(c.synthetic)

    def test_pinned_patch(self):
        p = LOCAL / "upstream/runtime_mlx/inkling/generate.py"
        if not p.exists():
            self.skipTest("checkout missing")
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), policy.SHA)
        s = p.read_text()
        node = next(
            n
            for n in ast.parse(s).body
            if getattr(n, "name", "") == "_stream_dspark_eagle2"
        )
        edited = policy.transform(ast.get_source_segment(s, node))
        compile(edited, "policy", "exec")
        self.assertIn("cache.commit_tree_verify", edited)
        with self.assertRaises(RuntimeError):
            policy.transform("changed")

    def test_suites(self):
        self.assertEqual(len(suite("dev")), 9)
        self.assertEqual(len(suite("held")), 36)
        self.assertEqual(len(set(suite("held") + suite("dev"))), 45)

        class Fake:
            def encode_prompt(self, t, chat=True):
                return list(map(ord, t))

        self.assertEqual(len(prompt_ids(Fake(), "hi", 512)), 512)

    def test_events(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "e"
            path.write_bytes(b'{"type":"start"}\n{"inco')
            self.assertEqual(demo.events(path), [{"type": "start"}])
        self.assertIn("groups_vector", demo.report())

    def test_no_selection_leakage(self):
        rows = [
            dict(
                category="code",
                prompt_id="code-4",
                context=512,
                rep=0,
                drafter="default",
                mode="serial",
                tps=1,
                valid=True,
            )
        ]
        with self.assertRaises(ValueError):
            bench.rank(rows)
        rows[0].update(prompt_id="code-0")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bench.rank(rows * 2)

    def test_artifact_integrity(self):
        lock = json.loads((ROOT / "artifacts.json").read_text())
        weights = lock["weights"]["files"]
        self.assertNotIn("vision_bf16.safetensors", weights)
        self.assertEqual(
            len(
                [
                    n
                    for n in weights
                    if n.startswith("layer") and n.endswith("safetensors")
                ]
            ),
            24,
        )
        manifest = LOCAL / "weights/manifest.json"
        if manifest.exists():
            for name, h in json.loads(manifest.read_text())["packed_sha256"].items():
                if len(weights[name][1]) == 64:
                    self.assertEqual(weights[name][1], h)


if __name__ == "__main__":
    unittest.main()
