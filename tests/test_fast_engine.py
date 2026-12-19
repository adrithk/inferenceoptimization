"""Checks for the FastModel backend wiring. No weights.

Everything runs on CPU except `MetalKernelExactness`, which needs INK_METAL_TEST=1.
"""

import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from inkbench import cli, drafter_tune, engine, m5_decode, prompts
from inkbench.engine import Engine, fast_mode, traced


def bare(backend="lamq", drafter=True):
    """An Engine without loading anything, as in test_exact."""
    e = object.__new__(Engine)
    e.backend = backend
    e.serial_mode = "fast-serial" if backend == "fast" else "serial"
    e.rt = SimpleNamespace(
        model=object(), drafter=SimpleNamespace(block_size=8) if drafter else None
    )
    e.mx = object()
    e.eos = {1}
    e.chunk = 32
    return e


class FastModeNames(unittest.TestCase):
    def test_accepted_and_rejected_names(self):
        self.assertEqual(fast_mode("fast-serial"), "serial")
        self.assertEqual(fast_mode("fast-m5"), "m5")
        for w in range(2, 9):
            self.assertEqual(fast_mode(f"fast-linear{w}"), f"linear{w}")
        for bad in (
            "serial",
            "fast-",
            "fast-linear1",
            "fast-linear9",
            "fast-linearx",
            "fast-upstream",
            "fast-exact-m5",
        ):
            with self.subTest(mode=bad), self.assertRaises(ValueError):
                fast_mode(bad)

    def test_trace_only_for_m5_style_modes(self):
        self.assertTrue(traced("fast-m5"))
        self.assertFalse(traced("fast-serial"))
        self.assertFalse(traced("fast-linear4"))
        # Existing LAMQ behaviour is unchanged.
        self.assertFalse(traced("serial"))
        self.assertFalse(traced("linear4"))
        self.assertFalse(traced("exact-linear4"))
        self.assertTrue(traced("upstream"))
        self.assertTrue(traced("exact-m5"))

    def test_fast_cost_tables(self):
        self.assertEqual(sorted(m5_decode.FAST_M5_LINEAR_SHORT), list(range(1, 9)))
        for k, v in m5_decode.FAST_M5_LINEAR_SHORT.items():
            self.assertAlmostEqual(m5_decode.FAST_M5_LINEAR_LONG[k], v * 1.03)
        # The packed-model curve is untouched.
        self.assertEqual(m5_decode.M5_AIR_LINEAR_SHORT[1], 45.5)
        self.assertEqual(m5_decode.M5_AIR_LINEAR_SHORT[8], 138.0)


class EngineFailClosed(unittest.TestCase):
    def test_backends_reject_each_others_modes(self):
        lamq, fast = bare("lamq"), bare("fast")
        self.assertIs(lamq.target("serial"), lamq.rt.model)
        for mode in ("fast-serial", "fast-m5", "fast-linear4"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                lamq.target(mode)
            self.assertIs(fast.target(mode), fast.rt.model)
        for mode in ("serial", "upstream", "linear4", "m5", "exact-m5", "exact-linear4"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                fast.target(mode)
        with self.assertRaises(ValueError):
            fast.target("fast-linear9")

    def test_speculative_fast_modes_require_a_drafter(self):
        e = bare("fast", drafter=False)
        self.assertIs(e.target("fast-serial"), e.rt.model)
        for mode in ("fast-m5", "fast-linear2", "fast-linear8"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "drafter"):
                e.target(mode)

    def test_run_rejects_routes_and_wrong_modes_before_any_work(self):
        e = bare("fast")
        with self.assertRaisesRegex(ValueError, "routing capture"):
            e.run("hi", "fast-serial", route=True)
        with self.assertRaises(ValueError):
            e.run("hi", "serial")
        with self.assertRaises(ValueError):
            e.verify("hi")

    def test_stream_routing(self):
        fake = types.ModuleType("runtime_mlx.inkling.generate")
        fake.stream_serial = MagicMock(return_value="serial")
        fake.stream_dspark = MagicMock(return_value="dspark")
        fake._unwrap_model = lambda m: m
        e = bare("fast")
        with (
            patch.dict(sys.modules, {"runtime_mlx.inkling.generate": fake}),
            patch.object(m5_decode, "stream", return_value="m5") as m5,
        ):
            self.assertEqual(e.stream([5], 4, "fast-serial"), "serial")
            fake.stream_serial.assert_called_once_with(
                e.rt.model, [5], max_tokens=4, eos_ids={1}, prefill_chunk=32
            )
            trace = []
            self.assertEqual(e.stream([5], 4, "fast-m5", trace=trace), "m5")
            args, kw = m5.call_args
            self.assertEqual(args, (e.rt.model, e.rt.drafter, [5]))
            self.assertIs(kw["trace"], trace)
            self.assertIs(kw["linear_short"], m5_decode.FAST_M5_LINEAR_SHORT)
            self.assertIs(kw["linear_long"], m5_decode.FAST_M5_LINEAR_LONG)
            self.assertTrue(kw["adaptive_curve"])
            self.assertEqual(e.stream([5], 4, "fast-linear6"), "dspark")
            kw = fake.stream_dspark.call_args.kwargs
            self.assertEqual(
                (kw["tree"], kw["adaptive"], kw["ngram"], kw["draft_len"]),
                ("linear", False, False, 6),
            )
            with self.assertRaises(ValueError):
                e.stream([5], 4, "fast-m5", synthetic=([1], None))
            e.rt.drafter.block_size = 4
            with self.assertRaisesRegex(ValueError, "width"):
                e.stream([5], 4, "fast-linear6")


class EngineConstruction(unittest.TestCase):
    """Drive Engine.__init__ with stub runtime and MLX modules."""

    def stubs(self):
        mx = MagicMock(name="mlx.core")
        mlx = types.ModuleType("mlx")
        mlx.core = mx
        runtime = types.ModuleType("runtime_mlx.runtime")
        runtime.Runtime = MagicMock(name="Runtime")
        runtime._eos_ids = lambda tok: {7}
        return {"mlx": mlx, "mlx.core": mx, "runtime_mlx.runtime": runtime}, runtime

    def test_adapter_and_backend_preconditions_fail_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(engine, "check_assets") as assets:
            adapter = Path(tmp) / "a.safetensors"
            adapter.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "requires a drafter"):
                Engine("none", 32, drafter_adapter=adapter)
            with self.assertRaisesRegex(ValueError, "backend"):
                Engine("default", 32, backend="gguf")
            with self.assertRaisesRegex(FileNotFoundError, "meta.json"):
                Engine("default", 32, fast_weights=Path(tmp))
            with self.assertRaisesRegex(FileNotFoundError, "adapter"):
                Engine("default", 32, drafter_adapter=Path(tmp) / "missing")
            assets.assert_not_called()

    def test_fast_backend_never_loads_the_packed_model(self):
        modules, runtime = self.stubs()
        drafter = SimpleNamespace(block_size=8)
        rt = SimpleNamespace(model=object(), drafter=drafter, tokenizer=object())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, modules),
            patch.object(engine, "check_assets") as assets,
            patch.object(engine.host, "identity", return_value={"chip": "test"}),
            patch.object(Engine, "_load_fast", return_value=rt) as load_fast,
            patch.object(drafter_tune, "apply_adapter", return_value={}) as apply,
        ):
            fast_dir = Path(tmp) / "fast"
            fast_dir.mkdir()
            (fast_dir / "meta.json").write_text("{}")
            adapter = Path(tmp) / "adapter.safetensors"
            adapter.write_bytes(b"adapter-bytes")
            e = Engine(
                "default",
                32,
                stock_head=True,
                fast_weights=fast_dir,
                drafter_adapter=adapter,
            )
            assets.assert_called_once()
            runtime.Runtime.load.assert_not_called()
            load_fast.assert_called_once()
            self.assertEqual(load_fast.call_args.args[1:], (fast_dir, "mtp_4bit.safetensors"))
            apply.assert_called_once_with(drafter, str(adapter.resolve()))
            self.assertEqual(e.backend, "fast")
            self.assertEqual(e.serial_mode, "fast-serial")
            self.assertEqual(e.eos, {7})
            info = e.adapter_info()
            self.assertEqual(info["path"], str(adapter.resolve()))
            self.assertEqual(info["sha256"], engine.file_sha256(adapter))

            # The device key covers the backend and the adapter contents.
            plain = Engine("default", 32, stock_head=True, fast_weights=fast_dir)
            self.assertNotEqual(plain.token, e.token)

    def test_default_backend_and_device_key_are_unchanged(self):
        modules, runtime = self.stubs()
        runtime.Runtime.load.return_value = SimpleNamespace(
            model=object(), drafter=None, tokenizer=object()
        )
        with (
            patch.dict(sys.modules, modules),
            patch.object(engine, "check_assets"),
            patch.object(engine.host, "identity", return_value={"chip": "test"}),
            patch.object(Engine, "_load_fast") as load_fast,
            patch.dict("os.environ", {}, clear=True),
        ):
            e = Engine("none", 32)
            load_fast.assert_not_called()
            runtime.Runtime.load.assert_called_once()
            self.assertEqual(e.backend, "lamq")
            self.assertEqual(
                e.token,
                engine.digest(
                    [{"chip": "test"}, "none", 32, engine.ALLOCATOR_CACHE_BYTES, None, {}]
                ),
            )
            with self.assertRaisesRegex(ValueError, "requires a drafter"):
                Engine("none", 32, drafter_adapter=Path("x"))

    def test_adapter_requires_a_loaded_drafter(self):
        modules, _ = self.stubs()
        rt = SimpleNamespace(model=object(), drafter=None, tokenizer=object())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, modules),
            patch.object(engine, "check_assets"),
            patch.object(engine.host, "identity", return_value={}),
            patch.object(Engine, "_load_fast", return_value=rt),
            patch.object(drafter_tune, "apply_adapter") as apply,
        ):
            (Path(tmp) / "meta.json").write_text("{}")
            adapter = Path(tmp) / "a.safetensors"
            adapter.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "loaded drafter"):
                Engine("default", 32, fast_weights=Path(tmp), drafter_adapter=adapter)
            apply.assert_not_called()


class Stop(Exception):
    pass


class CliValidation(unittest.TestCase):
    def invoke(self, *argv):
        with patch("sys.argv", ["inkling", *argv]):
            return cli.main()

    def rejected(self, *argv, message=None):
        stderr = MagicMock()
        with (
            patch.object(cli, "Engine") as model,
            patch("sys.stderr", stderr),
            self.assertRaises(SystemExit) as cm,
        ):
            self.invoke(*argv)
        self.assertEqual(cm.exception.code, 2)
        model.assert_not_called()
        if message:
            written = "".join(c.args[0] for c in stderr.write.call_args_list)
            self.assertIn(message, written)

    def engine_call(self, *argv):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli, "Engine", side_effect=Stop) as model,
            patch.object(cli.host, "check_ac"),
        ):
            with self.assertRaises(Stop):
                self.invoke(*argv, "--out", str(Path(tmp) / "o.jsonl"))
        return model.call_args

    def test_mixing_and_drafter_rules(self):
        self.rejected("benchmark", "--modes", "fast-serial", "serial", message="cannot mix")
        self.rejected("benchmark", "--modes", "fast-m5", "exact-m5", message="cannot mix")
        self.rejected("generate", "--mode", "exact-linear4", "--weights-fast", "w", message="cannot mix")
        self.rejected("generate", "--mode", "serial", "--weights-fast", "w", message="cannot mix")
        self.rejected("generate", "--mode", "fast-linear9", message="unsupported FastModel mode")
        self.rejected("generate", "--mode", "fast-m5", "--drafter", "none", message="require a drafter")
        self.rejected("generate", "--mode", "fast-linear4", "--drafter", "none")
        self.rejected("profile", "--mode", "fast-m5", "--routes", message="routing capture")
        self.rejected("calibrate", "--mode", "fast-m5", message="fast-* modes support")
        self.rejected("benchmark", "--suite", "sweep", "--weights-fast", "w")
        self.rejected("generate", "--drafter", "none", "--drafter-adapter", "a", message="requires a drafter")
        self.rejected("verify", "--drafter-adapter", "a", message="--drafter-adapter supports")

    def test_fast_defaults_and_engine_options(self):
        call = self.engine_call("generate", "--mode", "fast-m5")
        self.assertEqual(call.args, ("default", 32))
        self.assertEqual(
            call.kwargs,
            dict(stock_head=False, backend="fast", fast_weights=None, drafter_adapter=None),
        )
        call = self.engine_call(
            "benchmark",
            "--weights-fast",
            "/w",
            "--drafter-adapter",
            "/a.safetensors",
            "--drafter",
            "specialist",
        )
        self.assertEqual(call.args, ("specialist", 32))
        self.assertEqual(call.kwargs["backend"], "fast")
        self.assertEqual(call.kwargs["fast_weights"], Path("/w"))
        self.assertEqual(call.kwargs["drafter_adapter"], Path("/a.safetensors"))
        # An explicit chunk still wins.
        call = self.engine_call("generate", "--mode", "fast-serial", "--chunk", "64", "--drafter", "none")
        self.assertEqual(call.args, ("none", 64))

    def test_default_modes_with_fast_weights(self):
        seen = {}

        def capture(engine_, args, profile):
            seen.update(mode=args.mode, modes=args.modes)
            raise Stop

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli, "Engine"),
            patch.object(cli.host, "check_ac"),
            patch.object(cli.bench, "bench", side_effect=capture),
        ):
            with self.assertRaises(Stop):
                self.invoke("benchmark", "--weights-fast", tmp, "--out", str(Path(tmp) / "b.jsonl"))
        self.assertEqual(seen, dict(mode="fast-serial", modes=["fast-serial", "fast-m5"]))

    def test_lamq_default_is_unchanged(self):
        call = self.engine_call("generate")
        self.assertEqual(call.args, ("default", 256))
        self.assertEqual(
            call.kwargs,
            dict(stock_head=False, backend="lamq", fast_weights=None, drafter_adapter=None),
        )
        call = self.engine_call("generate", "--mode", "exact-m5")
        self.assertEqual(call.args, ("default", 32))

    def test_soak_forwards_engine_options(self):
        from inkbench import limits

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(limits, "soak") as soak,
        ):
            self.invoke(
                "soak",
                "--mode",
                "fast-m5",
                "--drafter-adapter",
                "/a.safetensors",
                "--out",
                str(Path(tmp) / "s.jsonl"),
            )
        args, kw = soak.call_args
        self.assertEqual(args[2], "fast-m5")
        self.assertEqual(args[7], 32)
        self.assertEqual(
            kw["engine"],
            dict(backend="fast", fast_weights=None, drafter_adapter=Path("/a.safetensors")),
        )


class LloydMaxPacking(unittest.TestCase):
    """Pure-NumPy checks of the LM2_gs64 / LM3_gs128 bit layouts the Metal kernels read."""

    def setUp(self):
        import numpy as np

        from inkbench import fast_repack as fr

        self.np, self.fr = np, fr
        self.rng = np.random.default_rng(1234)

    def codes(self, n, levels, rows=3):
        return self.rng.integers(0, levels, size=(2, rows, n), dtype=self.np.uint8)

    def test_constants(self):
        fr = self.fr
        self.assertEqual((fr.LM2_GS, fr.LM3_GS), (64, 128))
        for levels, th in ((fr.LM2_LEVELS, fr.LM2_TH), (fr.LM3_LEVELS, fr.LM3_TH)):
            self.assertEqual(list(levels), sorted(levels))
            self.assertEqual(len(th), len(levels) - 1)
            for a, b in zip(levels, reversed(levels)):
                self.assertAlmostEqual(a, -b)
            # Lloyd-Max: each threshold is the midpoint of its neighbouring centroids.
            for i, t in enumerate(th):
                self.assertAlmostEqual(t, (levels[i] + levels[i + 1]) / 2, places=6)

    def test_lm2_roundtrip_and_layout(self):
        np, fr = self.np, self.fr
        for n in (1152, 2304):
            with self.subTest(n=n):
                codes = self.codes(n, 4)
                wq = fr.pack_lm2_codes(codes)
                self.assertEqual(wq.dtype, np.uint32)
                self.assertEqual(wq.shape, (2, 3, n // 16))
                np.testing.assert_array_equal(fr.unpack_lm2_codes(wq, n), codes)
                # Word w holds codes 16w..16w+15 at bits 2j.
                flat_c = codes.reshape(-1, n)[0]
                flat_w = wq.reshape(-1, n // 16)[0]
                for w in (0, 1, n // 16 - 1):
                    expect = sum(int(flat_c[16 * w + j]) << (2 * j) for j in range(16))
                    self.assertEqual(int(flat_w[w]), expect)
                # Every byte decodes through kLM2_BYTE to the levels of its 4 codes.
                table = fr.lm2_byte_table()
                byts = wq.view(np.uint8).reshape(2, 3, n // 4)
                lv = np.asarray(fr.LM2_LEVELS)
                got = np.asarray(table)[byts].reshape(2, 3, n)
                np.testing.assert_array_equal(got, lv[codes])

    def test_lm3_roundtrip_and_layout(self):
        np, fr = self.np, self.fr
        for n in (1152, 2304):
            with self.subTest(n=n):
                codes = self.codes(n, 8)
                wq = fr.pack_lm3_codes(codes)
                self.assertEqual(wq.dtype, np.uint32)
                self.assertEqual(wq.shape, (2, 3, n * 3 // 32))
                np.testing.assert_array_equal(fr.unpack_lm3_codes(wq, n), codes)
                # Code k of each 32-block sits at bit 3k of the little-endian 96-bit triple.
                tri = wq.reshape(-1, n // 32, 3).astype(object)
                blk_c = codes.reshape(-1, n // 32, 32)
                for r in range(tri.shape[0]):
                    for blk in (0, n // 32 - 1):
                        v = int(tri[r, blk, 0]) | (int(tri[r, blk, 1]) << 32) | (int(tri[r, blk, 2]) << 64)
                        self.assertEqual(v, sum(int(blk_c[r, blk, k]) << (3 * k) for k in range(32)))
                # Every 6-bit pair at bit (4q + 2p) * 3 decodes through kLM3_PAIR.
                table = np.asarray(fr.lm3_pair_table())
                lv = np.asarray(fr.LM3_LEVELS)
                for r in range(tri.shape[0]):
                    for blk in range(n // 32):
                        v = int(tri[r, blk, 0]) | (int(tri[r, blk, 1]) << 32) | (int(tri[r, blk, 2]) << 64)
                        for q in range(8):
                            for p in range(2):
                                k = 4 * q + 2 * p
                                pair = (v >> (3 * k)) & 63
                                np.testing.assert_array_equal(
                                    table[pair], lv[[blk_c[r, blk, k], blk_c[r, blk, k + 1]]]
                                )

    def test_extremes_and_errors(self):
        np, fr = self.np, self.fr
        for pack, unpack, top, words in (
            (fr.pack_lm2_codes, fr.unpack_lm2_codes, 3, 16),
            (fr.pack_lm3_codes, fr.unpack_lm3_codes, 7, 32),
        ):
            for fill in (0, top):
                c = np.full((1, 2304), fill, dtype=np.uint8)
                np.testing.assert_array_equal(unpack(pack(c), 2304), c)
            all_ones = pack(np.full((1, 2304), top, dtype=np.uint8))
            self.assertTrue(np.all(all_ones == np.uint32(0xFFFFFFFF)))
            with self.assertRaises(ValueError):
                pack(np.zeros((1, words + 8), dtype=np.uint8))

    def test_kernel_bit_extraction_matches_packer(self):
        """Evaluate the generated Metal index expressions in Python against the packer."""
        np, fr = self.np, self.fr
        from inkbench import fast_model

        def c_eval(expr, env):
            return eval(re.sub(r"(\d+)u\b", r"\1", expr), {}, dict(env)) & 0xFFFFFFFF

        codes = self.codes(2304, 8, rows=1).reshape(-1)
        tri = fr.pack_lm3_codes(codes[None])[0].reshape(-1, 3)
        _, vex = fast_model._lm_vexprs("lm3")
        table = np.asarray(fr.lm3_pair_table())
        lv = np.asarray(fr.LM3_LEVELS)
        for blk in range(tri.shape[0]):
            env = {f"w{i}": int(tri[blk, i]) for i in range(3)}
            for q, expr in enumerate(vex):
                idxs = re.findall(r"kLM3_PAIR\[(.*?\))\]", expr)
                self.assertEqual(len(idxs), 2)
                got = np.concatenate([table[c_eval(e, env)] for e in idxs])
                np.testing.assert_array_equal(got, lv[codes[blk * 32 + 4 * q : blk * 32 + 4 * q + 4]])

        codes2 = self.codes(2304, 4, rows=1).reshape(-1)
        wq2 = fr.pack_lm2_codes(codes2[None])[0]
        _, vex2 = fast_model._lm_vexprs("lm2")
        comps = dict(x=0, y=1, z=2, w=3)
        tab2 = np.asarray(fr.lm2_byte_table())
        lv2 = np.asarray(fr.LM2_LEVELS)
        for c in range(2304 // 32):
            ww = (int(wq2[2 * c]), int(wq2[2 * c + 1]))
            for q, expr in enumerate(vex2):
                b, comp = re.search(r"kLM2_BYTE\[b(\d)\.(\w)\]", expr).groups()
                byte = (ww[int(b)] >> (8 * comps[comp])) & 0xFF
                np.testing.assert_array_equal(tab2[byte], lv2[codes2[32 * c + 4 * q : 32 * c + 4 * q + 4]])

    def test_kernel_tables_are_exact_fp16(self):
        np, fr = self.np, self.fr
        from inkbench import fast_model

        hdr = fast_model.lm_tables_header()
        self.assertIn("constant half4 kLM2_BYTE[256]", hdr)
        self.assertIn("constant half2 kLM3_PAIR[64]", hdr)
        self.assertEqual(hdr.count("half4("), 256)
        self.assertEqual(hdr.count("half2("), 64)
        lits = [float(x) for x in re.findall(r"(-?\d+\.\d+(?:e-?\d+)?)h", hdr)]
        self.assertEqual(len(lits), 256 * 4 + 64 * 2)
        want = [v for row in fr.lm2_byte_table() for v in row] + [v for row in fr.lm3_pair_table() for v in row]
        np.testing.assert_array_equal(np.asarray(lits), np.asarray(want, dtype=np.float16).astype(np.float64))

    def test_generated_kernels_share_reduction_shape(self):
        """c1 and c2..c8 emit the same per-token dot/fma sequence and unroll pragmas."""
        from inkbench import fast_model

        for codec in ("lm2", "lm3"):
            for c_val in (1, 3, 5, 8):
                src = []
                fast_model._emit_lm_c_fn(src.append, codec, 2304, 8, 9, 144 if codec == "lm2" else 216, 36 if codec == "lm2" else 18, 1 if codec == "lm2" else 2, 2, c_val)
                text = "\n".join(src)
                with self.subTest(codec=codec, c=c_val):
                    self.assertIn(f"inline void {codec}_c{c_val}(", text)
                    self.assertIn("#pragma clang loop unroll(disable)\n", text)
                    self.assertEqual(text.count("s_loc0 += dot("), 8)
                    self.assertEqual(text.count(f"s_loc{c_val - 1} += dot("), 8)
                    self.assertEqual(text.count("fma(s_loc0, sc_f, acc0"), 1)
                    self.assertEqual(text.count("simd_shuffle_xor(sv0,"), 3)  # lpr=8

    def test_q4_dense_occupancy(self):
        from inkbench import fast_model

        occ = fast_model.q4_dense_occupancy
        self.assertEqual([occ(t) for t in (1, 2)], [(2, 1)] * 2)
        self.assertEqual([occ(t) for t in (3, 4)], [(4, 1)] * 2)
        self.assertEqual([occ(t) for t in range(5, 9)], [(8, 1)] * 4)

    def test_fid_bpw_map(self):
        fr = self.fr
        std = fr.fid_bpw_map(None)
        self.assertEqual(std[9], 2.25)  # rtr2p25
        self.assertEqual(std[10], 2.5)  # rtr2p5
        self.assertEqual(std[7], 4.0)  # nvfp4
        self.assertEqual(std[0], 1.0)  # ht1
        self.assertEqual(std, fr.fid_bpw_map({}))
        custom = fr.fid_bpw_map({"fmt_ids": {"rtr3": 40, "rtr2p25": 41, "lm4": 14}})
        self.assertEqual(custom, {40: 3.0, 41: 2.25})

    def test_loop_aware_allocation(self):
        fr = self.fr
        lc = lambda layer, bpw: fr.lm_codec_for(layer, bpw, 6, 18)
        # Loop layers (6..17): LM2 only at <= 2.25 bpw.
        for layer in (6, 11, 17):
            self.assertEqual(lc(layer, 2.0), "lm2")
            self.assertEqual(lc(layer, 2.25), "lm2")
            self.assertEqual(lc(layer, 2.5), "lm3")
            self.assertEqual(lc(layer, 2.75), "lm3")
        # Outer layers (0..5, 18..23): LM2 up to 2.50 bpw.
        for layer in (0, 5, 18, 23):
            self.assertEqual(lc(layer, 2.25), "lm2")
            self.assertEqual(lc(layer, 2.5), "lm2")
            self.assertEqual(lc(layer, 2.75), "lm3")
            self.assertEqual(lc(layer, 4.0), "lm3")
        self.assertEqual(fr.lm_codec_for(10, 2.5, 6, 18, loop_thresh=2.5), "lm2")
        self.assertEqual(fr.lm_codec_for(0, 2.5, 6, 18, once_thresh=2.25), "lm3")

    def test_side_codecs_and_exp_meta(self):
        np, fr = self.np, self.fr
        bpw = fr.fid_bpw_map(None)
        fids = [9, 10, 5, 4, 10, 7, 9, 12]  # 2.25, 2.5, 3, 2, 2.5, nvfp4, 2.25, 3.5
        for layer, want in (
            (10, ["lm2", "lm3", "lm3", "lm2", "lm3", "lm3", "lm2", "lm3"]),
            (2, ["lm2", "lm2", "lm3", "lm2", "lm2", "lm3", "lm2", "lm3"]),
        ):
            codecs, meta = fr.side_lm_codecs(fids, layer, 6, 18, bpw)
            self.assertEqual(codecs, want)
            self.assertEqual(meta.dtype, np.uint32)
            n2 = n3 = 0
            for e, c in enumerate(codecs):
                self.assertEqual(int(meta[e]) & 1, int(c == "lm3"))
                self.assertEqual(int(meta[e]) >> 1, n3 if c == "lm3" else n2)
                if c == "lm3":
                    n3 += 1
                else:
                    n2 += 1
        with self.assertRaisesRegex(ValueError, "unknown LAMQ fid"):
            fr.side_lm_codecs([99], 0, 6, 18, bpw)

    def test_dequant_uses_fp16_levels_and_scales(self):
        np, fr = self.np, self.fr
        codes = self.codes(256, 4, rows=2)[0]
        sc = np.asarray([[0.5, 2.0, 1.0, 0.25], [1.5, 1.0, 3.0, 0.125]], dtype=np.float16)
        w = fr.lm_dequant_np(fr.pack_lm2_codes(codes), sc, 256, "lm2")
        lv = np.asarray(fr.LM2_LEVELS, dtype=np.float16).astype(np.float32)
        np.testing.assert_array_equal(w, lv[codes] * np.repeat(sc.astype(np.float32), 64, axis=-1))

    def test_cli_flags(self):
        fr = self.fr
        with patch.object(fr, "repack_all") as run:
            fr.main([])
        kw = run.call_args.kwargs
        self.assertEqual((kw["moe_codec"], kw["lm_loop_thresh"], kw["lm_once_thresh"]), ("lm_mix", 2.25, 2.5))
        with patch.object(fr, "repack_all") as run:
            fr.main(["--moe-codec", "q3", "--lm-loop-thresh", "2.0", "--lm-once-thresh", "3.0"])
        kw = run.call_args.kwargs
        self.assertEqual((kw["moe_codec"], kw["lm_loop_thresh"], kw["lm_once_thresh"]), ("q3", 2.0, 3.0))
        self.assertEqual((kw["moe_bits"], kw["moe_gs"]), (3, 128))
        with patch("sys.stderr", MagicMock()), self.assertRaises(SystemExit):
            fr.main(["--moe-codec", "q2"])


class Phase3RepackAndKernelSource(unittest.TestCase):
    """CPU-only: v3 repack helpers, CLI defaults, and the generated `hacc` kernel source."""

    def setUp(self):
        import numpy as np

        from inkbench import fast_model, fast_repack

        self.np, self.fm, self.fr = np, fast_model, fast_repack
        self.rng = np.random.default_rng(31337)

    def test_format_versions(self):
        fr = self.fr
        self.assertEqual(fr.FORMAT_VERSION_V3, "inkling2-fast-lm-v3")
        self.assertEqual(fr.format_version("lm_mix", "tiered", 3), fr.FORMAT_VERSION_V3)
        self.assertEqual(fr.format_version("q3", "tiered", 4), fr.FORMAT_VERSION_V3)
        self.assertEqual(fr.format_version("lm_mix", "q4", 3), fr.FORMAT_VERSION_V3)
        # Legacy layouts keep their tags.
        self.assertEqual(fr.format_version("lm_mix", "q4", 4), fr.FORMAT_VERSION_LM)
        self.assertEqual(fr.format_version("q3", "q4", 4), fr.FORMAT_VERSION)

    def test_head_tier_ends(self):
        fr = self.fr
        lamq = [25008, 50016, 75023, 100030, 125037, 150044, 175051, 200058]
        self.assertEqual(fr.head_tier_ends(lamq, 200058), (100030, 125037, 200058))
        # 5 buckets: tier 1 falls back to V // 8 rows after t0.
        self.assertEqual(fr.head_tier_ends([10, 20, 30, 40, 64], 64), (40, 48, 64))
        # Few buckets: halves / eighths of V.
        self.assertEqual(fr.head_tier_ends([10, 20, 64], 64), (32, 40, 64))
        self.assertEqual(fr.head_tier_ends((), 1000), (500, 625, 1000))
        # Tiny heads: tiers may be empty but stay ordered and within [0, V].
        self.assertEqual(fr.head_tier_ends((), 4), (2, 2, 4))
        self.assertEqual(fr.head_tier_ends((), 1), (0, 0, 1))
        for ends in ([5, 6, 7, 8, 9, 10, 11], [1, 2, 3, 99, 120]):
            t0, t1, V = fr.head_tier_ends(ends, 50)
            self.assertTrue(0 <= t0 <= t1 <= V == 50)

    def test_head_meta_fields(self):
        fr = self.fr
        self.assertEqual(fr.head_meta_fields("q4", 4, 64), {"head_codec": "q4", "head_bits": 4, "head_gs": 64})
        meta = fr.head_meta_fields("tiered", 4, 64, (100030, 125037, 200058))
        self.assertEqual(meta["head_codec"], "tiered")
        self.assertEqual(meta["head_tier_ends"], [100030, 125037, 200058])
        self.assertEqual(
            [meta[k] for k in ("head_t0_bits", "head_t0_gs", "head_t1_bits", "head_t1_gs", "head_t2_gs")],
            [4, 128, 3, 128, 64],
        )

    def test_cli_v3_defaults_and_legacy_flags(self):
        fr = self.fr
        with patch.object(fr, "repack_all") as run:
            fr.main([])
        kw = run.call_args.kwargs
        self.assertEqual((kw["attn_bits"], kw["attn_gs"], kw["head_codec"]), (4, 128, "tiered"))
        with patch.object(fr, "repack_all") as run:
            fr.main(["--attn-bits", "3"])
        kw = run.call_args.kwargs
        self.assertEqual((kw["attn_bits"], kw["attn_gs"], kw["head_codec"]), (3, 128, "tiered"))
        with patch.object(fr, "repack_all") as run:
            fr.main(["--attn-bits", "4", "--attn-gs", "64", "--head-codec", "q4", "--head-gs", "64"])
        kw = run.call_args.kwargs
        self.assertEqual((kw["attn_bits"], kw["attn_gs"], kw["head_codec"], kw["head_gs"]), (4, 64, "q4", 64))
        with patch("sys.stderr", MagicMock()), self.assertRaises(SystemExit):
            fr.main(["--head-codec", "lm2"])
        with self.assertRaisesRegex(ValueError, "head_codec"):
            fr.repack_all(Path("/nonexistent"), Path("/nonexistent2"), head_codec="q8")

    def test_dense_occupancy_and_dispatch(self):
        fm = self.fm
        self.assertEqual([fm.q3_dense_occupancy(t) for t in range(1, 9)], [(4, 1)] * 8)
        self.assertTrue(fm.hacc_ok(3, 2304, 128, 1))
        self.assertTrue(fm.hacc_ok(4, 3072, 64, 32))
        for args in ((4, 2304, 64, 33), (4, 2304, 64, 0), (8, 2304, 64, 4), (3, 2304, 96, 4), (3, 2300, 128, 4)):
            self.assertFalse(fm.hacc_ok(*args), args)

    def test_hacc_per_token_ops_independent_of_t_blk(self):
        """Token 0's op sequence at t_blk=8 is line-for-line the t_blk=1 sequence."""
        fm = self.fm
        for codec, gs in (("q4", 64), ("q4", 128), ("q3", 128), ("lm2", 64)):
            texts = {}
            for tb in (1, 8):
                src = []
                fm._emit_hacc_fn(src.append, codec, 2304, gs, tb)
                texts[tb] = src
            with self.subTest(codec=codec, gs=gs):
                tok0 = lambda lines: [ln for ln in lines if "hs0" in ln or "acc0" in ln]  # noqa: E731
                self.assertEqual(tok0(texts[8]), tok0(texts[1]))
                self.assertEqual(len(tok0(texts[1])), 1 + 1 + 8 + 1 + 3 + 1)
                body8 = "\n".join(texts[8])
                for u in (0, 7):
                    self.assertEqual(body8.count(f"hs{u} = fma(vh, "), 8)
                    self.assertEqual(body8.count(f"half4 hs{u} = half4(0.0h);"), 1)
                    self.assertEqual(
                        body8.count(f"acc{u} += (float(hs{u}.x) + float(hs{u}.y)) + (float(hs{u}.z) + float(hs{u}.w));"), 1
                    )
                    self.assertEqual(body8.count(f"acc{u} += simd_shuffle_xor(acc{u},"), 3)  # lpr = 8
                self.assertIn("#pragma clang loop unroll(disable)", body8)

    def test_hacc_unpack_matches_packers(self):
        """Evaluate the generated `half4` weight expressions in Python against the packers."""
        np, fm, fr = self.np, self.fm, self.fr

        def c_eval(expr, env):
            env = dict(env, half=lambda v: v, half4=lambda *a: tuple(a), fma=lambda v, s, b: v)
            return eval(re.sub(r"(\d+)u\b", r"\1", expr), {}, env)

        n = 2304
        # Q4 (MLX layout: weight j at bits 4*(j % 8) of word j // 8).
        c4 = self.rng.integers(0, 16, size=n, dtype=np.uint64)
        w4 = (c4.reshape(-1, 8) << (4 * np.arange(8, dtype=np.uint64))).sum(axis=1).astype(np.uint32)
        _, vex = fm._hacc_vexprs("q4", 1)
        for c in range(n // 32):
            ww = SimpleNamespace(**dict(zip("xyzw", (int(v) for v in w4[4 * c : 4 * c + 4]))))
            got = [x for q in range(8) for x in c_eval(vex[q], {"ww": ww, "sc_h": 1, "bi_h": 0})]
            np.testing.assert_array_equal(got, c4[32 * c : 32 * c + 32])
        # Q3 (MLX 3-bit layout == the LM3 96-bit triple layout).
        c3 = self.rng.integers(0, 8, size=n, dtype=np.uint8)
        w3 = fr.pack_lm3_codes(c3[None])[0]
        _, vex = fm._hacc_vexprs("q3", 2)
        for c in range(n // 32):
            env = {f"w{i}": int(w3[3 * c + i]) for i in range(3)}
            env.update(sc_h=1, bi_h=0)
            got = [x & 7 for q in range(8) for x in c_eval(vex[q], env)]
            np.testing.assert_array_equal(got, c3[32 * c : 32 * c + 32])
        # LM2 via kLM2_BYTE.
        c2 = self.rng.integers(0, 4, size=n, dtype=np.uint8)
        w2 = fr.pack_lm2_codes(c2[None])[0]
        table = fr.lm2_byte_table()
        lv = np.asarray(fr.LM2_LEVELS)
        _, vex = fm._hacc_vexprs("lm2", 1)
        for c in range(n // 32):
            bs = [SimpleNamespace(**{k: (int(w2[2 * c + i]) >> (8 * j)) & 0xFF for j, k in enumerate("xyzw")}) for i in range(2)]
            env = {"b0": bs[0], "b1": bs[1], "kLM2_BYTE": table, "sc_h": 1}
            got = [x for q in range(8) for x in c_eval(vex[q], env)]
            np.testing.assert_array_equal(got, lv[c2[32 * c : 32 * c + 32]])

    def test_split_qkv_row_blocks(self):
        fm = self.fm
        self.assertEqual((fm.QKV_ROWS, fm.K_ROWS, fm.V_ROWS), (8576, (3072, 4096), (4096, 5120)))
        # The fused kernel's input selection matches the fr.QKV_SLICES layout.
        self.assertEqual(self.fr.QKV_SLICES["k"], fm.K_ROWS)
        self.assertEqual(self.fr.QKV_SLICES["v"], fm.V_ROWS)
        self.assertEqual(self.fr.QKV_SLICES["o_gate"][1], fm.QKV_ROWS)

    def test_tier_partition_and_restore(self):
        np, fm = self.np, self.fm
        ends = [5, 5, 12]  # empty middle tier
        ord_idx = np.asarray([7, 0, 11, 4, 5, 2], dtype=np.int32)
        parts = fm._tier_partition(ord_idx, ends)
        self.assertEqual([p[0] for p in parts], [0, 2])
        np.testing.assert_array_equal(parts[0][1], [1, 3, 5])
        np.testing.assert_array_equal(parts[0][2], [0, 4, 2])
        np.testing.assert_array_equal(parts[1][1], [0, 2, 4])
        np.testing.assert_array_equal(parts[1][2], [2, 6, 0])
        perm = fm._restore_order([p[1] for p in parts])
        cat = np.concatenate([p[2] + (0 if p[0] == 0 else 5) for p in parts])
        np.testing.assert_array_equal(cat[perm], ord_idx)
        self.assertIsNone(fm._restore_order([np.arange(3), np.arange(3, 5)]))

    def test_tier_bits_gs(self):
        fm = self.fm
        arr = lambda *s: SimpleNamespace(shape=s)  # noqa: E731
        self.assertEqual(fm._tier_bits_gs(arr(10, 288), arr(10, 18), 2304), (4, 128))
        self.assertEqual(fm._tier_bits_gs(arr(10, 216), arr(10, 18), 2304), (3, 128))
        self.assertEqual(fm._tier_bits_gs(arr(10, 288), arr(10, 36), 2304), (4, 64))


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def shingles(text, n=6):
    words = normalize(text).split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class TrainingPromptsDisjoint(unittest.TestCase):
    def evaluation_prompts(self):
        from inkbench import study

        texts = [t for tasks in prompts.TASKS.values() for t in tasks]
        for split in ("dev", "smoke", "held"):
            texts.extend(text for _, _, text in prompts.suite(split))
        texts.append(study.REPLAY[2])
        texts.append(cli_default_prompt())
        return texts

    def test_all_thirty_training_prompts_are_disjoint(self):
        train = drafter_tune.TRAIN_PROMPTS
        self.assertEqual(len(train), 30)
        self.assertEqual(len({normalize(t) for t in train}), 30)
        held = self.evaluation_prompts()
        held_norm = [normalize(t) for t in held]
        held_shingles = set().union(*(shingles(t) for t in held))
        for prompt in train:
            p = normalize(prompt)
            with self.subTest(prompt=prompt[:60]):
                for h in held_norm:
                    self.assertNotEqual(p, h)
                    self.assertNotIn(h, p)
                    self.assertNotIn(p, h)
                self.assertFalse(shingles(prompt) & held_shingles)


def cli_default_prompt():
    for action in cli_parser_actions():
        if "--prompt" in action.option_strings:
            return action.default
    raise AssertionError("no --prompt default")


def cli_parser_actions():
    # Rebuild the CLI parser without running a command.
    captured = {}

    def fake_parse(self, *a, **kw):
        captured["actions"] = list(self._actions)
        raise Stop

    with patch("argparse.ArgumentParser.parse_args", fake_parse), patch("sys.argv", ["inkling"]):
        try:
            cli.main()
        except Stop:
            pass
    return captured["actions"]


METAL = os.environ.get("INK_METAL_TEST") == "1"


@unittest.skipUnless(METAL, "set INK_METAL_TEST=1 to run Metal bit-exactness tests")
class MetalKernelExactness(unittest.TestCase):
    """GPU checks: T=1 and batched/grouped kernels must agree to the bit, row by row."""

    def setUp(self):
        import mlx.core as mx
        import numpy as np

        from inkbench import fast_model, fast_repack

        self.mx, self.np, self.fm, self.fr = mx, np, fast_model, fast_repack
        self.rng = np.random.default_rng(20261218)

    def _x_f16(self, T, n):
        return self.np.asarray(self.rng.standard_normal((T, n)), dtype=self.np.float16)

    def test_metal_q4_dense_row_exact(self):
        np, mx, fm = self.np, self.mx, self.fm
        m, gs = 256, 64
        for n in (2304, 3072):
            wq = self.rng.integers(0, 2**32, size=(m, n // 8), dtype=np.uint64).astype(np.uint32)
            sc = (self.rng.uniform(0.002, 0.02, size=(m, n // gs))).astype(np.float16)
            bi = (-8.0 * sc.astype(np.float32) + self.rng.normal(0, 1e-3, size=sc.shape)).astype(np.float16)
            wq_mx, sc_mx, bi_mx = mx.array(wq), mx.array(sc), mx.array(bi)
            X = self._x_f16(8, n)

            def run(x):
                y = fm.qlinear_f32(mx.array(x), wq_mx, sc_mx, bi_mx, bits=4, gs=gs, exact_rows=True)
                mx.eval(y)
                return np.asarray(y)

            singles = [run(X[t : t + 1])[0] for t in range(8)]
            for t, y1 in enumerate(singles):
                self.assertEqual(y1.shape, (m,))
                self.assertTrue(np.all(np.isfinite(y1)), f"n={n} t={t}")
            for T in (2, 4, 8):
                yT = run(X[:T])
                self.assertEqual(yT.shape, (T, m))
                for t in range(T):
                    with self.subTest(n=n, T=T, t=t):
                        diff = float(np.max(np.abs(yT[t] - singles[t])))
                        self.assertEqual(diff, 0.0)
                        np.testing.assert_array_equal(yT[t].view(np.uint32), singles[t].view(np.uint32))

    @staticmethod
    def _routing(T):
        """Distinct 8 experts per token over 16 experts; per-expert counts cover 1..8 at T=8.

        Hot expert j (0..7) is used by tokens 0..7-j; token t fills its remaining t
        slots with cold experts 8..8+t-1 (shuffled within the token).
        """
        rows = []
        for t in range(T):
            hot = [j for j in range(8) if t < 8 - j]
            cold = list(range(8, 8 + t))
            ids = hot + cold
            rot = (3 * t) % 8
            rows.append(ids[rot:] + ids[:rot])
        return rows

    @staticmethod
    def _plan(routing, plan_cap=64):
        """Grouped plan: `[n_units, eid|cnt<<8 ..., pk0 ..., pk1 ...]`, up to 8 slots/unit."""
        by_e: dict[int, list[int]] = {}
        for t, ids in enumerate(routing):
            for j, e in enumerate(ids):
                by_e.setdefault(e, []).append(t * 8 + j)
        units = []
        for e in sorted(by_e):
            slots = by_e[e]
            for i in range(0, len(slots), 8):
                units.append((e, slots[i : i + 8]))
        plan = [0] * (1 + 3 * plan_cap)
        plan[0] = len(units)
        for u, (e, slots) in enumerate(units):
            pk0 = pk1 = 0
            for k, s in enumerate(slots):
                if k < 4:
                    pk0 |= s << (8 * k)
                else:
                    pk1 |= s << (8 * (k - 4))
            plan[1 + u] = e | (len(slots) << 8)
            plan[1 + plan_cap + u] = pk0
            plan[1 + 2 * plan_cap + u] = pk1
        return plan, units

    def test_metal_lm_mix_t1_vs_grouped_exact(self):
        np, mx, fm, fr = self.np, self.mx, self.fm, self.fr
        m, n_exp, rps, sg, plan_cap = 128, 16, 2, 4, 64
        is_lm3 = [e % 2 for e in range(n_exp)]  # interleave LM2 / LM3 experts
        lm2_ids = [e for e in range(n_exp) if not is_lm3[e]]
        lm3_ids = [e for e in range(n_exp) if is_lm3[e]]
        exp_meta = np.zeros(n_exp, dtype=np.uint32)
        for loc, e in enumerate(lm2_ids):
            exp_meta[e] = loc << 1
        for loc, e in enumerate(lm3_ids):
            exp_meta[e] = (loc << 1) | 1

        for n in (1152, 2304):
            c2 = self.rng.integers(0, 4, size=(len(lm2_ids), m, n), dtype=np.uint8)
            c3 = self.rng.integers(0, 8, size=(len(lm3_ids), m, n), dtype=np.uint8)
            lm2_wq = fr.pack_lm2_codes(c2)
            lm3_wq = fr.pack_lm3_codes(c3)
            lm2_sc = self.rng.uniform(0.005, 0.02, size=(len(lm2_ids), m, n // 64)).astype(np.float16)
            lm3_sc = self.rng.uniform(0.005, 0.02, size=(len(lm3_ids), m, n // 128)).astype(np.float16)
            dense = np.zeros((n_exp, m, n), dtype=np.float64)
            for loc, e in enumerate(lm2_ids):
                dense[e] = fr.lm_dequant_np(lm2_wq[loc], lm2_sc[loc], n, "lm2")
            for loc, e in enumerate(lm3_ids):
                dense[e] = fr.lm_dequant_np(lm3_wq[loc], lm3_sc[loc], n, "lm3")
            weights = [
                mx.array(lm2_wq.reshape(-1)),
                mx.array(lm2_sc.reshape(-1)),
                mx.array(lm3_wq.reshape(-1)),
                mx.array(lm3_sc.reshape(-1)),
                mx.array(exp_meta),
            ]

            t1, rpt = fm.make_t1_lm_mix_kernel(n, 64, 128, rps, sg)
            grp, rpt_g = fm.make_grouped_lm_mix_kernel(n, 64, 128, rps, sg, max_c=8)
            self.assertEqual(rpt, rpt_g)
            ntg = (m + rpt - 1) // rpt

            def run_t1(x_row, eids):
                y = t1(
                    inputs=[
                        mx.array(x_row.reshape(-1)),
                        *weights,
                        mx.array(np.asarray(eids, dtype=np.uint32)),
                        mx.array([m, 8], dtype=mx.uint32),
                    ],
                    grid=(ntg * sg * 32, 8, 1),
                    threadgroup=(sg * 32, 1, 1),
                    output_shapes=[(8, m)],
                    output_dtypes=[mx.float32],
                )[0]
                mx.eval(y)
                return np.asarray(y)

            for T in (4, 8):
                routing = self._routing(T)
                plan, units = self._plan(routing, plan_cap)
                counts = sorted({len(s) for _, s in units})
                if T == 8:
                    self.assertEqual(counts, list(range(1, 9)))  # hits c1..c8
                else:
                    self.assertGreaterEqual(max(counts), 4)
                X = self._x_f16(T, n)
                ns = T * 8
                y_grp = grp(
                    inputs=[
                        mx.array(X.reshape(-1)),
                        *weights,
                        mx.array(np.asarray(plan, dtype=np.uint32)),
                        mx.array([m, 8, 1 + plan_cap, 1 + 2 * plan_cap], dtype=mx.uint32),
                    ],
                    grid=(ntg * sg * 32, ns, 1),
                    threadgroup=(sg * 32, 1, 1),
                    output_shapes=[(ns, m)],
                    output_dtypes=[mx.float32],
                )[0]
                mx.eval(y_grp)
                y_grp = np.asarray(y_grp)
                for t in range(T):
                    y1 = run_t1(X[t], routing[t])
                    ref = np.stack([dense[e] @ X[t].astype(np.float64) for e in routing[t]])
                    with self.subTest(n=n, T=T, t=t):
                        got = y_grp[t * 8 : (t + 1) * 8]
                        self.assertEqual(float(np.max(np.abs(got - y1))), 0.0)
                        np.testing.assert_array_equal(got.view(np.uint32), y1.view(np.uint32))
                        self.assertLess(float(np.max(np.abs(y1 - ref))), 1e-3)

    # ------------------------------------------------------------------ Phase 3

    def _np(self, a):
        self.mx.eval(a)
        return self.np.asarray(a)

    def _assert_bits_equal(self, a, b, msg=""):
        np = self.np
        a, b = np.ascontiguousarray(np.asarray(a)), np.ascontiguousarray(np.asarray(b))
        self.assertEqual(a.shape, b.shape, msg)
        self.assertEqual(float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))), 0.0, msg)
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), msg)

    def _affine(self, m, n, bits, gs, scale=0.03):
        mx = self.mx
        w = mx.array(self.rng.normal(0.0, scale, size=(m, n)).astype(self.np.float16))
        return mx.quantize(w, group_size=gs, bits=bits)

    def _lm2(self, m, n, gs=64):
        np, mx, fr = self.np, self.mx, self.fr
        codes = self.rng.integers(0, 4, size=(m, n), dtype=np.uint8)
        sc = self.rng.uniform(0.005, 0.03, size=(m, n // gs)).astype(np.float16)
        return mx.array(fr.pack_lm2_codes(codes)), mx.array(sc), fr.lm_dequant_np(fr.pack_lm2_codes(codes), sc, n, "lm2")

    def _check_rows(self, run, X, ref=None, tol=None):
        """`run(X[:T])` rows equal `run(X[t:t+1])` bit-for-bit for T in 2, 4, 8, 12."""
        singles = [self._np(run(X[t : t + 1]))[0] for t in range(X.shape[0])]
        for T in (2, 4, 8, 12):
            yT = self._np(run(X[:T]))
            for t in range(T):
                with self.subTest(T=T, t=t):
                    self._assert_bits_equal(yT[t], singles[t])
        if ref is not None:
            got = self.np.stack(singles).astype(self.np.float64)
            rel = float(self.np.max(self.np.abs(got - ref)) / (self.np.max(self.np.abs(ref)) + 1e-12))
            self.assertLess(rel, tol)
        return singles

    def test_metal_mma_prefill_moe_matches_reference(self):
        """Expert bucketing plan + neural-accelerator prefill MoE (T > 32) vs an FP64 dequant reference."""
        np, mx, fm, fr = self.np, self.mx, self.fm, self.fr
        if not fm.nax_available():
            self.skipTest("Metal 4 matmul2d neural accelerators need an M5-class GPU")
        from runtime_mlx.inkling import fast_kernels as fk

        n_exp, m = 128, 128
        is_lm3 = [(e * 7) % 3 == 0 for e in range(n_exp)]
        lm2_ids = [e for e in range(n_exp) if not is_lm3[e]]
        lm3_ids = [e for e in range(n_exp) if is_lm3[e]]
        exp_meta = np.zeros(n_exp, dtype=np.uint32)
        for loc, e in enumerate(lm2_ids):
            exp_meta[e] = loc << 1
        for loc, e in enumerate(lm3_ids):
            exp_meta[e] = (loc << 1) | 1
        for n, x_div in ((2304, 8), (1152, 1)):
            c2 = self.rng.integers(0, 4, size=(len(lm2_ids), m, n), dtype=np.uint8)
            c3 = self.rng.integers(0, 8, size=(len(lm3_ids), m, n), dtype=np.uint8)
            lm2_wq, lm3_wq = fr.pack_lm2_codes(c2), fr.pack_lm3_codes(c3)
            lm2_sc = self.rng.uniform(0.005, 0.02, size=(len(lm2_ids), m, n // 64)).astype(np.float16)
            lm3_sc = self.rng.uniform(0.005, 0.02, size=(len(lm3_ids), m, n // 128)).astype(np.float16)
            dense = np.zeros((n_exp, m, n), dtype=np.float64)
            for loc, e in enumerate(lm2_ids):
                dense[e] = fr.lm_dequant_np(lm2_wq[loc], lm2_sc[loc], n, "lm2")
            for loc, e in enumerate(lm3_ids):
                dense[e] = fr.lm_dequant_np(lm3_wq[loc], lm3_sc[loc], n, "lm3")
            weights = [
                mx.array(lm2_wq.reshape(-1)), mx.array(lm2_sc.reshape(-1)),
                mx.array(lm3_wq.reshape(-1)), mx.array(lm3_sc.reshape(-1)), mx.array(exp_meta),
            ]
            mma = fm.make_nax_lm_mix_kernel(n)
            for T in (64, 128, 256):
                ns = T * 8
                # Skewed routing: a few hot experts (> 32 slots -> several units) and a cold tail.
                hot = self.rng.choice(n_exp, size=6, replace=False)
                eids = np.empty((T, 8), dtype=np.uint32)
                for t in range(T):
                    pool = np.concatenate([hot, self.rng.choice(n_exp, size=16, replace=False)])
                    eids[t] = np.unique(pool)[self.rng.permutation(len(np.unique(pool)))[:8]]
                eids_flat = eids.reshape(-1)
                plan, sorted_slots, mu = fm.expert_bucket_plan(mx.array(eids_flat))
                p, srt = np.asarray(plan), np.asarray(sorted_slots)
                n_units = int(p[0])
                self.assertLessEqual(n_units, mu)
                seen = []
                for uu in range(n_units):
                    e, st, c = int(p[1 + uu]), int(p[1 + mu + uu]), int(p[1 + 2 * mu + uu])
                    self.assertTrue(1 <= c <= fm.MMA_UNIT)
                    slots = srt[st : st + c]
                    self.assertTrue(np.all(eids_flat[slots] == e))
                    seen.extend(slots.tolist())
                self.assertEqual(sorted(seen), list(range(ns)))
                if T >= 128:  # hot experts split into several full units
                    self.assertGreater(sum(int(p[1 + 2 * mu + uu]) == fm.MMA_UNIT for uu in range(n_units)), 0)

                X = self._x_f16(ns // x_div, n)
                y = mma(
                    inputs=[mx.array(X.reshape(-1)), *weights, plan, sorted_slots, fk._u32(m, x_div, mu)],
                    grid=(((m + fm.NAX_ROWS - 1) // fm.NAX_ROWS) * 128, mu, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(ns, m)],
                    output_dtypes=[mx.float32],
                )[0]
                y = self._np(y).astype(np.float64)
                src = np.arange(ns) // x_div
                ref = np.einsum("smn,sn->sm", dense[eids_flat], X[src].astype(np.float64))
                with self.subTest(n=n, T=T):
                    self.assertTrue(np.all(np.isfinite(y)))
                    rel = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
                    self.assertLess(rel, 1e-5)
                    cos = float(np.sum(y * ref) / (np.linalg.norm(y) * np.linalg.norm(ref)))
                    self.assertGreater(cos, 0.999999)

    def test_metal_hacc_dense_row_exact(self):
        """Q4 / Q3 / LM2 `hacc` dense kernels: T=1 vs T=2..12 to the bit, close to fp64 reference."""
        np, mx, fm = self.np, self.mx, self.fm
        m = 300  # not a multiple of rows-per-threadgroup
        for n in (2304, 3072):
            X = self._x_f16(12, n)
            for bits, gs in ((4, 64), (4, 128), (3, 128)):
                wq, sc, bi = self._affine(m, n, bits, gs)
                dense = np.asarray(mx.dequantize(wq, sc, bi, group_size=gs, bits=bits).astype(mx.float32)).astype(np.float64)
                with self.subTest(n=n, bits=bits, gs=gs):
                    self._check_rows(
                        lambda x: fm.qlinear_f32(mx.array(x), wq, sc, bi, bits=bits, gs=gs, exact_rows=True),
                        X, X.astype(np.float64) @ dense.T, 2e-2,
                    )
            wq2, sc2, dense2 = self._lm2(m, n)
            with self.subTest(n=n, codec="lm2"):
                self._check_rows(lambda x: fm.lm2_linear_f32(mx.array(x), wq2, sc2, gs=64), X,
                                 X.astype(np.float64) @ dense2.T.astype(np.float64), 2e-2)

    def test_metal_fused_split_qkv_exact(self):
        """1-launch split QKV == the 3 dense projections it replaces, bit-for-bit, and T=1 vs T=8."""
        np, mx, fm = self.np, self.mx, self.fm
        n = 2304
        for bits, gs in ((3, 128), (4, 64)):
            wq, sc, bi = self._affine(fm.QKV_ROWS, n, bits, gs)
            xs = [self._x_f16(8, n) for _ in range(3)]

            def fused(T, t0=0):
                return self._np(fm.fused_split_qkv_f32(*(mx.array(x[t0 : t0 + T]) for x in xs), wq, sc, bi, bits=bits, gs=gs))

            def dense(x):
                return self._np(fm.qlinear_f32(mx.array(x), wq, sc, bi, bits=bits, gs=gs, exact_rows=True))

            y8 = fused(8)
            yq, yk, yv = (dense(x) for x in xs)
            want = np.concatenate([yq[:, :3072], yk[:, 3072:4096], yv[:, 4096:5120], yq[:, 5120:]], axis=1)
            with self.subTest(bits=bits):
                self._assert_bits_equal(y8, want)
                for t in range(8):
                    self._assert_bits_equal(fused(1, t)[0], y8[t])

    def _tiered_base(self, V=1000, ends=(400, 600), n=2304):
        """Synthetic tiered lm_head arrays (`lm_head.t*`, order, inv_order, tier_ends)."""
        np, mx, fr = self.np, self.mx, self.fr
        e0, e1 = ends
        W = self.rng.normal(0.0, 0.03, size=(V, n)).astype(np.float32)
        order = self.rng.permutation(V).astype(np.int32)
        inv = np.empty(V, dtype=np.int32)
        inv[order] = np.arange(V, dtype=np.int32)
        base = {}

        def put(prefix, arrs, names, cols):
            if arrs is None:
                arrs = [mx.zeros((1, c), dtype=d) for c, d in cols]
            for nm, a in zip(names, arrs):
                base[f"lm_head.{prefix}.{nm}"] = a

        put("t0", mx.quantize(mx.array(W[:e0].astype(np.float16)), group_size=128, bits=4), ("wq", "sc", "bi"), None)
        put("t1", mx.quantize(mx.array(W[e0:e1].astype(np.float16)), group_size=128, bits=3) if e1 > e0 else None,
            ("wq", "sc", "bi"), [(n * 3 // 32, mx.uint32), (n // 128, mx.float16), (n // 128, mx.float16)])
        put("t2", fr.quantize_pack_lm2(mx.array(W[e1:]), 64), ("wq", "sc"), None)
        base["lm_head.order"] = mx.array(order)
        base["lm_head.inv_order"] = mx.array(inv)
        base["lm_head.bucket_order"] = mx.array(order)
        base["lm_head.tier_ends"] = mx.array(np.asarray([e0, e1, V], dtype=np.int32))
        mx.eval(*base.values())
        return base, order, inv

    def test_metal_tiered_lm_head_logits_and_argmax(self):
        np, mx, fm = self.np, self.mx, self.fm
        for ends in ((400, 600), (400, 400)):  # second: empty Tier 1 placeholder
            base, order, inv = self._tiered_base(ends=ends)
            head = fm.FastLMHead(base, 30.0, 2304, exact_rows=True)
            self.assertEqual(head.head_codec, "tiered")
            self.assertEqual((head.t0_bits, head.t0_gs, head.t1_bits, head.t1_gs, head.t2_gs), (4, 128, 3, 128, 64))
            self.assertEqual((head.t0_end, head.t1_end, head.vocab_size), (*ends, 1000))
            # Steer tokens toward rows in every tier (incl. tier boundaries).
            rows = [0, ends[0] - 1, ends[0], ends[1], 999, 517, 3, 870]
            w_ord = np.asarray(head._dequant_ord_rows(np.asarray(rows, dtype=np.int32)).astype(mx.float32))
            X = (w_ord / np.linalg.norm(w_ord, axis=1, keepdims=True) * 8.0).astype(np.float16)
            X = X + self._x_f16(8, 2304) * np.float16(0.05)
            h = mx.array(X.astype(np.float32))[None]

            with self.subTest(ends=ends, check="ordered rows exact"):
                ordered = self._np(head.ordered_logits(h))[0]
                for t in range(8):
                    self._assert_bits_equal(ordered[t], self._np(head.ordered_logits(h[:, t : t + 1]))[0, 0])
            with self.subTest(ends=ends, check="canonical scatter"):
                raw = self._np(head._raw_logits(h[0]))
                self._assert_bits_equal(raw, ordered[:, inv])
            with self.subTest(ends=ends, check="argmax"):
                am8 = self._np(head.argmax(h))[0]
                am1 = [int(self._np(head.argmax(h[:, t : t + 1]))[0, 0]) for t in range(8)]
                self.assertEqual(am8.tolist(), am1)
                self.assertEqual(am8.tolist(), order[np.argmax(ordered, axis=-1)].tolist())
                self.assertEqual(am8.tolist(), np.argmax(self._np(head(h))[0], axis=-1).tolist())
                self.assertEqual(am8.tolist(), order[rows].tolist())  # steering landed in each tier
                # T > 8 chunks, and T > 32 falls back to logits.
                h40 = mx.concatenate([h] * 5, axis=1)
                self.assertEqual(self._np(head.argmax(h40))[0].tolist(), am8.tolist() * 5)
                self.assertEqual(self._np(head.argmax(h40[:, :24]))[0].tolist(), am8.tolist() * 3)

    def test_metal_legacy_q4_head_fused_argmax(self):
        np, mx, fm = self.np, self.mx, self.fm
        wq, sc, bi = self._affine(777, 2304, 4, 64)
        base = {"lm_head.wq": wq, "lm_head.sc": sc, "lm_head.bi": bi}
        head = fm.FastLMHead(base, 30.0, 2304, bits=4, gs=64, exact_rows=True)
        self.assertEqual(head.head_codec, "q4")
        h = mx.array(self._x_f16(8, 2304).astype(np.float32))[None]
        want = np.argmax(self._np(head._raw_logits(h[0])), axis=-1)
        self.assertEqual(self._np(head.argmax(h))[0].tolist(), want.tolist())
        sel = np.asarray([5, 700, 2, 2], dtype=np.int32)
        got = head.extract_shortlist_rows(sel, bits=4, gs=64)
        for a, b in zip(got[:3], (wq, sc, bi)):
            self._assert_bits_equal(self._np(a), self._np(b)[sel])
        self.assertEqual(self._np(got[3]).tolist(), sel.tolist())

    def test_metal_extract_shortlist_rows(self):
        np, mx, fm = self.np, self.mx, self.fm
        base, order, inv = self._tiered_base()
        head = fm.FastLMHead(base, 30.0, 2304, exact_rows=True)
        t0w = [self._np(a) for a in head.t0]
        all_t0 = order[[3, 0, 399, 10]]
        mixed = order[[3, 450, 999, 0, 650, 599, 400]]  # tiers 0, 1, 2, 0, 2, 1, 1
        # Zero-copy Tier 0 gather.
        wq, sc, bi, sel = head.extract_shortlist_rows(all_t0, bits=4, gs=128)
        for a, b in zip((wq, sc, bi), t0w):
            self._assert_bits_equal(self._np(a), b[inv[all_t0]])
        self.assertEqual(self._np(sel).tolist(), all_t0.tolist())
        # Mixed tiers: Tier 0 rows untouched, others requantized from their own codec, in order.
        wq, sc, bi, sel = head.extract_shortlist_rows(mixed, bits=4, gs=128)
        ordi = inv[mixed]
        ref = mx.quantize(head._dequant_ord_rows(ordi), group_size=128, bits=4)
        for k, (a, r) in enumerate(zip((wq, sc, bi), ref)):
            a, r = self._np(a), self._np(r)
            for i, o in enumerate(ordi):
                self._assert_bits_equal(a[i], t0w[k][o] if o < 400 else r[i])
        # Other (bits, gs): everything requantized; dequant stays close to the source rows.
        wq, sc, bi, _ = head.extract_shortlist_rows(mixed, bits=4, gs=64)
        deq = self._np(mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32))
        src = self._np(head._dequant_ord_rows(ordi).astype(mx.float32))
        self.assertLess(float(np.max(np.abs(deq - src))), 0.05)
        # Draft head helpers keep working in tiered mode.
        entry = head._ensure_draft_head(shortlist_ids=mixed)
        self.assertEqual(entry[4], 4)
        self.assertEqual(self._np(entry[3]).tolist(), sorted(mixed.tolist()))
        with self.assertRaises(ValueError):
            head.extract_shortlist_rows([1000])

    # ---- conv history kernels

    def _conv_cases(self):
        self.fm._ensure_upstream()
        from runtime_mlx.inkling import fast_kernels as fk

        yield 2, None, "linear2"
        yield 5, None, "linear5"
        yield 8, None, "linear8"
        yield 20, None, "linear20"  # upstream float4-tiled MoE path
        for parents in ((-1, 0, 0, 1, 1, 2, 5, 3), (-1, 0, 1, 2, 3)):
            yield len(parents), fk.make_tree_spec(parents)["lag_mx"], f"tree{len(parents)}"

    def _f32(self, *shape, scale=1.0):
        return self.mx.array((self.rng.standard_normal(shape) * scale).astype(self.np.float32))

    def _check_hist(self, hist, prev, raw, T, new_prev=None):
        np = self.np
        want = np.concatenate([self._np(prev).reshape(1, 3, -1), self._np(raw).reshape(1, T, -1)], axis=1)
        self._assert_bits_equal(self._np(hist), want)
        if new_prev is not None:
            self._assert_bits_equal(self._np(hist)[:, T : T + 3], self._np(new_prev))

    def test_metal_hist_conv_kernels_match_upstream(self):
        mx, fm = self.mx, self.fm
        fm._ensure_upstream()
        from runtime_mlx.inkling import fast_kernels as fk

        for T, lag, name in self._conv_cases():
            kp, vp = self._f32(1, 3, 1024), self._f32(1, 3, 1024)
            kw, vw = self._f32(4, 1024, scale=0.3), self._f32(4, 1024, scale=0.3)
            with self.subTest(kernel="qkv_rel_prep_sliding", case=name):
                y = self._f32(T, 8576)
                qs, rs = self._f32(3072, scale=0.5), self._f32(384, scale=0.5)
                ref = fk.qkv_rel_prep_sliding_fused(y, qs, rs, kp, kw, vp, vw, T, 4.0, 2.0, tree_lag=lag)
                got = fm.qkv_rel_prep_sliding_hist(y, qs, rs, kp, kw, vp, vw, T, 4.0, 2.0, tree_lag=lag)
                for a, b in zip(got[:3], ref[:3]):
                    self._assert_bits_equal(self._np(a), self._np(b))
                self._check_hist(got[3], kp, y[:, 3072:4096], T, ref[3])
                self._check_hist(got[4], vp, y[:, 4096:5120], T, ref[4])
            with self.subTest(kernel="kv_sconv4_norm", case=name):
                kr, vr = self._f32(T, 1024), self._f32(T, 1024)
                ref = fk.kv_sconv4_norm_fused(kp, kr, kw, vp, vr, vw, T, 4.0, tree_lag=lag)
                got = fm.kv_sconv4_norm_hist(kp, kr, kw, vp, vr, vw, T, 4.0, tree_lag=lag)
                self._assert_bits_equal(self._np(got[0]), self._np(ref[0]))
                self._check_hist(got[1], kp, kr, T, ref[1])
                self._check_hist(got[2], vp, vr, T, ref[2])
            with self.subTest(kernel="kv_dyn_sconv4_norm", case=name):
                kr, vr = self._f32(T, 1024), self._f32(T, 1024)
                ki, vi = self._f32(T, 2304), self._f32(T, 2304)
                kst, vst = self._f32(4, 1024, scale=0.3), self._f32(4, 1024, scale=0.3)
                kpr = self._f32(32, 2304, scale=0.01).astype(mx.float16)
                vpr = self._f32(32, 2304, scale=0.01).astype(mx.float16)
                args = (kp, kr, ki, kst, kpr, vp, vr, vi, vst, vpr, T, 4.0)
                ref = fk.kv_dyn_sconv4_norm_fused(*args, tree_lag=lag)
                got = fm.kv_dyn_sconv4_norm_hist(*args, tree_lag=lag)
                self._assert_bits_equal(self._np(got[0]), self._np(ref[0]))
                self._check_hist(got[1], kp, kr, T, ref[1])
                self._check_hist(got[2], vp, vr, T, ref[2])
            for with_res in (False, True):
                with self.subTest(kernel="short_conv4_res", res=with_res, case=name):
                    prev, x, w = self._f32(1, 3, 2304), self._f32(T, 2304), self._f32(4, 2304, scale=0.3)
                    res = self._f32(T, 2304) if with_res else None
                    ref = fk.short_conv4_res_fused(prev, x, w, T, 2304, residual=res, tree_lag=lag)
                    got = fm.short_conv4_res_hist(prev, x, w, T, 2304, residual=res, tree_lag=lag)
                    self._assert_bits_equal(self._np(got[0]), self._np(ref[0]))
                    self._check_hist(got[1], prev, x, T, ref[1])
            if lag is not None and T > 16:
                continue  # upstream tree MoE conv supports T <= 16 only
            with self.subTest(kernel="moe_wsum_sconv4_res", case=name):
                y_dn = self._f32(T * 8, 2304)
                w_np = self.rng.uniform(0.0, 0.3, size=T * 8).astype(self.np.float32)
                w_np[::5] = 0.0  # skipped slots
                w_norm = mx.array(w_np)
                prev, cw, res = self._f32(1, 3, 2304), self._f32(4, 2304, scale=0.3), self._f32(T, 2304)
                ref = fk.moe_wsum_sconv4_res_fused(y_dn, w_norm, prev, cw, res, T, tree_lag=lag)
                got = fm.moe_wsum_sconv4_res_hist(y_dn, w_norm, prev, cw, res, T, tree_lag=lag)
                self._assert_bits_equal(self._np(got[0]), self._np(ref[0]))
                self._check_hist(got[1], prev, ref[2], T, ref[1])

    def _bare_cache(self):
        fm = self.fm
        fm._ensure_upstream()
        from runtime_mlx.inkling.model import Inkling2Cache

        c = object.__new__(Inkling2Cache)
        c._fast = False
        c.keys = [None]
        c._spec_kv_full = [None]
        c.cfg = SimpleNamespace(sliding_window_size=1024)
        c.conv_states = [[None] * 4]
        c._spec_conv_pair = [[None] * 4]
        c._spec_conv_full = [[None] * 4]
        c.seq_len = 0
        c.begin_spec_verify()
        return c

    def test_metal_hist_commit_matches_set_conv_after(self):
        """`_set_conv_hist` + commit_{spec,tree}_verify == `set_conv_after` + commit, to the bit."""
        np, mx, fm = self.np, self.mx, self.fm
        T, C = 8, 64
        prev, x = self._f32(1, 3, C), self._f32(1, T, C)
        full = mx.concatenate([prev, x], axis=1)
        new_prev = full[:, T : T + 3]
        commits = [("spec", k) for k in range(1, T + 1)] + [
            ("tree", p) for p in ([0, 2], [0, 2, 5], [0, 1, 3, 4], [0, 2, 5, 6], [0])
        ]
        for kind, arg in commits:
            a, b = self._bare_cache(), self._bare_cache()
            a.set_conv_after(0, 1, prev, x, new_prev)
            fm._set_conv_hist(b, 0, 1, full, T)
            self.assertTrue(fm._hist_mode(b, T))
            self._assert_bits_equal(self._np(b.conv_states[0][1]), self._np(new_prev))
            for c in (a, b):
                if kind == "spec":
                    c.commit_spec_verify(arg, T)
                else:
                    c.commit_tree_verify(arg, T)
            with self.subTest(kind=kind, arg=arg):
                self.assertIsNone(b._spec_conv_full[0][1])
                self._assert_bits_equal(self._np(b.conv_states[0][1]), self._np(a.conv_states[0][1]))
                self.assertFalse(fm._hist_mode(b, T))


if __name__ == "__main__":
    unittest.main()
