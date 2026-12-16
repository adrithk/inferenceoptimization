import ctypes
import sys
import unittest

from inkbench import host
from inkbench.results import condition
from inkbench.study import collect


class ProcessSample(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "Darwin rusage required")
    def test_darwin_usage(self):
        self.assertEqual(ctypes.sizeof(host._UsageV2), 160)
        before = host.process_memory()
        after = host.process_memory()
        for k in ("pageins", "disk_read_bytes"):
            self.assertGreaterEqual(after[k], before[k])
        for k in ("footprint_bytes", "resident_bytes"):
            self.assertGreater(after[k], 0)

    @staticmethod
    def snapshot():
        return dict(
            thermal="nominal",
            power="AC",
            swap_mb=0,
            swapins=0,
            swapouts=0,
            pageouts=0,
            process=dict(
                pageins=5,
                disk_read_bytes=1024,
                resident_bytes=4096,
                footprint_bytes=2048,
            ),
        )

    def test_global_exclusion_still_applies_when_local_pageins_flat(self):
        a, b = self.snapshot(), self.snapshot()
        b["pageouts"] += 1
        result = condition(dict(before=a, after=b, issues=host.issues(a, b)))
        self.assertEqual(result["process"]["pageins"], 0)
        self.assertEqual(result["issues"], ["pageouts"])

    def test_delta_is_interval_specific(self):
        a, b = self.snapshot(), self.snapshot()
        b["process"]["disk_read_bytes"] += 4096
        row = dict(before=a, after=b, issues=[])
        self.assertEqual(condition(row)["process"]["disk_read_bytes"], 4096)
        b["process"]["pageins"] -= 1
        with self.assertRaises(ValueError):
            condition(row)

    def test_bad_modes_rejected_before_model_load(self):
        with self.assertRaisesRegex(ValueError, "serial only"):
            collect(None, drafter="none", modes=["serial"], long_modes=["upstream"])
        with self.assertRaisesRegex(ValueError, "serial only"):
            collect(None, drafter="none", modes=["linear4"], long_modes=["serial"])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            collect(None, idle_seconds=-1)

    def test_control_reproduces_reference(self):
        import json
        from inkbench import ROOT

        def serial_hash(name):
            data = json.loads((ROOT / f"evidence/m5/{name}.json").read_text())
            return {
                row["ids_hash"]
                for row in data["observations"]
                if row["mode"] == "serial" and row["stage"] == "repeat"
            }

        self.assertEqual(len(serial_hash("serial-only")), 1)
        self.assertEqual(serial_hash("serial-only"), serial_hash("default"))

    def test_sleep_or_clock_adjustment(self):
        a, b = self.snapshot(), self.snapshot()
        a.update(at=1000.0, monotonic=5.0)
        b.update(at=1004.0, monotonic=9.0)
        self.assertEqual(host.issues(a, b), [])
        b["at"] += 20
        self.assertEqual(host.issues(a, b), ["clock_gap"])
        b["at"] -= 40
        self.assertEqual(host.issues(a, b), ["clock_gap"])

    def test_legacy_unexplained_interval_is_quarantined(self):
        from inkbench.results import trial_condition

        a, b = self.snapshot(), self.snapshot()
        a.update(at=5.0)
        b.update(at=30.0)
        row = dict(before=a, after=b, ttft_s=1.0, decode_s=4.0, issues=[], valid=True)
        result = trial_condition(row)
        self.assertEqual(result["unaccounted_wall_s"], 20.0)
        self.assertFalse(result["valid"])
        self.assertEqual(result["issues"], ["wall_gap"])
        self.assertEqual(row["issues"], [])
        b.update(pageouts=5)
        with self.assertRaisesRegex(ValueError, "counters"):
            trial_condition(row)

    def test_copy_control_uses_inference_build(self):
        import json
        import statistics
        from inkbench import ROOT

        root = ROOT / "evidence/m5"
        copy = json.loads((root / "bandwidth.json").read_text())
        machine = json.loads((root / "default.json").read_text())["setup"]["machine"]
        self.assertEqual(copy["mlx"], machine["mlx"])
        self.assertEqual(copy["device"]["device_name"], machine["chip"])
        for size in copy["results"]:
            medians = []
            for run in size["trials"]:
                self.assertEqual(run["mib"], size["mib"])
                self.assertEqual(len(run["samples"]), 11)
                medians.append(statistics.median(run["samples"]))
                self.assertAlmostEqual(medians[-1], run["median_GBs"])
            self.assertEqual(len(medians), 3)
            self.assertAlmostEqual(statistics.median(medians), size["median_GBs"])
