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
