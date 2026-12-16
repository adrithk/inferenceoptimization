import json
import tempfile
import unittest
from pathlib import Path

from inkbench.overhead import CONDITIONS, name, report


def sample():
    return dict(
        at=0.0,
        monotonic=0.0,
        thermal="nominal",
        swap_mb=0.0,
        swapouts=0,
        swapins=0,
        pageouts=0,
        compressed_pages=0,
        power="AC",
        process=dict(pageins=0, disk_read_bytes=0, footprint_bytes=1, resident_bytes=1),
    )


def trial(prompt, mode, controls, seconds, rounds, ids_hash, first=None):
    return dict(
        prompt_id=prompt,
        category="code",
        context=40,
        mode=mode,
        controls=list(controls),
        ids_hash=ids_hash,
        first_difference=first,
        ttft_s=0.5,
        decode_s=seconds,
        decode_tokens=100,
        rounds=rounds,
        verifications=rounds,
        positions=4 * rounds,
        calls={c: 48 * rounds for c in controls},
        tps=100 / seconds,
        before=sample(),
        after=sample(),
        issues=[],
    )


class OverheadTests(unittest.TestCase):
    def test_names_are_distinct(self):
        self.assertEqual(len({name(c) for c in CONDITIONS}), len(CONDITIONS))

    def test_round_time_ratios(self):
        rows = [dict(stage="load", diagnostic=True)]
        for p in ("code-0", "prose-0"):
            rows += [
                trial(p, "serial", (), 5.0, 100, p),
                trial(p, "serial", (), 5.0, 100, p),
                trial(p, "linear4", (), 4.0, 40, "other", first=10),
                trial(p, "linear4", ("experts",), 8.0, 40, p),
            ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "o.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            result = report(path)
            self.assertAlmostEqual(result["serial"]["decode_tps"], 20.0)
            table = {r["controls"]: r for r in result["corrections"]}
            self.assertAlmostEqual(table["experts"]["round_time_vs_native"], 2.0)
            self.assertEqual(table["experts"]["exact"], 2)
            self.assertEqual(table["native"]["exact"], 0)
            self.assertAlmostEqual(table["experts"]["over_serial"], 12.5 / 20)
            rows[3]["first_difference"] = None
            path.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                report(path)


if __name__ == "__main__":
    unittest.main()
