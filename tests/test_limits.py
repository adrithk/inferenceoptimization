import json
import tempfile
import unittest
from pathlib import Path

from inkbench.engine import digest
from inkbench.limits import ladder_report, pressure, soak_report


def sample(
    t, pageouts=0, swap=100.0, swapouts=0, pageins=0, reads=0, thermal="nominal"
):
    return dict(
        at=1000.0 + t,
        monotonic=t,
        thermal=thermal,
        swap_mb=swap,
        swapouts=swapouts,
        swapins=0,
        pageouts=pageouts,
        compressed_pages=0,
        power="Now drawing from 'AC Power'",
        process=dict(
            pageins=pageins,
            disk_read_bytes=reads,
            footprint_bytes=9_200_000_000,
            resident_bytes=9_000_000_000,
        ),
    )


def run(t, ctx, ids, tps=20.0, ttft=0.5, after=None, **extra):
    from inkbench import host

    decode_s = (len(ids) - 1) / tps
    a = sample(t)
    b = after or sample(t + ttft + decode_s)
    b["at"], b["monotonic"] = a["at"] + ttft + decode_s, t + ttft + decode_s
    issues = host.issues(a, b)
    row = dict(
        device_key="key",
        diagnostic=False,
        mode="serial",
        prefill_chunk=32,
        context=ctx,
        max_tokens=len(ids),
        ids=ids,
        ids_hash=digest(ids),
        prompt_hash=digest([ctx]),
        ttft_s=ttft,
        prompt_tps=ctx / ttft,
        decode_tokens=len(ids) - 1,
        decode_s=decode_s,
        tps=tps,
        peak_mb=9100.0,
        before=a,
        after=b,
        issues=issues,
        valid=not issues,
    )
    row["pressure"] = pressure(row)
    row.update(extra)
    return row


def load(kind, **settings):
    return dict(
        stage="load",
        kind=kind,
        seconds=5.0,
        before=sample(0),
        after=sample(0),
        issues=[],
        machine={},
        device_key="key",
        drafter="none",
        chunk=32,
        recommended_bytes=1,
        resident_mlx_bytes=1,
        **settings,
    )


def write(rows):
    temp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    with temp:
        for r in rows:
            print(json.dumps(r), file=temp)
    return Path(temp.name)


class LimitTests(unittest.TestCase):
    def test_complete_ac_run_is_still_disqualified_by_paging(self):
        from inkbench import ROOT, host
        from inkbench.limits import rate

        folder = ROOT / "evidence/m5"
        ac = json.loads((folder / "soak-ac.json").read_text())
        battery = json.loads((folder / "soak.json").read_text())
        runs = ac["runs"]
        self.assertTrue(ac["setup"]["require_ac"])
        self.assertTrue(ac["summary"]["completed_window"])
        self.assertFalse(battery["summary"]["completed_window"])
        self.assertEqual(len(runs), 84)
        self.assertEqual({r["power"] for r in runs}, {host.AC})
        self.assertEqual(
            {r["ids_hash"] for r in runs}, {battery["runs"][0]["ids_hash"]}
        )
        self.assertTrue(
            all(
                r["exact"] and "pageouts" in r["issues"] and not r["valid"]
                for r in runs
            )
        )
        self.assertIsNone(ac["summary"]["decode_tps_clean"])
        self.assertAlmostEqual(ac["summary"]["decode_tps_all"], rate(runs))
        self.assertEqual(len(ac["windows"]), 4)
        for w in ac["windows"]:
            t = w["start_s"]
            subset = [r for r in runs if t <= r["start_s"] < t + 300]
            self.assertEqual(w["runs"], len(subset))
            self.assertAlmostEqual(w["decode_tps_all"], rate(subset))

    def test_study_exports_require_one_revision_and_a_consistent_power_source(self):
        from inkbench import host, results, study

        modes = ["serial", "exact-linear4"]
        meta = load(
            "study",
            modes=modes,
            stock_head=False,
            tokens=3,
            reps=1,
            aa=0,
            replay=0,
            contexts=[],
            require_ac=True,
        )
        meta["drafter"] = "default"
        rows = [meta]
        for i, (rep, (pid, _, _), mode) in enumerate(study.schedule(1, modes)):
            r = run(
                i,
                128,
                [1, 2, 3],
                stage="screen",
                prompt_id=pid,
                rep=rep,
                mode=mode,
                difference=None,
                prompt_hash=digest(pid),
            )
            if mode == "serial":
                rows.insert(1, dict(r, stage="reference", valid=False))
            else:
                r["verifier_revision"] = "a" * 64
            rows.append(r)
        exported = results.screen(write(rows))
        self.assertEqual(exported["setup"]["verifier_revision"], "a" * 64)
        self.assertTrue(exported["setup"]["require_ac"])
        self.assertNotIn('"ids":', json.dumps(exported))
        rows[0]["before"]["power"] = "Battery"
        with self.assertRaises(host.PowerError):
            results.screen(write(rows))
        rows[0]["before"]["power"] = host.AC
        next(r for r in rows if r.get("mode") == "exact-linear4")[
            "verifier_revision"
        ] = "b" * 64
        with self.assertRaisesRegex(ValueError, "mixed verifier"):
            results.screen(write(rows))

    def test_pressure_classes(self):
        ids = [1, 2, 3]
        self.assertIsNone(pressure(run(0, 512, ids)))
        self.assertEqual(
            pressure(run(0, 512, ids, after=sample(1, pageouts=3))), "background"
        )
        self.assertEqual(
            pressure(run(0, 512, ids, after=sample(1, swap=101))), "growth"
        )
        self.assertEqual(
            pressure(run(0, 512, ids, after=sample(1, pageouts=3, pageins=1))), "model"
        )

    def test_ladder_retries_background_and_stops(self):
        ids = list(range(9))
        meta = load(
            "ladder",
            mode="serial",
            contexts=[512, 1024],
            tokens=9,
            attempts=3,
            settle=1,
        )
        rows = [
            meta,
            run(0, 512, ids, stage="ladder", attempt=0),
            run(20, 1024, ids, stage="ladder", attempt=0, after=sample(21, pageouts=5)),
            run(40, 1024, ids, stage="ladder", attempt=1, after=sample(41, pageouts=5)),
            run(60, 1024, ids, stage="ladder", attempt=2, after=sample(61, pageouts=5)),
        ]
        result = ladder_report(write(rows))
        self.assertEqual(result["largest_clean_context"], 512)
        self.assertEqual(result["largest_fit_context"], 1024)
        self.assertEqual(
            [c["verdict"] for c in result["contexts"]], ["clean", "background only"]
        )
        self.assertNotIn('"ids":', json.dumps(result))
        rows[3]["ids_hash"] = "changed"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            ladder_report(write(rows))
        del rows[3]
        with self.assertRaisesRegex(ValueError, "missing ladder attempt"):
            ladder_report(write(rows))

    def test_soak_windows_and_exactness(self):
        ids = list(range(9))
        meta = load(
            "soak",
            mode="serial",
            context=0,
            tokens=9,
            duration_s=600,
            cooldown_s=0,
        )
        rows = [meta, run(0, 19, ids, stage="reference")]
        rows[1].pop("pressure")
        for i in range(4):
            r = run(150 * i, 19, ids, tps=20 - i, stage="soak", index=i, exact=True)
            if i == 2:
                r = run(
                    300,
                    19,
                    ids,
                    tps=18,
                    stage="soak",
                    index=i,
                    exact=True,
                    after=sample(301, pageouts=2, thermal="fair"),
                )
                r["valid"] = False
            r.update(start_s=r["before"]["monotonic"], end_s=r["after"]["monotonic"])
            rows.append(r)
        result = soak_report(write(rows))
        summary = result["summary"]
        self.assertEqual(
            (summary["runs"], summary["exact"], summary["clean"]), (4, 4, 3)
        )
        self.assertEqual(summary["first_non_nominal_s"], 300)
        self.assertFalse(summary["completed_window"])
        meta["duration_s"] = 450
        self.assertTrue(soak_report(write(rows))["summary"]["completed_window"])
        self.assertEqual([w["runs"] for w in result["windows"]], [2, 2])
        self.assertAlmostEqual(
            result["windows"][0]["decode_tps_all"], 2 / (1 / 20 + 1 / 19)
        )
        self.assertLess(summary["last_over_first_window"], 1)
        rows[3]["exact"] = False
        with self.assertRaisesRegex(ValueError, "corrupt"):
            soak_report(write(rows))

    def test_soak_cools_before_model_load_and_writes_valid_report(self):
        from unittest.mock import patch
        from inkbench import host, limits

        events = []
        ids = [1, 2, 3, 4]
        clock = [100.0]

        def fake_perf():
            t = clock[0]
            clock[0] += 1.0
            return t

        def fake_recover(seconds, *, require_ac=False):
            events.append(("recover", seconds, require_ac))

        class FakeEngine:
            machine = {"chip": "Apple M5"}
            token = "key"

            def __init__(self, drafter, chunk):
                events.append(("load", drafter, chunk))
                self.mx = type(
                    "MX",
                    (),
                    {
                        "gpu": "gpu",
                        "device_info": staticmethod(
                            lambda _: {"max_recommended_working_set_size": 1}
                        ),
                        "get_active_memory": staticmethod(lambda: 1),
                    },
                )()

            def run(self, text, mode, ctx, tokens, profile=None):
                events.append(("run", mode))
                return run(clock[0], 19, ids, mode=mode)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "soak.jsonl"
            with (
                patch.object(limits, "Engine", FakeEngine),
                patch.object(host, "recover", side_effect=fake_recover),
                patch.object(host, "sample", side_effect=lambda: sample(clock[0])),
                patch.object(host, "power_source", return_value=host.AC),
                patch.object(limits.time, "perf_counter", side_effect=fake_perf),
            ):
                limits.soak(
                    out,
                    drafter="none",
                    mode="serial",
                    tokens=4,
                    seconds=2,
                    cooldown=60,
                    require_ac=True,
                )
            self.assertEqual(events[0], ("recover", 60, True))
            self.assertEqual(events[1], ("load", "none", 32))
            report = soak_report(out)
            self.assertTrue(report["setup"]["require_ac"])
            self.assertEqual(report["summary"]["runs"], 1)
            self.assertEqual(report["summary"]["exact"], 1)


if __name__ == "__main__":
    unittest.main()
