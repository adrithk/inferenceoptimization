import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inkbench import cli, host

BATTERY = "Now drawing from 'Battery Power'"


class PowerTests(unittest.TestCase):
    def test_conflicting_header(self):
        for header, state, allowed in (
            (host.AC, "charging", True),
            (host.AC, "charged", True),
            (host.AC, "discharging", False),
            (BATTERY, "discharging", False),
            ("", "", False),
        ):
            with (
                self.subTest(header=header, state=state),
                patch.object(
                    host,
                    "capture",
                    return_value=header
                    + "\n InternalBattery-0 71%; "
                    + state
                    + "; present: true"
                    if state
                    else "",
                ),
            ):
                self.assertEqual(host.power_source() == host.AC, allowed)

    def test_unplug_during_cooldown(self):
        with (
            patch.object(host, "power_source", side_effect=[host.AC, BATTERY]),
            patch.object(host.time, "sleep") as sleep,
        ):
            with self.assertRaisesRegex(host.PowerError, "AC power required"):
                host.recover(600, require_ac=True)
            sleep.assert_called_once_with(15)

    def test_offline_guard_and_interval(self):
        with patch.object(host, "power_source") as probe:
            host.check_ac(False)
            host.check_ac(True, dict(power=host.AC))
            with self.assertRaises(host.PowerError):
                host.check_ac(True, dict(power=host.AC), dict(power=BATTERY))
            probe.assert_not_called()

    def test_ac_preflight_runs_before_model_load_and_creates_no_log(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(host, "power_source", return_value=BATTERY),
        ):
            for cmd, module in (
                ("soak", "limits"),
                ("overhead", "overhead"),
                ("study", "study"),
                ("benchmark", "cli"),
            ):
                target = Path(tmp) / (cmd + ".jsonl")
                with (
                    self.subTest(cmd=cmd),
                    patch(
                        "sys.argv",
                        ["inkling", cmd, "--require-ac", "--out", str(target)],
                    ),
                    patch("inkbench." + module + ".Engine") as model,
                ):
                    with self.assertRaisesRegex(SystemExit, "AC power required"):
                        cli.main()
                    model.assert_not_called()
                    self.assertFalse(target.exists())
