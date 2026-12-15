import unittest
from collections import Counter

from inkbench.chat import fit
from inkbench.study import MODES, schedule
from inkbench.timeline import intervals, attribute


class StudyTests(unittest.TestCase):
    def test_balanced_screen(self):
        tasks = list(schedule(2))
        self.assertEqual(tasks, list(schedule(2)))
        self.assertEqual(len(tasks), 42)
        self.assertEqual(Counter(mode for _, _, mode in tasks), {k: 6 for k in MODES})
        self.assertEqual(len({(i, t[0], mode) for i, t, mode in tasks}), 42)
        self.assertTrue(all(t[0].endswith("-0") for _, t, _ in tasks))

    def test_command_union(self):
        rows = [(0, 0.1, 0.4), (0.2, 0.3, 0.5), (0.6, 0.7, 1.1)]
        summary = intervals(rows, 1)
        self.assertAlmostEqual(summary["coverage"], 0.7)
        self.assertAlmostEqual(summary["gap_max_ms"], 200)
        with self.assertRaises(RuntimeError):
            intervals([], 1)
        with self.assertRaises(ValueError):
            intervals([(0, 1, 0)], 1)

    def test_attribution(self):
        rows = [(0, 0.1, 0.2), (0.2, 0.3, 0.5), (0.6, 0.7, 1.1)]
        result = attribute(rows, [(0, 0.1, "head"), (0.5, 1.2, "gate_up")])
        self.assertAlmostEqual(result["gpu_ms"]["other"], 200)
        self.assertAlmostEqual(result["gpu_ms"]["gate_up"], 400)

    def test_chat_keeps_whole_turns(self):
        history = [
            dict(role=k, content=v) for k, v in zip(["user", "assistant"] * 2, "abcd")
        ]

        def enc(messages):
            return [m["content"] for m in messages]

        messages, ids, removed = fit(history, "e", enc, 3)
        self.assertEqual(removed, 1)
        self.assertEqual(ids, ["c", "d", "e"])
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(len(history), 4)
        with self.assertRaises(ValueError):
            fit(history, "e", enc, 0)
