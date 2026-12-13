import unittest
from collections import Counter
from inkbench.packed import patterns


class Routes(unittest.TestCase):
    def test_realizable_top8(self):
        for name, ids in patterns():
            self.assertEqual(len(ids) % 8, 0)
            for i in range(0, len(ids), 8):
                self.assertEqual(len(set(ids[i : i + 8])), 8, name)
            self.assertTrue(all(0 <= e < 128 for e in ids))

    def test_controlled_format_mix(self):
        cases = dict(patterns())
        self.assertEqual(cases, dict(patterns()))
        even = Counter(cases["split4-4"])
        left = Counter(cases["split3-5"])
        right = Counter(cases["split5-3"])
        self.assertEqual(len(even), 16)
        self.assertEqual(left + right, even + even)
        for case, expected in ((even, 16), (left, 24), (right, 24)):
            self.assertEqual(sum((c + 3) // 4 for c in case.values()), expected)
