import unittest

import numpy as np

from inkbench.stream_probe import accepted_rows, fingerprint


class StreamProbeTests(unittest.TestCase):
    def test_shapes_and_branch_recovery(self):
        self.assertEqual(accepted_rows(1, 1, False, []), [0])
        self.assertEqual(accepted_rows(6, 2, False, []), [0, 1])
        self.assertEqual(accepted_rows(6, 3, True, [([0, 2, 5], 6)]), [0, 2, 5])
        for bad in (
            [],
            [([1, 2, 3], 6)],
            [([0, 2, 2], 6)],
            [([0, 1, 2], 7)],
            [([0, 2, 6], 6)],
            [([0, 3, 2], 6)],
            [([0, 3], 6)],
        ):
            with self.assertRaises(ValueError):
                accepted_rows(6, 3, True, bad)
        for bad in (0, 7):
            with self.assertRaises(ValueError):
                accepted_rows(6, bad, False, [])

    def test_hashing_strided_logits_and_checks(self):
        base = np.array([1.0, 2.0, 0.0], dtype=np.float32)
        other = np.arange(6, dtype=np.float32)
        other[::2] = base
        self.assertEqual(fingerprint(base), fingerprint(other[::2]))
        self.assertNotEqual(fingerprint(base), fingerprint(base.astype(np.float16)))
        other[-2] = -0.0
        self.assertNotEqual(fingerprint(base), fingerprint(other[::2]))
        for bad in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                fingerprint(bad)
