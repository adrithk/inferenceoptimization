import unittest

from inkbench.display import Answer, END, MODEL, TEXT, answer_prefix, stop_reason

THINK = 200008
EOS = 200006


class DisplayTests(unittest.TestCase):
    def test_every_chunk_boundary(self):
        ids = [MODEL, THINK, 1, 2, END, MODEL, TEXT, 3, 4, END, EOS]
        for i in range(len(ids) + 1):
            answer = Answer()
            self.assertEqual(answer.select(ids[:i]) + answer.select(ids[i:]), [3, 4])
            self.assertEqual(answer.count, 2)

    def test_direct(self):
        self.assertEqual(answer_prefix([1, END]), [1, END, MODEL, TEXT])
        with self.assertRaises(ValueError):
            answer_prefix([1])
        answer = Answer(direct=True)
        self.assertEqual(answer.select([1, 2, END, MODEL, THINK, 3]), [1, 2])
        self.assertEqual(answer.select([END, MODEL, TEXT, 4]), [4])

    def test_early_stop(self):
        self.assertEqual(Answer().select([MODEL, THINK, 1]), [])
        self.assertEqual(stop_reason([MODEL, THINK, 1], {EOS}, 3), "limit")
        self.assertEqual(stop_reason([1, EOS], {EOS}, 2), "eos")
        self.assertEqual(stop_reason([1], {EOS}, 2), "stream ended")

    def test_role_boundaries(self):
        self.assertEqual(Answer().select([200000, TEXT, 1, END, MODEL, TEXT, 2]), [2])
