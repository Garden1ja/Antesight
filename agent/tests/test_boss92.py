"""The observation token count need not equal the number of legal moves."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from live465.rules import boss92


class TestBossReview(unittest.TestCase):
    def setUp(self):
        self.view = {'global': np.zeros((1, 236)), 'counts': [2], 'place': [2]}
        self.view['global'][0, 235] = 1
        self.seen = set()

    def decide(self, moves, base, blocked=False):
        table = SimpleNamespace(deeds=lambda: [(moves, '')])
        first = [torch.zeros(1, 16)]
        note = dict(place=2, final=0.76, survive=0.96)
        return boss92.decide(None, None, table, self.view, first, 0, 0, base,
                             note, [], self.seen, blocked)

    def test_only_move_skips_review(self):
        for a, name in [(2, 'play 1'), (3, 'play 3'), (7, 'play 236')]:
            for blocked in (False, True):
                self.assertEqual(self.decide([(a, name)], a, blocked), (None, a))
                self.assertEqual(self.seen, set())

    def test_multiple_moves_are_still_screened(self):
        review, choice = self.decide([(2, 'play 1'), (4, 'discard 1')], 2, True)
        self.assertIsNotNone(review['gate'])
        self.assertEqual(choice, 2)

    def test_invalid_input_is_not_a_forced_move(self):
        with self.assertRaises(ValueError):
            self.decide([], 2)
        with self.assertRaises(ValueError):
            self.decide([(2, 'play 1')], 3)


if __name__ == '__main__':
    unittest.main()
