"""CPU acceptance of representation, ranks, inverse map and frozen partitions."""
import unittest

import numpy as np

from .protocol import (ARMS, CFG, TASKS, encode_features, inverse_rank, load_data,
                       make_split, read, train_target, validate_split)


class Acceptance(unittest.TestCase):
    def test_position_specific_adjacent_pairs(self):
        codes = np.asarray([[0, 1, 2, 3, 0, 0, 1, 2, 3, 0, 1, 2]], dtype=np.uint8)
        expected = ['AC', 'CG', 'GU', 'UA', 'AC', 'CG']
        original = encode_features(codes, 'P_B')
        enhanced = encode_features(codes, 'P_B_B2')
        self.assertEqual(enhanced.shape, (1, 18))
        self.assertEqual(enhanced[0, 12:].tolist(), expected)
        np.testing.assert_array_equal(enhanced[:, :12], original)
        np.testing.assert_array_equal(encode_features(codes, 'P_B_RANK'), original)

    def test_training_only_midrank_and_inverse(self):
        y = np.asarray([-20., -10., -10., 0.])
        u = train_target(y, 'P_B_RANK')
        np.testing.assert_array_equal(u, [.125, .5, .5, .875])
        np.testing.assert_array_equal(inverse_rank(u, y), y)
        np.testing.assert_allclose(inverse_rank(np.asarray([-.1, .3125, .6875, 1.1]), y), [-20., -15., -5., 0.])
        np.testing.assert_array_equal(inverse_rank(np.asarray([0., .5, 1.]), np.asarray([7., 7.])), [7., 7., 7.])
        for arm in ARMS[:2]:
            transformed = train_target(y, arm)
            transformed[0] = 123.
            self.assertEqual(y[0], -20.)

    def test_legal_unknown_pair_does_not_change_training_features(self):
        train = np.zeros((4, 12), dtype=np.uint8)
        before = encode_features(train, 'P_B_B2')
        query = train.copy()
        query[:, 8:10] = 3
        changed = encode_features(query, 'P_B_B2')
        self.assertIn('UU', changed[0, 12:].tolist())
        self.assertNotIn('UU', before[0, 12:].tolist())
        np.testing.assert_array_equal(encode_features(train, 'P_B_B2'), before)

    def test_all_frozen_partitions(self):
        frame, codes = load_data()
        sources, groups = frame['source'].to_numpy(), frame['A'].to_numpy()
        partitions = read(CFG / 'splits.json')['development']
        self.assertEqual(codes.shape, (2904, 12))
        self.assertEqual(sum(len(partitions[t]) for t in TASKS), 90)
        for task in TASKS:
            for spec in partitions[task]:
                validate_split(spec, sources, groups)
                self.assertEqual(spec, make_split(task, spec['seed'], sources, groups))


if __name__ == '__main__':
    unittest.main()
