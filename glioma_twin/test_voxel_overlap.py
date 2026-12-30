import unittest

import numpy as np

if __package__:
    from .voxel_overlap import overlap
else:
    from voxel_overlap import overlap


class TestVoxelOverlap(unittest.TestCase):
    def test_inclusive_cutoffs_and_adjacent_classes(self):
        local = np.array([[[.30, .20, .25, 0, .30]]], 'f')
        regional = np.array([[[.20, .30, 0, .25, 0]]], 'f')
        result = overlap(local, regional, .20)
        self.assertEqual(result['counts'], [2, 1, 2])
        self.assertEqual(result['runs'], [[0, 0, 0, 2, 3], [0, 0, 2, 1, 1],
                                          [0, 0, 3, 1, 2], [0, 0, 4, 1, 1]])
        self.assertEqual(overlap(local, regional, .30)['counts'], [2, 1, 0])

    def test_row_and_plane_boundaries(self):
        local = np.ones((2, 2, 3), 'f')
        records = overlap(local, local, .2)['runs']
        self.assertEqual(records, [[z, y, 0, 3, 3] for z in range(2) for y in range(2)])
        self.assertEqual(overlap(local*0, local*0, .2)['runs'], [])

    def test_invalid_input(self):
        a = np.zeros((2, 2, 3), 'f')
        for b in (a[0], a.astype('d'), a + np.nan):
            with self.assertRaises(ValueError):
                overlap(a, b, .2)
