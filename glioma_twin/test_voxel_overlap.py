import unittest

import numpy as np

if __package__:
    from .voxel_overlap import final_switch, overlap, sweep_events
else:
    from voxel_overlap import final_switch, overlap, sweep_events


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

    def test_sweep_is_inclusive_and_groups_tied_events(self):
        local = np.array([[[0, .20, .30, .225, .25, .199999]]], 'f')
        regional = np.array([[[0, .20, .299999, .30, 0, .22]]], 'f')
        self.assertEqual(sweep_events(local, regional), [
            (200001, 0), (200001, 1), (220001, 9), (225001, 4),
            (250001, 6), (300000, 3)])

    def test_sweep_reconstructs_masks_in_scan_order(self):
        rng = np.random.default_rng(42)
        local, regional = rng.uniform(.14, .36, (2, 4, 5, 6)).astype('f')
        events = sweep_events(local, regional)
        union = (local >= .20) | (regional >= .20)
        counts = ((local[union] >= .20).astype('u1')
                  + 2 * (regional[union] >= .20).astype('u1'))
        i = 0
        for tick in sorted({200000, 300000} | {k for t, _ in events for k in (t-1, t)}):
            while i < len(events) and events[i][0] <= tick:
                _, code = events[i]
                counts[code // 2] ^= 1 << (code % 2)
                i += 1
            threshold = np.float32(tick / 1e6)
            direct = (local >= threshold).astype('u1') + 2 * (regional >= threshold).astype('u1')
            np.testing.assert_array_equal(counts, direct[union])

    def test_final_switch_uses_last_lead_change_across_a_tie(self):
        local = np.zeros((2, 3, 4), 'f')
        regional = np.zeros_like(local)
        local[0, 0, :3] = [.21, .21, .30]
        regional[0, 0, 0] = .22
        local[1, 2, 3], regional[1, 2, 3] = .155, .24
        result = final_switch(local, regional, sweep_events(local, regional))
        self.assertEqual(result, dict(
            previous_lead_tick=220000, last_tie_tick=240000, switch_tick=240001,
            changes=[dict(xyz=[3, 2, 1], before=2, after=0,
                          local_density=float(np.float32(.155)),
                          regional_density=float(np.float32(.24)))]))

    def test_final_switch_includes_every_voxel_once_for_simultaneous_losses(self):
        local = np.array([[[.25, .25, .25, .30, 0]]], 'f')
        regional = np.array([[[.25, 0, 0, .30, .30]]], 'f')
        result = final_switch(local, regional, sweep_events(local, regional))
        self.assertEqual(result['previous_lead_tick'], 250000)
        self.assertIsNone(result['last_tie_tick'])
        self.assertEqual(result['switch_tick'], 250001)
        self.assertEqual([(v['xyz'], v['before'], v['after']) for v in result['changes']],
                         [([0, 0, 0], 3, 0), ([1, 0, 0], 1, 0), ([2, 0, 0], 1, 0)])

    def test_ties_alone_do_not_count_as_reversals(self):
        local = np.array([[[.25, .27, .30]]], 'f')
        for regional in [local, np.array([[[.26, .29, 0]]], 'f')]:
            self.assertIsNone(final_switch(local, regional, sweep_events(local, regional)))
