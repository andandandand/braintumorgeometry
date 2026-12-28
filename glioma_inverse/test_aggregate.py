"""Exercise the reporting pipeline using fabricated ratios only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from aggregate import aggregate


class TestAggregate(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        q = np.array([[5., 10., 20., 40.], [10., 20., 40., 80.]])
        for i, seed in enumerate((2027, 2028, 2029)):
            for arm, factor in [
                ("mse", 2**i), ("global", [.79, .8, 1.25, 1.26]),
                ("aligned", 2**i), ("split", [[1., 1., 1., 1.], [1., 8., 16., 32.]]),
            ]:
                np.savez(self.folder / f"{seed}-{arm}.npz",
                         q_true=q, q_pred=q*factor, q_shift=q/4,
                         real_q=np.array([1., 3., 7.])+i,
                         real_dice=[[.4, .6], [.6, .8], [.8, 1.]],
                         unrelated=np.array(["never-export-this"]))

    def test_pooled_metrics_and_export(self):
        report = aggregate(self.folder)
        output = (self.folder / "summary.json").read_text()
        self.assertEqual(json.loads(output), report)
        self.assertNotIn("never-export-this", output)
        self.assertEqual(report["n_subjects"], 2)
        self.assertEqual(report["trials_per_subject"], 4)
        self.assertEqual(report["n_real"], 3)
        self.assertEqual(report["seeds"], [2027, 2028, 2029])
        arms = report["arms"]
        mse = arms["mse"]
        self.assertNotIn("vs_mse", mse)
        self.assertAlmostEqual(mse["mae_log"], np.log(2))
        self.assertAlmostEqual(mse["median_ape_pct"], 100.)
        self.assertAlmostEqual(mse["within_1_25"], 1/3)
        self.assertAlmostEqual(mse["mae_mm2"], 37.5)
        self.assertAlmostEqual(mse["median_log_bias"], np.log(2))
        self.assertAlmostEqual(mse["shift_mae_log"], np.log(4))
        self.assertAlmostEqual(mse["real_q_median_mm2"], 4.)
        self.assertEqual(mse["real_q_iqr_mm2"], [3., 7.])
        self.assertAlmostEqual(mse["real_dice_core"], .6)
        self.assertAlmostEqual(mse["real_dice_whole"], .8)
        for i, seed in enumerate(report["seeds"]):
            self.assertAlmostEqual(mse["mae_log_by_seed"][str(seed)], i*np.log(2))
        self.assertEqual(arms["global"]["within_1_25"], .5)

    def test_paired_bootstrap_resamples_subjects_with_all_trials_and_seeds(self):
        report = aggregate(self.folder)
        self.assertEqual(report, aggregate(self.folder))
        comparison = report["arms"]["split"]["vs_mse"]
        # Two clusters with deltas -ln(2) and +2 ln(2). Each extreme
        # appears in a quarter of resamples when the cluster stays intact.
        self.assertAlmostEqual(comparison["delta_mae_log"], .5*np.log(2))
        np.testing.assert_allclose(comparison["ci95"], [-np.log(2), np.log(4)])
        self.assertEqual(comparison["subject_win_fraction"], .5)
        tie = report["arms"]["aligned"]["vs_mse"]
        self.assertEqual(tie["subject_win_fraction"], 0.)
        self.assertEqual(tie["ci95"], [0., 0.])

    def test_reject_invalid_or_unmatched_runs_without_export(self):
        path = self.folder / "2029-split.npz"
        with np.load(path) as data:
            original = dict(data)
        for change in [
            {"q_true": original["q_true"][::-1]},
            {"q_true": np.ones((2, 3))},
            {key: np.ones((1, 4)) for key in ("q_true", "q_pred", "q_shift")},
            {"q_pred": np.ones((4, 2))},
            {"q_shift": np.zeros((2, 4))},
            {"q_pred": np.full((2, 4), np.nan)},
            {"real_q": [1., 2.], "real_dice": np.ones((2, 2))},
            {"real_q": [1., -1., 2.]},
            {"real_dice": np.ones((2, 3))},
            {"real_dice": np.full((3, 2), 1.1)},
            {"real_dice": np.full((3, 2), np.inf)},
        ]:
            with self.subTest(fields=list(change)):
                np.savez(path, **(original | change))
                with self.assertRaises(ValueError):
                    aggregate(self.folder)
                self.assertFalse((self.folder / "summary.json").exists())
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            aggregate(self.folder)


if __name__ == "__main__":
    unittest.main()
