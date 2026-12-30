"""Numerical and inferential checks for the synthetic demonstrations."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from simulate import (  # noqa: E402
    evolve, front_verification, posterior, sample_cohort, score_cohort, contrasts,
    tissue, segment, solve_clock, prior_support, V0,
)


class GrowthTests(unittest.TestCase):
    def test_reflecting_flux_conserves_mass_across_materials_and_holes(self):
        d = np.array([[0.1, 0.4, 0.1], [0.0, 0.3, 0.0]])
        u = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        after = evolve(u, d, 0.0, 1, 1.0, 0.25)
        self.assertAlmostEqual(after.sum(), 1.0)
        self.assertTrue(np.all(after[d == 0] == 0))
        self.assertTrue(np.all((0 <= after) & (after <= 1)))

    def test_clock_is_a_symmetry_of_baseline_not_followup(self):
        initial, d = tissue(2)
        a = evolve(initial, d, 0.05, 2.0, 1.0, 0.2)
        b = evolve(initial, 2*d, 0.1, 1.0, 1.0, 0.1)
        np.testing.assert_allclose(a, b, atol=1e-14)
        self.assertTrue(np.linalg.norm(evolve(a,d,.05,2.,1.,.2) -
                                       evolve(b,2*d,.1,2.,1.,.1)) > .1)

    def test_unstable_step_is_rejected(self):
        with self.assertRaises(ValueError):
            evolve(np.zeros(4), np.ones(4), .05, 1., 1., 1.)

    def test_exact_front_converges_at_second_order(self):
        errors = [r["rms"] for r in front_verification()]
        self.assertTrue(all(3.5 < a/b < 4.5 for a,b in zip(errors,errors[1:])))

    def test_segmentation_preserves_threshold_order(self):
        u, d = tissue(2)
        lo = segment(u, d, .3)
        hi = segment(u, d, .7)
        self.assertTrue(np.all(lo >= hi))
        self.assertTrue(np.all(hi[d == 0] == 0))


class InferenceTests(unittest.TestCase):
    def test_prior_support_sensitivity(self):
        cohort = sample_cohort(100, 562)
        values = {(r["arm"], r["prior"]): r for r in prior_support(cohort)}
        self.assertEqual(len(values), 4)
        for arm, sd in (("A", .9), ("B", .35)):
            self.assertAlmostEqual(values[arm, "unbounded"]["mean_speed_mm_day"],
                                   V0 * np.exp(.5 * sd**2), places=12)
        self.assertLess(values["A", "bounded_grid"]["mean_speed_mm_day"],
                        values["A", "unbounded"]["mean_speed_mm_day"])
        self.assertAlmostEqual(values["B", "bounded_grid"]["mean_speed_mm_day"],
                               values["B", "unbounded"]["mean_speed_mm_day"], places=8)

    def test_one_radius_does_not_update_the_speed_prior(self):
        c = sample_cohort(12, 9)
        p = posterior(c, "B")
        self.assertTrue(np.allclose(p["speed"], p["speed"][0]))
        self.assertTrue(np.allclose(p["width"], p["width"][0]))

    def test_heldout_targets_are_not_used_to_fit(self):
        c = sample_cohort(11, 562)
        alt = dict(c, truth=c["truth"]+5, x=-c["x"])
        for arm in "ABCDEFG":
            for k, v in posterior(c, arm).items():
                np.testing.assert_allclose(v, posterior(alt, arm)[k])

    def test_paired_contrasts_and_calibration(self):
        c = sample_cohort(800, 562)
        result = score_cohort(c)
        self.assertEqual(list(result), list("ABCDEFG"))
        self.assertLess(result["C"]["volume"].mean(),result["B"]["volume"].mean())
        self.assertGreater(result["E"]["volume"].mean(),result["B"]["volume"].mean())
        self.assertTrue(85 < result["G"]["cover"].mean() < 95)
        self.assertTrue(85 < result["G"]["forecast_cover"].mean() < 95)
        ci = contrasts(result, seed=3, draws=100)
        cb = next(r for r in ci if r["pair"]=="C-B" and r["metric"]=="volume")
        self.assertLess(cb["upper"],0)
        self.assertAlmostEqual(cb["delta"],(result["C"]["volume"]-result["B"]["volume"]).mean())


if __name__ == "__main__":
    unittest.main()
