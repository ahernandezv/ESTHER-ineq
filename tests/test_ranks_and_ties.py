"""Golden mathematical verification of tie-exact ranks and Gâteaux Influence Functions."""

from __future__ import annotations

import unittest

import numpy as np

from esther_ineq.core.influence import (
    influence_atkinson,
    influence_concentration_index,
    influence_curve_ordinates,
    influence_generalized_entropy,
)
from esther_ineq.core.ranks import compute_fractional_ranks


class TestRanksAndInfluenceFunctions(unittest.TestCase):
    def test_row_permutation_invariance_with_heavy_ties(self) -> None:
        rng = np.random.default_rng(123)
        n = 120
        rank_quintiles = rng.integers(1, 6, size=n).astype(float)
        h_binary = rng.integers(0, 2, size=n).astype(float)
        weights = rng.uniform(0.5, 4.0, size=n)

        perm = rng.permutation(n)
        inv_perm = np.argsort(perm)

        r1 = compute_fractional_ranks(rank_quintiles, weights=weights)
        r2 = compute_fractional_ranks(rank_quintiles[perm], weights=weights[perm])
        np.testing.assert_allclose(r1.ridit, r2.ridit[inv_perm], rtol=0, atol=1e-14)
        self.assertAlmostEqual(float(np.average(r1.ridit, weights=weights)), 0.5, places=14)

        for method in [
            "standard",
            "generalized",
            "wagstaff",
            "erreygers",
            "extended",
            "extended_erreygers",
            "extended_wagstaff",
            "symmetric",
            "symmetric_relative",
        ]:
            est1, psi1, _ = influence_concentration_index(
                h_binary, rank_quintiles, weights=weights, method=method, bounds=(0, 1), v=3.5, beta=3.2
            )
            est2, psi2, _ = influence_concentration_index(
                h_binary[perm],
                rank_quintiles[perm],
                weights=weights[perm],
                method=method,
                bounds=(0, 1),
                v=3.5,
                beta=3.2,
            )
            self.assertAlmostEqual(est1, est2, places=13, msg=f"Failed invariance for {method}")
            np.testing.assert_allclose(psi1, psi2[inv_perm], rtol=1e-12, atol=1e-12)

    def test_extended_v2_and_symmetric_beta2_collapse_to_standard(self) -> None:
        rng = np.random.default_rng(99)
        h = rng.uniform(0.0, 1.0, size=80)
        r = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=80)
        w = rng.uniform(1.0, 5.0, size=80)

        ci_std, psi_std, _ = influence_concentration_index(h, r, weights=w, method="standard")
        ci_ext2, psi_ext2, _ = influence_concentration_index(h, r, weights=w, method="extended", v=2.0)
        ci_sym2, psi_sym2, _ = influence_concentration_index(
            h, r, weights=w, method="symmetric_relative", beta=2.0
        )
        self.assertAlmostEqual(ci_std, ci_ext2, places=13)
        self.assertAlmostEqual(ci_std, ci_sym2, places=13)
        np.testing.assert_allclose(psi_std, psi_ext2, atol=1e-12)
        np.testing.assert_allclose(psi_std, psi_sym2, atol=1e-12)

        e_std, psi_e, _ = influence_concentration_index(
            h, r, weights=w, method="erreygers", bounds=(0, 1)
        )
        e_ext2, psi_ee2, _ = influence_concentration_index(
            h, r, weights=w, method="extended_erreygers", bounds=(0, 1), v=2.0
        )
        e_sym2, psi_es2, _ = influence_concentration_index(
            h, r, weights=w, method="symmetric", bounds=(0, 1), beta=2.0
        )
        self.assertAlmostEqual(e_std, e_ext2, places=13)
        self.assertAlmostEqual(e_std, e_sym2, places=13)
        np.testing.assert_allclose(psi_e, psi_ee2, atol=1e-12)
        np.testing.assert_allclose(psi_e, psi_es2, atol=1e-12)

        w_std, psi_w, _ = influence_concentration_index(
            h, r, weights=w, method="wagstaff", bounds=(0, 1)
        )
        w_ext2, psi_ew2, _ = influence_concentration_index(
            h, r, weights=w, method="extended_wagstaff", bounds=(0, 1), v=2.0
        )
        self.assertAlmostEqual(w_std, w_ext2, places=13)
        np.testing.assert_allclose(psi_w, psi_ew2, atol=1e-12)

    def test_gateaux_derivative_exactness_for_all_concentration_ifs(self) -> None:
        """Verify analytical IFs against numerical central finite differences of weight perturbations."""
        rng = np.random.default_rng(2026)
        n = 25
        h = rng.uniform(0.05, 0.92, size=n)
        # Include deliberate ties in the socioeconomic ranking variable!
        r = rng.choice([10.0, 20.0, 20.0, 30.0, 40.0, 50.0, 60.0], size=n)
        w = rng.uniform(1.0, 4.0, size=n)
        w_sum = float(np.sum(w))
        eps = 1e-6

        methods = [
            "standard",
            "generalized",
            "modified",
            "wagstaff",
            "erreygers",
            "extended",
            "extended_erreygers",
            "extended_wagstaff",
            "symmetric",
            "symmetric_relative",
        ]
        for m in methods:
            est, psi, _ = influence_concentration_index(
                h, r, weights=w, method=m, bounds=(0.0, 1.0), v=3.0, beta=2.8
            )
            # Property 1: Weighted mean of IF must be identically zero
            self.assertAlmostEqual(float(np.sum(w * psi) / w_sum), 0.0, places=12, msg=m)

            # Property 2: d/d_eta theta((1 - eta)F + eta delta_i)|_{eta=0} == psi_i
            # Equivalently, perturbing raw weight w_i -> w_i + delta gives d(theta)/dw_i = psi_i / W
            num_psi = np.zeros(n)
            for i in range(n):
                w_plus = w.copy()
                w_minus = w.copy()
                w_plus[i] += eps
                w_minus[i] -= eps
                e_p, _, _ = influence_concentration_index(
                    h, r, weights=w_plus, method=m, bounds=(0.0, 1.0), v=3.0, beta=2.8
                )
                e_m, _, _ = influence_concentration_index(
                    h, r, weights=w_minus, method=m, bounds=(0.0, 1.0), v=3.0, beta=2.8
                )
                num_psi[i] = w_sum * (e_p - e_m) / (2.0 * eps)

            np.testing.assert_allclose(psi, num_psi, rtol=1e-5, atol=1e-6, err_msg=f"Gâteaux mismatch for {m}")

    def test_gateaux_derivative_for_ge_atkinson_and_curves(self) -> None:
        rng = np.random.default_rng(7)
        n = 30
        y = rng.lognormal(mean=2.0, sigma=0.6, size=n)
        w = rng.uniform(1.0, 3.0, size=n)
        w_sum = float(np.sum(w))
        eps = 1e-6

        for alpha in [0.0, 0.5, 1.0, 2.0]:
            est, psi = influence_generalized_entropy(y, weights=w, alpha=alpha)
            self.assertAlmostEqual(float(np.sum(w * psi) / w_sum), 0.0, places=12)
            num_psi = np.array(
                [
                    w_sum
                    * (
                        influence_generalized_entropy(y, weights=w + eps * np.eye(1, n, i).ravel(), alpha=alpha)[0]
                        - influence_generalized_entropy(y, weights=w - eps * np.eye(1, n, i).ravel(), alpha=alpha)[0]
                    )
                    / (2.0 * eps)
                    for i in range(n)
                ]
            )
            np.testing.assert_allclose(psi, num_psi, rtol=1e-5, atol=1e-6)

        for e_param in [0.5, 1.0, 2.0]:
            est_a, psi_a, _ = influence_atkinson(y, weights=w, epsilon=e_param)
            self.assertAlmostEqual(float(np.sum(w * psi_a) / w_sum), 0.0, places=12)
            num_psi_a = np.array(
                [
                    w_sum
                    * (
                        influence_atkinson(y, weights=w + eps * np.eye(1, n, i).ravel(), epsilon=e_param)[0]
                        - influence_atkinson(y, weights=w - eps * np.eye(1, n, i).ravel(), epsilon=e_param)[0]
                    )
                    / (2.0 * eps)
                    for i in range(n)
                ]
            )
            np.testing.assert_allclose(psi_a, num_psi_a, rtol=1e-5, atol=1e-6)

        # Curve ordinate IFs at p = 0.25, 0.50, 0.75
        grid = np.array([0.25, 0.50, 0.75])
        _, ords, psi_c = influence_curve_ordinates(y, y, weights=w, grid=grid, curve_type="relative")
        np.testing.assert_allclose((w @ psi_c) / w_sum, np.zeros(3), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
