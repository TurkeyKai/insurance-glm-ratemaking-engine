"""Unit tests for P&C Insurance Frequency-Severity GLM Ratemaking Engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from glm_pricing import (
    fit_log_link_glm_irls,
    generate_synthetic_auto_book,
    render_ratemaking_report_html,
    run_ratemaking_pipeline,
)


class TestInsuranceGLMRatemaking(unittest.TestCase):
    def test_irls_recovers_positive_risk_relativities(self) -> None:
        book = generate_synthetic_auto_book(n_policies=1800, seed=42)
        rep = run_ratemaking_pipeline(book)
        self.assertGreater(rep.freq_glm.relativities["young_driver"], 1.20)
        self.assertGreater(rep.freq_glm.relativities["prior_claims"], 1.15)
        self.assertGreater(rep.sev_glm.relativities["sport_vehicle"], 1.15)
        self.assertGreater(rep.gini_index, 0.15)

    def test_lift_table_has_ten_deciles_and_monotonic_predictions(self) -> None:
        book = generate_synthetic_auto_book(n_policies=1000, seed=7)
        rep = run_ratemaking_pipeline(book)
        self.assertEqual(len(rep.lift_table), 10)
        self.assertGreater(rep.lift_table[-1].predicted_pure_prem, rep.lift_table[0].predicted_pure_prem * 2.0)

    def test_pure_premium_relativity_equals_freq_times_sev(self) -> None:
        book = generate_synthetic_auto_book(n_policies=800, seed=9)
        rep = run_ratemaking_pipeline(book)
        for k in ["young_driver", "urban_territory", "sport_vehicle", "prior_claims"]:
            expected = rep.freq_glm.relativities[k] * rep.sev_glm.relativities[k]
            self.assertAlmostEqual(rep.pure_premium_relativities[k], expected, places=3)

    def test_irls_rejects_tiny_dataset(self) -> None:
        with self.assertRaises(ValueError):
            fit_log_link_glm_irls([[1.0, 0.0]], [1.0], family="poisson")

    def test_lorenz_curve_starts_at_zero_and_ends_at_one(self) -> None:
        book = generate_synthetic_auto_book(n_policies=500, seed=3)
        rep = run_ratemaking_pipeline(book)
        self.assertEqual(rep.lorenz_x[0], 0.0)
        self.assertEqual(rep.lorenz_y[0], 0.0)
        self.assertAlmostEqual(rep.lorenz_x[-1], 1.0, places=5)
        self.assertAlmostEqual(rep.lorenz_y[-1], 1.0, places=5)

    def test_warm_svg_ratemaking_report_generation(self) -> None:
        book = generate_synthetic_auto_book(n_policies=800, seed=42)
        rep = run_ratemaking_pipeline(book)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "glm.html"
            html = render_ratemaking_report_html(rep, out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", html)
            self.assertIn("Gini", html)

    def test_gini_bounds_and_overall_ae_balance(self) -> None:
        book = generate_synthetic_auto_book(n_policies=1200, seed=13)
        rep = run_ratemaking_pipeline(book)
        self.assertTrue(0.0 < rep.gini_index < 1.0)
        tot_actual = sum(row.actual_pure_prem for row in rep.lift_table)
        tot_pred = sum(row.predicted_pure_prem for row in rep.lift_table)
        ae_ratio = tot_actual / max(tot_pred, 1e-9)
        self.assertTrue(0.85 <= ae_ratio <= 1.15)


if __name__ == "__main__":
    unittest.main()
