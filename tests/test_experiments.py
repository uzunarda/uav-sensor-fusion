from __future__ import annotations
import os
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.experiments import (
    run_collection_benchmark,
    run_dataset_benchmark,
    run_monte_carlo,
    run_latency_sweep,
)


class TestAcademicExperiments(unittest.TestCase):

    def test_real_dataset_benchmark_ntu_and_euroc(self):
        """Verify 5-mode online benchmark on NTU VIRAL, EuRoC MAV, Q-Drone, and MMAUD datasets."""
        for ds_id in ("ntu_viral_eee_01", "euroc_v1_02_medium", "qdrone_field_01", "mmaud_m300"):
            res = run_dataset_benchmark(ds_id, duration=20.0, seed=42, save_fig_path=None)
            for mk in ("mode_a", "mode_b", "mode_c", "mode_d", "mode_e"):
                self.assertIn(mk, res)
                self.assertGreater(res[mk]["ss_pos_rmse"], 0.0)
                self.assertGreater(res[mk]["ss_ospa"], 0.0)
                self.assertTrue(np.isfinite(res[mk]["ss_pos_rmse"]))
            self.assertGreater(res["oosm_count"], 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_c = os.path.join(tmpdir, "col.csv")
            tex_c = os.path.join(tmpdir, "col.tex")
            cres = run_collection_benchmark("mmaud", duration=25.0, save_csv_path=csv_c, save_latex_path=tex_c)
            self.assertEqual(cres["num_flights"], 5)
            self.assertTrue(os.path.isfile(csv_c))
            self.assertTrue(os.path.isfile(tex_c))

    def test_monte_carlo_exports_csv_and_latex(self):
        """Verify Monte Carlo statistics aggregation and CSV/LaTeX outputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "mc.csv")
            tex_path = os.path.join(tmpdir, "mc.tex")
            mc = run_monte_carlo(
                "ntu_viral_eee_01",
                num_runs=3,
                duration=12.0,
                save_csv_path=csv_path,
                save_latex_path=tex_path,
            )
            self.assertEqual(mc["num_runs"], 3)
            self.assertTrue(os.path.isfile(csv_path))
            self.assertTrue(os.path.isfile(tex_path))
            with open(tex_path, "r", encoding="utf-8") as f:
                tex = f.read()
            self.assertIn("\\begin{table}", tex)
            self.assertIn("Mode C (Rollback)", tex)

    def test_latency_stress_sweep_degradation_curve(self):
        """Verify Latency Sweep proves Naive degradation while OOSM modes stay stable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = os.path.join(tmpdir, "sweep.png")
            csv_path = os.path.join(tmpdir, "sweep.csv")
            sw = run_latency_sweep(
                "ntu_viral_eee_01",
                latencies_ms=(20.0, 120.0, 220.0),
                num_runs_per_level=2,
                duration=12.0,
                save_fig_path=fig_path,
                save_csv_path=csv_path,
            )
            self.assertTrue(os.path.isfile(fig_path))
            self.assertTrue(os.path.isfile(csv_path))
            b_rmse = sw["curves"]["mode_b"]["ss_pos_rmse"]
            c_rmse = sw["curves"]["mode_c"]["ss_pos_rmse"]
            self.assertGreater(b_rmse[-1], b_rmse[0])
            self.assertLess(c_rmse[-1], b_rmse[-1])


if __name__ == "__main__":
    unittest.main()
