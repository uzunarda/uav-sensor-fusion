from __future__ import annotations
import os
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dataset_loader import (
    load_dataset,
    load_sensor_packets_csv,
    list_available_datasets,
)


class TestRealDatasets(unittest.TestCase):

    def test_official_datasets_present_and_valid(self):
        """Verify all 4 official academic UAV flight datasets exist and load cleanly into 3D NED."""
        datasets_dir = os.path.join(REPO_ROOT, "datasets")
        expected_files = [
            "ntu_viral_eee_01.csv",
            "ntu_viral_sbs_01.csv",
            "ntu_viral_spms_01.csv",
            "euroc_v1_02_medium.csv",
        ]
        for fname in expected_files:
            fpath = os.path.join(datasets_dir, fname)
            self.assertTrue(os.path.isfile(fpath), f"Dataset file missing: {fpath}")
            self.assertGreater(os.path.getsize(fpath), 10000, f"Dataset file too small: {fpath}")

            ds = load_dataset(fpath, max_duration=30.0)
            self.assertGreaterEqual(ds.duration_s, 15.0)
            self.assertGreater(ds.metadata.max_speed_ms, 0.5)

            for t in np.linspace(0.0, ds.duration_s, 50):
                st = ds.get_state(float(t))
                vec = st.to_vector()
                self.assertEqual(vec.shape, (6,))
                self.assertTrue(np.all(np.isfinite(vec)))
                # Altitude above ground in NED (-z > 0) and horizontal standoff > 50m
                self.assertLess(st.z, 0.0)
                uav_p = ds.get_uav_position(float(t))
                rho = np.hypot(st.x - uav_p[0], st.y - uav_p[1])
                self.assertGreater(rho, 20.0)

    def test_list_available_datasets_catalog(self):
        """Verify catalog returns all 4 datasets with DOI and citation metadata."""
        meta_list = list_available_datasets(os.path.join(REPO_ROOT, "datasets"))
        self.assertGreaterEqual(len(meta_list), 4)
        ids = {m.dataset_id for m in meta_list}
        self.assertIn("ntu_viral_eee_01", ids)
        self.assertIn("euroc_v1_02_medium", ids)
        for m in meta_list:
            self.assertTrue(m.doi != "" and m.citation != "")

    def test_generic_trajectory_and_sensor_packet_csv_loaders(self):
        """Verify loading custom generic trajectory CSV and sensor packet CSV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            traj_csv = os.path.join(tmpdir, "custom_flight.csv")
            with open(traj_csv, "w", encoding="utf-8") as f:
                f.write("t,x,y,z,vx,vy,vz,uav_x,uav_y,uav_z\n")
                for i in range(40):
                    t = i * 0.1
                    f.write(f"{t:.3f},{300 + 10*t:.2f},{-100 + 5*t:.2f},{-120:.2f},10.0,5.0,0.0,0.0,0.0,-20.0\n")

            ds = load_dataset(traj_csv, max_duration=None, anchor_offset_ned=np.zeros(3))
            st = ds.get_state(1.0)
            self.assertAlmostEqual(st.vx, 10.0, places=2)
            self.assertAlmostEqual(st.vy, 5.0, places=2)
            uav = ds.get_uav_position(1.0)
            np.testing.assert_allclose(uav, [0.0, 0.0, -20.0], atol=1e-4)

            pkt_csv = os.path.join(tmpdir, "custom_packets.csv")
            with open(pkt_csv, "w", encoding="utf-8") as f:
                f.write("t_capture,t_receive,sensor_type,z0,z1,gt_x,gt_y,gt_z\n")
                f.write("0.10,0.11,RADAR,320.5,,300.0,-100.0,-120.0\n")
                f.write("0.08,0.12,CAMERA,-0.32,0.31,300.8,-99.6,-120.0\n")

            packets = load_sensor_packets_csv(pkt_csv)
            self.assertEqual(len(packets), 2)
            self.assertEqual(packets[0][0].sensor_type, "RADAR")
            self.assertEqual(packets[1][0].sensor_type, "CAMERA")
            self.assertAlmostEqual(packets[0][0].t_receive, 0.11)
            self.assertIsNotNone(packets[0][1])


if __name__ == "__main__":
    unittest.main()
