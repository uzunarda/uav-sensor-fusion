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
    load_dataset_manifest,
    load_real_sensor_dataset,
    load_sensor_packets_csv,
    list_available_datasets,
    resolve_dataset_path,
)


class TestRealDatasets(unittest.TestCase):

    def test_official_datasets_present_and_valid(self):
        """Verify NTU VIRAL & EuRoC trajectory datasets load cleanly in full duration into 3D NED."""
        for ds_id in ("ntu_viral_eee_01", "ntu_viral_sbs_01", "ntu_viral_spms_01", "euroc_v1_02_medium"):
            fpath = resolve_dataset_path(ds_id)
            self.assertTrue(os.path.isfile(fpath), f"Dataset file missing: {fpath}")
            self.assertGreater(os.path.getsize(fpath), 10000)

            ds = load_dataset(fpath, max_duration=None)
            self.assertGreaterEqual(ds.duration_s, 50.0)
            self.assertGreater(ds.metadata.max_speed_ms, 0.5)

            for t in np.linspace(0.0, ds.duration_s, 30):
                st = ds.get_state(float(t))
                vec = st.to_vector()
                self.assertEqual(vec.shape, (6,))
                self.assertTrue(np.all(np.isfinite(vec)))
                self.assertLess(st.z, 0.0)

    def test_real_hardware_mmaud_and_qdrone_catalog(self):
        """Verify MMAUD mmWave Radar, Q-Drone UWB+Baro, and 18 NTU VIRAL sequences in manifest."""
        manifest = load_dataset_manifest()
        by_col = {}
        for entry in manifest:
            by_col.setdefault(entry["collection"], []).append(entry)

        self.assertGreaterEqual(len(by_col.get("mmaud", [])), 5)
        self.assertGreaterEqual(len(by_col.get("qdrone", [])), 8)
        self.assertEqual(len(by_col.get("ntu_viral", [])), 18)
        self.assertGreaterEqual(len(by_col.get("euroc", [])), 1)

        # Verify loading real MMAUD Radar dataset and real Q-Drone UWB+Baro dataset
        ds_mmaud = load_real_sensor_dataset(by_col["mmaud"][0]["dataset_id"])
        self.assertTrue(ds_mmaud.is_radar_dataset)
        self.assertGreater(len(ds_mmaud.packets), 200)
        self.assertIn(ds_mmaud.packets[0].sensor_type, ("RADAR", "RADAR_AZEL"))

        ds_qdrone = load_real_sensor_dataset(by_col["qdrone"][0]["dataset_id"])
        self.assertFalse(ds_qdrone.is_radar_dataset)
        self.assertGreater(len(ds_qdrone.packets), 1000)
        stypes = {p.sensor_type for p in ds_qdrone.packets}
        self.assertIn("UWB", stypes)
        self.assertIn("BARO", stypes)

    def test_list_available_datasets_catalog(self):
        """Verify trajectory dataset catalog includes NTU VIRAL sequences and EuRoC."""
        meta_list = list_available_datasets(os.path.join(REPO_ROOT, "datasets"))
        self.assertGreaterEqual(len(meta_list), 18)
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
