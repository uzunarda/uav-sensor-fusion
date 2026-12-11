from __future__ import annotations
import json
import os
import socket
import sys
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dataset_loader import load_dataset, load_real_sensor_dataset
from src.dynamics import TargetState
from src.live_engine import (
    ALL_FUSION_MODES,
    LiveUDPReceiver,
    OnlineMultiModeFusionEngine,
    OpenSkyLiveStreamer,
    RealSensorPacketStreamer,
    RealTimeDatasetStreamer,
    wgs84_to_local_ned,
)
from src.sensors import RadarSensor, CameraSensor


class TestLiveEngine(unittest.TestCase):

    def test_realtime_streamer_processes_incrementally(self):
        """Verify streamer processes measurements strictly online as clock advances."""
        ds = load_dataset("ntu_viral_eee_01", max_duration=15.0)
        params = ds.recommended_filter_params()
        x0 = ds.get_state(0.0).to_vector() + params["initial_offset"]
        engine = OnlineMultiModeFusionEngine(
            initial_state=x0,
            initial_covariance=params["P_init"],
            process_noise_spectral_density=params["q_continuous"],
            sim_duration=ds.duration_s,
        )
        streamer = RealTimeDatasetStreamer(
            trajectory=ds,
            uav_position_fn=ds.get_uav_position,
            duration_s=ds.duration_s,
            engine=engine,
            radar_sigma_m=params["radar_sigma_m"],
            cam_sigma_rad=params["cam_sigma_rad"],
            radar_latency_s=params["radar_latency_s"],
            cam_latency_s=params["cam_latency_s"],
            cam_clock_bias_s=params["cam_clock_bias_s"],
            seed=42,
        )

        # Must be zero processed packets before simulation clock starts
        self.assertEqual(engine.total_processed("MODE_C"), 0)

        streamer.step_to(1.0)
        count_1s = engine.total_processed("MODE_C")
        self.assertGreater(count_1s, 20)
        self.assertLess(count_1s, 60)

        streamer.step_to(5.0)
        count_5s = engine.total_processed("MODE_C")
        self.assertGreater(count_5s, count_1s + 100)

        streamer.step_to(ds.duration_s, drain_all_remaining=True)
        self.assertTrue(streamer.is_finished)

        for mode in ALL_FUSION_MODES:
            frames = engine.get_mode_frames(mode)
            self.assertGreater(len(frames), 300)
            P = engine._modes[mode].ekf.get_covariance()
            self.assertTrue(np.allclose(P, P.T))
            self.assertTrue(np.all(np.linalg.eigvalsh(P) > 0.0))

        summary = engine.get_live_metrics_summary()
        self.assertGreater(summary["oosm_count"], 30)
        # Delay-compensated Mode C must outperform delay-ignorant Mode B on real NTU VIRAL flight
        self.assertLess(summary["mode_c"]["ss_pos_rmse"], summary["mode_b"]["ss_pos_rmse"])

    def test_udp_receiver_loopback_end_to_end(self):
        """Verify non-blocking UDP JSON receiver feeds incoming delayed packets into online engine."""
        ds = load_dataset("ntu_viral_eee_01", max_duration=10.0)
        params = ds.recommended_filter_params()
        x0 = ds.get_state(0.0).to_vector() + params["initial_offset"]
        engine = OnlineMultiModeFusionEngine(
            initial_state=x0,
            initial_covariance=params["P_init"],
            process_noise_spectral_density=params["q_continuous"],
            sim_duration=10.0,
        )

        receiver = LiveUDPReceiver(host="127.0.0.1", port=0)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            rng = np.random.default_rng(7)
            radar = RadarSensor(10.0, params["radar_sigma_m"], 0.008, 0.002, 0.0, rng, enable_radar_dsp=False)
            cam = CameraSensor(30.0, params["cam_sigma_rad"], params["cam_sigma_rad"], 0.045, 0.005, 0.025, rng, enable_image_processing=False)

            packets = []
            for t in np.arange(0.0, 2.0, 0.1):
                gt = ds.get_state(float(t))
                uav = ds.get_uav_position(float(t))
                packets.append((radar.measure(float(t), gt.position, uav), gt, uav))
            for t in np.arange(0.0125, 2.0, 1.0 / 30.0):
                gt = ds.get_state(float(t))
                uav = ds.get_uav_position(float(t))
                packets.append((cam.measure(float(t), gt.position, uav), gt, uav))
            packets.sort(key=lambda item: item[0].t_receive)

            for meas, gt, uav in packets:
                payload = {
                    "t_capture": float(meas.t_capture),
                    "t_receive": float(meas.t_receive),
                    "sensor_type": meas.sensor_type,
                    "z": [float(v) for v in meas.z],
                    "R_cov": meas.R_cov.tolist(),
                    "uav_pos": [float(v) for v in uav],
                    "gt_pos": [float(v) for v in gt.position],
                    "gt_vel": [float(v) for v in gt.velocity],
                    "cam_clock_bias_s": 0.025,
                }
                sender.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", receiver.port))

            # Wait briefly for UDP packets to be ingested by background thread
            import time
            deadline = time.monotonic() + 2.0
            while receiver.received_count < len(packets) and time.monotonic() < deadline:
                time.sleep(0.02)

            drained = receiver.drain_packets()
            self.assertEqual(len(drained), len(packets))

            for meas, gt, cam_bias in drained:
                engine.process_delayed_packet(
                    event=meas,
                    uav_pos=meas.uav_pos,
                    gt_at_cap=gt,
                    cam_clock_bias_s=cam_bias,
                    also_feed_mode_a=True,
                )

            self.assertEqual(engine.total_processed("MODE_C"), len(packets))
            self.assertGreater(engine._modes["MODE_C"].ekf.oosm_count, 0)
            self.assertEqual(receiver.bad_packet_count, 0)
        finally:
            sender.close()
            receiver.stop()

    def test_wgs84_to_local_ned_accuracy(self):
        """Verify WGS-84 geodetic to local 3D NED conversion accuracy."""
        # Moving ~0.01 deg North from Ankara reference should yield ~1110.3 m North and -100m Down for +100m alt
        ned = wgs84_to_local_ned(
            lat_deg=39.930 + 0.01,
            lon_deg=32.850,
            alt_m=1100.0,
            ref_lat_deg=39.930,
            ref_lon_deg=32.850,
            ref_alt_m=1000.0,
        )
        self.assertGreater(ned[0], 1105.0)
        self.assertLess(ned[0], 1115.0)
        self.assertAlmostEqual(ned[1], 0.0, places=4)
        self.assertAlmostEqual(ned[2], -100.0, places=4)

    def test_real_sensor_packet_streamer_qdrone_and_mmaud(self):
        """Verify incremental RealSensorPacketStreamer processes real hardware UWB/Baro & Radar packets online."""
        for ds_id in ("qdrone_field_01", "mmaud_m300"):
            ds = load_real_sensor_dataset(ds_id, max_duration=15.0)
            params = ds.recommended_filter_params()
            x0 = ds.get_state(0.0).to_vector() + params["initial_offset"]
            engine = OnlineMultiModeFusionEngine(
                initial_state=x0,
                initial_covariance=params["P_init"],
                process_noise_spectral_density=params["q_continuous"],
                max_buffer_size=300,
                sim_duration=ds.duration_s,
                mahalanobis_gate=params.get("mahalanobis_gate"),
            )
            streamer = RealSensorPacketStreamer(
                dataset=ds,
                engine=engine,
                duration_s=ds.duration_s,
                primary_latency_s=params["primary_latency_s"],
                primary_jitter_s=params["primary_jitter_s"],
                secondary_latency_s=params["secondary_latency_s"],
                secondary_jitter_s=params["secondary_jitter_s"],
                seed=42,
            )
            self.assertEqual(engine.total_processed("MODE_C"), 0)
            streamer.step_to(ds.duration_s, drain_all_remaining=True)
            self.assertTrue(streamer.is_finished)
            self.assertGreater(engine.total_processed("MODE_C"), 30)
            summary = engine.get_live_metrics_summary()
            self.assertGreater(summary["oosm_count"], 5)
            self.assertTrue(np.isfinite(summary["mode_c"]["ss_pos_rmse"]))
            self.assertTrue(np.isfinite(summary["mode_d"]["ss_pos_rmse"]))

    def test_opensky_smooth_step_no_teleport_spike(self):
        """Verify OpenSkyLiveStreamer smoothly absorbs a 500 m ADS-B poll jump without EKF divergence."""
        from unittest.mock import patch

        x0 = np.array([1200.0, 100.0, 1200.0, 100.0, -1200.0, 0.0], dtype=np.float64)
        P0 = np.diag([100.0**2, 20.0**2, 100.0**2, 20.0**2, 80.0**2, 15.0**2])
        engine = OnlineMultiModeFusionEngine(x0, P0, process_noise_spectral_density=4.0, sim_duration=30.0)

        snap0 = [{
            "icao24": "abc123",
            "callsign": "THY123",
            "country": "Turkey",
            "lon": 32.850,
            "lat": 39.930,
            "alt_m": 6000.0,
            "vx_ned": 180.0,
            "vy_ned": 60.0,
            "vz_ned": 0.0,
            "speed_ms": 189.7,
        }]
        # ~500 m abrupt jump on next poll
        snap1 = [{
            **snap0[0],
            "lat": 39.9345,
            "lon": 32.8535,
            "alt_m": 6020.0,
        }]

        with patch("src.live_engine.fetch_opensky_aircraft", return_value=snap0):
            streamer = OpenSkyLiveStreamer(engine)
            try:
                streamer._apply_polled_aircraft(snap0)
                for _ in range(50):
                    streamer.step(0.05)

                streamer._apply_polled_aircraft(snap1)
                for _ in range(100):
                    streamer.step(0.05)

                summary = engine.get_live_metrics_summary()
                mc = summary["mode_c"]
                self.assertGreater(engine.total_processed("MODE_C"), 50)
                self.assertTrue(np.isfinite(mc["ss_pos_rmse"]))
                self.assertLess(mc["ss_pos_rmse"], 40.0)
                self.assertLess(mc["ss_nees"], 80.0)
            finally:
                streamer.stop()


if __name__ == "__main__":
    unittest.main()
