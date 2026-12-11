"""
Standalone Live UDP Sensor Stream Sender for Real Academic UAV Datasets.
Reads a real flight CSV (NTU VIRAL, EuRoC MAV, or custom CSV) and streams delayed,
jittered asynchronous Radar (10 Hz) and EO/Camera (30 Hz) JSON packets in real time
over UDP to the Tactical Radar GUI Console (default: 127.0.0.1:5005).
"""

from __future__ import annotations
import argparse
import csv
import heapq
import json
import os
import socket
import sys
import time
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dataset_loader import (
    _detect_csv_format,
    load_dataset,
    load_real_sensor_dataset,
    resolve_dataset_path,
)
from src.sensors import RadarSensor, CameraSensor


def stream_dataset_over_udp(
    dataset_path: str,
    host: str = "127.0.0.1",
    port: int = 5005,
    speed: float = 1.0,
    duration: float = 20.0,
    seed: int = 42,
) -> int:
    """Streams asynchronous sensor packets from a real dataset over UDP in real time."""
    resolved = resolve_dataset_path(dataset_path)
    with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
        headers = next(csv.reader(f), [])
    fmt = _detect_csv_format(headers)
    rng = np.random.default_rng(seed)

    events = []
    seq = 0

    if fmt == "REAL_SENSOR_PACKETS":
        ds = load_real_sensor_dataset(resolved, max_duration=duration if duration > 0 else None)
        params = ds.recommended_filter_params()
        bias_s = 0.0
        for pkt in ds.packets:
            is_sec = (
                pkt.sensor_type in ("RADAR_AZEL", "CAMERA")
                if ds.is_radar_dataset
                else (pkt.sensor_type == "BARO" or pkt.sensor_id in ds.delayed_uwb_ids)
            )
            lat = params["secondary_latency_s"] if is_sec else params["primary_latency_s"]
            jit = params["secondary_jitter_s"] if is_sec else params["primary_jitter_s"]
            t_rx = pkt.t_capture + max(0.0, lat + float(rng.normal(0.0, jit)))
            from src.sensors import SensorMeasurement
            meas = SensorMeasurement(
                t_capture=pkt.t_capture,
                sensor_type=pkt.sensor_type,
                z=pkt.z,
                R_cov=pkt.R_cov,
                t_receive=t_rx,
                uav_pos=pkt.anchor_pos,
            )
            seq += 1
            heapq.heappush(events, (t_rx, seq, meas, pkt.gt_state, pkt.anchor_pos))
    else:
        ds = load_dataset(resolved, max_duration=duration if duration > 0 else None)
        params = ds.recommended_filter_params()
        bias_s = float(params["cam_clock_bias_s"])
        radar = RadarSensor(
            frequency_hz=10.0,
            sigma_r=params["radar_sigma_m"],
            latency_mean=params["radar_latency_s"],
            latency_jitter_std=params["radar_jitter_s"],
            clock_bias=0.0,
            rng=rng,
            enable_radar_dsp=False,
        )
        camera = CameraSensor(
            frequency_hz=30.0,
            sigma_psi=params["cam_sigma_rad"],
            sigma_lambda=params["cam_sigma_rad"],
            latency_mean=params["cam_latency_s"],
            latency_jitter_std=params["cam_jitter_s"],
            clock_bias=bias_s,
            rng=rng,
            enable_image_processing=False,
        )
        for sensor, offset in [(radar, 0.0), (camera, 0.0125)]:
            t = offset
            while t <= ds.duration_s + 1e-9:
                gt = ds.get_state(t)
                uav_p = ds.get_uav_position(t)
                meas = sensor.measure(t, gt.position, uav_pos=uav_p)
                seq += 1
                heapq.heappush(events, (meas.t_receive, seq, meas, gt, uav_p))
                t += sensor.period

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sent_count = 0
    wall_start = time.monotonic()
    speed_eff = max(0.05, float(speed))

    print(f"[UDP SENDER] Veri Seti: {ds.metadata.name} ({ds.duration_s:.1f}s)")
    print(f"[UDP SENDER] Hedef: {host}:{port} | Hiz: {speed_eff:.2f}x | Toplam Paket: {len(events)}")

    try:
        while events:
            t_rx, _, meas, gt, uav_p = heapq.heappop(events)
            target_wall = wall_start + (t_rx / speed_eff)
            wait_s = target_wall - time.monotonic()
            if wait_s > 0:
                time.sleep(wait_s)

            payload = {
                "t_capture": float(meas.t_capture),
                "t_receive": float(meas.t_receive),
                "sensor_type": meas.sensor_type,
                "z": [float(v) for v in meas.z],
                "R_cov": meas.R_cov.tolist(),
                "uav_pos": [float(v) for v in uav_p],
                "gt_pos": [float(v) for v in gt.position],
                "gt_vel": [float(v) for v in gt.velocity],
                "cam_clock_bias_s": float(params["cam_clock_bias_s"]),
            }
            sock.sendto(json.dumps(payload).encode("utf-8"), (host, int(port)))
            sent_count += 1
            if sent_count % 50 == 0:
                print(f"  -> Gonderilen paket: {sent_count} (T+{t_rx:05.2f}s)")
    finally:
        sock.close()

    print(f"[UDP SENDER] Tamamlandi. Toplam gonderilen paket: {sent_count}")
    return sent_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time UDP Dataset Sensor Streamer")
    parser.add_argument("--dataset", default="datasets/ntu_viral_eee_01.csv", help="Path to real UAV CSV dataset")
    parser.add_argument("--host", default="127.0.0.1", help="Target UDP host")
    parser.add_argument("--port", type=int, default=5005, help="Target UDP port")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--duration", type=float, default=20.0, help="Stream duration in seconds")
    args = parser.parse_args()
    stream_dataset_over_udp(args.dataset, args.host, args.port, args.speed, args.duration)


if __name__ == "__main__":
    main()
