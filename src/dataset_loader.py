"""
Real-World Academic UAV Dataset Loader & Coordinate Adapter (ENU -> 3D NED).
Supports:
  1. MMAUD (ICRA 2024, DOI: 10.1109/ICRA57147.2024.10610126) Real mmWave Radar + Leica GT
  2. Q-Drone UWB Benchmark (IEEE ITSC 2020, DOI: 10.1109/ITSC45102.2020.9294689) Real UWB + Baro + GT
  3. NTU VIRAL (IJRR 2022, DOI: 10.1177/02783649211052312) All 18 Ground Truth CSV Sequences
  4. EuRoC MAV (IJRR 2016, DOI: 10.1177/0278364915620033) Ground Truth CSV
  5. Generic Trajectory CSV (t, x, y, z, [vx, vy, vz, uav_x, uav_y, uav_z])
  6. Raw Asynchronous Sensor Packet CSV (t_capture, t_receive, sensor_type, z0, z1, ...)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import csv
import json
import os
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

from src.dynamics import TargetState
from src.sensors import SensorMeasurement


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ANCHOR_OFFSET_NED = np.array([65.0, -45.0, -25.0], dtype=np.float64)
DEFAULT_STATION_UAV_POS = np.array([0.0, 0.0, -2.0], dtype=np.float64)


KNOWN_DATASET_CATALOG: Dict[str, Dict[str, str]] = {
    "ntu_viral_eee_01.csv": {
        "dataset_id": "ntu_viral_eee_01",
        "name": "NTU VIRAL eee_01 (DJI M600 - Gerçek Uçuş)",
        "citation": "Nguyen et al., IJRR 2022 (NTU VIRAL)",
        "doi": "10.1177/02783649211052312",
        "description": "DJI Matrice 600 dış mekan uçuşu, Leica MS60 lazer izleyici yer gerçeği.",
    },
    "ntu_viral_sbs_01.csv": {
        "dataset_id": "ntu_viral_sbs_01",
        "name": "NTU VIRAL sbs_01 (DJI M600 - Gerçek Uçuş)",
        "citation": "Nguyen et al., IJRR 2022 (NTU VIRAL)",
        "doi": "10.1177/02783649211052312",
        "description": "DJI Matrice 600 açık alan dönüş ve irtifa değişimli gerçek uçuş.",
    },
    "ntu_viral_spms_01.csv": {
        "dataset_id": "ntu_viral_spms_01",
        "name": "NTU VIRAL spms_01 (DJI M600 - Geniş Alan)",
        "citation": "Nguyen et al., IJRR 2022 (NTU VIRAL)",
        "doi": "10.1177/02783649211052312",
        "description": "DJI Matrice 600 geniş alan yüksek manevralı gerçek uçuş.",
    },
    "euroc_v1_02_medium.csv": {
        "dataset_id": "euroc_v1_02_medium",
        "name": "EuRoC MAV V1_02_medium (AscTec Firefly)",
        "citation": "Burri et al., IJRR 2016 (EuRoC MAV)",
        "doi": "10.1177/0278364915620033",
        "description": "AscTec Firefly MAV 200 Hz Vicon 3B konum ve hız yer gerçeği.",
    },
}


@dataclass
class DatasetMetadata:
    """Metadata describing a real-world UAV flight dataset."""
    dataset_id: str
    name: str
    file_path: str
    format_type: str
    citation: str
    doi: str
    duration_s: float
    sample_count: int
    sample_rate_hz: float
    max_speed_ms: float
    description: str


def _normalize_timestamps(raw_times: np.ndarray) -> np.ndarray:
    """Normalizes ns / ms / s epoch timestamps to relative seconds starting at 0.0."""
    arr = np.asarray(raw_times, dtype=np.float64)
    if len(arr) == 0:
        return arr
    med = float(np.median(np.abs(arr)))
    if med > 1e15:
        scale = 1e-9  # Nanoseconds
    elif med > 1e11:
        scale = 1e-3  # Milliseconds
    else:
        scale = 1.0   # Seconds
    return (arr - arr[0]) * scale


def _detect_csv_format(headers: List[str]) -> str:
    """Detects dataset CSV schema from cleaned header column names."""
    cols = {h.strip().lower() for h in headers}
    if "field.pose.position.x" in cols or "field.header.stamp" in cols:
        return "NTU_VIRAL"
    if any(c.startswith("p_rs_r_x") for c in cols):
        return "EUROC_MAV"
    if {"t_capture", "sensor_type", "anchor_x"}.issubset(cols) and ("z0" in cols or "z" in cols):
        return "REAL_SENSOR_PACKETS"
    if {"t_capture", "sensor_type"}.issubset(cols):
        return "SENSOR_PACKETS"
    if any(c in cols for c in ("t", "time", "timestamp")) and {"x", "y", "z"}.issubset(cols):
        return "GENERIC_TRAJECTORY"
    raise ValueError(f"Desteklenmeyen CSV başlık yapısı: {headers}")


def resolve_dataset_path(name_or_path: str, datasets_dir: Optional[str] = None) -> str:
    """Resolves a dataset ID, legacy path, or filename across datasets/ subdirectories."""
    s = str(name_or_path).strip()
    if os.path.isfile(s):
        return os.path.abspath(s)
    repo_candidate = os.path.join(REPO_ROOT, s)
    if os.path.isfile(repo_candidate):
        return os.path.abspath(repo_candidate)

    ds_root = datasets_dir or os.path.join(REPO_ROOT, "datasets")
    manifest_path = os.path.join(ds_root, "manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                for entry in json.load(mf):
                    rel = entry.get("rel_path", "")
                    if entry.get("dataset_id") == s or os.path.basename(rel) == os.path.basename(s):
                        full = os.path.join(REPO_ROOT, rel)
                        if os.path.isfile(full):
                            return os.path.abspath(full)
        except Exception:
            pass

    base = os.path.basename(s)
    fname = base if base.lower().endswith(".csv") else f"{base}.csv"
    for sub in ("", "mmaud", "qdrone", "ntu_viral", "euroc"):
        cand = os.path.join(ds_root, sub, fname) if sub else os.path.join(ds_root, fname)
        if os.path.isfile(cand):
            return os.path.abspath(cand)

    raise FileNotFoundError(f"Veri seti dosyası bulunamadı: '{name_or_path}'")


class RealTrajectoryDataset:
    """
    Continuous-time 6-DOF target trajectory wrapper backed by real flight logs.
    Provides `.get_state(t)` and `.generate_ground_truth_samples(...)` compatible
    with ConstantVelocityTrajectory and AsyncSensorEventSimulator.
    """

    def __init__(
        self,
        timestamps: np.ndarray,
        positions_ned: np.ndarray,
        velocities_ned: np.ndarray,
        metadata: DatasetMetadata,
        uav_positions_ned: Optional[np.ndarray] = None,
        default_uav_pos: Optional[np.ndarray] = None,
    ) -> None:
        if len(timestamps) < 2:
            raise ValueError("Veri seti en az 2 zaman örneği içermelidir.")

        self.timestamps = np.asarray(timestamps, dtype=np.float64)
        self.positions_ned = np.asarray(positions_ned, dtype=np.float64)
        self.velocities_ned = np.asarray(velocities_ned, dtype=np.float64)
        self.metadata = metadata
        self.scenario_code = metadata.dataset_id
        self.t0 = float(self.timestamps[0])
        self.duration_s = float(self.timestamps[-1] - self.timestamps[0])
        self.default_uav_pos = (
            np.asarray(default_uav_pos, dtype=np.float64).flatten()
            if default_uav_pos is not None
            else DEFAULT_STATION_UAV_POS.copy()
        )
        self.uav_positions_ned = (
            np.asarray(uav_positions_ned, dtype=np.float64)
            if uav_positions_ned is not None
            else None
        )

        # Build smooth interpolators for O(1) continuous-time sampling at any sensor frequency
        if len(self.timestamps) >= 4:
            self._pos_splines = [
                CubicSpline(self.timestamps, self.positions_ned[:, i], bc_type="natural")
                for i in range(3)
            ]
            self._vel_splines = [
                CubicSpline(self.timestamps, self.velocities_ned[:, i], bc_type="natural")
                for i in range(3)
            ]
            self._use_spline = True
        else:
            self._use_spline = False

        if self.uav_positions_ned is not None and len(self.timestamps) >= 4:
            self._uav_splines = [
                CubicSpline(self.timestamps, self.uav_positions_ned[:, i], bc_type="natural")
                for i in range(3)
            ]
        else:
            self._uav_splines = None

        self.initial_state = self.get_state(self.t0)

    def _clamp_time(self, t: float) -> float:
        return float(np.clip(float(t), self.timestamps[0], self.timestamps[-1]))

    def get_state(self, t: float) -> TargetState:
        """Evaluates interpolated 6-DOF NED target state [x, vx, y, vy, z, vz] at epoch t."""
        tc = self._clamp_time(t)
        if self._use_spline:
            x, y, z = (float(s(tc)) for s in self._pos_splines)
            vx, vy, vz = (float(s(tc)) for s in self._vel_splines)
        else:
            x = float(np.interp(tc, self.timestamps, self.positions_ned[:, 0]))
            y = float(np.interp(tc, self.timestamps, self.positions_ned[:, 1]))
            z = float(np.interp(tc, self.timestamps, self.positions_ned[:, 2]))
            vx = float(np.interp(tc, self.timestamps, self.velocities_ned[:, 0]))
            vy = float(np.interp(tc, self.timestamps, self.velocities_ned[:, 1]))
            vz = float(np.interp(tc, self.timestamps, self.velocities_ned[:, 2]))
        return TargetState(x=x, vx=vx, y=y, vy=vy, z=z, vz=vz)

    def get_uav_position(self, t: float) -> np.ndarray:
        """Returns sensor platform (ownship/station) 3D NED position at epoch t."""
        if self.uav_positions_ned is None:
            return self.default_uav_pos.copy()
        tc = self._clamp_time(t)
        if self._uav_splines is not None:
            return np.array([float(s(tc)) for s in self._uav_splines], dtype=np.float64)
        return np.array(
            [float(np.interp(tc, self.timestamps, self.uav_positions_ned[:, i])) for i in range(3)],
            dtype=np.float64,
        )

    def generate_ground_truth_samples(
        self, t_start: float, t_end: float, dt: float = 0.01
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generates sampled ground truth vectors over [t_start, t_end]."""
        timestamps = np.arange(t_start, t_end + 1e-9, dt)
        states = np.zeros((len(timestamps), 6), dtype=np.float64)
        for i, t in enumerate(timestamps):
            states[i, :] = self.get_state(t).to_vector()
        return timestamps, states

    def recommended_filter_params(self) -> Dict[str, Any]:
        """
        Returns calibrated EKF & near/mid-range Anti-UAV sensor noise parameters
        matched to real-world MAV/UAV dynamics scale (while keeping realistic OOSM latencies).
        """
        return {
            "uav_pos": self.default_uav_pos.copy(),
            "initial_offset": np.array([1.5, -0.3, -1.5, 0.3, 0.8, 0.2], dtype=np.float64),
            "P_init": np.diag([5.0**2, 2.0**2, 5.0**2, 2.0**2, 3.0**2, 1.0**2]).astype(np.float64),
            "q_continuous": 0.6,
            "radar_sigma_m": 0.15,
            "cam_sigma_rad": 0.0015,
            "radar_latency_s": 0.008,
            "radar_jitter_s": 0.002,
            "cam_latency_s": 0.040,
            "cam_jitter_s": 0.005,
            "cam_clock_bias_s": 0.0,
            "max_buffer_size": 250,
        }


def load_dataset(
    file_path: str,
    max_duration: Optional[float] = None,
    anchor_offset_ned: Optional[np.ndarray] = None,
    trim_static_prefix: bool = True,
    select_most_active_window: bool = True,
) -> RealTrajectoryDataset:
    """
    Loads a real-world UAV trajectory CSV (NTU VIRAL, EuRoC MAV, or generic CSV)
    into a 3D NED RealTrajectoryDataset preserving 1:1 metric scale.
    Defaults to full flight duration (max_duration=None).
    """
    file_path = resolve_dataset_path(file_path)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if not headers:
            raise ValueError(f"Boş CSV dosyası: {file_path}")
        fmt = _detect_csv_format(headers)
        if fmt in ("SENSOR_PACKETS", "REAL_SENSOR_PACKETS"):
            raise ValueError(
                "Bu dosya ham sensör paketi formatında ('t_capture,sensor_type'); "
                "yörünge yükleyici yerine load_real_sensor_dataset veya load_sensor_packets_csv kullanın."
            )

        col_idx = {h.strip().lower(): idx for idx, h in enumerate(headers)}
        rows: List[List[float]] = []

        if fmt == "NTU_VIRAL":
            i_t = col_idx["field.header.stamp"] if "field.header.stamp" in col_idx else col_idx["%time"]
            i_x = col_idx["field.pose.position.x"]
            i_y = col_idx["field.pose.position.y"]
            i_z = col_idx["field.pose.position.z"]
            for row in reader:
                if len(row) <= max(i_t, i_x, i_y, i_z):
                    continue
                try:
                    rows.append([float(row[i_t]), float(row[i_x]), float(row[i_y]), float(row[i_z])])
                except ValueError:
                    continue
            data = np.asarray(rows, dtype=np.float64)
            t_raw = _normalize_timestamps(data[:, 0])
            # ENU -> NED: North = y_enu, East = x_enu, Down = -z_enu
            pos_ned = np.column_stack([data[:, 2], data[:, 1], -data[:, 3]])
            vel_ned: Optional[np.ndarray] = None
            uav_ned: Optional[np.ndarray] = None

        elif fmt == "EUROC_MAV":
            def _find_col(prefix: str) -> int:
                for k, v in col_idx.items():
                    if k.startswith(prefix):
                        return v
                raise KeyError(prefix)

            i_t = _find_col("#timestamp")
            i_px, i_py, i_pz = _find_col("p_rs_r_x"), _find_col("p_rs_r_y"), _find_col("p_rs_r_z")
            has_vel = any(k.startswith("v_rs_r_x") for k in col_idx)
            i_vx = _find_col("v_rs_r_x") if has_vel else -1
            i_vy = _find_col("v_rs_r_y") if has_vel else -1
            i_vz = _find_col("v_rs_r_z") if has_vel else -1

            for row in reader:
                if len(row) <= max(i_t, i_px, i_py, i_pz, i_vx, i_vy, i_vz):
                    continue
                try:
                    item = [float(row[i_t]), float(row[i_px]), float(row[i_py]), float(row[i_pz])]
                    if has_vel:
                        item.extend([float(row[i_vx]), float(row[i_vy]), float(row[i_vz])])
                    rows.append(item)
                except ValueError:
                    continue
            data = np.asarray(rows, dtype=np.float64)
            t_raw = _normalize_timestamps(data[:, 0])
            pos_ned = np.column_stack([data[:, 2], data[:, 1], -data[:, 3]])
            vel_ned = np.column_stack([data[:, 5], data[:, 4], -data[:, 6]]) if has_vel else None
            uav_ned = None

        else:  # GENERIC_TRAJECTORY
            t_key = "t" if "t" in col_idx else ("time" if "time" in col_idx else "timestamp")
            i_t = col_idx[t_key]
            i_x, i_y, i_z = col_idx["x"], col_idx["y"], col_idx["z"]
            has_vel = {"vx", "vy", "vz"}.issubset(col_idx)
            has_uav = {"uav_x", "uav_y", "uav_z"}.issubset(col_idx)

            for row in reader:
                if len(row) <= max(i_t, i_x, i_y, i_z):
                    continue
                try:
                    item = [float(row[i_t]), float(row[i_x]), float(row[i_y]), float(row[i_z])]
                    if has_vel:
                        item.extend([float(row[col_idx["vx"]]), float(row[col_idx["vy"]]), float(row[col_idx["vz"]])])
                    if has_uav:
                        item.extend([float(row[col_idx["uav_x"]]), float(row[col_idx["uav_y"]]), float(row[col_idx["uav_z"]])])
                    rows.append(item)
                except ValueError:
                    continue
            data = np.asarray(rows, dtype=np.float64)
            t_raw = _normalize_timestamps(data[:, 0])
            pos_ned = data[:, 1:4].copy()
            offset_col = 4
            vel_ned = data[:, offset_col : offset_col + 3].copy() if has_vel else None
            if has_vel:
                offset_col += 3
            uav_ned = data[:, offset_col : offset_col + 3].copy() if has_uav else None

    if len(t_raw) < 4:
        raise ValueError(f"Yetersiz satır sayısı ({len(t_raw)}): {file_path}")

    # Enforce strictly increasing timestamps
    keep_mask = np.ones(len(t_raw), dtype=bool)
    last_t = t_raw[0]
    for i in range(1, len(t_raw)):
        if t_raw[i] - last_t <= 1e-5:
            keep_mask[i] = False
        else:
            last_t = t_raw[i]

    t_clean = t_raw[keep_mask]
    pos_clean = pos_ned[keep_mask]
    vel_clean = vel_ned[keep_mask] if vel_ned is not None else None
    uav_clean = uav_ned[keep_mask] if uav_ned is not None else None

    # Estimate smooth velocities if dataset provides positions only (e.g. NTU VIRAL Leica GT)
    if vel_clean is None:
        vel_clean = np.column_stack([
            np.gradient(pos_clean[:, 0], t_clean),
            np.gradient(pos_clean[:, 1], t_clean),
            np.gradient(pos_clean[:, 2], t_clean),
        ])
        if len(t_clean) >= 15:
            win = min(21, len(t_clean) if len(t_clean) % 2 == 1 else len(t_clean) - 1)
            if win >= 5:
                for ax in range(3):
                    vel_clean[:, ax] = savgol_filter(vel_clean[:, ax], window_length=win, polyorder=2)

    # Trim ground-idle static prefix so active flight tracking starts immediately
    start_idx = 0
    if trim_static_prefix:
        speeds = np.linalg.norm(vel_clean, axis=1)
        moving_idxs = np.where(speeds >= 0.35)[0]
        if len(moving_idxs) > 0:
            start_idx = max(0, int(moving_idxs[0]) - 5)

    t_trimmed = t_clean[start_idx:] - t_clean[start_idx]
    pos_trimmed = pos_clean[start_idx:]
    vel_trimmed = vel_clean[start_idx:]
    uav_trimmed = uav_clean[start_idx:] if uav_clean is not None else None

    if max_duration is not None and max_duration > 0.0:
        win_dur = float(max_duration)
        if select_most_active_window and t_trimmed[-1] > win_dur + 2.0:
            speeds_win = np.linalg.norm(vel_trimmed, axis=1)
            best_t0, best_score = 0.0, -1.0
            for cand_t0 in np.arange(0.0, t_trimmed[-1] - win_dur + 1e-6, 5.0):
                w_mask = (t_trimmed >= cand_t0) & (t_trimmed <= cand_t0 + win_dur)
                if np.sum(w_mask) >= 20:
                    sc = float(np.mean(speeds_win[w_mask]))
                    if sc > best_score:
                        best_score = sc
                        best_t0 = float(cand_t0)
            dur_mask = (t_trimmed >= best_t0 - 1e-6) & (t_trimmed <= best_t0 + win_dur + 1e-6)
        else:
            dur_mask = t_trimmed <= win_dur + 1e-6

        if np.sum(dur_mask) >= 4:
            t_trimmed = t_trimmed[dur_mask] - t_trimmed[dur_mask][0]
            pos_trimmed = pos_trimmed[dur_mask]
            vel_trimmed = vel_trimmed[dur_mask]
            if uav_trimmed is not None:
                uav_trimmed = uav_trimmed[dur_mask]

    # Translate trajectory into tactical NED standoff range preserving 1:1 metric scale
    if anchor_offset_ned is not None:
        offset = np.asarray(anchor_offset_ned, dtype=np.float64).flatten()
        pos_trimmed = pos_trimmed - pos_trimmed[0] + offset
    elif fmt in ("NTU_VIRAL", "EUROC_MAV") or np.linalg.norm(pos_trimmed[0, :2]) < 50.0:
        pos_trimmed = pos_trimmed - pos_trimmed[0] + DEFAULT_ANCHOR_OFFSET_NED

    base_name = os.path.basename(file_path)
    catalog_info = KNOWN_DATASET_CATALOG.get(base_name, {})
    dt_med = float(np.median(np.diff(t_trimmed))) if len(t_trimmed) > 1 else 0.05
    sample_rate = 1.0 / max(dt_med, 1e-6)
    max_speed = float(np.max(np.linalg.norm(vel_trimmed, axis=1)))

    meta = DatasetMetadata(
        dataset_id=catalog_info.get("dataset_id", os.path.splitext(base_name)[0]),
        name=catalog_info.get("name", f"Özel CSV ({base_name})"),
        file_path=os.path.abspath(file_path),
        format_type=fmt,
        citation=catalog_info.get("citation", "Kullanıcı / Harici Uçuş Kaydı"),
        doi=catalog_info.get("doi", "-"),
        duration_s=float(t_trimmed[-1]),
        sample_count=len(t_trimmed),
        sample_rate_hz=float(sample_rate),
        max_speed_ms=max_speed,
        description=catalog_info.get("description", f"Harici CSV uçuş verisi ({base_name})."),
    )

    return RealTrajectoryDataset(
        timestamps=t_trimmed,
        positions_ned=pos_trimmed,
        velocities_ned=vel_trimmed,
        metadata=meta,
        uav_positions_ned=uav_trimmed,
    )


@dataclass
class RealHardwarePacket:
    """Single unmodified real hardware sensor observation with ground truth."""
    t_capture: float
    sensor_type: str       # "UWB", "BARO", "RADAR", "RADAR_AZEL", "CAMERA"
    sensor_id: str         # Anchor module ID (e.g. "103"), "baro0", "mmwave_r", "mmwave_ang"
    z: np.ndarray
    R_cov: np.ndarray
    anchor_pos: np.ndarray
    gt_state: TargetState


class RealSensorPacketDataset:
    """
    Real hardware sensor packet stream dataset (MMAUD mmWave Radar, Q-Drone UWB+Baro)
    coupled with continuous-time Ground Truth interpolation.
    """

    def __init__(
        self,
        packets: List[RealHardwarePacket],
        metadata: DatasetMetadata,
    ) -> None:
        if len(packets) < 4:
            raise ValueError("Gerçek sensör paketi veri seti en az 4 ölçüm içermelidir.")

        self.packets: List[RealHardwarePacket] = packets
        self.metadata: DatasetMetadata = metadata
        self.scenario_code: str = metadata.dataset_id
        self.t0: float = float(packets[0].t_capture)
        self.duration_s: float = float(packets[-1].t_capture - packets[0].t_capture)

        # Determine sensor station reference position (radar origin or anchor centroid)
        pos_sensors = [
            p.anchor_pos for p in packets if p.sensor_type in ("RADAR", "RADAR_AZEL", "UWB")
        ]
        self.default_uav_pos: np.ndarray = (
            np.mean(np.asarray(pos_sensors, dtype=np.float64), axis=0)
            if pos_sensors
            else DEFAULT_STATION_UAV_POS.copy()
        )

        # Build monotonic GT table for smooth evaluation at any epoch t
        gt_t_list, gt_pos_list, gt_vel_list = [], [], []
        last_t = -1e9
        for pkt in packets:
            if pkt.t_capture - last_t > 1e-4:
                gt_t_list.append(pkt.t_capture)
                gt_pos_list.append(pkt.gt_state.position)
                gt_vel_list.append(pkt.gt_state.velocity)
                last_t = pkt.t_capture

        self.timestamps = np.asarray(gt_t_list, dtype=np.float64)
        self.positions_ned = np.asarray(gt_pos_list, dtype=np.float64)
        self.velocities_ned = np.asarray(gt_vel_list, dtype=np.float64)

        if len(self.timestamps) >= 4:
            self._pos_splines = [
                CubicSpline(self.timestamps, self.positions_ned[:, i], bc_type="natural")
                for i in range(3)
            ]
            self._vel_splines = [
                CubicSpline(self.timestamps, self.velocities_ned[:, i], bc_type="natural")
                for i in range(3)
            ]
            self._use_spline = True
        else:
            self._use_spline = False

        self.initial_state: TargetState = packets[0].gt_state
        uwb_ids = sorted({p.sensor_id for p in packets if p.sensor_type == "UWB"})
        self.delayed_uwb_ids = set(uwb_ids[1::2]) if len(uwb_ids) >= 2 else set()
        self.is_radar_dataset = any(p.sensor_type in ("RADAR", "RADAR_AZEL") for p in packets)

    def get_state(self, t: float) -> TargetState:
        tc = float(np.clip(float(t), self.timestamps[0], self.timestamps[-1]))
        if self._use_spline:
            x, y, z = (float(s(tc)) for s in self._pos_splines)
            vx, vy, vz = (float(s(tc)) for s in self._vel_splines)
        else:
            x = float(np.interp(tc, self.timestamps, self.positions_ned[:, 0]))
            y = float(np.interp(tc, self.timestamps, self.positions_ned[:, 1]))
            z = float(np.interp(tc, self.timestamps, self.positions_ned[:, 2]))
            vx = float(np.interp(tc, self.timestamps, self.velocities_ned[:, 0]))
            vy = float(np.interp(tc, self.timestamps, self.velocities_ned[:, 1]))
            vz = float(np.interp(tc, self.timestamps, self.velocities_ned[:, 2]))
        return TargetState(x=x, vx=vx, y=y, vy=vy, z=z, vz=vz)

    def get_uav_position(self, t: float) -> np.ndarray:
        return self.default_uav_pos.copy()

    def recommended_filter_params(self) -> Dict[str, Any]:
        if self.is_radar_dataset:
            return {
                "uav_pos": self.default_uav_pos.copy(),
                "initial_offset": np.array([1.2, -0.3, -1.2, 0.3, 0.6, 0.2], dtype=np.float64),
                "P_init": np.diag([4.0**2, 2.0**2, 4.0**2, 2.0**2, 3.0**2, 1.5**2]).astype(np.float64),
                "q_continuous": 1.2,
                "mahalanobis_gate": 25.0,
                "primary_latency_s": 0.008,
                "primary_jitter_s": 0.002,
                "secondary_latency_s": 0.110,
                "secondary_jitter_s": 0.012,
                "cam_clock_bias_s": 0.0,
                "max_buffer_size": 300,
            }
        return {
            "uav_pos": self.default_uav_pos.copy(),
            "initial_offset": np.array([1.2, -0.3, -1.2, 0.3, 0.5, 0.2], dtype=np.float64),
            "P_init": np.diag([3.5**2, 2.0**2, 3.5**2, 2.0**2, 2.0**2, 1.0**2]).astype(np.float64),
            "q_continuous": 2.2,
            "mahalanobis_gate": 36.0,
            "primary_latency_s": 0.006,
            "primary_jitter_s": 0.002,
            "secondary_latency_s": 0.055,
            "secondary_jitter_s": 0.006,
            "cam_clock_bias_s": 0.0,
            "max_buffer_size": 300,
        }


def load_real_sensor_dataset(
    file_path: str,
    max_duration: Optional[float] = None,
    trim_static_prefix: bool = True,
) -> RealSensorPacketDataset:
    """
    Loads a standardized real hardware sensor packet CSV (MMAUD or Q-Drone)
    containing exact sensor readings, anchor/station positions, and 3D NED GT.
    """
    file_path = resolve_dataset_path(file_path)
    packets: List[RealHardwarePacket] = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
            t_cap = float(cleaned["t_capture"])
            stype = cleaned["sensor_type"].upper()
            sid = cleaned.get("sensor_id") or stype

            if stype in ("CAMERA", "RADAR_AZEL"):
                z = np.array([float(cleaned["z0"]), float(cleaned["z1"])], dtype=np.float64)
                s0 = float(cleaned.get("sigma0") or 0.04)
                s1 = float(cleaned.get("sigma1") or 0.04)
                if stype == "RADAR_AZEL":
                    s0 = max(s0, 0.16)
                    s1 = max(s1, 0.16)
                R_cov = np.diag([s0**2, s1**2]).astype(np.float64)
            else:
                z = np.array([float(cleaned["z0"])], dtype=np.float64)
                s0 = float(cleaned.get("sigma0") or 0.35)
                if stype == "RADAR":
                    s0 = max(s0, 0.55)
                elif stype in ("UWB", "UWB_RANGE"):
                    s0 = max(s0, 0.25)
                elif stype in ("BARO", "ALTITUDE"):
                    s0 = max(s0, 0.30)
                R_cov = np.array([[s0**2]], dtype=np.float64)

            anchor_pos = np.array([
                float(cleaned.get("anchor_x") or 0.0),
                float(cleaned.get("anchor_y") or 0.0),
                float(cleaned.get("anchor_z") or 0.0),
            ], dtype=np.float64)

            gt_state = TargetState(
                x=float(cleaned["gt_x"]),
                vx=float(cleaned.get("gt_vx") or 0.0),
                y=float(cleaned["gt_y"]),
                vy=float(cleaned.get("gt_vy") or 0.0),
                z=float(cleaned["gt_z"]),
                vz=float(cleaned.get("gt_vz") or 0.0),
            )
            packets.append(RealHardwarePacket(
                t_capture=t_cap,
                sensor_type=stype,
                sensor_id=sid,
                z=z,
                R_cov=R_cov,
                anchor_pos=anchor_pos,
                gt_state=gt_state,
            ))

    if len(packets) < 4:
        raise ValueError(f"Yetersiz gerçek sensör paketi ({len(packets)}): {file_path}")

    packets.sort(key=lambda p: p.t_capture)
    if trim_static_prefix:
        p0 = packets[0].gt_state.position
        move_idx = next(
            (i for i, p in enumerate(packets) if float(np.linalg.norm(p.gt_state.position - p0)) > 0.35),
            0,
        )
        if move_idx > 0 and (len(packets) - move_idx) >= 4:
            t_start = max(packets[0].t_capture, packets[move_idx].t_capture - 1.5)
            trimmed = [p for p in packets if p.t_capture >= t_start - 1e-9]
            if len(trimmed) >= 4:
                packets = trimmed

    t0 = packets[0].t_capture
    for p in packets:
        p.t_capture -= t0
    if max_duration is not None and max_duration > 0.0:
        packets = [p for p in packets if p.t_capture <= float(max_duration) + 1e-9]

    dur = float(packets[-1].t_capture)
    rate = len(packets) / max(dur, 1e-6)
    max_spd = float(max(np.linalg.norm(p.gt_state.velocity) for p in packets))
    base_name = os.path.basename(file_path)
    ds_id = os.path.splitext(base_name)[0]

    manifest_info: Dict[str, Any] = {}
    manifest_file = os.path.join(os.path.dirname(os.path.dirname(file_path)), "manifest.json")
    for mf_cand in (manifest_file, os.path.join(REPO_ROOT, "datasets", "manifest.json")):
        if os.path.isfile(mf_cand):
            try:
                with open(mf_cand, "r", encoding="utf-8") as mf:
                    for item in json.load(mf):
                        if item.get("dataset_id") == ds_id or os.path.basename(item.get("rel_path", "")) == base_name:
                            manifest_info = item
                            break
            except Exception:
                pass
        if manifest_info:
            break

    is_mmaud = ds_id.startswith("mmaud") or any(p.sensor_type == "RADAR_AZEL" for p in packets)
    default_cit = "Yuan et al., ICRA 2024 (MMAUD)" if is_mmaud else "Arjmandi et al., IEEE ITSC 2020 (Q-Drone)"
    default_doi = "10.1109/ICRA57147.2024.10610126" if is_mmaud else "10.1109/ITSC45102.2020.9294689"

    meta = DatasetMetadata(
        dataset_id=ds_id,
        name=manifest_info.get("name", f"Gerçek Sensör Verisi ({base_name})"),
        file_path=os.path.abspath(file_path),
        format_type="REAL_SENSOR_PACKETS",
        citation=manifest_info.get("citation", default_cit),
        doi=manifest_info.get("doi", default_doi),
        duration_s=dur,
        sample_count=len(packets),
        sample_rate_hz=float(rate),
        max_speed_ms=max_spd,
        description=manifest_info.get("collection_label", "Gerçek Donanım Çok Sensörlü Uçuş Verisi"),
    )
    return RealSensorPacketDataset(packets=packets, metadata=meta)


def load_dataset_manifest(datasets_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Loads datasets/manifest.json catalog (or falls back to scanning datasets/)."""
    ds_root = datasets_dir or os.path.join(REPO_ROOT, "datasets")
    manifest_path = os.path.join(ds_root, "manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass

    fallback: List[Dict[str, Any]] = []
    for ds_meta in list_available_datasets(ds_root):
        col = "euroc" if "euroc" in ds_meta.dataset_id else "ntu_viral"
        fallback.append({
            "dataset_id": ds_meta.dataset_id,
            "collection": col,
            "collection_label": "EuRoC MAV [Vicon GT]" if col == "euroc" else "NTU VIRAL [Gerçek Uçuş GT]",
            "name": ds_meta.name,
            "sensor_kind": "REAL_FLIGHT_TRAJECTORY",
            "site_or_drone": ds_meta.dataset_id,
            "duration_s": round(ds_meta.duration_s, 2),
            "sample_count": ds_meta.sample_count,
            "packet_count": ds_meta.sample_count,
            "rel_path": os.path.relpath(ds_meta.file_path, REPO_ROOT).replace("\\", "/"),
            "citation": ds_meta.citation,
            "doi": ds_meta.doi,
        })
    return fallback


def load_sensor_packets_csv(file_path: str) -> List[Tuple[SensorMeasurement, Optional[TargetState]]]:
    """
    Loads pre-recorded asynchronous sensor measurements from a CSV file with columns:
      t_capture, t_receive, sensor_type, z0, [z1, sigma0, sigma1, uav_x/anchor_x, ..., gt_x, gt_y, gt_z, gt_vx, gt_vy, gt_vz]
    """
    file_path = resolve_dataset_path(file_path)

    packets: List[Tuple[SensorMeasurement, Optional[TargetState]]] = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
            t_cap = float(cleaned["t_capture"])
            t_rx = float(cleaned.get("t_receive") or t_cap)
            stype = cleaned["sensor_type"].upper()

            if stype in ("RADAR", "UWB", "UWB_RANGE", "BARO", "ALTITUDE"):
                z = np.array([float(cleaned["z0"])], dtype=np.float64)
                sig = float(cleaned.get("sigma0") or (0.35 if stype in ("UWB", "BARO") else 1.5))
                R_cov = np.array([[sig**2]], dtype=np.float64)
            else:
                z = np.array([float(cleaned["z0"]), float(cleaned["z1"])], dtype=np.float64)
                s0 = float(cleaned.get("sigma0") or 0.004)
                s1 = float(cleaned.get("sigma1") or 0.004)
                R_cov = np.diag([s0**2, s1**2]).astype(np.float64)

            if all(cleaned.get(k, "") != "" for k in ("uav_x", "uav_y", "uav_z")):
                uav_pos = np.array(
                    [float(cleaned["uav_x"]), float(cleaned["uav_y"]), float(cleaned["uav_z"])],
                    dtype=np.float64,
                )
            elif all(cleaned.get(k, "") != "" for k in ("anchor_x", "anchor_y", "anchor_z")):
                uav_pos = np.array(
                    [float(cleaned["anchor_x"]), float(cleaned["anchor_y"]), float(cleaned["anchor_z"])],
                    dtype=np.float64,
                )
            else:
                uav_pos = DEFAULT_STATION_UAV_POS.copy()

            gt_state: Optional[TargetState] = None
            if all(cleaned.get(k, "") != "" for k in ("gt_x", "gt_y", "gt_z")):
                gt_state = TargetState(
                    x=float(cleaned["gt_x"]),
                    vx=float(cleaned.get("gt_vx") or 0.0),
                    y=float(cleaned["gt_y"]),
                    vy=float(cleaned.get("gt_vy") or 0.0),
                    z=float(cleaned["gt_z"]),
                    vz=float(cleaned.get("gt_vz") or 0.0),
                )

            meas = SensorMeasurement(
                t_capture=t_cap,
                sensor_type=stype,
                z=z,
                R_cov=R_cov,
                t_receive=t_rx,
                uav_pos=uav_pos,
            )
            packets.append((meas, gt_state))

    packets.sort(key=lambda item: (item[0].t_receive, item[0].t_capture))
    return packets


def list_available_datasets(datasets_dir: str = "datasets") -> List[DatasetMetadata]:
    """Scans datasets/ and subdirectories for trajectory CSVs and returns metadata."""
    if not os.path.isdir(datasets_dir):
        return []

    candidate_paths: List[str] = []
    ordered_names = list(KNOWN_DATASET_CATALOG.keys())
    for sub in ("", "ntu_viral", "euroc"):
        sub_dir = os.path.join(datasets_dir, sub) if sub else datasets_dir
        if os.path.isdir(sub_dir):
            for fname in sorted(os.listdir(sub_dir)):
                if fname.lower().endswith(".csv"):
                    candidate_paths.append(os.path.join(sub_dir, fname))

    # Preserve catalog ordering first
    def _sort_key(p: str) -> Tuple[int, str]:
        bn = os.path.basename(p)
        return (ordered_names.index(bn) if bn in ordered_names else 999, bn)

    candidate_paths.sort(key=_sort_key)
    results: List[DatasetMetadata] = []
    for fpath in candidate_paths:
        try:
            ds = load_dataset(fpath, max_duration=None)
            results.append(ds.metadata)
        except Exception:
            continue
    return results
