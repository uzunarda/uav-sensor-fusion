"""
Real-Time (Online / Incremental) Multi-Mode EKF Sensor Fusion Engine,
Dataset Streamer, Universal UDP Live Receiver, and OpenSky ADS-B Live Bridge.

Unlike offline precomputation, this module processes incoming sensor measurements
strictly packet-by-packet as their processor arrival epoch (t_receive) arrives,
supporting both live real-world flight datasets and live network/ADS-B streams.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import heapq
import json
import queue
import socket
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request
import numpy as np

from src.dynamics import TargetState
from src.sensors import RadarSensor, CameraSensor, SensorMeasurement, reconstruct_pseudo_cartesian
from src.ekf import ExtendedKalmanFilter
from src.metrics import (
    compute_nees_series,
    compute_ospa_series,
    compute_track_continuity_and_idf1,
    evaluate_Comprehensive_metrics,
)


ALL_FUSION_MODES: List[str] = ["MODE_A", "MODE_B", "MODE_C", "MODE_D", "MODE_E"]


@dataclass
class SyntheticPacketRecord:
    """Single sensor packet record for the live Data Link Inspector."""
    seq_id: int
    sensor_type: str       # "RADAR" or "CAMERA"
    t_capture: float       # Physical capture epoch (with sensor clock bias)
    t_receive: float       # Processor arrival epoch
    latency_ms: float      # Total arrival delay (t_receive - t_capture) * 1000
    raw_meas_str: str      # Formatted noisy measurement z_k
    true_meas_str: str     # Formatted ground-truth reference h(x_true) or N/A
    noise_delta_str: str   # Formatted residual delta
    status: str            # "IN-SEQ", "OOSM-ROLLBACK", "OOSM-MOD-EKF", "OOSM-PREDICT", or "NAIVE-DELAY"
    is_oosm: bool = False


@dataclass
class SimulationFrame:
    """Telemetry, sensor link, academic metrics, and display state for a single epoch."""
    timestamp: float
    sim_mode: str  # "MODE_A", "MODE_B", "MODE_C", "MODE_D", "MODE_E"
    target_gt_pos: np.ndarray  # [x, y, z] NED
    target_gt_vel: np.ndarray  # [vx, vy, vz]
    uav_pos: np.ndarray        # [x, y, z] NED
    ekf_pos: np.ndarray        # [x, y, z]
    ekf_vel: np.ndarray        # [vx, vy, vz]
    cov_2d: np.ndarray         # 2x2 position covariance matrix in North-East (X-Y)
    latest_raw_pos: Optional[np.ndarray]  # [x, y, z] pseudo-cartesian or None
    latest_raw_type: Optional[str]        # 'RADAR' or 'CAMERA' or None
    is_oosm_triggered: bool
    oosm_total_count: int
    pos_error_3d: float
    vel_error_3d: float
    range_to_target: float
    altitude: float            # Height above ground (-z in NED)
    progress_pct: float        # 0.0 to 100.0
    packet_seq_id: int = 0
    t_capture: float = 0.0
    t_receive: float = 0.0
    latency_ms: float = 0.0
    latest_radar_meas: Optional[float] = None
    latest_radar_gt: Optional[float] = None
    latest_cam_meas: Optional[Tuple[float, float]] = None  # (psi_deg, lambda_deg)
    latest_cam_gt: Optional[Tuple[float, float]] = None    # (psi_gt_deg, lambda_gt_deg)
    recent_packets: List[SyntheticPacketRecord] = field(default_factory=list)
    nees_val: float = 6.0
    nis_val: float = 1.0
    ospa_val: float = 0.0
    mae_pos: float = 0.0
    track_continuity_pct: float = 100.0
    idf1_score: float = 1.0
    step_exec_us: float = 45.0
    has_ground_truth: bool = True


@dataclass
class _ModeState:
    """Internal per-mode state and telemetry accumulators for online fusion."""
    ekf: ExtendedKalmanFilter
    frames: List[SimulationFrame] = field(default_factory=list)
    gt_track: List[np.ndarray] = field(default_factory=list)
    ekf_track: List[np.ndarray] = field(default_factory=list)
    uav_track: List[np.ndarray] = field(default_factory=list)
    raw_points: List[Tuple[float, np.ndarray]] = field(default_factory=list)
    rolling_packets: List[SyntheticPacketRecord] = field(default_factory=list)
    running_pos_errors: List[float] = field(default_factory=list)
    running_nees_vals: List[float] = field(default_factory=list)
    log_time: List[float] = field(default_factory=list)
    log_err_pos: List[float] = field(default_factory=list)
    log_err_vel: List[float] = field(default_factory=list)
    log_state: List[np.ndarray] = field(default_factory=list)
    log_gt: List[np.ndarray] = field(default_factory=list)
    log_cov: List[np.ndarray] = field(default_factory=list)
    log_nis: List[float] = field(default_factory=list)
    pure_filter_ns: int = 0
    seq_counter: int = 0
    prev_oosm_count: int = 0
    latest_radar_range: Optional[float] = None
    latest_radar_gt: Optional[float] = None
    latest_cam_angles: Optional[Tuple[float, float]] = None
    latest_cam_deg: Optional[Tuple[float, float]] = None
    latest_cam_gt_deg: Optional[Tuple[float, float]] = None


class OnlineMultiModeFusionEngine:
    """
    Incremental, packet-by-packet 5-Mode EKF engine (Modes A-E).
    Processes each incoming sensor measurement immediately on arrival without precomputation.
    """

    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise_spectral_density: float = 2.0,
        max_buffer_size: int = 150,
        sim_duration: float = 20.0,
        initial_timestamp: float = 0.0,
        mahalanobis_gate: Optional[float] = None,
    ) -> None:
        self.sim_duration = max(1e-3, float(sim_duration))
        self.mahalanobis_gate: Optional[float] = mahalanobis_gate
        self._modes: Dict[str, _ModeState] = {}
        self.reset(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            process_noise_spectral_density=process_noise_spectral_density,
            max_buffer_size=max_buffer_size,
            sim_duration=sim_duration,
            initial_timestamp=initial_timestamp,
            mahalanobis_gate=mahalanobis_gate,
        )

    def reset(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise_spectral_density: float = 2.0,
        max_buffer_size: int = 150,
        sim_duration: float = 20.0,
        initial_timestamp: float = 0.0,
        mahalanobis_gate: Optional[float] = None,
    ) -> None:
        """Resets all 5 EKF filters and accumulated telemetry."""
        self.sim_duration = max(1e-3, float(sim_duration))
        if mahalanobis_gate is not None:
            self.mahalanobis_gate = float(mahalanobis_gate)
        x0 = np.asarray(initial_state, dtype=np.float64).flatten()
        P0 = np.asarray(initial_covariance, dtype=np.float64)
        q_c = float(process_noise_spectral_density)
        t0 = float(initial_timestamp)

        strategy_map = {
            "MODE_A": (False, "ROLLBACK"),
            "MODE_B": (False, "ROLLBACK"),
            "MODE_C": (True, "ROLLBACK"),
            "MODE_D": (True, "RETRODICTION"),
            "MODE_E": (True, "EXTRAPOLATION"),
        }
        self._modes = {}
        for mode, (enable_buf, strategy) in strategy_map.items():
            ekf = ExtendedKalmanFilter(
                initial_state=x0.copy(),
                initial_covariance=P0.copy(),
                process_noise_spectral_density=q_c,
                initial_timestamp=t0,
                enable_oosm_buffer=enable_buf,
                max_buffer_size=max_buffer_size,
                oosm_strategy=strategy,
                mahalanobis_gate=self.mahalanobis_gate,
            )
            self._modes[mode] = _ModeState(ekf=ekf)

    def total_processed(self, mode: str = "MODE_C") -> int:
        """Returns number of packets processed online so far for the given mode."""
        ms = self._modes.get(mode)
        return ms.seq_counter if ms is not None else 0

    def get_mode_frames(self, mode: str) -> List[SimulationFrame]:
        return self._modes[mode].frames

    def get_mode_tracks(self, mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, np.ndarray]]]:
        ms = self._modes[mode]
        gt_arr = np.array(ms.gt_track) if ms.gt_track else np.zeros((0, 3), dtype=np.float64)
        ekf_arr = np.array(ms.ekf_track) if ms.ekf_track else np.zeros((0, 3), dtype=np.float64)
        uav_arr = np.array(ms.uav_track) if ms.uav_track else np.zeros((0, 3), dtype=np.float64)
        return gt_arr, ekf_arr, uav_arr, ms.raw_points

    def _step_single_mode(
        self,
        mode: str,
        event: SensorMeasurement,
        uav_pos: np.ndarray,
        gt_at_cap: Optional[TargetState],
        gt_at_eval: Optional[TargetState],
        cam_clock_bias_s: float = 0.0,
        display_station_pos: Optional[np.ndarray] = None,
    ) -> SimulationFrame:
        ms = self._modes[mode]
        ekf = ms.ekf
        ms.seq_counter += 1
        is_naive = mode == "MODE_B"
        enable_oosm = mode in ("MODE_C", "MODE_D", "MODE_E")

        bias_offset = cam_clock_bias_s if (event.sensor_type == "CAMERA" and mode != "MODE_A") else 0.0
        t_phys = max(0.0, event.t_capture - bias_offset)
        station_pos = np.asarray(display_station_pos, dtype=np.float64) if display_station_pos is not None else uav_pos

        if gt_at_cap is not None:
            rel_cap = gt_at_cap.position - uav_pos
            true_r_cap = float(np.linalg.norm(rel_cap))
        else:
            rel_cap = None
            true_r_cap = None

        stype = event.sensor_type.upper().strip()
        if stype in ("RADAR", "UWB", "UWB_RANGE"):
            meas_r = float(event.z[0])
            ms.latest_radar_range = meas_r
            prefix = "UWB" if stype.startswith("UWB") else "R"
            raw_str = f"{prefix} = {meas_r:7.2f} m"
            if true_r_cap is not None:
                ms.latest_radar_gt = true_r_cap
                err_r = meas_r - true_r_cap
                true_str = f"{prefix}_gt = {true_r_cap:7.2f} m"
                delta_str = f"dR = {err_r:+5.2f} m"
            else:
                true_str = f"{prefix}_gt = N/A (CANLI)"
                delta_str = "CANLI PAKET"
        elif stype in ("BARO", "ALTITUDE"):
            meas_h = float(event.z[0])
            raw_str = f"ALT = {meas_h:6.2f} m"
            if gt_at_cap is not None:
                true_h = float(-gt_at_cap.position[2])
                true_str = f"ALT_gt = {true_h:6.2f} m"
                delta_str = f"dH = {meas_h - true_h:+5.2f} m"
            else:
                true_str = "ALT_gt = N/A"
                delta_str = "CANLI PAKET"
        else:
            meas_psi = float(event.z[0])
            meas_lam = float(event.z[1])
            ms.latest_cam_angles = (meas_psi, meas_lam)
            m_psi_deg = float(np.degrees(meas_psi))
            m_lam_deg = float(np.degrees(meas_lam))
            ms.latest_cam_deg = (m_psi_deg, m_lam_deg)
            raw_str = f"AZ:{m_psi_deg:+6.2f}° EL:{m_lam_deg:+6.2f}°"

            if rel_cap is not None and true_r_cap is not None:
                true_psi = float(np.arctan2(rel_cap[1], rel_cap[0]))
                true_lam = float(np.arcsin(np.clip(rel_cap[2] / max(true_r_cap, 1e-6), -1.0, 1.0)))
                t_psi_deg = float(np.degrees(true_psi))
                t_lam_deg = float(np.degrees(true_lam))
                ms.latest_cam_gt_deg = (t_psi_deg, t_lam_deg)
                d_psi_deg = ((m_psi_deg - t_psi_deg + 180.0) % 360.0) - 180.0
                d_lam_deg = m_lam_deg - t_lam_deg
                true_str = f"AZ:{t_psi_deg:+6.2f}° EL:{t_lam_deg:+6.2f}°"
                delta_str = f"dAZ:{d_psi_deg:+5.2f}° dEL:{d_lam_deg:+5.2f}°"
            else:
                true_str = "AZ/EL = N/A (CANLI)"
                delta_str = "CANLI PAKET"

        raw_pos: Optional[np.ndarray] = None
        if stype in ("RADAR", "CAMERA", "RADAR_AZEL") and ms.latest_radar_range is not None and ms.latest_cam_angles is not None:
            raw_pos = reconstruct_pseudo_cartesian(
                range_val=ms.latest_radar_range,
                azimuth_val=ms.latest_cam_angles[0],
                elevation_val=ms.latest_cam_angles[1],
                uav_pos=uav_pos,
            )

        is_oosm_event = bool(enable_oosm and event.t_capture < ekf.current_time - 1e-9)

        t0_ns = time.perf_counter_ns()
        ekf.update(event, uav_pos=uav_pos, is_naive=is_naive)
        step_ns = time.perf_counter_ns() - t0_ns
        ms.pure_filter_ns += step_ns
        step_us = step_ns / 1000.0

        t_eval = event.t_receive if is_naive else ekf.current_time
        est_state = ekf.x.flatten().copy()
        ekf_pos = est_state[[0, 2, 4]]
        ekf_vel = est_state[[1, 3, 5]]
        cov_2d = ekf.P[[0, 2], :][:, [0, 2]].copy()
        range_to_target = float(np.linalg.norm(ekf_pos - station_pos))
        altitude = float(-ekf_pos[2])

        has_gt = gt_at_eval is not None
        if gt_at_eval is not None:
            target_gt_pos = gt_at_eval.position.copy()
            target_gt_vel = gt_at_eval.velocity.copy()
            gt_vec = gt_at_eval.to_vector()
            err_vec = est_state - gt_vec
            err_pos = float(np.linalg.norm(err_vec[[0, 2, 4]]))
            err_vel = float(np.linalg.norm(err_vec[[1, 3, 5]]))

            nees_val = float(compute_nees_series(est_state.reshape(1, 6), gt_vec.reshape(1, 6), [ekf.P])[0])
            ospa_val = float(compute_ospa_series(np.array([err_pos]), nees_series=np.array([nees_val]))[0])

            if t_eval >= 3.0 or len(ms.running_pos_errors) < 10:
                ms.running_pos_errors.append(err_pos)
                ms.running_nees_vals.append(nees_val)

            mae_pos = float(np.mean(ms.running_pos_errors))
            tc_dict = compute_track_continuity_and_idf1(
                np.array(ms.running_pos_errors),
                nees_series=np.array(ms.running_nees_vals),
            )
            ms.log_time.append(t_eval)
            ms.log_err_pos.append(err_pos)
            ms.log_err_vel.append(err_vel)
            ms.log_state.append(est_state)
            ms.log_gt.append(gt_vec)
            ms.log_cov.append(ekf.P.copy())
            ms.log_nis.append(ekf.last_nis)
        else:
            target_gt_pos = ekf_pos.copy()
            target_gt_vel = ekf_vel.copy()
            err_pos = 0.0
            err_vel = 0.0
            nees_val = 6.0
            ospa_val = 0.0
            mae_pos = 0.0
            tc_dict = {"track_continuity_pct": 100.0, "idf1_score": 1.0}

        is_oosm_now = is_oosm_event or (ekf.oosm_count > ms.prev_oosm_count)
        ms.prev_oosm_count = ekf.oosm_count

        latency_ms = max(0.0, (event.t_receive - t_phys) * 1000.0)
        if is_oosm_now:
            if mode == "MODE_C":
                pkt_status = "OOSM-ROLLBACK"
            elif mode == "MODE_D":
                pkt_status = "OOSM-MOD-EKF"
            else:
                pkt_status = "OOSM-PREDICT"
        elif mode == "MODE_B" and latency_ms > 1.0:
            pkt_status = "NAIVE-DELAY"
        else:
            pkt_status = "IN-SEQ"

        pkt_record = SyntheticPacketRecord(
            seq_id=ms.seq_counter,
            sensor_type=event.sensor_type,
            t_capture=event.t_capture,
            t_receive=event.t_receive,
            latency_ms=latency_ms,
            raw_meas_str=raw_str,
            true_meas_str=true_str,
            noise_delta_str=delta_str,
            status=pkt_status,
            is_oosm=is_oosm_now,
        )
        ms.rolling_packets.append(pkt_record)
        recent_slice = list(ms.rolling_packets[-25:])

        frame = SimulationFrame(
            timestamp=t_eval,
            sim_mode=mode,
            target_gt_pos=target_gt_pos,
            target_gt_vel=target_gt_vel,
            uav_pos=station_pos.copy(),
            ekf_pos=ekf_pos,
            ekf_vel=ekf_vel,
            cov_2d=cov_2d,
            latest_raw_pos=raw_pos,
            latest_raw_type=event.sensor_type,
            is_oosm_triggered=is_oosm_now,
            oosm_total_count=ekf.oosm_count,
            pos_error_3d=err_pos,
            vel_error_3d=err_vel,
            range_to_target=range_to_target,
            altitude=altitude,
            progress_pct=min(100.0, (t_eval / self.sim_duration) * 100.0),
            packet_seq_id=ms.seq_counter,
            t_capture=event.t_capture,
            t_receive=event.t_receive,
            latency_ms=latency_ms,
            latest_radar_meas=ms.latest_radar_range,
            latest_radar_gt=ms.latest_radar_gt,
            latest_cam_meas=ms.latest_cam_deg,
            latest_cam_gt=ms.latest_cam_gt_deg,
            recent_packets=recent_slice,
            nees_val=nees_val,
            nis_val=ekf.last_nis,
            ospa_val=ospa_val,
            mae_pos=mae_pos,
            track_continuity_pct=tc_dict["track_continuity_pct"],
            idf1_score=tc_dict["idf1_score"],
            step_exec_us=step_us,
            has_ground_truth=has_gt,
        )
        ms.frames.append(frame)
        ms.gt_track.append(target_gt_pos)
        ms.ekf_track.append(ekf_pos)
        ms.uav_track.append(station_pos.copy())
        if raw_pos is not None:
            ms.raw_points.append((t_eval, raw_pos))
        return frame

    def process_ideal_packet(
        self,
        event: SensorMeasurement,
        uav_pos: np.ndarray,
        gt_at_cap: Optional[TargetState] = None,
        display_station_pos: Optional[np.ndarray] = None,
    ) -> SimulationFrame:
        """Processes a zero-latency ideal measurement exclusively for MODE_A."""
        return self._step_single_mode(
            mode="MODE_A",
            event=event,
            uav_pos=uav_pos,
            gt_at_cap=gt_at_cap,
            gt_at_eval=gt_at_cap,
            cam_clock_bias_s=0.0,
            display_station_pos=display_station_pos,
        )

    def process_delayed_packet(
        self,
        event: SensorMeasurement,
        uav_pos: np.ndarray,
        gt_at_cap: Optional[TargetState] = None,
        gt_eval_fn: Optional[Callable[[float], Optional[TargetState]]] = None,
        cam_clock_bias_s: float = 0.0,
        also_feed_mode_a: bool = False,
        display_station_pos: Optional[np.ndarray] = None,
    ) -> Dict[str, SimulationFrame]:
        """
        Processes a single incoming delayed/asynchronous measurement in real time
        across Modes B, C, D, and E (and optionally Mode A when no separate ideal stream exists).
        """
        out: Dict[str, SimulationFrame] = {}
        target_modes = ALL_FUSION_MODES if also_feed_mode_a else ["MODE_B", "MODE_C", "MODE_D", "MODE_E"]
        for mode in target_modes:
            is_naive = mode == "MODE_B"
            if gt_eval_fn is not None:
                t_eval = event.t_receive if is_naive else max(self._modes[mode].ekf.current_time, event.t_capture)
                gt_eval = gt_eval_fn(t_eval)
            else:
                gt_eval = gt_at_cap
            out[mode] = self._step_single_mode(
                mode=mode,
                event=event,
                uav_pos=uav_pos,
                gt_at_cap=gt_at_cap,
                gt_at_eval=gt_eval,
                cam_clock_bias_s=cam_clock_bias_s,
                display_station_pos=display_station_pos,
            )
        return out

    def get_live_metrics_summary(self) -> Dict[str, Any]:
        """Computes cumulative literature evaluation metrics for all 5 modes processed so far."""
        summary: Dict[str, Any] = {}
        key_map = {
            "MODE_A": "mode_a",
            "MODE_B": "mode_b",
            "MODE_C": "mode_c",
            "MODE_D": "mode_d",
            "MODE_E": "mode_e",
        }
        for mode, out_key in key_map.items():
            ms = self._modes[mode]
            if not ms.log_time:
                continue
            met = evaluate_Comprehensive_metrics(
                times=ms.log_time,
                err_pos_list=ms.log_err_pos,
                err_vel_list=ms.log_err_vel,
                states_est=ms.log_state,
                states_gt=ms.log_gt,
                covs=ms.log_cov,
                nis_list=ms.log_nis,
                exec_time_ms=ms.pure_filter_ns / 1e6,
            )
            summary[out_key] = met

        if "mode_b" in summary and summary["mode_b"]["ss_pos_rmse"] > 1e-9:
            b_rmse = summary["mode_b"]["ss_pos_rmse"]
            if "mode_c" in summary:
                summary["pos_improvement_vs_naive"] = (1.0 - summary["mode_c"]["ss_pos_rmse"] / b_rmse) * 100.0
            if "mode_d" in summary:
                summary["pos_improvement_d_vs_naive"] = (1.0 - summary["mode_d"]["ss_pos_rmse"] / b_rmse) * 100.0
            if "mode_e" in summary:
                summary["pos_improvement_e_vs_naive"] = (1.0 - summary["mode_e"]["ss_pos_rmse"] / b_rmse) * 100.0
        summary["oosm_count"] = self._modes["MODE_C"].ekf.oosm_count
        summary["oosm_count_d"] = self._modes["MODE_D"].ekf.oosm_count
        summary["oosm_count_e"] = self._modes["MODE_E"].ekf.oosm_count
        summary["dropped_oosm_count"] = self._modes["MODE_C"].ekf.dropped_oosm_count
        return summary


class RealTimeDatasetStreamer:
    """
    True Incremental (Online) Streamer for Real Flight Datasets and Dynamic Trajectories.
    Unlike batch precomputation, sensor measurements are generated incrementally as
    the simulation clock advances and processed strictly at their arrival time t_receive.
    """

    def __init__(
        self,
        trajectory: Any,
        uav_position_fn: Callable[[float], np.ndarray],
        duration_s: float,
        engine: OnlineMultiModeFusionEngine,
        radar_freq_hz: float = 10.0,
        radar_sigma_m: float = 1.5,
        radar_latency_s: float = 0.008,
        radar_jitter_s: float = 0.002,
        cam_freq_hz: float = 30.0,
        cam_sigma_rad: float = 0.004,
        cam_latency_s: float = 0.040,
        cam_jitter_s: float = 0.005,
        cam_clock_bias_s: float = 0.025,
        seed: int = 42,
        enable_dsp: bool = False,
    ) -> None:
        self.trajectory = trajectory
        self.uav_position_fn = uav_position_fn
        self.duration_s = float(duration_s)
        self.engine = engine
        self.cam_clock_bias_s = float(cam_clock_bias_s)
        self.current_sim_time: float = 0.0

        rng_delay = np.random.default_rng(seed)
        rng_ideal = np.random.default_rng(seed)

        self._radar_delayed = RadarSensor(
            frequency_hz=radar_freq_hz,
            sigma_r=radar_sigma_m,
            latency_mean=radar_latency_s,
            latency_jitter_std=radar_jitter_s,
            clock_bias=0.0,
            rng=rng_delay,
            enable_radar_dsp=enable_dsp,
        )
        self._cam_delayed = CameraSensor(
            frequency_hz=cam_freq_hz,
            sigma_psi=cam_sigma_rad,
            sigma_lambda=cam_sigma_rad,
            latency_mean=cam_latency_s,
            latency_jitter_std=cam_jitter_s,
            clock_bias=cam_clock_bias_s,
            rng=rng_delay,
            enable_image_processing=enable_dsp,
        )
        self._radar_ideal = RadarSensor(
            frequency_hz=radar_freq_hz,
            sigma_r=radar_sigma_m,
            latency_mean=0.0,
            latency_jitter_std=0.0,
            clock_bias=0.0,
            rng=rng_ideal,
            enable_radar_dsp=enable_dsp,
        )
        self._cam_ideal = CameraSensor(
            frequency_hz=cam_freq_hz,
            sigma_psi=cam_sigma_rad,
            sigma_lambda=cam_sigma_rad,
            latency_mean=0.0,
            latency_jitter_std=0.0,
            clock_bias=0.0,
            rng=rng_ideal,
            enable_image_processing=enable_dsp,
        )

        # Incremental sensor clocks
        self._next_radar_t = 0.0
        self._next_cam_t = 0.0125
        self._next_radar_ideal_t = 0.0
        self._next_cam_ideal_t = 0.0125

        # Live priority queues storing generated measurements until their arrival time
        self._delayed_heap: List[Tuple[float, int, SensorMeasurement, TargetState, np.ndarray]] = []
        self._ideal_heap: List[Tuple[float, int, SensorMeasurement, TargetState, np.ndarray]] = []
        self._heap_seq: int = 0

    @property
    def is_finished(self) -> bool:
        return (
            self.current_sim_time >= self.duration_s - 1e-9
            and len(self._delayed_heap) == 0
            and len(self._ideal_heap) == 0
        )

    def _enqueue_until(self, target_time: float) -> None:
        limit = min(float(target_time), self.duration_s)

        while self._next_radar_t <= limit + 1e-9:
            t_m = self._next_radar_t
            tgt_st = self.trajectory.get_state(t_m)
            uav_p = self.uav_position_fn(t_m)
            meas = self._radar_delayed.measure(t_m, tgt_st.position, uav_pos=uav_p)
            self._heap_seq += 1
            heapq.heappush(self._delayed_heap, (meas.t_receive, self._heap_seq, meas, tgt_st, uav_p))
            self._next_radar_t += self._radar_delayed.period

        while self._next_cam_t <= limit + 1e-9:
            t_m = self._next_cam_t
            tgt_st = self.trajectory.get_state(t_m)
            uav_p = self.uav_position_fn(t_m)
            meas = self._cam_delayed.measure(t_m, tgt_st.position, uav_pos=uav_p)
            self._heap_seq += 1
            heapq.heappush(self._delayed_heap, (meas.t_receive, self._heap_seq, meas, tgt_st, uav_p))
            self._next_cam_t += self._cam_delayed.period

        while self._next_radar_ideal_t <= limit + 1e-9:
            t_m = self._next_radar_ideal_t
            tgt_st = self.trajectory.get_state(t_m)
            uav_p = self.uav_position_fn(t_m)
            meas = self._radar_ideal.measure(t_m, tgt_st.position, uav_pos=uav_p)
            self._heap_seq += 1
            heapq.heappush(self._ideal_heap, (meas.t_receive, self._heap_seq, meas, tgt_st, uav_p))
            self._next_radar_ideal_t += self._radar_ideal.period

        while self._next_cam_ideal_t <= limit + 1e-9:
            t_m = self._next_cam_ideal_t
            tgt_st = self.trajectory.get_state(t_m)
            uav_p = self.uav_position_fn(t_m)
            meas = self._cam_ideal.measure(t_m, tgt_st.position, uav_pos=uav_p)
            self._heap_seq += 1
            heapq.heappush(self._ideal_heap, (meas.t_receive, self._heap_seq, meas, tgt_st, uav_p))
            self._next_cam_ideal_t += self._cam_ideal.period

    def step_to(self, target_sim_time: float, drain_all_remaining: bool = False) -> int:
        """
        Advances stream clock to target_sim_time and feeds only arrived packets
        (t_receive <= target_sim_time) into the OnlineMultiModeFusionEngine.
        Returns number of delayed packets processed in this tick.
        """
        target_t = float(target_sim_time)
        self.current_sim_time = max(self.current_sim_time, min(target_t, self.duration_s))
        self._enqueue_until(self.current_sim_time)

        cutoff = float("inf") if drain_all_remaining else self.current_sim_time + 1e-9

        while self._ideal_heap and self._ideal_heap[0][0] <= cutoff:
            _, _, meas, tgt_st, uav_p = heapq.heappop(self._ideal_heap)
            self.engine.process_ideal_packet(meas, uav_pos=uav_p, gt_at_cap=tgt_st)

        processed = 0
        while self._delayed_heap and self._delayed_heap[0][0] <= cutoff:
            _, _, meas, tgt_st, uav_p = heapq.heappop(self._delayed_heap)
            self.engine.process_delayed_packet(
                event=meas,
                uav_pos=uav_p,
                gt_at_cap=tgt_st,
                gt_eval_fn=self.trajectory.get_state,
                cam_clock_bias_s=self.cam_clock_bias_s,
                also_feed_mode_a=False,
            )
            processed += 1

        return processed


class RealSensorPacketStreamer:
    """
    True Incremental (Online) Hardware Sensor Packet Streamer for MMAUD & Q-Drone.
    Feeds exact unmodified hardware observations (UWB, BARO, mmWave RADAR, RADAR_AZEL)
    strictly in arrival order (t_receive <= target_sim_time) without any synthetic noise.
    """

    def __init__(
        self,
        dataset: Any,
        engine: OnlineMultiModeFusionEngine,
        duration_s: Optional[float] = None,
        primary_latency_s: float = 0.008,
        primary_jitter_s: float = 0.002,
        secondary_latency_s: float = 0.060,
        secondary_jitter_s: float = 0.006,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.engine = engine
        self.duration_s: float = float(duration_s) if duration_s is not None else float(dataset.duration_s)
        self.primary_latency_s = float(primary_latency_s)
        self.primary_jitter_s = float(primary_jitter_s)
        self.secondary_latency_s = float(secondary_latency_s)
        self.secondary_jitter_s = float(secondary_jitter_s)
        self.rng = np.random.default_rng(seed)

        self.current_sim_time: float = 0.0
        self._pkt_idx: int = 0
        self._delayed_heap: List[Tuple[float, int, SensorMeasurement, TargetState]] = []
        self._ideal_heap: List[Tuple[float, int, SensorMeasurement, TargetState]] = []
        self._heap_seq: int = 0

    @property
    def is_finished(self) -> bool:
        all_enqueued = (
            self._pkt_idx >= len(self.dataset.packets)
            or self.dataset.packets[self._pkt_idx].t_capture > self.duration_s + 1e-9
        )
        return (
            self.current_sim_time >= self.duration_s - 1e-9
            and all_enqueued
            and len(self._delayed_heap) == 0
            and len(self._ideal_heap) == 0
        )

    def _is_secondary_channel(self, pkt: Any) -> bool:
        if getattr(self.dataset, "is_radar_dataset", False):
            return pkt.sensor_type in ("RADAR_AZEL", "CAMERA")
        return pkt.sensor_type in ("BARO", "ALTITUDE") or pkt.sensor_id in getattr(self.dataset, "delayed_uwb_ids", ())

    def _enqueue_until(self, target_time: float) -> None:
        limit = min(float(target_time), self.duration_s)
        packets = self.dataset.packets
        while self._pkt_idx < len(packets) and packets[self._pkt_idx].t_capture <= limit + 1e-9:
            pkt = packets[self._pkt_idx]
            self._pkt_idx += 1

            meas_ideal = SensorMeasurement(
                t_capture=pkt.t_capture,
                sensor_type=pkt.sensor_type,
                z=pkt.z.copy(),
                R_cov=pkt.R_cov.copy(),
                t_receive=pkt.t_capture,
                uav_pos=pkt.anchor_pos.copy(),
            )
            self._heap_seq += 1
            heapq.heappush(self._ideal_heap, (pkt.t_capture, self._heap_seq, meas_ideal, pkt.gt_state))

            if self._is_secondary_channel(pkt):
                jitter = float(self.rng.normal(0.0, self.secondary_jitter_s)) if self.secondary_jitter_s > 0.0 else 0.0
                delay = max(0.0, self.secondary_latency_s + jitter)
            else:
                jitter = float(self.rng.normal(0.0, self.primary_jitter_s)) if self.primary_jitter_s > 0.0 else 0.0
                delay = max(0.0, self.primary_latency_s + jitter)

            t_rx = pkt.t_capture + delay
            meas_delayed = SensorMeasurement(
                t_capture=pkt.t_capture,
                sensor_type=pkt.sensor_type,
                z=pkt.z.copy(),
                R_cov=pkt.R_cov.copy(),
                t_receive=t_rx,
                uav_pos=pkt.anchor_pos.copy(),
            )
            self._heap_seq += 1
            heapq.heappush(self._delayed_heap, (t_rx, self._heap_seq, meas_delayed, pkt.gt_state))

    def step_to(self, target_sim_time: float, drain_all_remaining: bool = False) -> int:
        target_t = float(target_sim_time)
        self.current_sim_time = max(self.current_sim_time, min(target_t, self.duration_s))
        self._enqueue_until(self.current_sim_time)

        cutoff = float("inf") if drain_all_remaining else self.current_sim_time + 1e-9
        station_pos = self.dataset.default_uav_pos

        while self._ideal_heap and self._ideal_heap[0][0] <= cutoff:
            _, _, meas, gt_st = heapq.heappop(self._ideal_heap)
            self.engine.process_ideal_packet(
                meas, uav_pos=meas.uav_pos, gt_at_cap=gt_st, display_station_pos=station_pos
            )

        processed = 0
        while self._delayed_heap and self._delayed_heap[0][0] <= cutoff:
            _, _, meas, gt_st = heapq.heappop(self._delayed_heap)
            self.engine.process_delayed_packet(
                event=meas,
                uav_pos=meas.uav_pos,
                gt_at_cap=gt_st,
                gt_eval_fn=self.dataset.get_state,
                cam_clock_bias_s=0.0,
                also_feed_mode_a=False,
                display_station_pos=station_pos,
            )
            processed += 1

        return processed


class LiveUDPReceiver:
    """
    Universal Non-Blocking UDP JSON Packet Receiver (default port 5005).
    Accepts real-time Radar/Camera JSON packets from MATLAB (`udpport`), PX4/MAVLink bridges,
    OpenSky relays, or external sensor streaming scripts.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5005) -> None:
        self.host = str(host)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, int(port)))
        self._sock.settimeout(0.1)
        self.port: int = int(self._sock.getsockname()[1])

        self._queue: queue.Queue[Tuple[SensorMeasurement, Optional[TargetState], float]] = queue.Queue()
        self._stop_event = threading.Event()
        self.bad_packet_count: int = 0
        self.received_count: int = 0
        self._thread = threading.Thread(target=self._listen_loop, name="LiveUDPReceiverThread", daemon=True)
        self._thread.start()

    def _listen_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                raw_bytes, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
                t_cap = float(payload["t_capture"])
                t_rx = float(payload.get("t_receive", t_cap))
                stype = str(payload["sensor_type"]).upper()
                z = np.asarray(payload["z"], dtype=np.float64)
                if "R_cov" in payload:
                    R_cov = np.asarray(payload["R_cov"], dtype=np.float64)
                else:
                    R_cov = np.array([[1.5**2]], dtype=np.float64) if stype == "RADAR" else np.diag([0.004**2, 0.004**2])
                uav_pos = np.asarray(payload.get("uav_pos", [0.0, 0.0, -10.0]), dtype=np.float64).flatten()
                cam_bias = float(payload.get("cam_clock_bias_s", 0.0))

                gt_state: Optional[TargetState] = None
                if "gt_pos" in payload and payload["gt_pos"] is not None:
                    gp = payload["gt_pos"]
                    gv = payload.get("gt_vel", [0.0, 0.0, 0.0])
                    gt_state = TargetState(
                        x=float(gp[0]), vx=float(gv[0]),
                        y=float(gp[1]), vy=float(gv[1]),
                        z=float(gp[2]), vz=float(gv[2]),
                    )

                meas = SensorMeasurement(
                    t_capture=t_cap,
                    sensor_type=stype,
                    z=z,
                    R_cov=R_cov,
                    t_receive=t_rx,
                    uav_pos=uav_pos,
                )
                self._queue.put((meas, gt_state, cam_bias))
                self.received_count += 1
            except Exception:
                self.bad_packet_count += 1

    def drain_packets(self) -> List[Tuple[SensorMeasurement, Optional[TargetState], float]]:
        """Drains all queued UDP measurements received since last tick."""
        items: List[Tuple[SensorMeasurement, Optional[TargetState], float]] = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def stop(self) -> None:
        """Cleanly stops background listener thread and closes socket."""
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


def wgs84_to_local_ned(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
    ref_alt_m: float,
) -> np.ndarray:
    """
    Converts geodetic WGS-84 (latitude, longitude, altitude) coordinates into local
    3D North-East-Down (NED) Cartesian meters relative to reference station (ref_lat, ref_lon, ref_alt).
    """
    a = 6378137.0
    e2 = 6.69437999014e-3
    lat_rad = np.radians(float(ref_lat_deg))
    sin_lat = float(np.sin(lat_rad))
    denom = np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    r_n = a * (1.0 - e2) / (denom ** 3)
    r_e = a / denom

    d_lat = np.radians(float(lat_deg) - float(ref_lat_deg))
    d_lon = np.radians(float(lon_deg) - float(ref_lon_deg))

    north = d_lat * r_n
    east = d_lon * r_e * float(np.cos(lat_rad))
    down = -(float(alt_m) - float(ref_alt_m))
    return np.array([north, east, down], dtype=np.float64)


def fetch_opensky_aircraft(
    lamin: float = 36.0,
    lomin: float = 26.0,
    lamax: float = 42.0,
    lomax: float = 45.0,
    timeout: float = 6.0,
) -> List[Dict[str, Any]]:
    """
    Queries the public OpenSky Network REST API for live airborne aircraft state vectors
    within the specified lat/lon bounding box (default: Turkey airspace).
    """
    url = (
        f"https://opensky-network.org/api/states/all?"
        f"lamin={lamin:.3f}&lomin={lomin:.3f}&lamax={lamax:.3f}&lomax={lomax:.3f}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "uav-sensor-fusion/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    states = data.get("states") or []
    aircraft: List[Dict[str, Any]] = []
    for s in states:
        if len(s) < 12 or s[5] is None or s[6] is None or s[7] is None or s[8]:
            continue
        speed = float(s[9]) if s[9] is not None else 180.0
        track_deg = float(s[10]) if s[10] is not None else 0.0
        vrate = float(s[11]) if s[11] is not None else 0.0
        track_rad = np.radians(track_deg)
        aircraft.append({
            "icao24": str(s[0]),
            "callsign": str(s[1] or s[0]).strip(),
            "country": str(s[2] or ""),
            "lon": float(s[5]),
            "lat": float(s[6]),
            "alt_m": float(s[7]),
            "vx_ned": speed * float(np.cos(track_rad)),
            "vy_ned": speed * float(np.sin(track_rad)),
            "vz_ned": -vrate,
            "speed_ms": speed,
        })
    return aircraft


class OpenSkyLiveStreamer:
    """
    Streams live ADS-B aircraft position updates from OpenSky Network, projects them
    into local 3D NED standoff coordinates, and drives asynchronous Radar/Camera measurements.
    """

    def __init__(self, engine: OnlineMultiModeFusionEngine) -> None:
        self.engine = engine
        self.status_message: str = "OpenSky ADS-B bağlanıyor..."
        self.active_callsign: str = "--"
        self.error_message: Optional[str] = None
        self.available_aircraft: List[Dict[str, Any]] = []
        self.active_aircraft_info: Dict[str, Any] = {}
        self.last_update_str: str = "--:--:--"
        self.aircraft_list_version: int = 0

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._lock = threading.Lock()
        self._track_state: Optional[TargetState] = None
        self._target_api_state: Optional[TargetState] = None
        self._corr_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._ref_lat: Optional[float] = None
        self._ref_lon: Optional[float] = None
        self._ref_alt: Optional[float] = None
        self._selected_icao: Optional[str] = None
        self._uav_pos = np.array([0.0, 0.0, -10.0], dtype=np.float64)

        rng = np.random.default_rng(77)
        self._radar = RadarSensor(10.0, 8.0, latency_mean=0.008, latency_jitter_std=0.002, clock_bias=0.0, rng=rng, enable_radar_dsp=False)
        self._camera = CameraSensor(30.0, 0.004, 0.004, latency_mean=0.040, latency_jitter_std=0.005, clock_bias=0.025, rng=rng, enable_image_processing=False)
        self._next_radar_t = 0.0
        self._next_cam_t = 0.0125
        self._sim_t = 0.0
        self._heap: List[Tuple[float, int, SensorMeasurement, TargetState]] = []
        self._seq = 0

        self._thread = threading.Thread(target=self._poll_loop, name="OpenSkyPollThread", daemon=True)
        self._thread.start()

    def refresh_now(self) -> None:
        """Wakes background OpenSky polling thread for an immediate API refresh."""
        self._wake_event.set()

    def select_aircraft(self, icao24: str) -> None:
        """Switches tracked real aircraft by ICAO24 transponder address."""
        with self._lock:
            if icao24 == self._selected_icao:
                return
            self._selected_icao = str(icao24).strip()
            self._track_state = None
            self._target_api_state = None
            self._corr_vel = np.zeros(3, dtype=np.float64)
            self._ref_lat = None
            self._ref_lon = None
            self._ref_alt = None
            self._heap.clear()
            self._sim_t = 0.0
            self._next_radar_t = 0.0
            self._next_cam_t = 0.0125
            for ac in self.available_aircraft:
                if ac["icao24"] == self._selected_icao:
                    self.active_aircraft_info = dict(ac)
                    self.active_callsign = ac["callsign"]
                    break
            self.status_message = f"CANLI ADS-B: {self.active_callsign} kilitleniyor..."
        self._wake_event.set()

    def _apply_polled_aircraft(self, aircraft: List[Dict[str, Any]]) -> None:
        """Applies an OpenSky aircraft state snapshot cleanly under thread lock."""
        from datetime import datetime
        with self._lock:
            self.available_aircraft = list(aircraft)
            self.aircraft_list_version += 1
            chosen = None
            if self._selected_icao:
                for ac in aircraft:
                    if ac["icao24"] == self._selected_icao:
                        chosen = ac
                        break
            if chosen is None:
                chosen = aircraft[0]
                self._selected_icao = chosen["icao24"]

            if self._ref_lat is None:
                # Place reference sensor station ~1200 m southwest of initial aircraft position
                self._ref_lat = chosen["lat"] - 0.011
                self._ref_lon = chosen["lon"] - 0.011
                self._ref_alt = max(0.0, chosen["alt_m"] - 1200.0)

            ned_pos = wgs84_to_local_ned(
                chosen["lat"], chosen["lon"], chosen["alt_m"],
                self._ref_lat, self._ref_lon, self._ref_alt,
            )
            st = TargetState(
                x=float(ned_pos[0]), vx=float(chosen["vx_ned"]),
                y=float(ned_pos[1]), vy=float(chosen["vy_ned"]),
                z=float(ned_pos[2]), vz=float(chosen["vz_ned"]),
            )
            if self._track_state is None:
                x0 = st.to_vector() + np.array([25.0, -3.0, -25.0, 3.0, 15.0, 1.0])
                P0 = np.diag([100.0**2, 20.0**2, 100.0**2, 20.0**2, 80.0**2, 15.0**2])
                self.engine.reset(x0, P0, process_noise_spectral_density=8.0, sim_duration=120.0)
                self._track_state = st
                self._corr_vel = np.zeros(3, dtype=np.float64)
            self._target_api_state = st
            self.active_aircraft_info = dict(chosen)
            self.active_callsign = chosen["callsign"]
            self.last_update_str = datetime.now().strftime("%H:%M:%S")
            self.error_message = None
            self.status_message = (
                f"CANLI ADS-B [{len(aircraft)} UÇAK]: {chosen['callsign']} | "
                f"{chosen['lat']:.3f}°N {chosen['lon']:.3f}°E | {chosen['alt_m']:.0f}m | {chosen['speed_ms']:.0f} m/s"
            )

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                aircraft = fetch_opensky_aircraft()
                aircraft.sort(key=lambda a: (0 if a["country"] == "Turkey" else 1, a["callsign"]))
                if not aircraft:
                    self.error_message = "OpenSky hava sahasında aktif uçak bulunamadı."
                    self.status_message = self.error_message
                else:
                    self._apply_polled_aircraft(aircraft)
            except Exception as exc:
                self.error_message = f"OpenSky API erişilemedi: {exc}"
                self.status_message = self.error_message

            self._wake_event.wait(5.0)
            self._wake_event.clear()

    def step(self, dt: float) -> int:
        """
        Advances dt-synchronized smooth kinematic target state and feeds arrived
        Radar/Camera packets into engine without discontinuous API poll teleports.
        """
        dt_step = max(0.0, float(dt))
        with self._lock:
            track = self._track_state
            api_target = self._target_api_state
            if track is None:
                return 0

            self._sim_t += dt_step

            # Propagate continuous track & co-moving API reference strictly by dt_step
            pos = track.position.copy()
            vel_base = track.velocity.copy()
            vel_eff = vel_base.copy()

            if api_target is not None and dt_step > 0.0:
                api_pos = api_target.position + api_target.velocity * dt_step
                api_vel = api_target.velocity
                api_target = TargetState(
                    x=float(api_pos[0]), vx=float(api_vel[0]),
                    y=float(api_pos[1]), vy=float(api_vel[1]),
                    z=float(api_pos[2]), vz=float(api_vel[2]),
                )
                self._target_api_state = api_target

                # Smoothly absorb discontinuous ADS-B poll deltas without velocity spikes
                err_pos = api_pos - pos
                target_corr = err_pos / 4.0
                corr_norm = float(np.linalg.norm(target_corr))
                if corr_norm > 25.0:
                    target_corr = target_corr * (25.0 / corr_norm)
                alpha_c = min(1.0, dt_step / 1.5)
                self._corr_vel = (1.0 - alpha_c) * self._corr_vel + alpha_c * target_corr

                alpha_v = min(1.0, dt_step / 2.0)
                vel_base = (1.0 - alpha_v) * vel_base + alpha_v * api_vel
                vel_eff = vel_base + self._corr_vel

            pos = pos + vel_eff * dt_step

            self._track_state = TargetState(
                x=float(pos[0]), vx=float(vel_base[0]),
                y=float(pos[1]), vy=float(vel_base[1]),
                z=float(pos[2]), vz=float(vel_base[2]),
            )
            curr_st = TargetState(
                x=float(pos[0]), vx=float(vel_eff[0]),
                y=float(pos[1]), vy=float(vel_eff[1]),
                z=float(pos[2]), vz=float(vel_eff[2]),
            )

        while self._next_radar_t <= self._sim_t + 1e-9:
            meas = self._radar.measure(self._next_radar_t, curr_st.position, uav_pos=self._uav_pos)
            self._seq += 1
            heapq.heappush(self._heap, (meas.t_receive, self._seq, meas, curr_st))
            self._next_radar_t += self._radar.period

        while self._next_cam_t <= self._sim_t + 1e-9:
            meas = self._camera.measure(self._next_cam_t, curr_st.position, uav_pos=self._uav_pos)
            self._seq += 1
            heapq.heappush(self._heap, (meas.t_receive, self._seq, meas, curr_st))
            self._next_cam_t += self._camera.period

        processed = 0
        while self._heap and self._heap[0][0] <= self._sim_t + 1e-9:
            _, _, meas, st_cap = heapq.heappop(self._heap)
            self.engine.process_delayed_packet(
                event=meas,
                uav_pos=self._uav_pos,
                gt_at_cap=st_cap,
                gt_eval_fn=lambda _t, s=st_cap: s,
                cam_clock_bias_s=0.025,
                also_feed_mode_a=True,
            )
            processed += 1
        return processed

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
