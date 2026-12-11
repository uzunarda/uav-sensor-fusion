"""
Simulation Engine and Real-Time Online Worker for UAV Multi-Sensor EKF Tactical GUI.
Supports:
  - Precomputed 6-DOF RK4 Dynamic Maneuver Playback (SIM_6DOF: EVASIVE, CT, CV)
  - True Incremental / Online Processing of Real Academic Datasets (NTU VIRAL, EuRoC MAV, Custom CSV)
  - Universal Live UDP JSON Streaming (Port 5005)
  - Live Real-World Aircraft Tracking via OpenSky Network ADS-B API
  - Instant Mode Switching across Modes A, B, C, D, and E
"""

from __future__ import annotations
import csv
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from PyQt6.QtCore import QObject, pyqtSignal, QTimer

from src.dynamics import TargetState, UAVFlightTrajectory, create_trajectory
from src.sensors import RadarSensor, CameraSensor, SensorMeasurement, reconstruct_pseudo_cartesian
from src.simulator import AsyncSensorEventSimulator
from src.ekf import ExtendedKalmanFilter
from src.metrics import compute_nees_series, compute_ospa_series, compute_track_continuity_and_idf1
from src.dataset_loader import (
    _detect_csv_format,
    load_dataset,
    load_dataset_manifest,
    load_real_sensor_dataset,
    load_sensor_packets_csv,
    resolve_dataset_path,
)
from src.live_engine import (
    ALL_FUSION_MODES,
    LiveUDPReceiver,
    OnlineMultiModeFusionEngine,
    OpenSkyLiveStreamer,
    RealSensorPacketStreamer,
    RealTimeDatasetStreamer,
    SimulationFrame,
    SyntheticPacketRecord,
)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SimulationWorker(QObject):
    """
    Simulation & Real-Time Live Stream Controller for the Tactical GUI.
    """
    ALL_MODES = ALL_FUSION_MODES
    ALL_SCENARIOS = ["CV", "CT", "EVASIVE"]

    frame_ready = pyqtSignal(object, object, object, object)  # frame, gt_history, ekf_history, raw_history
    playback_state_changed = pyqtSignal(bool)
    mode_changed = pyqtSignal(str)
    scenario_changed = pyqtSignal(str)
    data_source_changed = pyqtSignal(str, str)  # source_type, human_label
    source_status_changed = pyqtSignal(str)
    source_metadata_changed = pyqtSignal(dict)
    live_summary_ready = pyqtSignal(dict)
    simulation_finished = pyqtSignal()

    def __init__(
        self,
        sim_duration: float = 20.0,
        seed: int = 42,
        default_source: str = "SIM_6DOF",
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.default_sim_duration = float(sim_duration)
        self.sim_duration = float(sim_duration)
        self.seed = int(seed)

        # Simulation platform & target parameters (for SIM_6DOF)
        self.uav_pos = np.array([0.0, 0.0, -150.0], dtype=np.float64)
        self.true_initial_state = TargetState(
            x=1200.0,
            vx=35.0,
            y=-800.0,
            vy=25.0,
            z=-500.0,
            vz=-4.0,
        )
        self.initial_offset = np.array([80.0, -15.0, -90.0, 10.0, 40.0, 6.0])
        self.x_init_guess = self.true_initial_state.to_vector() + self.initial_offset
        self.P_init = np.diag([
            150.0**2, 20.0**2,
            150.0**2, 20.0**2,
            100.0**2, 15.0**2,
        ])

        # Configurable Sensor & EKF Parameters
        self.radar_freq_hz: float = 10.0
        self.radar_sigma_m: float = 6.0
        self.radar_latency_s: float = 0.008
        self.radar_jitter_s: float = 0.002

        self.cam_freq_hz: float = 30.0
        self.cam_sigma_rad: float = 0.004
        self.cam_latency_s: float = 0.040
        self.cam_jitter_s: float = 0.005
        self.cam_clock_bias_s: float = 0.025

        self.q_continuous: float = 0.8
        self.max_buffer_size: int = 150
        self.scenario_type: str = "EVASIVE"
        self.uav_motion_enabled: bool = True
        self.custom_config_active: bool = False

        # Active state & Data Source
        self.source_type: str = "SIM_6DOF"
        self.source_label: str = "6-DOF SİMÜLASYON [EVASIVE]"
        self.active_dataset_path: Optional[str] = None
        self.active_source_meta: Dict[str, Any] = {
            "source_type": "SIM_6DOF",
            "collection": "sim",
            "dataset_id": "EVASIVE",
            "label": self.source_label,
            "sensor_kind": "SIM_6DOF",
            "citation": "6-DOF RK4 Kinematik + Sentetik CFAR",
            "doi": "-",
            "duration_s": self.sim_duration,
            "packet_count": 0,
            "live_detail": "",
            "opensky_aircraft": [],
            "udp_test_running": False,
        }
        self.udp_port: int = 5005

        self.current_mode = "MODE_C"
        self.speed_multiplier = 1.0  # 0.5, 1.0, 2.0, or 0.0 (Max speed)
        self.is_playing = False
        self.current_time = 0.0

        # Precomputed frame cache for SIM_6DOF scrubbing
        self._mode_frames: Dict[str, List[SimulationFrame]] = {}
        self._mode_gt_tracks: Dict[str, np.ndarray] = {}
        self._mode_ekf_tracks: Dict[str, np.ndarray] = {}
        self._mode_uav_tracks: Dict[str, np.ndarray] = {}
        self._mode_raw_points: Dict[str, List[tuple]] = {}

        # Real-time online components
        self._online_engine: Optional[OnlineMultiModeFusionEngine] = None
        self._online_streamer: Optional[Any] = None
        self._udp_receiver: Optional[LiveUDPReceiver] = None
        self._udp_pub_stop: Optional[threading.Event] = None
        self._udp_pub_thread: Optional[threading.Thread] = None
        self._opensky_streamer: Optional[OpenSkyLiveStreamer] = None
        self._last_opensky_ver: int = -1
        self._packet_csv_list: List[Tuple[SensorMeasurement, Optional[TargetState]]] = []
        self._packet_csv_idx: int = 0
        self._udp_initialized_origin: bool = False
        self._online_preview_anchor: Optional[Tuple[np.ndarray, np.ndarray]] = None

        # Timer for 60 FPS playback / live stream polling (16 ms interval)
        self._timer_interval_ms = 16
        self._timer = QTimer(self)
        self._timer.setInterval(self._timer_interval_ms)
        self._timer.timeout.connect(self._on_timer_tick)

        if str(default_source).upper() == "AUTO_REAL":
            self._init_default_real_source()
        else:
            self.recompute_all_modes()

    def _init_default_real_source(self) -> None:
        """Selects best available real hardware dataset at GUI launch (no fake sim startup)."""
        manifest = load_dataset_manifest()
        preferred = None
        for col in ("qdrone", "mmaud", "ntu_viral", "euroc"):
            cands = [m for m in manifest if m.get("collection") == col]
            if cands:
                preferred = cands[0]
                break
        if preferred is not None:
            path = os.path.join(REPO_ROOT, preferred["rel_path"])
            src = "REAL_SENSOR" if str(preferred.get("sensor_kind", "")).startswith("REAL_HARDWARE") else "REAL_DATASET"
            try:
                self.set_data_source(src, dataset_path=path, emit_frame=False)
                return
            except Exception:
                pass
        self.recompute_all_modes()

    # -------------------------------------------------------------------------
    # Batch 6-DOF Precomputation (for timeline scrubbing in SIM_6DOF mode)
    # -------------------------------------------------------------------------

    def recompute_all_modes(self) -> None:
        """Recomputes active source: precomputes SIM_6DOF or resets active real-time stream."""
        if self.source_type == "SIM_6DOF":
            for mode in self.ALL_MODES:
                self._compute_mode_data(mode)
        elif self.source_type in ("REAL_DATASET", "REAL_SENSOR", "PACKET_CSV") and self.active_dataset_path:
            self.set_data_source(self.source_type, dataset_path=self.active_dataset_path, emit_frame=False)

    def _compute_mode_data(self, mode: str) -> None:
        """Runs the EKF engine for SIM_6DOF mode and stores timeline frames."""
        rng = np.random.default_rng(self.seed)
        trajectory = create_trajectory(self.scenario_type, self.true_initial_state, t0=0.0)
        uav_traj = UAVFlightTrajectory(
            initial_pos=self.uav_pos,
            cruise_speed=28.0,
            orbit_radius=380.0,
            dynamic_flight=self.uav_motion_enabled,
        )

        if mode == "MODE_A":
            radar = RadarSensor(self.radar_freq_hz, self.radar_sigma_m, 0.0, 0.0, 0.0, rng=rng)
            camera = CameraSensor(self.cam_freq_hz, self.cam_sigma_rad, self.cam_sigma_rad, 0.0, 0.0, 0.0, rng=rng)
            is_naive, enable_oosm, strategy = False, False, "ROLLBACK"
        else:
            radar = RadarSensor(self.radar_freq_hz, self.radar_sigma_m, self.radar_latency_s, self.radar_jitter_s, 0.0, rng=rng)
            camera = CameraSensor(self.cam_freq_hz, self.cam_sigma_rad, self.cam_sigma_rad, self.cam_latency_s, self.cam_jitter_s, self.cam_clock_bias_s, rng=rng)
            if mode == "MODE_B":
                is_naive, enable_oosm, strategy = True, False, "ROLLBACK"
            elif mode == "MODE_C":
                is_naive, enable_oosm, strategy = False, True, "ROLLBACK"
            elif mode == "MODE_D":
                is_naive, enable_oosm, strategy = False, True, "RETRODICTION"
            else:
                is_naive, enable_oosm, strategy = False, True, "EXTRAPOLATION"

        sim = AsyncSensorEventSimulator(trajectory)
        sim.register_sensor(radar, phase_offset=0.0)
        sim.register_sensor(camera, phase_offset=0.0125)
        sim.populate_events(t_start=0.0, t_end=self.sim_duration, uav_position_fn=uav_traj.get_position)

        q_eff = self.q_continuous
        if self.scenario_type == "CT":
            q_eff = max(q_eff, 6.0)
        elif self.scenario_type == "EVASIVE":
            q_eff = max(q_eff, 14.0)

        ekf = ExtendedKalmanFilter(
            initial_state=self.x_init_guess.copy(),
            initial_covariance=self.P_init.copy(),
            process_noise_spectral_density=q_eff,
            enable_oosm_buffer=enable_oosm,
            max_buffer_size=self.max_buffer_size,
            oosm_strategy=strategy,
        )

        frames: List[SimulationFrame] = []
        gt_track_list, ekf_track_list, uav_track_list, raw_points_list = [], [], [], []
        rolling_packets: List[SyntheticPacketRecord] = []
        running_pos_errors: List[float] = []
        running_nees_vals: List[float] = []

        latest_radar_range: Optional[float] = None
        latest_radar_gt: Optional[float] = None
        latest_cam_angles: Optional[Tuple[float, float]] = None
        latest_cam_deg: Optional[Tuple[float, float]] = None
        latest_cam_gt_deg: Optional[Tuple[float, float]] = None
        prev_oosm_count = 0
        seq_counter = 0

        import time
        for event in sim:
            seq_counter += 1
            bias_offset = self.cam_clock_bias_s if (event.sensor_type == "CAMERA" and mode != "MODE_A") else 0.0
            t_phys = max(0.0, event.t_capture - bias_offset)
            uav_pos_cap = uav_traj.get_position(t_phys)
            gt_at_cap = trajectory.get_state(t_phys)
            rel_cap = gt_at_cap.position - uav_pos_cap
            true_r_cap = float(np.linalg.norm(rel_cap))

            if event.sensor_type == "RADAR":
                meas_r = float(event.z[0])
                latest_radar_range = meas_r
                latest_radar_gt = true_r_cap
                err_r = meas_r - true_r_cap
                raw_str = f"R = {meas_r:7.2f} m"
                true_str = f"R_gt = {true_r_cap:7.2f} m"
                delta_str = f"dR = {err_r:+5.2f} m"
            else:
                meas_psi = float(event.z[0])
                meas_lam = float(event.z[1])
                latest_cam_angles = (meas_psi, meas_lam)
                true_psi = float(np.arctan2(rel_cap[1], rel_cap[0]))
                true_lam = float(np.arcsin(np.clip(rel_cap[2] / max(true_r_cap, 1e-6), -1.0, 1.0)))
                m_psi_deg, m_lam_deg = float(np.degrees(meas_psi)), float(np.degrees(meas_lam))
                t_psi_deg, t_lam_deg = float(np.degrees(true_psi)), float(np.degrees(true_lam))
                latest_cam_deg = (m_psi_deg, m_lam_deg)
                latest_cam_gt_deg = (t_psi_deg, t_lam_deg)
                raw_str = f"AZ:{m_psi_deg:+6.2f}° EL:{m_lam_deg:+6.2f}°"
                true_str = f"AZ:{t_psi_deg:+6.2f}° EL:{t_lam_deg:+6.2f}°"
                delta_str = f"dAZ:{m_psi_deg - t_psi_deg:+5.2f}° dEL:{m_lam_deg - t_lam_deg:+5.2f}°"

            raw_pos: Optional[np.ndarray] = None
            if latest_radar_range is not None and latest_cam_angles is not None:
                raw_pos = reconstruct_pseudo_cartesian(
                    range_val=latest_radar_range,
                    azimuth_val=latest_cam_angles[0],
                    elevation_val=latest_cam_angles[1],
                    uav_pos=uav_pos_cap,
                )

            is_oosm_event = bool(enable_oosm and event.t_capture < ekf.current_time - 1e-9)
            t0_ns = time.perf_counter_ns()
            ekf.update(event, uav_pos=uav_pos_cap, is_naive=is_naive)
            step_us = (time.perf_counter_ns() - t0_ns) / 1000.0

            t_eval = event.t_receive if is_naive else ekf.current_time
            uav_pos_eval = uav_traj.get_position(t_eval)
            gt_state = trajectory.get_state(t_eval)
            target_gt_pos = gt_state.position.copy()
            target_gt_vel = gt_state.velocity.copy()
            gt_vec = gt_state.to_vector()

            est_state = ekf.x.flatten().copy()
            ekf_pos = est_state[[0, 2, 4]]
            ekf_vel = est_state[[1, 3, 5]]
            cov_2d = ekf.P[[0, 2], :][:, [0, 2]].copy()

            err_pos = float(np.linalg.norm(ekf_pos - target_gt_pos))
            err_vel = float(np.linalg.norm(ekf_vel - target_gt_vel))
            range_to_target = float(np.linalg.norm(ekf_pos - uav_pos_eval))
            altitude = float(-ekf_pos[2])

            nees_val = float(compute_nees_series(est_state.reshape(1, 6), gt_vec.reshape(1, 6), [ekf.P])[0])
            ospa_val = float(compute_ospa_series(np.array([err_pos]), nees_series=np.array([nees_val]))[0])

            if t_eval >= 3.0 or len(running_pos_errors) < 10:
                running_pos_errors.append(err_pos)
                running_nees_vals.append(nees_val)

            mae_pos = float(np.mean(running_pos_errors))
            tc_dict = compute_track_continuity_and_idf1(
                np.array(running_pos_errors),
                nees_series=np.array(running_nees_vals),
            )

            is_oosm_now = is_oosm_event or (ekf.oosm_count > prev_oosm_count)
            prev_oosm_count = ekf.oosm_count

            latency_ms = max(0.0, (event.t_receive - t_phys) * 1000.0)
            if is_oosm_now:
                pkt_status = {"MODE_C": "OOSM-ROLLBACK", "MODE_D": "OOSM-MOD-EKF"}.get(mode, "OOSM-PREDICT")
            elif mode == "MODE_B" and latency_ms > 1.0:
                pkt_status = "NAIVE-DELAY"
            else:
                pkt_status = "IN-SEQ"

            rolling_packets.append(SyntheticPacketRecord(
                seq_id=seq_counter,
                sensor_type=event.sensor_type,
                t_capture=event.t_capture,
                t_receive=event.t_receive,
                latency_ms=latency_ms,
                raw_meas_str=raw_str,
                true_meas_str=true_str,
                noise_delta_str=delta_str,
                status=pkt_status,
                is_oosm=is_oosm_now,
            ))

            frames.append(SimulationFrame(
                timestamp=t_eval,
                sim_mode=mode,
                target_gt_pos=target_gt_pos,
                target_gt_vel=target_gt_vel,
                uav_pos=uav_pos_eval.copy(),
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
                progress_pct=(t_eval / self.sim_duration) * 100.0,
                packet_seq_id=seq_counter,
                t_capture=event.t_capture,
                t_receive=event.t_receive,
                latency_ms=latency_ms,
                latest_radar_meas=latest_radar_range,
                latest_radar_gt=latest_radar_gt,
                latest_cam_meas=latest_cam_deg,
                latest_cam_gt=latest_cam_gt_deg,
                recent_packets=list(rolling_packets[-25:]),
                nees_val=nees_val,
                nis_val=ekf.last_nis,
                ospa_val=ospa_val,
                mae_pos=mae_pos,
                track_continuity_pct=tc_dict["track_continuity_pct"],
                idf1_score=tc_dict["idf1_score"],
                step_exec_us=step_us,
                has_ground_truth=True,
            ))
            gt_track_list.append(target_gt_pos)
            ekf_track_list.append(ekf_pos)
            uav_track_list.append(uav_pos_eval.copy())
            if raw_pos is not None:
                raw_points_list.append((t_eval, raw_pos))

        self._mode_frames[mode] = frames
        self._mode_gt_tracks[mode] = np.array(gt_track_list)
        self._mode_ekf_tracks[mode] = np.array(ekf_track_list)
        self._mode_uav_tracks[mode] = np.array(uav_track_list)
        self._mode_raw_points[mode] = raw_points_list

    # -------------------------------------------------------------------------
    # Data Source Switching (MMAUD, Q-Drone, NTU VIRAL, EuRoC, UDP, OpenSky)
    # -------------------------------------------------------------------------

    @property
    def is_udp_test_running(self) -> bool:
        return self._udp_pub_thread is not None and self._udp_pub_thread.is_alive()

    def stop_udp_test_stream(self) -> None:
        """Stops the built-in background UDP test streamer if active."""
        if self._udp_pub_stop is not None:
            self._udp_pub_stop.set()
        if self._udp_pub_thread is not None and self._udp_pub_thread.is_alive():
            self._udp_pub_thread.join(timeout=0.5)
        self._udp_pub_stop = None
        self._udp_pub_thread = None
        if self.active_source_meta.get("udp_test_running"):
            self.active_source_meta["udp_test_running"] = False
            self.source_metadata_changed.emit(dict(self.active_source_meta))

    def start_udp_test_stream(self, dataset_path: Optional[str] = None, speed: float = 1.0) -> bool:
        """Streams a real academic dataset asynchronously to local UDP receiver port."""
        self.stop_udp_test_stream()
        target_path = dataset_path
        if not target_path:
            manifest = load_dataset_manifest()
            if manifest:
                target_path = os.path.join(REPO_ROOT, manifest[0]["rel_path"])
        if not target_path:
            return False

        resolved = resolve_dataset_path(target_path)
        stop_ev = threading.Event()
        self._udp_pub_stop = stop_ev
        udp_target_port = int(self.udp_port or 5005)

        def _publish_loop() -> None:
            import heapq
            import json
            import socket
            with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
                hdr = next(csv.reader(f), [])
            fmt = _detect_csv_format(hdr)
            rng = np.random.default_rng(42)
            events: List[tuple] = []
            seq = 0
            if fmt == "REAL_SENSOR_PACKETS":
                ds = load_real_sensor_dataset(resolved, max_duration=None)
                p_cfg = ds.recommended_filter_params()
                bias_s = 0.0
                for pkt in ds.packets:
                    is_sec = (
                        pkt.sensor_type in ("RADAR_AZEL", "CAMERA")
                        if ds.is_radar_dataset
                        else (pkt.sensor_type == "BARO" or pkt.sensor_id in ds.delayed_uwb_ids)
                    )
                    lat = p_cfg["secondary_latency_s"] if is_sec else p_cfg["primary_latency_s"]
                    jit = p_cfg["secondary_jitter_s"] if is_sec else p_cfg["primary_jitter_s"]
                    t_rx = pkt.t_capture + max(0.0, lat + float(rng.normal(0.0, jit)))
                    m = SensorMeasurement(pkt.t_capture, pkt.sensor_type, pkt.z, pkt.R_cov, t_rx, pkt.anchor_pos)
                    seq += 1
                    heapq.heappush(events, (t_rx, seq, m, pkt.gt_state, pkt.anchor_pos))
            else:
                ds = load_dataset(resolved, max_duration=None)
                p_cfg = ds.recommended_filter_params()
                bias_s = float(p_cfg["cam_clock_bias_s"])
                r_sen = RadarSensor(10.0, p_cfg["radar_sigma_m"], p_cfg["radar_latency_s"], p_cfg["radar_jitter_s"], 0.0, rng=rng)
                c_sen = CameraSensor(30.0, p_cfg["cam_sigma_rad"], p_cfg["cam_sigma_rad"], p_cfg["cam_latency_s"], p_cfg["cam_jitter_s"], bias_s, rng=rng)
                for sen, off in [(r_sen, 0.0), (c_sen, 0.0125)]:
                    t = off
                    while t <= ds.duration_s + 1e-9:
                        gt = ds.get_state(t)
                        uav_p = ds.get_uav_position(t)
                        m = sen.measure(t, gt.position, uav_pos=uav_p)
                        seq += 1
                        heapq.heappush(events, (m.t_receive, seq, m, gt, uav_p))
                        t += sen.period

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            wall0 = time.monotonic()
            spd = max(0.25, float(speed))
            try:
                while events and not stop_ev.is_set():
                    t_rx, _, m, gt, uav_p = heapq.heappop(events)
                    wait_s = (wall0 + t_rx / spd) - time.monotonic()
                    if wait_s > 0 and stop_ev.wait(wait_s):
                        break
                    payload = {
                        "t_capture": float(m.t_capture),
                        "t_receive": float(m.t_receive),
                        "sensor_type": m.sensor_type,
                        "z": [float(v) for v in m.z],
                        "R_cov": m.R_cov.tolist(),
                        "uav_pos": [float(v) for v in uav_p],
                        "gt_pos": [float(v) for v in gt.position],
                        "gt_vel": [float(v) for v in gt.velocity],
                        "cam_clock_bias_s": bias_s,
                    }
                    sock.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", udp_target_port))
            finally:
                sock.close()

        self._udp_pub_thread = threading.Thread(target=_publish_loop, name="GuiUdpTestStreamer", daemon=True)
        self._udp_pub_thread.start()
        self.active_source_meta["udp_test_running"] = True
        self.active_source_meta["live_detail"] = f"Yerleşik Test Yayını: {os.path.basename(resolved)} -> :{udp_target_port}"
        self.source_metadata_changed.emit(dict(self.active_source_meta))
        return True

    def get_opensky_aircraft(self) -> List[Dict[str, Any]]:
        if self._opensky_streamer is not None:
            return list(self._opensky_streamer.available_aircraft)
        return []

    def select_opensky_aircraft(self, icao24: str) -> None:
        if self._opensky_streamer is not None and icao24:
            self._opensky_streamer.select_aircraft(icao24)
            self._emit_opensky_meta()

    def refresh_opensky_aircraft(self) -> None:
        if self._opensky_streamer is not None:
            self._opensky_streamer.refresh_now()

    def _emit_opensky_meta(self) -> None:
        if self._opensky_streamer is None:
            return
        ac = self._opensky_streamer.active_aircraft_info or {}
        if ac:
            detail = (
                f"{ac.get('callsign', '--')} ({ac.get('country', '')}) | "
                f"{ac.get('lat', 0.0):.3f}°N, {ac.get('lon', 0.0):.3f}°E | "
                f"İrtifa: {ac.get('alt_m', 0.0):.0f}m | Hız: {ac.get('speed_ms', 0.0):.0f}m/s | "
                f"Son API: {self._opensky_streamer.last_update_str}"
            )
        else:
            detail = self._opensky_streamer.status_message
        self.active_source_meta["live_detail"] = detail
        self.active_source_meta["opensky_aircraft"] = list(self._opensky_streamer.available_aircraft)
        self.active_source_meta["active_icao24"] = ac.get("icao24", "")
        self.source_metadata_changed.emit(dict(self.active_source_meta))

    def stop_live_sources(self) -> None:
        """Cleanly stops background UDP / OpenSky threads."""
        self.stop_udp_test_stream()
        if self._udp_receiver is not None:
            self._udp_receiver.stop()
            self._udp_receiver = None
        if self._opensky_streamer is not None:
            self._opensky_streamer.stop()
            self._opensky_streamer = None

    def set_data_source(
        self,
        source_type: str,
        dataset_path: Optional[str] = None,
        udp_port: int = 5005,
        emit_frame: bool = True,
    ) -> str:
        """
        Switches active data source between real hardware streams, flight datasets,
        network/ADS-B feeds, and optional 6-DOF simulation.
        Real datasets and network streams never precompute; packets are processed
        strictly online at arrival epoch t_receive.
        """
        self.pause()
        self.stop_live_sources()
        self.current_time = 0.0
        self._online_streamer = None
        self._packet_csv_list = []
        self._packet_csv_idx = 0
        self._udp_initialized_origin = False
        self._online_preview_anchor = None

        src = str(source_type).upper().strip()

        if src in ("REAL_DATASET", "REAL_SENSOR", "PACKET_CSV"):
            raw_target = dataset_path or os.path.join(REPO_ROOT, "datasets", "ntu_viral", "ntu_viral_eee_01.csv")
            fpath = resolve_dataset_path(raw_target)
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                headers = next(csv.reader(f), [])
            fmt = _detect_csv_format(headers)
            if fmt == "REAL_SENSOR_PACKETS":
                src = "REAL_SENSOR"
            elif fmt == "SENSOR_PACKETS":
                src = "PACKET_CSV"
            else:
                src = "REAL_DATASET"
        else:
            fpath = ""

        if src == "SIM_6DOF":
            self.source_type = "SIM_6DOF"
            self.active_dataset_path = None
            self.sim_duration = self.default_sim_duration
            self.source_label = f"6-DOF SİMÜLASYON [{self.scenario_type}]"
            self._online_engine = None
            self.active_source_meta = {
                "source_type": "SIM_6DOF",
                "collection": "sim",
                "dataset_id": self.scenario_type,
                "label": self.source_label,
                "sensor_kind": "SIM_6DOF",
                "citation": "6-DOF RK4 Kinematik + Sentetik CFAR",
                "doi": "-",
                "duration_s": self.sim_duration,
                "packet_count": 0,
                "live_detail": f"Manevra: {self.scenario_type} | RADAR {self.radar_freq_hz:.0f}Hz + EO/IR {self.cam_freq_hz:.0f}Hz",
                "opensky_aircraft": [],
                "udp_test_running": False,
            }
            self.recompute_all_modes()

        elif src == "REAL_SENSOR":
            ds_pkt = load_real_sensor_dataset(fpath, max_duration=None, trim_static_prefix=True)
            params = ds_pkt.recommended_filter_params()
            self.source_type = "REAL_SENSOR"
            self.active_dataset_path = os.path.abspath(fpath)
            self.sim_duration = max(2.0, float(ds_pkt.duration_s))
            self.source_label = ds_pkt.metadata.name

            x0 = ds_pkt.get_state(0.0).to_vector() + params["initial_offset"]
            q_eff = self.q_continuous if self.custom_config_active else params["q_continuous"]
            buf_eff = (
                max(self.max_buffer_size, 50)
                if self.custom_config_active
                else max(self.max_buffer_size, int(params.get("max_buffer_size", 300)))
            )
            prim_lat = self.radar_latency_s if self.custom_config_active else params["primary_latency_s"]
            prim_jit = self.radar_jitter_s if self.custom_config_active else params["primary_jitter_s"]
            sec_lat = self.cam_latency_s if self.custom_config_active else params["secondary_latency_s"]
            sec_jit = self.cam_jitter_s if self.custom_config_active else params["secondary_jitter_s"]

            self._online_engine = OnlineMultiModeFusionEngine(
                initial_state=x0,
                initial_covariance=params["P_init"],
                process_noise_spectral_density=q_eff,
                max_buffer_size=buf_eff,
                sim_duration=self.sim_duration,
                mahalanobis_gate=params.get("mahalanobis_gate"),
            )
            self._online_streamer = RealSensorPacketStreamer(
                dataset=ds_pkt,
                engine=self._online_engine,
                duration_s=self.sim_duration,
                primary_latency_s=prim_lat,
                primary_jitter_s=prim_jit,
                secondary_latency_s=sec_lat,
                secondary_jitter_s=sec_jit,
                seed=self.seed,
            )
            self._online_preview_anchor = (ds_pkt.get_state(0.0).position, ds_pkt.default_uav_pos)
            kind = "REAL_HARDWARE_RADAR" if ds_pkt.is_radar_dataset else "REAL_HARDWARE_UWB_BARO"
            col = "mmaud" if ds_pkt.is_radar_dataset else "qdrone"
            self.active_source_meta = {
                "source_type": "REAL_SENSOR",
                "collection": col,
                "dataset_id": ds_pkt.metadata.dataset_id,
                "label": ds_pkt.metadata.name,
                "sensor_kind": kind,
                "citation": ds_pkt.metadata.citation,
                "doi": ds_pkt.metadata.doi,
                "duration_s": self.sim_duration,
                "packet_count": ds_pkt.metadata.sample_count,
                "live_detail": f"Gerçek Donanım Paketi: {ds_pkt.metadata.sample_count} ölçüm | {ds_pkt.duration_s:.1f}s Tam Uçuş",
                "opensky_aircraft": [],
                "udp_test_running": False,
            }

        elif src == "REAL_DATASET":
            ds = load_dataset(fpath, max_duration=None)
            params = ds.recommended_filter_params()
            self.source_type = "REAL_DATASET"
            self.active_dataset_path = os.path.abspath(fpath)
            self.sim_duration = max(5.0, float(ds.duration_s))
            self.source_label = ds.metadata.name

            x0 = ds.get_state(0.0).to_vector() + params["initial_offset"]
            q_eff = self.q_continuous if self.custom_config_active else params["q_continuous"]
            buf_eff = (
                max(self.max_buffer_size, 50)
                if self.custom_config_active
                else max(self.max_buffer_size, int(params.get("max_buffer_size", 250)))
            )
            bias_eff = self.cam_clock_bias_s if self.custom_config_active else params["cam_clock_bias_s"]

            self._online_engine = OnlineMultiModeFusionEngine(
                initial_state=x0,
                initial_covariance=params["P_init"],
                process_noise_spectral_density=q_eff,
                max_buffer_size=buf_eff,
                sim_duration=self.sim_duration,
            )
            self._online_streamer = RealTimeDatasetStreamer(
                trajectory=ds,
                uav_position_fn=ds.get_uav_position,
                duration_s=self.sim_duration,
                engine=self._online_engine,
                radar_freq_hz=self.radar_freq_hz,
                radar_sigma_m=params["radar_sigma_m"],
                radar_latency_s=self.radar_latency_s,
                radar_jitter_s=self.radar_jitter_s,
                cam_freq_hz=self.cam_freq_hz,
                cam_sigma_rad=params["cam_sigma_rad"],
                cam_latency_s=self.cam_latency_s,
                cam_jitter_s=self.cam_jitter_s,
                cam_clock_bias_s=bias_eff,
                seed=self.seed,
                enable_dsp=False,
            )
            self._online_preview_anchor = (ds.get_state(0.0).position, ds.get_uav_position(0.0))
            col = "euroc" if "euroc" in ds.metadata.dataset_id else "ntu_viral"
            self.active_source_meta = {
                "source_type": "REAL_DATASET",
                "collection": col,
                "dataset_id": ds.metadata.dataset_id,
                "label": ds.metadata.name,
                "sensor_kind": "REAL_FLIGHT_TRAJECTORY",
                "citation": ds.metadata.citation,
                "doi": ds.metadata.doi,
                "duration_s": self.sim_duration,
                "packet_count": ds.metadata.sample_count,
                "live_detail": f"Gerçek GT Yörünge ({ds.duration_s:.1f}s) -> Anlık Radar 10Hz + Kamera 30Hz Füzyon",
                "opensky_aircraft": [],
                "udp_test_running": False,
            }

        elif src == "PACKET_CSV":
            packets = load_sensor_packets_csv(fpath)
            self.source_type = "PACKET_CSV"
            self.active_dataset_path = os.path.abspath(fpath)
            self._packet_csv_list = packets
            self._packet_csv_idx = 0
            last_t = packets[-1][0].t_receive if packets else 20.0
            self.sim_duration = max(5.0, float(last_t))
            self.source_label = f"SENSÖR CSV: {os.path.basename(fpath)}"

            first_meas, first_gt = packets[0] if packets else (None, None)
            if first_gt is not None:
                x0 = first_gt.to_vector() + np.array([5.0, 0.0, -5.0, 0.0, 2.0, 0.0])
            else:
                x0 = np.array([65.0, 0.0, -45.0, 0.0, -25.0, 0.0], dtype=np.float64)
            P0 = np.diag([50.0**2, 10.0**2, 50.0**2, 10.0**2, 30.0**2, 5.0**2])
            self._online_engine = OnlineMultiModeFusionEngine(x0, P0, self.q_continuous, self.max_buffer_size, self.sim_duration)
            uav_p = first_meas.uav_pos if (first_meas and first_meas.uav_pos is not None) else np.array([0.0, 0.0, -2.0])
            self._online_preview_anchor = (x0[[0, 2, 4]], uav_p)
            self.active_source_meta = {
                "source_type": "PACKET_CSV",
                "collection": "csv",
                "dataset_id": os.path.basename(fpath),
                "label": self.source_label,
                "sensor_kind": "PACKET_CSV",
                "citation": "Kullanıcı Sensör Paketi CSV",
                "doi": "-",
                "duration_s": self.sim_duration,
                "packet_count": len(packets),
                "live_detail": f"Dış Paket CSV: {len(packets)} paket | {self.sim_duration:.1f}s",
                "opensky_aircraft": [],
                "udp_test_running": False,
            }

        elif src == "LIVE_UDP":
            self.source_type = "LIVE_UDP"
            self.active_dataset_path = None
            self.sim_duration = 120.0
            self._udp_receiver = LiveUDPReceiver(host="127.0.0.1", port=int(udp_port))
            self.udp_port = self._udp_receiver.port
            self.source_label = f"CANLI UDP [PORT :{self.udp_port}]"
            x0 = np.array([65.0, 0.0, -45.0, 0.0, -25.0, 0.0], dtype=np.float64)
            P0 = np.diag([150.0**2, 20.0**2, 150.0**2, 20.0**2, 100.0**2, 15.0**2])
            self._online_engine = OnlineMultiModeFusionEngine(x0, P0, max(self.q_continuous, 2.5), self.max_buffer_size, self.sim_duration)
            self._online_preview_anchor = (x0[[0, 2, 4]], np.array([0.0, 0.0, -2.0], dtype=np.float64))
            self.active_source_meta = {
                "source_type": "LIVE_UDP",
                "collection": "udp",
                "dataset_id": f"udp_{self.udp_port}",
                "label": self.source_label,
                "sensor_kind": "LIVE_UDP",
                "citation": f"Gerçek Zamanlı UDP JSON Dinleyici (127.0.0.1:{self.udp_port})",
                "doi": "-",
                "duration_s": 120.0,
                "packet_count": 0,
                "live_detail": f"Port :{self.udp_port} dinleniyor — [ TEST YAYINI BAŞLAT ] ile paket gönderebilirsiniz",
                "opensky_aircraft": [],
                "udp_test_running": False,
            }

        elif src == "LIVE_OPENSKY":
            self.source_type = "LIVE_OPENSKY"
            self.active_dataset_path = None
            self.sim_duration = 120.0
            self._last_opensky_ver = -1
            self.source_label = "CANLI OPENSKY ADS-B [GERÇEK UÇAK]"
            x0 = np.array([1200.0, 50.0, 1200.0, 50.0, -1200.0, 0.0], dtype=np.float64)
            P0 = np.diag([150.0**2, 25.0**2, 150.0**2, 25.0**2, 100.0**2, 15.0**2])
            self._online_engine = OnlineMultiModeFusionEngine(x0, P0, 3.0, self.max_buffer_size, self.sim_duration)
            self._opensky_streamer = OpenSkyLiveStreamer(self._online_engine)
            self._online_preview_anchor = (x0[[0, 2, 4]], np.array([0.0, 0.0, -10.0], dtype=np.float64))
            self.active_source_meta = {
                "source_type": "LIVE_OPENSKY",
                "collection": "opensky",
                "dataset_id": "opensky_adsb",
                "label": self.source_label,
                "sensor_kind": "LIVE_OPENSKY",
                "citation": "OpenSky Network Canlı ADS-B REST API (Türkiye Hava Sahası)",
                "doi": "-",
                "duration_s": 120.0,
                "packet_count": 0,
                "live_detail": "OpenSky Network API'ye bağlanılıyor...",
                "opensky_aircraft": [],
                "udp_test_running": False,
            }

        else:
            raise ValueError(f"Bilinmeyen veri kaynağı: '{source_type}'")

        self.data_source_changed.emit(self.source_type, self.source_label)
        self.source_status_changed.emit(f"AKTİF KAYNAK: {self.source_label}")
        self.source_metadata_changed.emit(dict(self.active_source_meta))
        if emit_frame:
            self._emit_current_frame()
        return self.source_label

    def get_live_comparison_summary(self) -> Dict[str, Any]:
        """Returns accumulated 5-mode performance metrics from the active online engine."""
        if self._online_engine is not None:
            summary = self._online_engine.get_live_metrics_summary()
            summary["dataset_label"] = self.source_label
            summary["duration_s"] = self.current_time
            summary["packet_count"] = self._online_engine.total_processed("MODE_C")
            summary["citation"] = self.active_source_meta.get("citation", "-")
            summary["sensor_kind"] = self.active_source_meta.get("sensor_kind", self.source_type)
            return summary
        return {}

    # -------------------------------------------------------------------------
    # Playback & Live Stream Control Methods
    # -------------------------------------------------------------------------

    def play(self) -> None:
        """Starts playback or live real-time streaming."""
        if not self.is_playing:
            self.is_playing = True
            self._timer.start()
            self.playback_state_changed.emit(True)

    def pause(self) -> None:
        """Pauses playback / live stream polling."""
        if self.is_playing:
            self.is_playing = False
            self._timer.stop()
            self.playback_state_changed.emit(False)

    def toggle_play_pause(self) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def reset(self) -> None:
        """Resets timeline to 0.0s (re-initializes online stream if in real-dataset mode)."""
        self.pause()
        self.current_time = 0.0
        if self.source_type != "SIM_6DOF":
            self.set_data_source(self.source_type, dataset_path=self.active_dataset_path, udp_port=self.udp_port, emit_frame=True)
        else:
            self._emit_current_frame()

    def seek_time(self, target_time: float) -> None:
        """Jumps to target_time (instant scrub in SIM_6DOF, or advances online stream to target_time)."""
        target = max(0.0, min(self.sim_duration, float(target_time)))
        if self.source_type == "SIM_6DOF":
            self.current_time = target
        elif self.source_type in ("REAL_DATASET", "REAL_SENSOR") and self._online_streamer is not None:
            if target < self.current_time - 1e-6:
                self.set_data_source(self.source_type, dataset_path=self.active_dataset_path, emit_frame=False)
            self.current_time = target
            if target > 0.0:
                self._online_streamer.step_to(self.current_time)
        else:
            self.current_time = target
        self._emit_current_frame()

    def set_speed(self, multiplier: float) -> None:
        """Sets playback speed multiplier (0.5, 1.0, 2.0, or 0.0 for max speed)."""
        self.speed_multiplier = float(multiplier)

    def set_mode(self, mode: str) -> None:
        """Switches active simulation mode ('MODE_A', 'MODE_B', 'MODE_C', 'MODE_D', 'MODE_E')."""
        if mode in self.ALL_MODES and mode != self.current_mode:
            self.current_mode = mode
            self.mode_changed.emit(mode)
            self._emit_current_frame()

    def set_scenario(self, scenario: str, uav_dynamic: Optional[bool] = None) -> None:
        """Switches active 6-DOF maneuver scenario ('CV', 'CT', 'EVASIVE')."""
        scen = str(scenario).upper().strip()
        if scen not in self.ALL_SCENARIOS:
            return
        changed = scen != self.scenario_type
        self.scenario_type = scen
        if uav_dynamic is not None:
            changed = changed or (bool(uav_dynamic) != self.uav_motion_enabled)
            self.uav_motion_enabled = bool(uav_dynamic)
        if changed and self.source_type == "SIM_6DOF":
            self.source_label = f"6-DOF SİMÜLASYON [{self.scenario_type}]"
            self.active_source_meta["dataset_id"] = self.scenario_type
            self.active_source_meta["label"] = self.source_label
            self.recompute_all_modes()
            self.scenario_changed.emit(self.scenario_type)
            self.source_metadata_changed.emit(dict(self.active_source_meta))
            self._emit_current_frame()

    # -------------------------------------------------------------------------
    # Internal Timer Tick and Frame Dispatch
    # -------------------------------------------------------------------------

    def _on_timer_tick(self) -> None:
        """Advances simulation clock or drains real-time incoming packets."""
        dt_real = self._timer_interval_ms / 1000.0
        sim_dt = dt_real * (self.speed_multiplier if self.speed_multiplier > 0.0 else 8.0)

        if self.source_type == "SIM_6DOF":
            self.current_time += sim_dt
            if self.current_time >= self.sim_duration:
                self.current_time = self.sim_duration
                self._emit_current_frame()
                self.pause()
                self.simulation_finished.emit()
                return
            self._emit_current_frame()

        elif self.source_type in ("REAL_DATASET", "REAL_SENSOR") and self._online_streamer is not None:
            self.current_time = min(self.sim_duration, self.current_time + sim_dt)
            self._online_streamer.step_to(self.current_time, drain_all_remaining=(self.current_time >= self.sim_duration))
            self._emit_current_frame()
            if self.current_time >= self.sim_duration and self._online_streamer.is_finished:
                self.live_summary_ready.emit(self.get_live_comparison_summary())
                self.pause()
                self.simulation_finished.emit()

        elif self.source_type == "PACKET_CSV" and self._online_engine is not None:
            self.current_time = min(self.sim_duration, self.current_time + sim_dt)
            while (
                self._packet_csv_idx < len(self._packet_csv_list)
                and self._packet_csv_list[self._packet_csv_idx][0].t_receive <= self.current_time + 1e-9
            ):
                meas, gt = self._packet_csv_list[self._packet_csv_idx]
                self._packet_csv_idx += 1
                uav_p = meas.uav_pos if meas.uav_pos is not None else np.array([0.0, 0.0, -10.0])
                self._online_engine.process_delayed_packet(
                    event=meas,
                    uav_pos=uav_p,
                    gt_at_cap=gt,
                    also_feed_mode_a=True,
                )
            self._emit_current_frame()
            if self._packet_csv_idx >= len(self._packet_csv_list) and self.current_time >= self.sim_duration:
                self.live_summary_ready.emit(self.get_live_comparison_summary())
                self.pause()
                self.simulation_finished.emit()

        elif self.source_type == "LIVE_UDP" and self._udp_receiver is not None and self._online_engine is not None:
            packets = self._udp_receiver.drain_packets()
            for meas, gt, cam_bias in packets:
                if not self._udp_initialized_origin and gt is not None:
                    self._online_engine.reset(
                        initial_state=gt.to_vector() + np.array([2.5, -0.5, -2.5, 0.5, 1.0, 0.2]),
                        initial_covariance=np.diag([15.0**2, 5.0**2, 15.0**2, 5.0**2, 10.0**2, 3.0**2]),
                        process_noise_spectral_density=max(self.q_continuous, 2.0),
                        max_buffer_size=max(self.max_buffer_size, 250),
                        sim_duration=self.sim_duration,
                        initial_timestamp=max(0.0, meas.t_capture - 0.05),
                    )
                    self._udp_initialized_origin = True
                uav_p = meas.uav_pos if meas.uav_pos is not None else np.array([0.0, 0.0, -2.0])
                self._online_engine.process_delayed_packet(
                    event=meas,
                    uav_pos=uav_p,
                    gt_at_cap=gt,
                    cam_clock_bias_s=cam_bias,
                    also_feed_mode_a=True,
                )
                self.current_time = max(self.current_time, meas.t_receive)
            if packets:
                n_pkt = self._online_engine.total_processed("MODE_C")
                msg = f"CANLI UDP :{self.udp_port} // İşlenen Paket: {n_pkt}"
                self.source_status_changed.emit(msg)
                self.active_source_meta["packet_count"] = n_pkt
                self.active_source_meta["live_detail"] = msg
                self.source_metadata_changed.emit(dict(self.active_source_meta))
            self._emit_current_frame()

        elif self.source_type == "LIVE_OPENSKY" and self._opensky_streamer is not None and self._online_engine is not None:
            self.current_time += sim_dt
            self._opensky_streamer.step(sim_dt)
            self.source_status_changed.emit(self._opensky_streamer.status_message)
            if self._opensky_streamer.aircraft_list_version != self._last_opensky_ver:
                self._last_opensky_ver = self._opensky_streamer.aircraft_list_version
                self._emit_opensky_meta()
            self._emit_current_frame()

    def _emit_current_frame(self) -> None:
        """Dispatches active frame (from batch SIM_6DOF cache or live OnlineMultiModeFusionEngine)."""
        if self.source_type == "SIM_6DOF":
            frames = self._mode_frames.get(self.current_mode, [])
            if not frames:
                return
            times = [f.timestamp for f in frames]
            idx = min(int(np.searchsorted(times, self.current_time)), len(frames) - 1)
            current_frame = frames[idx]
            gt_history = self._mode_gt_tracks[self.current_mode][: idx + 1]
            ekf_history = self._mode_ekf_tracks[self.current_mode][: idx + 1]
            raw_all = self._mode_raw_points[self.current_mode]
            raw_filtered = [p[1] for p in raw_all if p[0] <= self.current_time]
            raw_tail = raw_filtered[-40:] if len(raw_filtered) > 40 else raw_filtered
            self.frame_ready.emit(current_frame, gt_history, ekf_history, raw_tail)
            return

        if self._online_engine is None:
            return

        frames = self._online_engine.get_mode_frames(self.current_mode)
        if not frames:
            # No packet processed yet (true online state before clock advances) -> emit clean initial frame
            tgt_p, uav_p = self._online_preview_anchor or (
                np.array([250.0, -180.0, -120.0]),
                np.array([0.0, 0.0, -10.0]),
            )
            ekf_x = self._online_engine._modes[self.current_mode].ekf.x.flatten()
            ekf_p = ekf_x[[0, 2, 4]]
            ekf_v = ekf_x[[1, 3, 5]]
            cov_2d = self._online_engine._modes[self.current_mode].ekf.P[[0, 2], :][:, [0, 2]].copy()
            placeholder = SimulationFrame(
                timestamp=0.0,
                sim_mode=self.current_mode,
                target_gt_pos=tgt_p.copy(),
                target_gt_vel=np.zeros(3, dtype=np.float64),
                uav_pos=uav_p.copy(),
                ekf_pos=ekf_p,
                ekf_vel=ekf_v,
                cov_2d=cov_2d,
                latest_raw_pos=None,
                latest_raw_type=None,
                is_oosm_triggered=False,
                oosm_total_count=0,
                pos_error_3d=float(np.linalg.norm(ekf_p - tgt_p)),
                vel_error_3d=0.0,
                range_to_target=float(np.linalg.norm(ekf_p - uav_p)),
                altitude=float(-ekf_p[2]),
                progress_pct=0.0,
            )
            self.frame_ready.emit(
                placeholder,
                np.array([tgt_p], dtype=np.float64),
                np.array([ekf_p], dtype=np.float64),
                [],
            )
            return

        current_frame = frames[-1]
        gt_hist, ekf_hist, _, raw_all = self._online_engine.get_mode_tracks(self.current_mode)
        raw_tail = [p[1] for p in raw_all[-40:]]
        self.frame_ready.emit(current_frame, gt_hist, ekf_hist, raw_tail)
