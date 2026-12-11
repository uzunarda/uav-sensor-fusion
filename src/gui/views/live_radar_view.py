"""
Tab 1: Live Tactical Radar View (2x2 MFD Layout: PPI Scope, 3D Spatial Trajectory,
Live Synthetic Sensor Data Stream Inspector, HUD Telemetry & Playback Bar).
"""

from __future__ import annotations
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QFrame,
    QSplitter,
    QFileDialog,
)

from src.gui.worker import SimulationWorker, SimulationFrame
from src.gui.widgets.radar_display import TacticalRadarDisplay
from src.gui.widgets.gl_display import Trajectory3DDisplay
from src.gui.widgets.telemetry_panel import TelemetryPanel
from src.gui.widgets.sensor_stream_panel import SensorDataStreamPanel
from src.gui.widgets.control_bar import PlaybackControlBar


class LiveRadarView(QWidget):
    """
    Live Radar & Multi-Sensor Fusion MFD Console View.
    """

    def __init__(self, worker: SimulationWorker, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.worker = worker

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Sleek 1-Line Active Source Telemetry Strip (Zero ambiguity about data origin)
        source_strip = QFrame()
        source_strip.setFixedHeight(28)
        source_strip.setStyleSheet("""
            QFrame {
                background-color: #080E15;
                border: 1px solid #182634;
                border-left: 3px solid #10B981;
            }
        """)
        ss_layout = QHBoxLayout(source_strip)
        ss_layout.setContentsMargins(8, 0, 8, 0)
        ss_layout.setSpacing(10)

        self.source_banner_badge = QLabel("[GERÇEK DONANIM]")
        self.source_banner_badge.setStyleSheet("color:#10B981; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold; border:none;")
        ss_layout.addWidget(self.source_banner_badge)

        self.source_banner_detail = QLabel("--")
        self.source_banner_detail.setStyleSheet("color:#E2EEF8; font-family:'Consolas',monospace; font-size:10px; font-weight:bold; border:none;")
        ss_layout.addWidget(self.source_banner_detail, stretch=1)

        self.source_banner_citation = QLabel("--")
        self.source_banner_citation.setStyleSheet("color:#7FA0B8; font-family:'Consolas',monospace; font-size:9px; border:none;")
        ss_layout.addWidget(self.source_banner_citation)

        layout.addWidget(source_strip, stretch=0)

        # Main Horizontal Splitter: Left MFD Column vs Right MFD Column
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setHandleWidth(4)

        # Left Column Vertical Splitter: Top (2D PPI Radar) / Bottom (Sensor Data Stream)
        left_splitter = QSplitter(Qt.Orientation.Vertical)
        left_splitter.setHandleWidth(4)

        self.radar_display = TacticalRadarDisplay(self)
        self.sensor_stream_panel = SensorDataStreamPanel(self)

        self.radar_display.setMinimumHeight(310)
        self.sensor_stream_panel.setMinimumHeight(220)

        left_splitter.addWidget(self.radar_display)
        left_splitter.addWidget(self.sensor_stream_panel)
        left_splitter.setStretchFactor(0, 6)
        left_splitter.setStretchFactor(1, 4)
        left_splitter.setSizes([460, 300])

        main_splitter.addWidget(left_splitter)

        # Right Column Vertical Splitter: Top (3D Trajectory) / Bottom (HUD Telemetry)
        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.setHandleWidth(4)

        self.gl_display = Trajectory3DDisplay(self)
        self.telemetry_panel = TelemetryPanel(self)

        self.gl_display.setMinimumWidth(480)
        self.gl_display.setMinimumHeight(310)
        self.telemetry_panel.setMinimumWidth(480)
        self.telemetry_panel.setMinimumHeight(220)

        right_splitter.addWidget(self.gl_display)
        right_splitter.addWidget(self.telemetry_panel)
        right_splitter.setStretchFactor(0, 6)
        right_splitter.setStretchFactor(1, 4)
        right_splitter.setSizes([460, 300])

        main_splitter.addWidget(right_splitter)

        # Balanced 52% / 48% split across Left and Right MFD columns
        main_splitter.setStretchFactor(0, 52)
        main_splitter.setStretchFactor(1, 48)
        main_splitter.setSizes([720, 660])

        layout.addWidget(main_splitter, stretch=1)

        # Bottom Section: Playback & Mode Control Bar
        self.control_bar = PlaybackControlBar(sim_duration=worker.sim_duration, parent=self)
        layout.addWidget(self.control_bar, stretch=0)

        # Connect Worker Signals
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.playback_state_changed.connect(self.control_bar.set_playing_state)
        self.worker.data_source_changed.connect(self._on_data_source_changed)
        self.worker.source_metadata_changed.connect(self._on_source_metadata_changed)

        # Connect Controls to Worker
        self.control_bar.play_requested.connect(self.worker.play)
        self.control_bar.pause_requested.connect(self.worker.pause)
        self.control_bar.reset_requested.connect(self.worker.reset)
        self.control_bar.seek_requested.connect(self.worker.seek_time)
        self.control_bar.speed_changed.connect(self.worker.set_speed)
        self.control_bar.mode_selected.connect(self.worker.set_mode)
        self.control_bar.scenario_selected.connect(lambda s: self.worker.set_scenario(s, uav_dynamic=True))
        self.control_bar.data_source_selected.connect(self._on_source_selected)
        self.control_bar.csv_load_requested.connect(self._on_csv_load_requested)
        self.control_bar.opensky_aircraft_selected.connect(self.worker.select_opensky_aircraft)
        self.control_bar.opensky_refresh_requested.connect(self.worker.refresh_opensky_aircraft)
        self.control_bar.udp_test_toggle_requested.connect(self._on_udp_test_toggle)

        # Initialize UI state from current worker metadata
        self._on_source_metadata_changed(self.worker.active_source_meta)
        self._on_data_source_changed(self.worker.source_type, self.worker.source_label)

    def _on_source_selected(self, source_type: str, dataset_path: str) -> None:
        self.worker.set_data_source(source_type, dataset_path=dataset_path or None)

    def _on_udp_test_toggle(self) -> None:
        if self.worker.is_udp_test_running:
            self.worker.stop_udp_test_stream()
        else:
            if not self.worker.is_playing:
                self.worker.play()
            self.worker.start_udp_test_stream()

    def _on_csv_load_requested(self) -> None:
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Gerçek Uçuş veya Sensör CSV Dosyası Seçin",
            "datasets",
            "CSV Files (*.csv);;All Files (*)",
        )
        if fpath:
            self.worker.set_data_source("REAL_DATASET", dataset_path=fpath)

    def _on_data_source_changed(self, source_type: str, label: str) -> None:
        self.control_bar.set_duration(self.worker.sim_duration)
        tgt_p, uav_p = self.worker._online_preview_anchor or (None, None)
        self.radar_display.reset_trails_and_focus(source_type, tgt_p, uav_p)
        self.gl_display.reset_focus(source_type, tgt_p, uav_p)

    def _on_source_metadata_changed(self, meta: dict) -> None:
        src = str(meta.get("source_type", "SIM_6DOF"))
        kind = str(meta.get("sensor_kind", ""))
        lbl = str(meta.get("label", "--"))
        detail = str(meta.get("live_detail", ""))
        cit = str(meta.get("citation", "-"))

        if src == "REAL_SENSOR":
            badge_txt = "[GERÇEK HAM RADAR]" if "RADAR" in kind else "[GERÇEK HAM UWB+BARO]"
            color = "#10B981"
        elif src in ("REAL_DATASET", "PACKET_CSV"):
            badge_txt = "[GERÇEK UÇUŞ GT // ANLIK EKF]"
            color = "#38BDF8"
        elif src == "LIVE_OPENSKY":
            badge_txt = "[CANLI OPENSKY ADS-B]"
            color = "#00B4D8"
        elif src == "LIVE_UDP":
            badge_txt = "[CANLI UDP :5005]"
            color = "#F59E0B"
        else:
            badge_txt = "[SENTETİK 6-DOF SİM]"
            color = "#C084FC"

        self.source_banner_badge.setText(badge_txt)
        self.source_banner_badge.setStyleSheet(f"color:{color}; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold; border:none;")
        self.source_banner_detail.setText(f"{lbl}  |  {detail}" if detail else lbl)
        self.source_banner_citation.setText(f"Kaynak: {cit}")

        self.control_bar.sync_selection(meta)
        self.sensor_stream_panel.set_source_info(src, kind, lbl)

    def _on_frame_ready(
        self,
        frame: SimulationFrame,
        gt_history: object,
        ekf_history: object,
        raw_tail: object,
    ) -> None:
        """Dispatches simulation frame to all 4 MFD quadrants and control bar."""
        self.radar_display.update_frame(frame, gt_history, ekf_history, raw_tail)
        self.gl_display.update_frame(frame, gt_history, ekf_history, raw_tail)
        self.sensor_stream_panel.update_frame(frame)
        self.telemetry_panel.update_frame(frame)
        self.control_bar.update_frame(frame)
