"""
Tactical Playback & Live Stream Control Bar for UAV Sensor Fusion GUI.
Provides a clean 2-level cascading source selector (Collection/Stream -> Flight/Aircraft/Maneuver),
contextual live stream actions (OpenSky Refresh / UDP Test Stream), full-duration timeline scrubber,
and 5-Mode EKF switcher (Modes A-E).
"""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
    QComboBox,
    QRadioButton,
    QButtonGroup,
    QSlider,
    QLabel,
    QFrame,
)

from src.dataset_loader import load_dataset_manifest
from src.live_engine import SimulationFrame


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class PlaybackControlBar(QWidget):
    """
    Bottom tactical control deck containing 2-level real-data/live selector,
    full-duration timeline slider, and 5-mode fusion controls.
    """
    play_requested = pyqtSignal()
    pause_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    seek_requested = pyqtSignal(float)
    speed_changed = pyqtSignal(float)
    mode_selected = pyqtSignal(str)
    scenario_selected = pyqtSignal(str)
    data_source_selected = pyqtSignal(str, str)  # source_type, dataset_path
    csv_load_requested = pyqtSignal()
    opensky_aircraft_selected = pyqtSignal(str)
    opensky_refresh_requested = pyqtSignal()
    udp_test_toggle_requested = pyqtSignal()

    CATEGORIES = [
        ("qdrone", "Q-Drone [Gerçek UWB+Baro]"),
        ("mmaud", "MMAUD [Gerçek mmWave Radar]"),
        ("ntu_viral", "NTU VIRAL [18 Gerçek Uçuş GT]"),
        ("euroc", "EuRoC MAV [Vicon GT]"),
        ("opensky", "Canlı OpenSky ADS-B [Uçaklar]"),
        ("udp", "Canlı UDP Akışı [Port 5005]"),
        ("sim", "6-DOF Sentetik Simülasyon"),
    ]

    SIM_SCENARIOS = [
        ("EVASIVE", "S-KAÇINMA MANEVRASI [6-DOF RK4]"),
        ("CT", "KOORDİNELİ VİRAJ [6-DOF RK4]"),
        ("CV", "DOĞRUSAL SABİT HIZ [CV]"),
    ]

    def __init__(self, sim_duration: float = 20.0, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.sim_duration = float(sim_duration)
        self._is_user_scrubbing = False
        self._manifest_by_col: Dict[str, List[Dict[str, Any]]] = {}
        self._item_payloads: List[Tuple[str, Any]] = []
        self._active_category: str = "sim"
        self.reload_manifest()

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        deck_frame = QFrame()
        deck_frame.setStyleSheet("""
            QFrame {
                background-color: #090E14;
                border: 1px solid #182634;
                border-top: 2px solid #1E3246;
            }
        """)
        main_layout = QVBoxLayout(deck_frame)
        main_layout.setContentsMargins(10, 5, 10, 5)
        main_layout.setSpacing(5)

        combo_style = """
            QComboBox {
                background-color: #0B1520;
                color: #38BDF8;
                border: 1px solid #1E3D59;
                padding: 3px 8px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
            }
            QComboBox:disabled { color: #566B7E; border: 1px solid #182534; }
            QComboBox QAbstractItemView {
                background-color: #0B1520;
                color: #38BDF8;
                selection-background-color: #163047;
                border: 1px solid #1E3D59;
            }
        """

        # ---------------- 1. 2-Level Source Selector & Timeline ----------------
        top_row = QHBoxLayout()
        top_row.setSpacing(7)

        lbl_cat = QLabel("KAYNAK:")
        lbl_cat.setStyleSheet("color: #38BDF8; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        top_row.addWidget(lbl_cat)

        self.combo_category = QComboBox()
        for _, title in self.CATEGORIES:
            self.combo_category.addItem(title)
        self.combo_category.setMinimumWidth(215)
        self.combo_category.setStyleSheet(combo_style)
        self.combo_category.currentIndexChanged.connect(self._on_category_changed)
        top_row.addWidget(self.combo_category)

        self.lbl_item = QLabel("UÇUŞ:")
        self.lbl_item.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        top_row.addWidget(self.lbl_item)

        self.combo_item = QComboBox()
        self.combo_item.setMinimumWidth(270)
        self.combo_item.setStyleSheet(combo_style)
        self.combo_item.currentIndexChanged.connect(self._on_item_changed)
        top_row.addWidget(self.combo_item)

        self.btn_ctx_action = QPushButton("[ TEST YAYINI ]")
        self.btn_ctx_action.setVisible(False)
        self.btn_ctx_action.setStyleSheet("""
            QPushButton {
                background-color: #1D2A14;
                color: #34D399;
                border: 1px solid #10B981;
                padding: 3px 9px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 9.5px;
            }
            QPushButton:hover { background-color: #164430; color: #FFFFFF; }
        """)
        self.btn_ctx_action.clicked.connect(self._on_ctx_action_clicked)
        top_row.addWidget(self.btn_ctx_action)

        self.btn_load_csv = QPushButton("[ CSV YÜKLE ]")
        self.btn_load_csv.setStyleSheet("""
            QPushButton {
                background-color: #101E2B;
                color: #9FB6C8;
                border: 1px solid #24405A;
                padding: 3px 8px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 9.5px;
            }
            QPushButton:hover { background-color: #172B3E; color: #FFFFFF; border: 1px solid #38BDF8; }
        """)
        self.btn_load_csv.clicked.connect(self.csv_load_requested.emit)
        top_row.addWidget(self.btn_load_csv)

        self.lbl_time_current = QLabel("T+00.00 s")
        self.lbl_time_current.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 10.5px; font-weight: bold; border: none;")
        top_row.addWidget(self.lbl_time_current)

        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, int(self.sim_duration * 100))
        self.time_slider.setValue(0)
        self.time_slider.setStyleSheet("""
            QSlider { border: none; background: transparent; }
            QSlider::groove:horizontal { height: 6px; background: #0F1822; border: 1px solid #1E3042; }
            QSlider::sub-page:horizontal { background: #10B981; }
            QSlider::handle:horizontal { background: #E2EEF8; border: 1px solid #10B981; width: 10px; margin-top: -4px; margin-bottom: -4px; }
            QSlider::handle:horizontal:hover { background: #10B981; }
        """)
        self.time_slider.sliderPressed.connect(self._on_slider_pressed)
        self.time_slider.sliderReleased.connect(self._on_slider_released)
        self.time_slider.sliderMoved.connect(self._on_slider_moved)
        top_row.addWidget(self.time_slider, stretch=1)

        self.lbl_time_total = QLabel(f"T+{self.sim_duration:05.2f} s")
        self.lbl_time_total.setStyleSheet("color: #68899E; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        top_row.addWidget(self.lbl_time_total)

        main_layout.addLayout(top_row)

        # ---------------- 2. Playback & 5-Mode EKF Switcher Row ----------------
        toolbar_row = QHBoxLayout()
        toolbar_row.setSpacing(8)

        self.btn_play_pause = QPushButton("[ > ] BAŞLAT")
        self.btn_play_pause.setCheckable(True)
        self.btn_play_pause.setStyleSheet("""
            QPushButton {
                background-color: #0D3B2A;
                color: #34D399;
                border: 1px solid #10B981;
                border-left: 3px solid #10B981;
                padding: 4px 11px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
                letter-spacing: 0.4px;
            }
            QPushButton:hover { background-color: #134E38; color: #FFFFFF; }
            QPushButton:checked {
                background-color: #4A2C06;
                color: #FBBF24;
                border: 1px solid #F59E0B;
                border-left: 3px solid #F59E0B;
            }
        """)
        self.btn_play_pause.clicked.connect(self._on_play_pause_clicked)
        toolbar_row.addWidget(self.btn_play_pause)

        self.btn_reset = QPushButton("[ 0 ] SIFIRLA")
        self.btn_reset.setStyleSheet("""
            QPushButton {
                background-color: #101923;
                color: #9FB6C8;
                border: 1px solid #223548;
                padding: 4px 9px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
            }
            QPushButton:hover { background-color: #182635; color: #FFFFFF; border: 1px solid #38BDF8; }
        """)
        self.btn_reset.clicked.connect(self._on_reset_clicked)
        toolbar_row.addWidget(self.btn_reset)

        lbl_speed = QLabel("HIZ:")
        lbl_speed.setStyleSheet("color: #7FA0B8; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        toolbar_row.addWidget(lbl_speed)

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.5x", "1.0x [CANLI]", "2.0x", "MAX"])
        self.combo_speed.setCurrentIndex(1)
        self.combo_speed.setStyleSheet(combo_style)
        self.combo_speed.currentIndexChanged.connect(self._on_speed_changed)
        toolbar_row.addWidget(self.combo_speed)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #1C2D3E;")
        toolbar_row.addWidget(sep)

        lbl_mode = QLabel("FÜZYON:")
        lbl_mode.setStyleSheet("color: #F59E0B; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        toolbar_row.addWidget(lbl_mode)

        self.radio_group = QButtonGroup(self)
        self.rb_mode_a = QRadioButton("MOD A [İDEAL]")
        self.rb_mode_b = QRadioButton("MOD B [NAIVE]")
        self.rb_mode_c = QRadioButton("MOD C [ROLLBACK]")
        self.rb_mode_d = QRadioButton("MOD D [MOD-EKF]")
        self.rb_mode_e = QRadioButton("MOD E [PREDICT]")
        self.rb_mode_c.setChecked(True)

        radio_style = """
            QRadioButton {
                color: #C4D6E5;
                font-family: 'Consolas', monospace;
                font-size: 9.5px;
                font-weight: bold;
                spacing: 4px;
                border: none;
            }
            QRadioButton::indicator:checked { background-color: #10B981; border: 1px solid #FFFFFF; width: 9px; height: 9px; }
            QRadioButton::indicator:unchecked { background-color: #0F1720; border: 1px solid #354E66; width: 9px; height: 9px; }
        """
        for rb in (self.rb_mode_a, self.rb_mode_b, self.rb_mode_c, self.rb_mode_d, self.rb_mode_e):
            rb.setStyleSheet(radio_style)
            self.radio_group.addButton(rb)
            toolbar_row.addWidget(rb)

        self.radio_group.buttonClicked.connect(self._on_mode_radio_clicked)
        toolbar_row.addStretch()

        self.lbl_stream_badge = QLabel("[HAZIR]")
        self.lbl_stream_badge.setStyleSheet("background:#0B1713; color:#10B981; border:1px solid #174435; padding:2px 8px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        toolbar_row.addWidget(self.lbl_stream_badge)

        main_layout.addLayout(toolbar_row)
        outer_layout.addWidget(deck_frame)

        self._populate_items_for_category(self.CATEGORIES[0][0])

    # -------------------------------------------------------------------------
    # Manifest & Cascading Source Population
    # -------------------------------------------------------------------------

    def reload_manifest(self) -> None:
        self._manifest_by_col = {"qdrone": [], "mmaud": [], "ntu_viral": [], "euroc": []}
        for entry in load_dataset_manifest():
            col = str(entry.get("collection", "")).lower()
            if col in self._manifest_by_col:
                self._manifest_by_col[col].append(entry)

    def _populate_items_for_category(self, category: str) -> None:
        self._active_category = category
        self.combo_item.blockSignals(True)
        self.combo_item.clear()
        self._item_payloads = []

        if category in ("qdrone", "mmaud", "ntu_viral", "euroc"):
            entries = self._manifest_by_col.get(category, [])
            if not entries:
                self.reload_manifest()
                entries = self._manifest_by_col.get(category, [])
            self.lbl_item.setText("UÇUŞ:")
            self.combo_item.setEnabled(bool(entries))
            self.btn_ctx_action.setVisible(False)
            for e in entries:
                self.combo_item.addItem(e.get("name", e.get("dataset_id", "")))
                src_type = "REAL_SENSOR" if str(e.get("sensor_kind", "")).startswith("REAL_HARDWARE") else "REAL_DATASET"
                full_path = os.path.join(REPO_ROOT, e.get("rel_path", ""))
                self._item_payloads.append((src_type, full_path))
            if not entries:
                self.combo_item.addItem("(Bu koleksiyon henüz indirilmedi)")
                self._item_payloads.append(("NONE", ""))

        elif category == "opensky":
            self.lbl_item.setText("UÇAK:")
            self.combo_item.setEnabled(True)
            self.btn_ctx_action.setText("[ UÇAKLARI YENİLE ]")
            self.btn_ctx_action.setVisible(True)
            self.combo_item.addItem("Canlı OpenSky bağlantısı kuruluyor...")
            self._item_payloads.append(("OPENSKY_AIRCRAFT", ""))

        elif category == "udp":
            self.lbl_item.setText("PORT:")
            self.combo_item.setEnabled(False)
            self.combo_item.addItem("UDP 127.0.0.1:5005 (JSON Dinleyici)")
            self._item_payloads.append(("LIVE_UDP", ""))
            self.btn_ctx_action.setText("[ TEST YAYINI BAŞLAT ]")
            self.btn_ctx_action.setVisible(True)

        else:  # sim
            self.lbl_item.setText("MANEVRA:")
            self.combo_item.setEnabled(True)
            self.btn_ctx_action.setVisible(False)
            for code, title in self.SIM_SCENARIOS:
                self.combo_item.addItem(title)
                self._item_payloads.append(("SIM_SCENARIO", code))

        self.combo_item.blockSignals(False)

    def sync_selection(self, meta: Dict[str, Any]) -> None:
        """Synchronizes combo boxes and badges cleanly with active SimulationWorker metadata."""
        col = str(meta.get("collection", "sim")).lower()
        cat_keys = [c[0] for c in self.CATEGORIES]
        if col in cat_keys:
            cat_idx = cat_keys.index(col)
            self.combo_category.blockSignals(True)
            if self.combo_category.currentIndex() != cat_idx:
                self.combo_category.setCurrentIndex(cat_idx)
                self._populate_items_for_category(col)
            self.combo_category.blockSignals(False)

            ds_id = str(meta.get("dataset_id", ""))
            if col in ("qdrone", "mmaud", "ntu_viral", "euroc"):
                entries = self._manifest_by_col.get(col, [])
                for i, e in enumerate(entries):
                    if e.get("dataset_id") == ds_id:
                        self.combo_item.blockSignals(True)
                        self.combo_item.setCurrentIndex(i)
                        self.combo_item.blockSignals(False)
                        break
            elif col == "sim":
                scen = ds_id.upper()
                for i, (code, _) in enumerate(self.SIM_SCENARIOS):
                    if code == scen:
                        self.combo_item.blockSignals(True)
                        self.combo_item.setCurrentIndex(i)
                        self.combo_item.blockSignals(False)
                        break
            elif col == "opensky":
                ac_list = meta.get("opensky_aircraft") or []
                active_icao = str(meta.get("active_icao24", ""))
                if ac_list:
                    self.combo_item.blockSignals(True)
                    self.combo_item.clear()
                    self._item_payloads = []
                    sel_idx = 0
                    for i, ac in enumerate(ac_list[:40]):
                        lbl = f"{ac['callsign']:<8} | {ac['country'][:12]:<12} | {ac['alt_m']:5.0f}m | {ac['speed_ms']:3.0f}m/s"
                        self.combo_item.addItem(lbl)
                        self._item_payloads.append(("OPENSKY_AIRCRAFT", ac["icao24"]))
                        if ac["icao24"] == active_icao:
                            sel_idx = i
                    self.combo_item.setCurrentIndex(sel_idx)
                    self.combo_item.blockSignals(False)
            elif col == "udp":
                running = bool(meta.get("udp_test_running", False))
                self.btn_ctx_action.setText("[ TEST YAYINI DURDUR ]" if running else "[ TEST YAYINI BAŞLAT ]")

        self.set_source_status(str(meta.get("source_type", "SIM_6DOF")), str(meta.get("sensor_kind", "")))

    # -------------------------------------------------------------------------
    # Event Handlers & Helpers
    # -------------------------------------------------------------------------

    def set_duration(self, duration_s: float) -> None:
        self.sim_duration = max(1.0, float(duration_s))
        self.time_slider.setRange(0, int(self.sim_duration * 100))
        self.lbl_time_total.setText(f"T+{self.sim_duration:05.2f} s")

    def set_source_status(self, source_type: str, sensor_kind: str = "") -> None:
        self.time_slider.setEnabled(source_type in ("SIM_6DOF", "REAL_DATASET", "REAL_SENSOR"))
        if source_type == "REAL_SENSOR":
            badge = "[GERÇEK HAM RADAR]" if "RADAR" in sensor_kind else "[GERÇEK UWB+BARO]"
            self.lbl_stream_badge.setText(badge)
            self.lbl_stream_badge.setStyleSheet("background:#0B261C; color:#34D399; border:1px solid #10B981; padding:2px 8px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        elif source_type in ("REAL_DATASET", "PACKET_CSV"):
            self.lbl_stream_badge.setText("[GERÇEK UÇUŞ // ANLIK]")
            self.lbl_stream_badge.setStyleSheet("background:#0A2130; color:#38BDF8; border:1px solid #0284C7; padding:2px 8px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        elif source_type == "LIVE_UDP":
            self.lbl_stream_badge.setText("[CANLI UDP :5005]")
            self.lbl_stream_badge.setStyleSheet("background:#2B1C06; color:#FBBF24; border:1px solid #F59E0B; padding:2px 8px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        elif source_type == "LIVE_OPENSKY":
            self.lbl_stream_badge.setText("[CANLI ADS-B UÇAK]")
            self.lbl_stream_badge.setStyleSheet("background:#0C2338; color:#38BDF8; border:1px solid #00B4D8; padding:2px 8px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        else:
            self.lbl_stream_badge.setText("[SENTETİK 6-DOF]")
            self.lbl_stream_badge.setStyleSheet("background:#1A132B; color:#C084FC; border:1px solid #7E22CE; padding:2px 8px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")

    def _on_category_changed(self, index: int) -> None:
        if not (0 <= index < len(self.CATEGORIES)):
            return
        cat = self.CATEGORIES[index][0]
        self._populate_items_for_category(cat)
        if cat == "opensky":
            self.data_source_selected.emit("LIVE_OPENSKY", "")
        elif cat == "udp":
            self.data_source_selected.emit("LIVE_UDP", "")
        elif cat == "sim":
            code = self.SIM_SCENARIOS[0][0]
            self.scenario_selected.emit(code)
            self.data_source_selected.emit("SIM_6DOF", "")
        elif self._item_payloads and self._item_payloads[0][0] != "NONE":
            src_type, path = self._item_payloads[0]
            self.data_source_selected.emit(src_type, path)

    def _on_item_changed(self, index: int) -> None:
        if not (0 <= index < len(self._item_payloads)):
            return
        kind, payload = self._item_payloads[index]
        if kind in ("REAL_SENSOR", "REAL_DATASET"):
            self.data_source_selected.emit(kind, str(payload))
        elif kind == "OPENSKY_AIRCRAFT" and payload:
            self.opensky_aircraft_selected.emit(str(payload))
        elif kind == "SIM_SCENARIO":
            self.scenario_selected.emit(str(payload))

    def _on_ctx_action_clicked(self) -> None:
        if self._active_category == "opensky":
            self.opensky_refresh_requested.emit()
        elif self._active_category == "udp":
            self.udp_test_toggle_requested.emit()

    def _on_play_pause_clicked(self) -> None:
        if self.btn_play_pause.isChecked():
            self.btn_play_pause.setText("[ || ] DURAKLAT")
            self.play_requested.emit()
        else:
            self.btn_play_pause.setText("[ > ] BAŞLAT")
            self.pause_requested.emit()

    def set_playing_state(self, is_playing: bool) -> None:
        self.btn_play_pause.setChecked(is_playing)
        self.btn_play_pause.setText("[ || ] DURAKLAT" if is_playing else "[ > ] BAŞLAT")

    def _on_reset_clicked(self) -> None:
        self.btn_play_pause.setChecked(False)
        self.btn_play_pause.setText("[ > ] BAŞLAT")
        self.time_slider.setValue(0)
        self.lbl_time_current.setText("T+00.00 s")
        self.reset_requested.emit()

    def _on_speed_changed(self, index: int) -> None:
        speeds = [0.5, 1.0, 2.0, 0.0]
        self.speed_changed.emit(speeds[index])

    def _on_mode_radio_clicked(self, button: QRadioButton) -> None:
        mapping = {
            self.rb_mode_a: "MODE_A",
            self.rb_mode_b: "MODE_B",
            self.rb_mode_c: "MODE_C",
            self.rb_mode_d: "MODE_D",
            self.rb_mode_e: "MODE_E",
        }
        if button in mapping:
            self.mode_selected.emit(mapping[button])

    def _on_slider_pressed(self) -> None:
        self._is_user_scrubbing = True

    def _on_slider_released(self) -> None:
        self._is_user_scrubbing = False
        self.seek_requested.emit(self.time_slider.value() / 100.0)

    def _on_slider_moved(self, value: int) -> None:
        target_time = value / 100.0
        self.lbl_time_current.setText(f"T+{target_time:05.2f} s")
        self.seek_requested.emit(target_time)

    def update_frame(self, frame: SimulationFrame) -> None:
        if not self._is_user_scrubbing:
            self.time_slider.setValue(min(self.time_slider.maximum(), int(frame.timestamp * 100)))
            self.lbl_time_current.setText(f"T+{frame.timestamp:05.2f} s")
