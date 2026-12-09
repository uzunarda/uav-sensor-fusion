"""
Tactical Playback & Live Stream Control Bar for UAV Sensor Fusion GUI.
Provides Play/Pause/Reset, Speed Multipliers, Maneuver Selector, 5-Mode EKF Switcher,
and Live Data Source Selector (6-DOF Sim, Real Academic Datasets, Custom CSV, UDP :5005, OpenSky ADS-B).
"""

from __future__ import annotations
import os
from typing import Optional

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

from src.live_engine import SimulationFrame


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class PlaybackControlBar(QWidget):
    """
    Bottom tactical control deck containing timeline slider, data source selector,
    and 5-mode fusion controls.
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

    SOURCE_OPTIONS = [
        ("SIM_6DOF", "", "6-DOF SİMÜLASYON [RK4 + CFAR]"),
        ("REAL_DATASET", os.path.join(REPO_ROOT, "datasets", "ntu_viral_eee_01.csv"), "GERÇEK VERİ: NTU VIRAL [eee_01 - DJI M600]"),
        ("REAL_DATASET", os.path.join(REPO_ROOT, "datasets", "ntu_viral_sbs_01.csv"), "GERÇEK VERİ: NTU VIRAL [sbs_01 - DJI M600]"),
        ("REAL_DATASET", os.path.join(REPO_ROOT, "datasets", "ntu_viral_spms_01.csv"), "GERÇEK VERİ: NTU VIRAL [spms_01 - DJI M600]"),
        ("REAL_DATASET", os.path.join(REPO_ROOT, "datasets", "euroc_v1_02_medium.csv"), "GERÇEK VERİ: EuRoC MAV [V1_02 - AscTec]"),
        ("LIVE_UDP", "", "CANLI UDP AKIŞI [PORT 5005]"),
        ("LIVE_OPENSKY", "", "CANLI OPENSKY ADS-B [GERÇEK UÇAK]"),
    ]

    def __init__(self, sim_duration: float = 20.0, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.sim_duration = float(sim_duration)
        self._is_user_scrubbing = False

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

        # ---------------- 1. Timeline Slider & Live Data Source Row ----------------
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        lbl_src = QLabel("VERİ KAYNAĞI:")
        lbl_src.setStyleSheet("color: #38BDF8; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        top_row.addWidget(lbl_src)

        self.combo_data_source = QComboBox()
        for _, _, title in self.SOURCE_OPTIONS:
            self.combo_data_source.addItem(title)
        self.combo_data_source.setMinimumWidth(295)
        self.combo_data_source.setStyleSheet("""
            QComboBox {
                background-color: #0B1520;
                color: #38BDF8;
                border: 1px solid #1E3D59;
                padding: 3px 8px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
            }
            QComboBox QAbstractItemView {
                background-color: #0B1520;
                color: #38BDF8;
                selection-background-color: #163047;
                border: 1px solid #1E3D59;
            }
        """)
        self.combo_data_source.currentIndexChanged.connect(self._on_data_source_changed)
        top_row.addWidget(self.combo_data_source)

        self.btn_load_csv = QPushButton("[ CSV YÜKLE ]")
        self.btn_load_csv.setStyleSheet("""
            QPushButton {
                background-color: #101E2B;
                color: #9FB6C8;
                border: 1px solid #24405A;
                padding: 3px 9px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 9.5px;
            }
            QPushButton:hover {
                background-color: #172B3E;
                color: #FFFFFF;
                border: 1px solid #38BDF8;
            }
        """)
        self.btn_load_csv.clicked.connect(self.csv_load_requested.emit)
        top_row.addWidget(self.btn_load_csv)

        self.lbl_stream_badge = QLabel("[MOD: 6-DOF SİM]")
        self.lbl_stream_badge.setStyleSheet("""
            QLabel {
                background-color: #0B1713;
                color: #10B981;
                border: 1px solid #174435;
                padding: 2px 7px;
                font-family: 'Consolas', monospace;
                font-size: 9.5px;
                font-weight: bold;
            }
        """)
        top_row.addWidget(self.lbl_stream_badge)

        lbl_epoch_tag = QLabel("EPOCH:")
        lbl_epoch_tag.setStyleSheet("color: #68899E; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        top_row.addWidget(lbl_epoch_tag)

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

        # ---------------- 2. Control Toolbar Row ----------------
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
        self.combo_speed.setStyleSheet("""
            QComboBox {
                background-color: #0C131B;
                color: #38BDF8;
                border: 1px solid #1E3246;
                padding: 3px 7px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
            }
            QComboBox QAbstractItemView {
                background-color: #0C131B;
                color: #38BDF8;
                selection-background-color: #162B3D;
                border: 1px solid #1E3246;
            }
        """)
        self.combo_speed.currentIndexChanged.connect(self._on_speed_changed)
        toolbar_row.addWidget(self.combo_speed)

        lbl_scen = QLabel("MANEVRA:")
        lbl_scen.setStyleSheet("color: #C084FC; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        toolbar_row.addWidget(lbl_scen)

        self.combo_scenario = QComboBox()
        self.combo_scenario.addItems([
            "KAÇINMA [S-WEAVE]",
            "VİRAJ [CT 6DOF]",
            "DOĞRUSAL [CV]",
        ])
        self.combo_scenario.setCurrentIndex(0)
        self.combo_scenario.setStyleSheet("""
            QComboBox {
                background-color: #130F24;
                color: #C084FC;
                border: 1px solid #7E22CE;
                padding: 3px 7px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
            }
            QComboBox:disabled { color: #564B6E; border: 1px solid #2A203D; }
            QComboBox QAbstractItemView {
                background-color: #130F24;
                color: #C084FC;
                selection-background-color: #2A1B4E;
                border: 1px solid #7E22CE;
            }
        """)
        self.combo_scenario.currentIndexChanged.connect(self._on_scenario_changed)
        toolbar_row.addWidget(self.combo_scenario)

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
        main_layout.addLayout(toolbar_row)
        outer_layout.addWidget(deck_frame)

    # -------------------------------------------------------------------------
    # Event Handlers & Helpers
    # -------------------------------------------------------------------------

    def set_duration(self, duration_s: float) -> None:
        self.sim_duration = max(1.0, float(duration_s))
        self.time_slider.setRange(0, int(self.sim_duration * 100))
        self.lbl_time_total.setText(f"T+{self.sim_duration:05.2f} s")

    def set_source_status(self, source_type: str, label: str) -> None:
        is_sim = source_type == "SIM_6DOF"
        self.combo_scenario.setEnabled(is_sim)
        self.time_slider.setEnabled(source_type in ("SIM_6DOF", "REAL_DATASET"))
        if source_type == "LIVE_UDP":
            self.lbl_stream_badge.setText("[CANLI UDP :5005]")
            self.lbl_stream_badge.setStyleSheet("background:#2B1C06; color:#FBBF24; border:1px solid #F59E0B; padding:2px 7px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        elif source_type == "LIVE_OPENSKY":
            self.lbl_stream_badge.setText("[CANLI ADS-B]")
            self.lbl_stream_badge.setStyleSheet("background:#0C2338; color:#38BDF8; border:1px solid #00B4D8; padding:2px 7px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        elif source_type in ("REAL_DATASET", "PACKET_CSV"):
            self.lbl_stream_badge.setText("[ANLIK / ONLINE]")
            self.lbl_stream_badge.setStyleSheet("background:#0B261C; color:#34D399; border:1px solid #10B981; padding:2px 7px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")
        else:
            self.lbl_stream_badge.setText("[6-DOF SİM]")
            self.lbl_stream_badge.setStyleSheet("background:#0B1713; color:#10B981; border:1px solid #174435; padding:2px 7px; font-family:'Consolas',monospace; font-size:9.5px; font-weight:bold;")

    def _on_data_source_changed(self, index: int) -> None:
        if 0 <= index < len(self.SOURCE_OPTIONS):
            src_type, path, _ = self.SOURCE_OPTIONS[index]
            self.data_source_selected.emit(src_type, path)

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

    def _on_scenario_changed(self, index: int) -> None:
        scenarios = ["EVASIVE", "CT", "CV"]
        if 0 <= index < len(scenarios):
            self.scenario_selected.emit(scenarios[index])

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
