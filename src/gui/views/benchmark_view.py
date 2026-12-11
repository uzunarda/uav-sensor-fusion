"""
Tab 2: Multi-Method OOSM & Academic Experiments Benchmark Dashboard.
Supports Real Hardware Datasets (MMAUD, Q-Drone), Full-Flight Trajectories (18 NTU VIRAL, EuRoC),
and 6-DOF Maneuvers across:
  1. Single 5-Mode Online Benchmark (Modes A-E across 16 Literature Metrics)
  2. Multi-Flight Collection Benchmark (Evaluates all flights in MMAUD / Q-Drone / NTU VIRAL + TeX)
  3. Monte Carlo Multi-Run Statistical Evaluation (mean +- std + CSV/LaTeX Export)
  4. Latency Stress Sweep (20 ms -> 250 ms Degradation Curves)
  5. Importing Live Real-Time Stream Comparison Results directly from Tab 1
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QFrame,
    QComboBox,
    QProgressBar,
)

import pyqtgraph as pg

from src.dataset_loader import load_dataset_manifest
from src.experiments import (
    run_collection_benchmark,
    run_dataset_benchmark,
    run_latency_sweep,
    run_monte_carlo,
)


class BenchmarkWorker(QThread):
    """Background worker to run benchmarks, collection evaluations, Monte Carlo, or latency sweep."""
    finished_experiment = pyqtSignal(str, dict)  # exp_type, result_dict
    failed_experiment = pyqtSignal(str)

    def __init__(
        self,
        dataset_source: str = "ntu_viral_eee_01",
        collection: str = "qdrone",
        exp_type: str = "BENCHMARK",
        duration: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.dataset_source = str(dataset_source)
        self.collection = str(collection)
        self.exp_type = str(exp_type)
        self.duration = duration
        self.seed = int(seed)

    def run(self) -> None:
        try:
            if self.exp_type == "COLLECTION":
                res = run_collection_benchmark(
                    collection=self.collection,
                    duration=self.duration,
                    seed=self.seed,
                )
            elif self.exp_type == "MONTE_CARLO":
                res = run_monte_carlo(
                    dataset_source=self.dataset_source,
                    num_runs=20,
                    duration=self.duration,
                    base_seed=self.seed,
                )
            elif self.exp_type == "LATENCY_SWEEP":
                res = run_latency_sweep(
                    dataset_source=self.dataset_source,
                    duration=self.duration,
                    base_seed=self.seed,
                )
            else:
                res = run_dataset_benchmark(
                    dataset_source=self.dataset_source,
                    duration=self.duration,
                    seed=self.seed,
                    save_fig_path="results/ekf_oosm_comparison.png",
                    show_plot=False,
                )
            self.finished_experiment.emit(self.exp_type, res)
        except Exception as exc:
            self.failed_experiment.emit(str(exc))


class BenchmarkView(QWidget):
    """
    Analytical Benchmark & Academic Experiments Dashboard View (Modes A-E).
    """

    CATEGORIES = [
        ("qdrone", "Q-Drone [Gerçek UWB+Baro]"),
        ("mmaud", "MMAUD [Gerçek mmWave Radar]"),
        ("ntu_viral", "NTU VIRAL [18 Gerçek Uçuş]"),
        ("euroc", "EuRoC MAV [Vicon GT]"),
        ("sim", "6-DOF Sentetik Manevralar"),
    ]

    EXPERIMENT_ITEMS = [
        ("BENCHMARK", "TEKLİ 5-MOD KIYASLAMA"),
        ("COLLECTION", "TOPLU KOLEKSİYON ANALİZİ"),
        ("MONTE_CARLO", "MONTE CARLO (N=20 + TEX)"),
        ("LATENCY_SWEEP", "GECİKME STRES TESTİ (20-250ms)"),
    ]

    SIM_ITEMS = [
        ("EVASIVE", "6-DOF S-KAÇIŞ MANEVRASI"),
        ("CT", "6-DOF KOORDİNELİ VİRAJ"),
        ("CV", "6-DOF DOĞRUSAL UÇUŞ"),
    ]

    def __init__(self, parent: Optional[QWidget] = None, sim_worker: Optional[Any] = None) -> None:
        super().__init__(parent)
        self.sim_worker = sim_worker
        self.worker: Optional[BenchmarkWorker] = None
        self._manifest_by_col: Dict[str, List[Dict[str, Any]]] = {}
        self._dataset_ids: List[str] = []
        self._reload_manifest()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # ---------------- Top Control Bar ----------------
        top_bar = QFrame()
        top_bar.setStyleSheet("""
            QFrame {
                background-color: #090E14;
                border: 1px solid #182634;
                border-left: 3px solid #38BDF8;
                padding: 4px 8px;
            }
        """)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(6, 4, 6, 4)
        top_layout.setSpacing(7)

        lbl_mod = QLabel("[MOD-02] KOLEKSİYON:")
        lbl_mod.setStyleSheet("color: #38BDF8; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; border: none;")
        top_layout.addWidget(lbl_mod)

        combo_style = """
            QComboBox {
                background-color: #0C131B;
                color: #38BDF8;
                border: 1px solid #1E3246;
                padding: 4px 7px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 9.5px;
            }
            QComboBox:disabled { color: #566B7E; border: 1px solid #16222E; }
            QComboBox QAbstractItemView {
                background-color: #0C131B;
                color: #38BDF8;
                selection-background-color: #162B3D;
                border: 1px solid #1E3246;
            }
        """

        self.combo_category = QComboBox()
        for _, label in self.CATEGORIES:
            self.combo_category.addItem(label)
        self.combo_category.setStyleSheet(combo_style)
        self.combo_category.currentIndexChanged.connect(self._on_category_changed)
        top_layout.addWidget(self.combo_category)

        self.combo_dataset = QComboBox()
        self.combo_dataset.setMinimumWidth(235)
        self.combo_dataset.setStyleSheet(combo_style)
        top_layout.addWidget(self.combo_dataset)

        self.combo_exp_type = QComboBox()
        for _, label in self.EXPERIMENT_ITEMS:
            self.combo_exp_type.addItem(label)
        self.combo_exp_type.setStyleSheet(combo_style)
        self.combo_exp_type.currentIndexChanged.connect(self._on_exp_type_changed)
        top_layout.addWidget(self.combo_exp_type)

        self.combo_dur = QComboBox()
        self.combo_dur.addItems(["20.0s", "60.0s", "TAM UÇUŞ"])
        self.combo_dur.setCurrentIndex(2)
        self.combo_dur.setStyleSheet(combo_style)
        top_layout.addWidget(self.combo_dur)

        self.btn_run = QPushButton("[ > ] ÇALIŞTIR")
        self.btn_run.setStyleSheet("""
            QPushButton {
                background-color: #0D3B2A;
                color: #34D399;
                border: 1px solid #10B981;
                border-left: 3px solid #10B981;
                padding: 5px 12px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 10px;
            }
            QPushButton:hover { background-color: #134E38; color: #FFFFFF; }
            QPushButton:disabled { background-color: #121E1A; color: #4A6B5D; border: 1px solid #1E332A; }
        """)
        self.btn_run.clicked.connect(self._start_benchmark)
        top_layout.addWidget(self.btn_run)

        self.btn_import_live = QPushButton("[ CANLI AKIŞ SONUCUNU AL ]")
        self.btn_import_live.setStyleSheet("""
            QPushButton {
                background-color: #102030;
                color: #38BDF8;
                border: 1px solid #1E4466;
                padding: 5px 10px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 9.5px;
            }
            QPushButton:hover { background-color: #183048; color: #FFFFFF; border: 1px solid #38BDF8; }
        """)
        self.btn_import_live.clicked.connect(self._import_live_results)
        top_layout.addWidget(self.btn_import_live)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.setFixedWidth(85)
        self.progress_bar.setStyleSheet("QProgressBar { background-color: #0C131B; border: 1px solid #1E3246; } QProgressBar::chunk { background-color: #10B981; }")
        top_layout.addWidget(self.progress_bar)

        top_layout.addStretch()
        layout.addWidget(top_bar)

        # ---------------- Dataset & Experiment Provenance Summary Strip ----------------
        info_bar = QFrame()
        info_bar.setFixedHeight(28)
        info_bar.setStyleSheet("background-color: #070D14; border: 1px solid #16222E; border-left: 3px solid #10B981;")
        ib_layout = QHBoxLayout(info_bar)
        ib_layout.setContentsMargins(8, 0, 8, 0)
        self.lbl_status = QLabel("DURUM: [HAZIR] // Gerçek veri seti veya koleksiyon seçip [ > ] ÇALIŞTIR'a basın (CPU hızında toplu analiz).")
        self.lbl_status.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")
        ib_layout.addWidget(self.lbl_status)
        layout.addWidget(info_bar)

        # ---------------- Main Splitter: Left Table vs Right Graphs ----------------
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setHandleWidth(4)

        table_container = QFrame()
        table_container.setMinimumWidth(680)
        table_container.setStyleSheet("background-color: #070B10; border: 1px solid #16222E;")
        tbox = QVBoxLayout(table_container)
        tbox.setContentsMargins(6, 6, 6, 6)
        tbox.setSpacing(5)

        self.table_title = QLabel("[TABLO-01] ANALİTİK DENEY SONUÇ MATRİSİ (HENÜZ ÇALIŞTIRILMADI)")
        self.table_title.setStyleSheet("color: #F59E0B; font-family: 'Consolas', monospace; font-size: 10px; font-weight: bold; letter-spacing: 0.5px; border: none;")
        tbox.addWidget(self.table_title)

        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels([
            "METRİK / UÇUŞ",
            "MOD A [İDEAL]",
            "MOD B [NAIVE]",
            "MOD C [ROLLBACK]",
            "MOD D [MOD-EKF]",
            "MOD E [PREDICTOR]",
        ])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col_idx, width in [(1, 92), (2, 92), (3, 105), (4, 105), (5, 105)]:
            self.table.horizontalHeader().setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(col_idx, width)

        self.table.setStyleSheet("""
            QTableWidget {
                background-color: #06090D;
                color: #C0D8E6;
                gridline-color: #14202C;
                border: 1px solid #16222E;
                font-family: 'Consolas', monospace;
                font-size: 9.5px;
            }
            QHeaderView::section {
                background-color: #0D151E;
                color: #7FA0B8;
                padding: 4px 3px;
                border: none;
                border-right: 1px solid #16222E;
                border-bottom: 1px solid #1E3042;
                font-weight: bold;
                font-size: 8.5px;
            }
            QTableWidget::item { padding: 2px 3px; }
            QTableWidget::item:selected { background-color: #132738; }
        """)
        tbox.addWidget(self.table)
        main_splitter.addWidget(table_container)

        # Right: Comparative Graphs
        graph_container = QFrame()
        graph_container.setStyleSheet("background-color: #070B10; border: 1px solid #16222E;")
        gbox = QVBoxLayout(graph_container)
        gbox.setContentsMargins(6, 6, 6, 6)
        gbox.setSpacing(6)

        self.plot_pos_err = pg.PlotWidget(title="[GRAFİK-01] 3B KONUM HATASI KARŞILAŞTIRMASI (m)")
        self.plot_pos_err.setBackground("#05080C")
        self.plot_pos_err.showGrid(x=True, y=True, alpha=0.14)
        self.plot_pos_err.getAxis("bottom").setLabel("ZAMAN / UÇUŞ", color="#68899E")
        self.plot_pos_err.getAxis("left").setLabel("KONUM HATASI", units="m", color="#68899E")
        self.plot_pos_err.addLegend(offset=(10, 10))

        self.curve_b_pos = self.plot_pos_err.plot(name="MOD B [NAIVE]", pen=pg.mkPen("#EF4444", width=1.6))
        self.curve_e_pos = self.plot_pos_err.plot(name="MOD E [PREDICTOR]", pen=pg.mkPen("#F59E0B", width=1.5, style=Qt.PenStyle.DashDotLine))
        self.curve_d_pos = self.plot_pos_err.plot(name="MOD D [MOD-EKF]", pen=pg.mkPen("#A855F7", width=1.7, style=Qt.PenStyle.DashLine))
        self.curve_c_pos = self.plot_pos_err.plot(name="MOD C [ROLLBACK]", pen=pg.mkPen("#10B981", width=2.0))
        self.curve_a_pos = self.plot_pos_err.plot(name="MOD A [İDEAL]", pen=pg.mkPen("#38BDF8", width=1.4, style=Qt.PenStyle.DotLine))
        gbox.addWidget(self.plot_pos_err)

        self.plot_vel_err = pg.PlotWidget(title="[GRAFİK-02] HIZ YAKINSAMA / OSPA PROFİLİ")
        self.plot_vel_err.setBackground("#05080C")
        self.plot_vel_err.showGrid(x=True, y=True, alpha=0.14)
        self.plot_vel_err.getAxis("bottom").setLabel("ZAMAN / UÇUŞ", color="#68899E")
        self.plot_vel_err.getAxis("left").setLabel("DEĞER", color="#68899E")
        self.plot_vel_err.addLegend(offset=(10, 10))

        self.curve_b_vel = self.plot_vel_err.plot(name="MOD B [NAIVE]", pen=pg.mkPen("#EF4444", width=1.6))
        self.curve_e_vel = self.plot_vel_err.plot(name="MOD E [PREDICTOR]", pen=pg.mkPen("#F59E0B", width=1.5, style=Qt.PenStyle.DashDotLine))
        self.curve_d_vel = self.plot_vel_err.plot(name="MOD D [MOD-EKF]", pen=pg.mkPen("#A855F7", width=1.7, style=Qt.PenStyle.DashLine))
        self.curve_c_vel = self.plot_vel_err.plot(name="MOD C [ROLLBACK]", pen=pg.mkPen("#10B981", width=2.0))
        self.curve_a_vel = self.plot_vel_err.plot(name="MOD A [İDEAL]", pen=pg.mkPen("#38BDF8", width=1.4, style=Qt.PenStyle.DotLine))
        gbox.addWidget(self.plot_vel_err)

        main_splitter.addWidget(graph_container)
        main_splitter.setStretchFactor(0, 5)
        main_splitter.setStretchFactor(1, 5)
        layout.addWidget(main_splitter, stretch=1)

        self._on_category_changed(0)
        self._populate_clean_ready_state()

    def _reload_manifest(self) -> None:
        self._manifest_by_col = {"qdrone": [], "mmaud": [], "ntu_viral": [], "euroc": []}
        for entry in load_dataset_manifest():
            col = str(entry.get("collection", "")).lower()
            if col in self._manifest_by_col:
                self._manifest_by_col[col].append(entry)

    def _on_category_changed(self, index: int) -> None:
        if not (0 <= index < len(self.CATEGORIES)):
            return
        cat = self.CATEGORIES[index][0]
        self.combo_dataset.clear()
        self._dataset_ids = []
        if cat == "sim":
            for code, lbl in self.SIM_ITEMS:
                self.combo_dataset.addItem(lbl)
                self._dataset_ids.append(code)
        else:
            entries = self._manifest_by_col.get(cat, [])
            if not entries:
                self._reload_manifest()
                entries = self._manifest_by_col.get(cat, [])
            for e in entries:
                self.combo_dataset.addItem(e.get("name", e["dataset_id"]))
                self._dataset_ids.append(e["dataset_id"])
            if not entries:
                self.combo_dataset.addItem("(Koleksiyon boş / yükleniyor)")
        self._on_exp_type_changed(self.combo_exp_type.currentIndex())

    def _on_exp_type_changed(self, index: int) -> None:
        cat = self.CATEGORIES[self.combo_category.currentIndex()][0]
        exp = self.EXPERIMENT_ITEMS[index][0] if 0 <= index < len(self.EXPERIMENT_ITEMS) else "BENCHMARK"
        self.combo_dataset.setEnabled(exp != "COLLECTION" and cat != "sim" or (exp != "COLLECTION" and bool(self._dataset_ids)))
        if exp == "COLLECTION" and cat == "sim":
            # Collections apply to real datasets
            self.btn_run.setEnabled(False)
            self.lbl_status.setText("BİLGİ: Toplu Koleksiyon Analizi gerçek veri koleksiyonları (Q-Drone/MMAUD/NTU VIRAL/EuRoC) içindir.")
        else:
            self.btn_run.setEnabled(True)

    def _populate_clean_ready_state(self) -> None:
        """Shows a clean unpopulated ready state instead of hardcoded fake baseline numbers."""
        metrics = [
            "Kalıcı Durum 3B Konum RMSE (m)",
            "  - Eksen X / Y / Z RMSE",
            "Kalıcı Durum 3B Konum MAE (m)",
            "Kalıcı Durum OSPA Skoru (m)",
            "Kalıcı Durum 3B Hız RMSE (m/s)",
            "Filtre Tutarlılığı NEES (İdeal~6)",
            "Yenilik Tutarlılığı NIS",
            "İz Sürekliliği & IDF1 Skoru",
            "İşlenen OOSM Olay Sayısı",
            "Döngü Süresi (us/pkt)",
            "Mod B (Naive)'ye Göre İyileşme",
        ]
        rows = [(m, "--", "--", "--", "--", "--") for m in metrics]
        self._set_table_rows(rows)

    def _set_table_rows(self, rows: list) -> None:
        self.table.setRowCount(len(rows))
        col_colors = [
            QColor("#C0D8E6"),
            QColor("#38BDF8"),
            QColor("#EF4444"),
            QColor("#10B981"),
            QColor("#A855F7"),
            QColor("#F59E0B"),
        ]
        for r, row_tuple in enumerate(rows):
            metric_name = row_tuple[0]
            is_highlight = (
                "İyileşme" in metric_name
                or "Kalıcı Durum 3B Konum RMSE" in metric_name
                or "ORTALAMA" in metric_name
                or "OSPA" in metric_name
                or "NEES" in metric_name
                or "IDF1" in metric_name
            )
            font = QFont("Consolas", 9, QFont.Weight.Bold if is_highlight else QFont.Weight.Normal)
            for c, val_str in enumerate(row_tuple):
                item = QTableWidgetItem(str(val_str))
                item.setTextAlignment((Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) if c == 0 else Qt.AlignmentFlag.AlignCenter)
                item.setForeground(col_colors[c])
                item.setFont(font)
                self.table.setItem(r, c, item)

    def _import_live_results(self) -> None:
        if self.sim_worker is None:
            return
        summary = self.sim_worker.get_live_comparison_summary()
        if not summary or "mode_c" not in summary or "mode_b" not in summary:
            self.lbl_status.setText("DURUM: [BİLGİ] // Önce Sekme 1'de gerçek veri veya UDP akışı başlatın.")
            self.lbl_status.setStyleSheet("color: #F59E0B; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")
            return
        self._apply_single_benchmark_results(summary, prefix="CANLI AKIŞ ÖZETİ")

    def _start_benchmark(self) -> None:
        if not self._dataset_ids and self.EXPERIMENT_ITEMS[self.combo_exp_type.currentIndex()][0] != "COLLECTION":
            self._reload_manifest()
            self._on_category_changed(self.combo_category.currentIndex())
        if not self._dataset_ids:
            return
        cat = self.CATEGORIES[self.combo_category.currentIndex()][0]
        ds_id = self._dataset_ids[max(0, self.combo_dataset.currentIndex())]
        exp_type = self.EXPERIMENT_ITEMS[self.combo_exp_type.currentIndex()][0]
        dur_choices: List[Optional[float]] = [20.0, 60.0, None]
        dur = dur_choices[self.combo_dur.currentIndex()]

        self.btn_run.setEnabled(False)
        self.progress_bar.setVisible(True)
        dur_txt = f"{dur:.0f}s" if dur is not None else "TAM UÇUŞ"
        self.lbl_status.setText(f"İŞLENİYOR [CPU HIZINDA]: Koleksiyon={cat.upper()} | Seçim={ds_id} | Mod={exp_type} | Süre={dur_txt}...")
        self.lbl_status.setStyleSheet("color: #F59E0B; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")

        self.worker = BenchmarkWorker(dataset_source=ds_id, collection=cat, exp_type=exp_type, duration=dur, seed=42)
        self.worker.finished_experiment.connect(self._on_experiment_finished)
        self.worker.failed_experiment.connect(self._on_experiment_failed)
        self.worker.start()

    def _on_experiment_failed(self, err_msg: str) -> None:
        self.btn_run.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_status.setText(f"HATA: {err_msg}")
        self.lbl_status.setStyleSheet("color: #EF4444; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")

    def _on_experiment_finished(self, exp_type: str, results: dict) -> None:
        self.btn_run.setEnabled(True)
        self.progress_bar.setVisible(False)
        if exp_type == "COLLECTION":
            self._apply_collection_results(results)
        elif exp_type == "MONTE_CARLO":
            self._apply_monte_carlo_results(results)
        elif exp_type == "LATENCY_SWEEP":
            self._apply_sweep_results(results)
        else:
            self._apply_single_benchmark_results(results, prefix=results.get("dataset_label", "BENCHMARK"))

    def _apply_single_benchmark_results(self, results: dict, prefix: str = "") -> None:
        dur_s = float(results.get("duration_s", 0.0))
        pkts = int(results.get("packet_count", 0))
        cit = str(results.get("citation", "-"))
        kind = str(results.get("sensor_kind", "-"))
        self.lbl_status.setText(
            f"TAMAMLANDI: {prefix}  |  Süre: {dur_s:.1f}s  |  Paket: {pkts}  |  Tür: {kind}  |  Kaynak: {cit}"
        )
        self.lbl_status.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")
        self.table_title.setText(f"[TABLO-01] 5-MOD KIYASLAMA: {prefix}")

        mb = results["mode_b"]
        mc = results["mode_c"]
        md = results.get("mode_d", mc)
        me = results.get("mode_e", mc)
        ma = results.get("mode_a", mc)
        imp_c = results.get("pos_improvement_vs_naive", 0.0)
        imp_d = results.get("pos_improvement_d_vs_naive", imp_c)
        imp_e = results.get("pos_improvement_e_vs_naive", imp_c)

        rows = [
            ("Kalıcı Durum 3B Konum RMSE (m)", f"{ma['ss_pos_rmse']:.3f} m", f"{mb['ss_pos_rmse']:.3f} m", f"{mc['ss_pos_rmse']:.3f} m", f"{md['ss_pos_rmse']:.3f} m", f"{me['ss_pos_rmse']:.3f} m"),
            ("  - Eksen X (Kuzey) RMSE (m)", f"{ma['ss_rmse_x']:.3f} m", f"{mb['ss_rmse_x']:.3f} m", f"{mc['ss_rmse_x']:.3f} m", f"{md['ss_rmse_x']:.3f} m", f"{me['ss_rmse_x']:.3f} m"),
            ("  - Eksen Y (Doğu) RMSE (m)", f"{ma['ss_rmse_y']:.3f} m", f"{mb['ss_rmse_y']:.3f} m", f"{mc['ss_rmse_y']:.3f} m", f"{md['ss_rmse_y']:.3f} m", f"{me['ss_rmse_y']:.3f} m"),
            ("  - Eksen Z (İrtifa) RMSE (m)", f"{ma['ss_rmse_z']:.3f} m", f"{mb['ss_rmse_z']:.3f} m", f"{mc['ss_rmse_z']:.3f} m", f"{md['ss_rmse_z']:.3f} m", f"{me['ss_rmse_z']:.3f} m"),
            ("Toplam 3B Konum RMSE (m)", f"{ma['total_pos_rmse']:.3f} m", f"{mb['total_pos_rmse']:.3f} m", f"{mc['total_pos_rmse']:.3f} m", f"{md['total_pos_rmse']:.3f} m", f"{me['total_pos_rmse']:.3f} m"),
            ("Kalıcı Durum 3B Konum MAE (m)", f"{ma['ss_pos_mae']:.3f} m", f"{mb['ss_pos_mae']:.3f} m", f"{mc['ss_pos_mae']:.3f} m", f"{md['ss_pos_mae']:.3f} m", f"{me['ss_pos_mae']:.3f} m"),
            ("Kalıcı Durum OSPA Skoru (m)", f"{ma['ss_ospa']:.3f} m", f"{mb['ss_ospa']:.3f} m", f"{mc['ss_ospa']:.3f} m", f"{md['ss_ospa']:.3f} m", f"{me['ss_ospa']:.3f} m"),
            ("Kalıcı Durum 3B Hız RMSE (m/s)", f"{ma['ss_vel_rmse']:.3f} m/s", f"{mb['ss_vel_rmse']:.3f} m/s", f"{mc['ss_vel_rmse']:.3f} m/s", f"{md['ss_vel_rmse']:.3f} m/s", f"{me['ss_vel_rmse']:.3f} m/s"),
            ("Filtre Tutarlılığı NEES (İdeal~6)", f"{ma['ss_nees']:.2f}", f"{mb['ss_nees']:.2f}", f"{mc['ss_nees']:.2f}", f"{md['ss_nees']:.2f}", f"{me['ss_nees']:.2f}"),
            ("NEES %95 Güven Bandı Uyumu (%)", f"%{ma['nees_consistency_pct']:.1f}", f"%{mb['nees_consistency_pct']:.1f}", f"%{mc['nees_consistency_pct']:.1f}", f"%{md['nees_consistency_pct']:.1f}", f"%{me['nees_consistency_pct']:.1f}"),
            ("Yenilik Tutarlılığı NIS", f"{ma['ss_nis']:.2f}", f"{mb['ss_nis']:.2f}", f"{mc['ss_nis']:.2f}", f"{md['ss_nis']:.2f}", f"{me['ss_nis']:.2f}"),
            ("İz Sürekliliği (Track Cont. %)", f"%{ma['track_continuity_pct']:.1f}", f"%{mb['track_continuity_pct']:.1f}", f"%{mc['track_continuity_pct']:.1f}", f"%{md['track_continuity_pct']:.1f}", f"%{me['track_continuity_pct']:.1f}"),
            ("Kimlik Koruma IDF1 Skoru", f"{ma['idf1_score']:.3f}", f"{mb['idf1_score']:.3f}", f"{mc['idf1_score']:.3f}", f"{md['idf1_score']:.3f}", f"{me['idf1_score']:.3f}"),
            ("İşlenen OOSM Olay Sayısı", "0 [0ms]", "0 [NAIVE]", f"{results.get('oosm_count', 0)}", f"{results.get('oosm_count_d', 0)}", f"{results.get('oosm_count_e', 0)}"),
            ("Döngü Süresi (us/pkt)", f"{ma['exec_us_per_pkt']:.1f}us", f"{mb['exec_us_per_pkt']:.1f}us", f"{mc['exec_us_per_pkt']:.1f}us", f"{md['exec_us_per_pkt']:.1f}us", f"{me['exec_us_per_pkt']:.1f}us"),
            ("Mod B (Naive)'ye Göre İyileşme", "-", "REFERANS", f"%{imp_c:.1f}", f"%{imp_d:.1f}", f"%{imp_e:.1f}"),
        ]
        self._set_table_rows(rows)

        self.plot_pos_err.setTitle("[GRAFİK-01] 3B KONUM HATASI KARŞILAŞTIRMASI (m)")
        self.plot_pos_err.getAxis("bottom").setLabel("ZAMAN (EPOCH)", units="s", color="#68899E")
        self.plot_pos_err.getAxis("left").setLabel("KONUM HATASI", units="m", color="#68899E")
        self.curve_b_pos.setData(mb["t_arr"], mb["p_err"])
        self.curve_e_pos.setData(me["t_arr"], me["p_err"])
        self.curve_d_pos.setData(md["t_arr"], md["p_err"])
        self.curve_c_pos.setData(mc["t_arr"], mc["p_err"])
        self.curve_a_pos.setData(ma["t_arr"], ma["p_err"])
        self.plot_pos_err.enableAutoRange()

        self.plot_vel_err.setTitle("[GRAFİK-02] 3B HIZ HATASI VE YAKINSAMA PROFİLİ (m/s)")
        self.plot_vel_err.getAxis("bottom").setLabel("ZAMAN (EPOCH)", units="s", color="#68899E")
        self.plot_vel_err.getAxis("left").setLabel("HIZ HATASI", units="m/s", color="#68899E")
        self.curve_b_vel.setData(mb["t_arr"], mb["v_err"])
        self.curve_e_vel.setData(me["t_arr"], me["v_err"])
        self.curve_d_vel.setData(md["t_arr"], md["v_err"])
        self.curve_c_vel.setData(mc["t_arr"], mc["v_err"])
        self.curve_a_vel.setData(ma["t_arr"], ma["v_err"])
        self.plot_vel_err.enableAutoRange()

    def _apply_collection_results(self, results: dict) -> None:
        col = str(results["collection"]).upper()
        nf = int(results["num_flights"])
        st = results["stats"]
        flights = results["flights"]
        self.lbl_status.setText(
            f"TOPLU KOLEKSİYON TAMAMLANDI: {col} ({nf} GERÇEK UÇUŞ) | Ort. İyileşme (Mod C): +%{results['pos_improvement_vs_naive']:.1f} -> {results['csv_path']}"
        )
        self.lbl_status.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")
        self.table_title.setText(f"[TABLO-01] {col} TOPLU UÇUŞ KIYASLAMA MATRİSİ (N={nf} GERÇEK UÇUŞ)")

        rows = []
        for fr in flights:
            rows.append((
                f"{fr['dataset_id']} ({fr['duration_s']:.0f}s, {fr['packets']}p)",
                f"{fr['mode_a_rmse']:.3f} m",
                f"{fr['mode_b_rmse']:.3f} m",
                f"{fr['mode_c_rmse']:.3f} m",
                f"{fr['mode_d_rmse']:.3f} m",
                f"{fr['mode_e_rmse']:.3f} m",
            ))

        def _ms(mk: str, key: str, dec: int = 3) -> str:
            mu, sd = st[mk][key]
            return f"{mu:.{dec}f}±{sd:.{dec}f}"

        rows.append((
            "KOLEKSİYON ORTALAMA ± STD (m)",
            _ms("mode_a", "ss_pos_rmse", 3),
            _ms("mode_b", "ss_pos_rmse", 3),
            _ms("mode_c", "ss_pos_rmse", 3),
            _ms("mode_d", "ss_pos_rmse", 3),
            _ms("mode_e", "ss_pos_rmse", 3),
        ))
        rows.append((
            "Ortalama İyileşme (vs Mod B)",
            "-",
            "REFERANS",
            f"%{results['pos_improvement_vs_naive']:.1f}",
            f"%{results['pos_improvement_d_vs_naive']:.1f}",
            f"%{results['pos_improvement_e_vs_naive']:.1f}",
        ))
        self._set_table_rows(rows)

        xs = np.arange(1, len(flights) + 1, dtype=np.float64)
        self.plot_pos_err.setTitle(f"[GRAFİK-01] {col} UÇUŞLAR BAZINDA 3B KONUM RMSE (m)")
        self.plot_pos_err.getAxis("bottom").setLabel("UÇUŞ SIRA NO (#)", color="#68899E")
        self.plot_pos_err.getAxis("left").setLabel("3B KONUM RMSE", units="m", color="#68899E")
        self.curve_b_pos.setData(xs, [f["mode_b_rmse"] for f in flights])
        self.curve_e_pos.setData(xs, [f["mode_e_rmse"] for f in flights])
        self.curve_d_pos.setData(xs, [f["mode_d_rmse"] for f in flights])
        self.curve_c_pos.setData(xs, [f["mode_c_rmse"] for f in flights])
        self.curve_a_pos.setData(xs, [f["mode_a_rmse"] for f in flights])
        self.plot_pos_err.enableAutoRange()

        self.plot_vel_err.setTitle(f"[GRAFİK-02] {col} UÇUŞLAR BAZINDA OSPA SKORU (m)")
        self.plot_vel_err.getAxis("bottom").setLabel("UÇUŞ SIRA NO (#)", color="#68899E")
        self.plot_vel_err.getAxis("left").setLabel("OSPA SKORU", units="m", color="#68899E")
        self.curve_b_vel.setData(xs, [f["mode_b_ospa"] for f in flights])
        self.curve_c_vel.setData(xs, [f["mode_c_ospa"] for f in flights])
        self.curve_a_vel.setData([], [])
        self.curve_d_vel.setData([], [])
        self.curve_e_vel.setData([], [])
        self.plot_vel_err.enableAutoRange()

    def _apply_monte_carlo_results(self, results: dict) -> None:
        n = results["num_runs"]
        lbl = results["dataset_label"]
        st = results["stats"]
        self.lbl_status.setText(f"MONTE CARLO (N={n}) TAMAMLANDI: {lbl} -> {results.get('csv_path')} & {results.get('latex_path')}")
        self.lbl_status.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")
        self.table_title.setText(f"[TABLO-01] MONTE CARLO (N={n} MEAN ± STD): {lbl}")

        def _fmt(key: str, dec: int = 3) -> tuple:
            vals = []
            for mk in ("mode_a", "mode_b", "mode_c", "mode_d", "mode_e"):
                mu, sd = st[mk][key]
                vals.append(f"{mu:.{dec}f}±{sd:.{dec}f}")
            return tuple(vals)

        rows = [
            ("Kalıcı Durum 3B Konum RMSE (m)", *_fmt("ss_pos_rmse", 3)),
            ("  - Eksen X (Kuzey) RMSE (m)", *_fmt("ss_rmse_x", 3)),
            ("  - Eksen Y (Doğu) RMSE (m)", *_fmt("ss_rmse_y", 3)),
            ("  - Eksen Z (İrtifa) RMSE (m)", *_fmt("ss_rmse_z", 3)),
            ("Toplam 3B Konum RMSE (m)", *_fmt("total_pos_rmse", 3)),
            ("Kalıcı Durum 3B Konum MAE (m)", *_fmt("ss_pos_mae", 3)),
            ("Kalıcı Durum OSPA Skoru (m)", *_fmt("ss_ospa", 3)),
            ("Kalıcı Durum 3B Hız RMSE (m/s)", *_fmt("ss_vel_rmse", 3)),
            ("Filtre Tutarlılığı NEES (İdeal~6)", *_fmt("ss_nees", 2)),
            ("NEES %95 Güven Bandı Uyumu (%)", *_fmt("nees_consistency_pct", 1)),
            ("Yenilik Tutarlılığı NIS", *_fmt("ss_nis", 2)),
            ("İz Sürekliliği (Track Cont. %)", *_fmt("track_continuity_pct", 1)),
            ("Kimlik Koruma IDF1 Skoru", *_fmt("idf1_score", 3)),
            ("Döngü Süresi (us/pkt)", *_fmt("exec_us_per_pkt", 1)),
            ("Mod B (Naive)'ye Göre İyileşme", "-", "REFERANS", f"%{results['pos_improvement_vs_naive']:.1f}", f"%{results['pos_improvement_d_vs_naive']:.1f}", f"%{results['pos_improvement_e_vs_naive']:.1f}"),
        ]
        self._set_table_rows(rows)

    def _apply_sweep_results(self, results: dict) -> None:
        lats = results["latencies_ms"]
        curves = results["curves"]
        lbl = results["dataset_label"]
        self.lbl_status.setText(f"GECİKME STRES TESTİ TAMAMLANDI: {lbl} -> {results.get('fig_path')} & {results.get('csv_path')}")
        self.lbl_status.setStyleSheet("color: #10B981; font-family: 'Consolas', monospace; font-size: 9.5px; font-weight: bold; border: none;")
        self.table_title.setText(f"[TABLO-01] GECİKME STRES TESTİ ({lats[0]:.0f}ms -> {lats[-1]:.0f}ms): {lbl}")

        rows = []
        for idx, lat in enumerate(lats):
            rows.append((
                f"RMSE @ {lat:.0f} ms Gecikme (m)",
                f"{curves['mode_a']['ss_pos_rmse'][idx]:.3f} m",
                f"{curves['mode_b']['ss_pos_rmse'][idx]:.3f} m",
                f"{curves['mode_c']['ss_pos_rmse'][idx]:.3f} m",
                f"{curves['mode_d']['ss_pos_rmse'][idx]:.3f} m",
                f"{curves['mode_e']['ss_pos_rmse'][idx]:.3f} m",
            ))
        for idx, lat in enumerate(lats):
            rows.append((
                f"OSPA @ {lat:.0f} ms Gecikme (m)",
                f"{curves['mode_a']['ss_ospa'][idx]:.3f} m",
                f"{curves['mode_b']['ss_ospa'][idx]:.3f} m",
                f"{curves['mode_c']['ss_ospa'][idx]:.3f} m",
                f"{curves['mode_d']['ss_ospa'][idx]:.3f} m",
                f"{curves['mode_e']['ss_ospa'][idx]:.3f} m",
            ))
        self._set_table_rows(rows)

        self.plot_pos_err.setTitle("[GRAFİK-01] GECİKME ARTIŞINA GÖRE 3B KONUM RMSE (m)")
        self.plot_pos_err.getAxis("bottom").setLabel("GECİKME", units="ms", color="#68899E")
        self.plot_pos_err.getAxis("left").setLabel("3B KONUM RMSE", units="m", color="#68899E")
        self.curve_b_pos.setData(lats, curves["mode_b"]["ss_pos_rmse"])
        self.curve_e_pos.setData(lats, curves["mode_e"]["ss_pos_rmse"])
        self.curve_d_pos.setData(lats, curves["mode_d"]["ss_pos_rmse"])
        self.curve_c_pos.setData(lats, curves["mode_c"]["ss_pos_rmse"])
        self.curve_a_pos.setData(lats, curves["mode_a"]["ss_pos_rmse"])
        self.plot_pos_err.enableAutoRange()

        self.plot_vel_err.setTitle("[GRAFİK-02] GECİKME ARTIŞINA GÖRE OSPA SKORU (m)")
        self.plot_vel_err.getAxis("bottom").setLabel("GECİKME", units="ms", color="#68899E")
        self.plot_vel_err.getAxis("left").setLabel("OSPA SKORU", units="m", color="#68899E")
        self.curve_b_vel.setData(lats, curves["mode_b"]["ss_ospa"])
        self.curve_e_vel.setData(lats, curves["mode_e"]["ss_ospa"])
        self.curve_d_vel.setData(lats, curves["mode_d"]["ss_ospa"])
        self.curve_c_vel.setData(lats, curves["mode_c"]["ss_ospa"])
        self.curve_a_vel.setData(lats, curves["mode_a"]["ss_ospa"])
        self.plot_vel_err.enableAutoRange()
