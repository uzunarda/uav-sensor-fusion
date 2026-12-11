"""
2D Tactical Radar Display (PPI Scope) for UAV Multi-Sensor Fusion.
Renders Ownship UAV, radar range rings, azimuth bearing spokes, camera FOV cone,
ground truth track, EKF fusion estimate, 2D error covariance uncertainty ellipse,
and raw synthetic sensor observations.
"""

from __future__ import annotations
from typing import Optional, List
import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame

import pyqtgraph as pg

from src.gui.worker import SimulationFrame


class TacticalRadarDisplay(QWidget):
    """
    2D Tactical Radar PPI Scope Widget using PyQtGraph for 60 FPS rendering.
    Coordinates: Horizontal = East (Y), Vertical = North (X) in NED frame.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Tactical MFD Header Bar
        header = QFrame()
        header.setFixedHeight(26)
        header.setStyleSheet("""
            QFrame {
                background-color: #0C131B;
                border-top: 1px solid #1C2C3B;
                border-bottom: 1px solid #1C2C3B;
                border-left: 3px solid #10B981;
            }
        """)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(8, 0, 8, 0)
        h_layout.setSpacing(8)

        self.title_label = QLabel("[MOD-01A] 2B TAKTİK RADAR (PPI SCOPE // DOĞU-KUZEY DÜZLEMİ)")
        self.title_label.setStyleSheet("""
            color: #10B981;
            font-family: 'Consolas', 'Courier New', monospace;
            font-size: 10px;
            font-weight: bold;
            letter-spacing: 0.8px;
            background: transparent;
            border: none;
        """)
        h_layout.addWidget(self.title_label)
        h_layout.addStretch(1)

        legend_label = QLabel("[- -] GERÇEK (GT)   [───] EKF FÜZYON   [ O ] 2σ KOVARYANS   [ x ] HAM ÖLÇÜM")
        legend_label.setStyleSheet("""
            color: #7FA0B8;
            font-family: 'Consolas', monospace;
            font-size: 9px;
            font-weight: bold;
            background: transparent;
            border: none;
        """)
        h_layout.addWidget(legend_label)
        layout.addWidget(header)

        # PyQtGraph PlotWidget
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("#05080C")
        self.plot_widget.setAspectLocked(True)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.12)
        self.plot_widget.getAxis("bottom").setLabel("DOĞU EKSENİ (EAST / +Y)", units="m", color="#68899E")
        self.plot_widget.getAxis("left").setLabel("KUZEY EKSENİ (NORTH / +X)", units="m", color="#68899E")

        # Range bounds
        self.plot_widget.setXRange(-1600, 450)
        self.plot_widget.setYRange(-250, 1850)

        layout.addWidget(self.plot_widget, stretch=1)

        # Create static radar elements (rings, azimuth spokes, crosshairs)
        self._grid_items: List[object] = []
        self._grid_center_e: float = 0.0
        self._grid_center_n: float = 0.0
        self._last_ekf_heading: float = 0.0
        self._last_uav_heading: float = 0.0
        self._last_uav_pos: Optional[np.ndarray] = None
        self._init_radar_grid()

        # Dynamic plot items
        self._init_dynamic_layers()

    @staticmethod
    def _aircraft_polygon(center_e: float, center_n: float, heading_rad: float, scale: float) -> tuple:
        """Returns closed (east_pts, north_pts) polygon of a swept-wing UAV/aircraft oriented to heading."""
        body_pts = np.array([
            [0.0, 1.35],
            [0.20, 0.55],
            [1.15, -0.15],
            [1.15, -0.35],
            [0.20, -0.25],
            [0.55, -0.85],
            [0.55, -1.05],
            [0.0, -0.80],
            [-0.55, -1.05],
            [-0.55, -0.85],
            [-0.20, -0.25],
            [-1.15, -0.35],
            [-1.15, -0.15],
            [-0.20, 0.55],
            [0.0, 1.35],
        ], dtype=np.float64) * float(scale)
        s = float(np.sin(heading_rad))
        c = float(np.cos(heading_rad))
        e_pts = center_e + body_pts[:, 0] * c + body_pts[:, 1] * s
        n_pts = center_n - body_pts[:, 0] * s + body_pts[:, 1] * c
        return e_pts, n_pts

    def _rebuild_radar_grid(self, center_e: float, center_n: float, view_half_span: float) -> None:
        """Builds scale-adaptive concentric range rings, spokes, and crosshairs centered at Ownship."""
        for item in self._grid_items:
            try:
                self.plot_widget.removeItem(item)
            except Exception:
                pass
        self._grid_items.clear()
        self._grid_center_e = float(center_e)
        self._grid_center_n = float(center_n)

        ring_pen = pg.mkPen(color=QColor(16, 185, 129, 75), width=1, style=Qt.PenStyle.DashLine)
        spoke_pen = pg.mkPen(color=QColor(16, 185, 129, 38), width=1, style=Qt.PenStyle.DotLine)
        axis_pen = pg.mkPen(color=QColor(16, 185, 129, 95), width=1)

        if view_half_span <= 55.0:
            rings = [5.0, 10.0, 15.0, 20.0, 30.0]
            max_r = 35.0
        elif view_half_span <= 350.0:
            rings = [25.0, 50.0, 100.0, 150.0, 200.0]
            max_r = 220.0
        else:
            rings = [500.0, 1000.0, 1500.0, 2000.0]
            max_r = 2000.0

        phi = np.linspace(0, 2 * np.pi, 160)
        for r in rings:
            x_ring = center_e + r * np.sin(phi)
            y_ring = center_n + r * np.cos(phi)
            ring_item = pg.PlotCurveItem(x_ring, y_ring, pen=ring_pen)
            self.plot_widget.addItem(ring_item)
            self._grid_items.append(ring_item)

            label = pg.TextItem(f"RNG {int(r)}m", color=QColor(52, 211, 153, 155), anchor=(0.5, 1.15))
            label.setFont(QFont("Consolas", 8))
            label.setPos(center_e, center_n + r)
            self.plot_widget.addItem(label)
            self._grid_items.append(label)

        for deg in [45, 135, 225, 315]:
            rad = np.radians(deg)
            spoke = pg.PlotCurveItem(
                [center_e, center_e + max_r * np.sin(rad)],
                [center_n, center_n + max_r * np.cos(rad)],
                pen=spoke_pen,
            )
            self.plot_widget.addItem(spoke)
            self._grid_items.append(spoke)

        ax_h = pg.PlotCurveItem([center_e - max_r, center_e + max_r], [center_n, center_n], pen=axis_pen)
        ax_v = pg.PlotCurveItem([center_e, center_e], [center_n - max_r, center_n + max_r], pen=axis_pen)
        self.plot_widget.addItem(ax_h)
        self.plot_widget.addItem(ax_v)
        self._grid_items.extend([ax_h, ax_v])

    def _init_radar_grid(self) -> None:
        """Initializes adaptive range grid and Ownship UAV layers."""
        self._rebuild_radar_grid(0.0, 0.0, 2000.0)

        # Ownship UAV Flight Path Curve & Silhouette
        self.uav_track_item = pg.PlotCurveItem(
            pen=pg.mkPen(color="#00B4D8", width=1.8, style=Qt.PenStyle.DotLine),
        )
        self.plot_widget.addItem(self.uav_track_item)

        self.ownship_aircraft_poly = pg.PlotCurveItem(
            pen=pg.mkPen("#38BDF8", width=2.2),
        )
        self.plot_widget.addItem(self.ownship_aircraft_poly)

        self.ownship_marker = pg.ScatterPlotItem(
            [0.0], [0.0],
            symbol="t1",
            size=9,
            pen=pg.mkPen("#00B4D8", width=1.5),
            brush=pg.mkBrush(0, 180, 216, 140),
        )
        self.plot_widget.addItem(self.ownship_marker)

        self.uav_label = pg.TextItem("OWNSHIP [İHA-01]", color=QColor(56, 189, 248, 220), anchor=(0.5, -0.75))
        self.uav_label.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self.uav_label.setPos(0.0, 0.0)
        self.plot_widget.addItem(self.uav_label)
        self._uav_east_hist: List[float] = []
        self._uav_north_hist: List[float] = []
        self._last_ts: float = -1.0

    def _init_dynamic_layers(self) -> None:
        """Initializes dynamic data curves and scatter layers."""
        # 1. Camera FOV Cone
        self.fov_cone_item = pg.PlotCurveItem(
            pen=pg.mkPen(color=QColor(16, 185, 129, 75), width=1, style=Qt.PenStyle.DotLine),
            brush=pg.mkBrush(16, 185, 129, 14),
            fillLevel=0,
        )
        self.plot_widget.addItem(self.fov_cone_item)

        # 2. Raw Synthetic Measurements (Amber/Red Crosshair Scatter Points)
        self.raw_scatter = pg.ScatterPlotItem(
            size=7,
            pen=pg.mkPen(color=QColor(239, 68, 68, 210), width=1.0),
            brush=pg.mkBrush(239, 68, 68, 140),
            symbol="x",
        )
        self.plot_widget.addItem(self.raw_scatter)

        # 3. Ground Truth Track (Cyan Dashed Line)
        self.gt_track_item = pg.PlotCurveItem(
            pen=pg.mkPen(color="#38BDF8", width=1.8, style=Qt.PenStyle.DashLine),
        )
        self.plot_widget.addItem(self.gt_track_item)

        # 4. EKF Fusion Track (Phosphor Green Solid Line)
        self.ekf_track_item = pg.PlotCurveItem(
            pen=pg.mkPen(color="#10B981", width=2.2),
        )
        self.plot_widget.addItem(self.ekf_track_item)

        # 5. 2D Covariance Uncertainty Ellipse (Amber Solid Line)
        self.cov_ellipse_item = pg.PlotCurveItem(
            pen=pg.mkPen(color="#F59E0B", width=1.6),
            brush=pg.mkBrush(245, 158, 11, 30),
            fillLevel=None,
        )
        self.plot_widget.addItem(self.cov_ellipse_item)

        # 6. Current Target Head Markers & Heading-Oriented Aircraft Silhouettes
        self.target_gt_aircraft_poly = pg.PlotCurveItem(
            pen=pg.mkPen(QColor(56, 189, 248, 175), width=1.3, style=Qt.PenStyle.DashLine),
        )
        self.plot_widget.addItem(self.target_gt_aircraft_poly)

        self.target_ekf_aircraft_poly = pg.PlotCurveItem(
            pen=pg.mkPen("#10B981", width=2.4),
        )
        self.plot_widget.addItem(self.target_ekf_aircraft_poly)

        self.target_vel_vec = pg.PlotCurveItem(
            pen=pg.mkPen("#34D399", width=1.6),
        )
        self.plot_widget.addItem(self.target_vel_vec)

        self.target_gt_head = pg.ScatterPlotItem(
            size=7,
            symbol="o",
            pen=pg.mkPen("#38BDF8", width=1.4),
            brush=pg.mkBrush(56, 189, 248, 95),
        )
        self.plot_widget.addItem(self.target_gt_head)

        self.target_ekf_head = pg.ScatterPlotItem(
            size=8,
            symbol="+",
            pen=pg.mkPen("#10B981", width=1.8),
            brush=pg.mkBrush(16, 185, 129),
        )
        self.plot_widget.addItem(self.target_ekf_head)

        self.target_label = pg.TextItem("HEDEF [EKF]", color=QColor(52, 211, 153, 235), anchor=(0.5, 1.4))
        self.target_label.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self.plot_widget.addItem(self.target_label)

    def update_frame(
        self,
        frame: SimulationFrame,
        gt_history: np.ndarray,
        ekf_history: np.ndarray,
        raw_tail: List[np.ndarray],
    ) -> None:
        """
        Updates radar layers with the current simulation frame.
        Note: In NED coordinates, x is North (plot Y), y is East (plot X).
        """
        # Keep dynamic view bounds synchronized if target moves far (e.g., OpenSky live ADS-B)
        vr = self.plot_widget.viewRange()
        x_lo, x_hi = float(vr[0][0]), float(vr[0][1])
        y_lo, y_hi = float(vr[1][0]), float(vr[1][1])
        span_x = max(12.0, x_hi - x_lo)
        span_y = max(12.0, y_hi - y_lo)

        tgt_e = float(frame.ekf_pos[1])
        tgt_n = float(frame.ekf_pos[0])
        if (
            tgt_e < x_lo + 0.06 * span_x
            or tgt_e > x_hi - 0.06 * span_x
            or tgt_n < y_lo + 0.06 * span_y
            or tgt_n > y_hi - 0.06 * span_y
        ):
            e_all = [float(frame.uav_pos[1]), tgt_e, float(frame.target_gt_pos[1])]
            n_all = [float(frame.uav_pos[0]), tgt_n, float(frame.target_gt_pos[0])]
            box_span = max(max(e_all) - min(e_all), max(n_all) - min(n_all), 16.0)
            pad = max(18.0, 0.45 * box_span)
            self.plot_widget.setXRange(min(e_all) - pad, max(e_all) + pad, padding=0.0)
            self.plot_widget.setYRange(min(n_all) - pad, max(n_all) + pad, padding=0.0)
            span_x = max(e_all) - min(e_all) + 2.0 * pad

        icon_scale = max(0.42, min(68.0, span_x * 0.026))

        # 0. Update Moving Ownship UAV Position, Trail & Heading-Oriented Silhouette
        uav_e = float(frame.uav_pos[1])
        uav_n = float(frame.uav_pos[0])
        if frame.timestamp <= 0.05 or frame.timestamp < self._last_ts - 0.6:
            self._uav_east_hist = [uav_e]
            self._uav_north_hist = [uav_n]
            self._last_uav_pos = frame.uav_pos.copy()
        else:
            self._uav_east_hist.append(uav_e)
            self._uav_north_hist.append(uav_n)
        if self._last_uav_pos is not None:
            du_n = uav_n - float(self._last_uav_pos[0])
            du_e = uav_e - float(self._last_uav_pos[1])
            if np.hypot(du_e, du_n) > 0.05:
                self._last_uav_heading = float(np.arctan2(du_e, du_n))
            else:
                self._last_uav_heading = float(np.arctan2(tgt_e - uav_e, tgt_n - uav_n))
        else:
            self._last_uav_heading = float(np.arctan2(tgt_e - uav_e, tgt_n - uav_n))
        self._last_uav_pos = frame.uav_pos.copy()
        self._last_ts = frame.timestamp

        self.uav_track_item.setData(self._uav_east_hist, self._uav_north_hist)
        self.ownship_marker.setData([uav_e], [uav_n])
        uav_poly_e, uav_poly_n = self._aircraft_polygon(uav_e, uav_n, self._last_uav_heading, icon_scale * 0.92)
        self.ownship_aircraft_poly.setData(uav_poly_e, uav_poly_n)
        self.uav_label.setPos(uav_e, uav_n)

        # Compute EKF Target Heading
        ve = float(frame.ekf_vel[1])
        vn = float(frame.ekf_vel[0])
        speed_2d = float(np.hypot(ve, vn))
        if speed_2d > 0.20:
            self._last_ekf_heading = float(np.arctan2(ve, vn))
        elif len(ekf_history) >= 2:
            de = float(ekf_history[-1, 1] - ekf_history[max(0, len(ekf_history) - 4), 1])
            dn = float(ekf_history[-1, 0] - ekf_history[max(0, len(ekf_history) - 4), 0])
            if np.hypot(de, dn) > 0.05:
                self._last_ekf_heading = float(np.arctan2(de, dn))

        # 1. Update Ground Truth Track & Silhouette
        if len(gt_history) > 0:
            east_gt = gt_history[:, 1]
            north_gt = gt_history[:, 0]
            self.gt_track_item.setData(east_gt, north_gt)
            self.target_gt_head.setData([east_gt[-1]], [north_gt[-1]])
            if frame.has_ground_truth:
                gt_h = self._last_ekf_heading
                if float(np.hypot(frame.target_gt_vel[1], frame.target_gt_vel[0])) > 0.20:
                    gt_h = float(np.arctan2(frame.target_gt_vel[1], frame.target_gt_vel[0]))
                gt_pe, gt_pn = self._aircraft_polygon(float(east_gt[-1]), float(north_gt[-1]), gt_h, icon_scale * 0.95)
                self.target_gt_aircraft_poly.setData(gt_pe, gt_pn)
            else:
                self.target_gt_aircraft_poly.setData([], [])

        # 2. Update EKF Fusion Track & Heading Aircraft Silhouette
        if len(ekf_history) > 0:
            east_ekf = ekf_history[:, 1]
            north_ekf = ekf_history[:, 0]
            self.ekf_track_item.setData(east_ekf, north_ekf)
            self.target_ekf_head.setData([east_ekf[-1]], [north_ekf[-1]])

            ekf_pe, ekf_pn = self._aircraft_polygon(float(east_ekf[-1]), float(north_ekf[-1]), self._last_ekf_heading, icon_scale)
            self.target_ekf_aircraft_poly.setData(ekf_pe, ekf_pn)
            nose_len = icon_scale * (2.6 if speed_2d > 0.20 else 1.8)
            self.target_vel_vec.setData(
                [float(east_ekf[-1]), float(east_ekf[-1]) + nose_len * np.sin(self._last_ekf_heading)],
                [float(north_ekf[-1]), float(north_ekf[-1]) + nose_len * np.cos(self._last_ekf_heading)],
            )
            self.target_label.setPos(float(east_ekf[-1]), float(north_ekf[-1]))

            # 3. Update Camera FOV Cone towards target
            self._update_fov_cone(
                uav_east=frame.uav_pos[1],
                uav_north=frame.uav_pos[0],
                tgt_east=east_ekf[-1],
                tgt_north=north_ekf[-1],
            )

        # 4. Update Raw Synthetic Measurements
        if raw_tail:
            raw_east = [p[1] for p in raw_tail]
            raw_north = [p[0] for p in raw_tail]
            self.raw_scatter.setData(raw_east, raw_north)
        else:
            self.raw_scatter.setData([], [])

        # 5. Update 2D Covariance Uncertainty Ellipse (2-Sigma)
        self._update_covariance_ellipse(
            center_east=frame.ekf_pos[1],
            center_north=frame.ekf_pos[0],
            cov_2d=frame.cov_2d,
            n_sigma=2.0,
        )

    def reset_trails_and_focus(self, source_type: str, anchor_tgt_ned: Optional[np.ndarray] = None, anchor_uav_ned: Optional[np.ndarray] = None) -> None:
        """Clears radar track buffers, rebuilds adaptive range rings, and adjusts PPI scope bounds."""
        self._uav_east_hist = []
        self._uav_north_hist = []
        self._last_ts = -1.0
        self._last_uav_pos = None
        self.uav_track_item.setData([], [])
        self.gt_track_item.setData([], [])
        self.ekf_track_item.setData([], [])
        self.raw_scatter.setData([], [])
        self.target_gt_aircraft_poly.setData([], [])
        self.target_ekf_aircraft_poly.setData([], [])
        self.target_vel_vec.setData([], [])

        if source_type == "SIM_6DOF":
            self._rebuild_radar_grid(0.0, 0.0, 2000.0)
            self.plot_widget.setXRange(-1600, 450)
            self.plot_widget.setYRange(-250, 1850)
        elif anchor_tgt_ned is not None and anchor_uav_ned is not None:
            e_vals = [float(anchor_uav_ned[1]), float(anchor_tgt_ned[1])]
            n_vals = [float(anchor_uav_ned[0]), float(anchor_tgt_ned[0])]
            span = max(abs(e_vals[1] - e_vals[0]), abs(n_vals[1] - n_vals[0]))
            pad = max(18.0, 0.55 * span)
            self._rebuild_radar_grid(float(anchor_uav_ned[1]), float(anchor_uav_ned[0]), max(pad, span))
            self.plot_widget.setXRange(min(e_vals) - pad, max(e_vals) + pad)
            self.plot_widget.setYRange(min(n_vals) - pad, max(n_vals) + pad)

    def _update_fov_cone(self, uav_east: float, uav_north: float, tgt_east: float, tgt_north: float) -> None:
        """Draws a triangular FOV wedge from UAV pointing towards target."""
        dx = tgt_north - uav_north
        dy = tgt_east - uav_east
        dist = np.sqrt(dx * dx + dy * dy)
        bearing = np.arctan2(dy, dx)

        cone_range = min(dist * 1.25, 2000.0)
        half_angle = np.radians(18.0)  # ~36 degree FOV

        phi_left = bearing - half_angle
        phi_right = bearing + half_angle

        x_cone = [uav_east, uav_east + cone_range * np.sin(phi_left), uav_east + cone_range * np.sin(phi_right), uav_east]
        y_cone = [uav_north, uav_north + cone_range * np.cos(phi_left), uav_north + cone_range * np.cos(phi_right), uav_north]

        self.fov_cone_item.setData(x_cone, y_cone)

    def _update_covariance_ellipse(
        self, center_east: float, center_north: float, cov_2d: np.ndarray, n_sigma: float = 2.0
    ) -> None:
        """
        Calculates and draws 2D covariance ellipse on East-North plane.
        cov_2d: [ [Pxx, Pxy], [Pyx, Pyy] ] where x=North, y=East.
        """
        cov_en = np.array([
            [cov_2d[1, 1], cov_2d[1, 0]],
            [cov_2d[0, 1], cov_2d[0, 0]],
        ], dtype=np.float64)

        vals, vecs = np.linalg.eigh(cov_en)
        vals = np.maximum(vals, 1e-6)

        r_major = n_sigma * np.sqrt(vals[1])
        r_minor = n_sigma * np.sqrt(vals[0])
        angle = np.arctan2(vecs[1, 1], vecs[0, 1])

        phi = np.linspace(0, 2 * np.pi, 60)
        e_pts = r_major * np.cos(phi) * np.cos(angle) - r_minor * np.sin(phi) * np.sin(angle) + center_east
        n_pts = r_major * np.cos(phi) * np.sin(angle) + r_minor * np.sin(phi) * np.cos(angle) + center_north

        self.cov_ellipse_item.setData(e_pts, n_pts)
