"""
Academic Experiment & Validation Engine for UAV Asynchronous Multi-Sensor OOSM Fusion.
Provides publication-grade benchmarking across real-world flight datasets (NTU VIRAL, EuRoC MAV)
and 6-DOF dynamic flight maneuvers:
  1. Single-Run 5-Mode Online Benchmark (Modes A-E across 16 Literature Metrics)
  2. Monte Carlo Multi-Run Statistical Evaluation (mean +- std -> CSV & LaTeX Booktabs Table)
  3. Latency Stress Sweep (20 ms -> 250 ms -> 300 DPI 2x2 Publication Plots & CSV)
"""

from __future__ import annotations
import argparse
import csv
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dataset_loader import load_dataset, RealTrajectoryDataset
from src.dynamics import TargetState, UAVFlightTrajectory, create_trajectory
from src.live_engine import OnlineMultiModeFusionEngine, RealTimeDatasetStreamer


def _build_source_components(
    dataset_source: str,
    duration: float,
) -> Tuple[str, Any, Any, Dict[str, Any]]:
    """
    Resolves dataset_source ('ntu_viral_eee_01', CSV path, or 'CV'/'CT'/'EVASIVE')
    into (label, trajectory, uav_position_fn, recommended_params).
    """
    src_str = str(dataset_source).strip()
    upper = src_str.upper()

    if upper in ("CV", "CT", "EVASIVE"):
        true_init = TargetState(x=1200.0, vx=35.0, y=-800.0, vy=25.0, z=-500.0, vz=-4.0)
        traj = create_trajectory(upper, true_init, t0=0.0)
        uav_traj = UAVFlightTrajectory(
            initial_pos=np.array([0.0, 0.0, -150.0], dtype=np.float64),
            cruise_speed=28.0,
            orbit_radius=380.0,
            dynamic_flight=(upper != "CV"),
        )
        q_eff = 0.8 if upper == "CV" else (6.0 if upper == "CT" else 14.0)
        params = {
            "initial_offset": np.array([80.0, -15.0, -90.0, 10.0, 40.0, 6.0], dtype=np.float64),
            "P_init": np.diag([150.0**2, 20.0**2, 150.0**2, 20.0**2, 100.0**2, 15.0**2]).astype(np.float64),
            "q_continuous": q_eff,
            "radar_sigma_m": 6.0,
            "cam_sigma_rad": 0.004,
            "radar_latency_s": 0.008,
            "radar_jitter_s": 0.002,
            "cam_latency_s": 0.040,
            "cam_jitter_s": 0.005,
            "cam_clock_bias_s": 0.025,
        }
        return f"6-DOF {upper} Manevra", traj, uav_traj.get_position, params

    if os.path.isfile(src_str):
        csv_path = src_str
    else:
        candidate = os.path.join(REPO_ROOT, "datasets", src_str if src_str.endswith(".csv") else f"{src_str}.csv")
        if not os.path.isfile(candidate):
            raise FileNotFoundError(f"Veri seti kaynağı bulunamadı: '{dataset_source}'")
        csv_path = candidate

    ds: RealTrajectoryDataset = load_dataset(csv_path, max_duration=duration)
    params = ds.recommended_filter_params()
    return ds.metadata.name, ds, ds.get_uav_position, params


def run_dataset_benchmark(
    dataset_source: str = "ntu_viral_eee_01",
    duration: float = 20.0,
    seed: int = 42,
    radar_latency_ms: float = 8.0,
    cam_latency_ms: float = 40.0,
    cam_bias_ms: Optional[float] = None,
    save_fig_path: Optional[str] = "results/real_dataset_benchmark.png",
    show_plot: bool = False,
) -> Dict[str, Any]:
    """
    Runs all 5 EKF fusion modes (Modes A-E) online over a real UAV dataset or 6-DOF scenario.
    """
    label, traj, uav_fn, params = _build_source_components(dataset_source, duration=duration)
    eff_duration = min(float(duration), float(getattr(traj, "duration_s", duration)))
    x_init = traj.get_state(0.0).to_vector() + params["initial_offset"]
    eff_cam_bias_s = (
        float(cam_bias_ms) / 1000.0
        if cam_bias_ms is not None
        else float(params.get("cam_clock_bias_s", 0.0))
    )

    engine = OnlineMultiModeFusionEngine(
        initial_state=x_init,
        initial_covariance=params["P_init"],
        process_noise_spectral_density=params["q_continuous"],
        max_buffer_size=max(250, int(params.get("max_buffer_size", 250))),
        sim_duration=eff_duration,
    )
    streamer = RealTimeDatasetStreamer(
        trajectory=traj,
        uav_position_fn=uav_fn,
        duration_s=eff_duration,
        engine=engine,
        radar_freq_hz=10.0,
        radar_sigma_m=params["radar_sigma_m"],
        radar_latency_s=float(radar_latency_ms) / 1000.0,
        radar_jitter_s=params["radar_jitter_s"],
        cam_freq_hz=30.0,
        cam_sigma_rad=params["cam_sigma_rad"],
        cam_latency_s=float(cam_latency_ms) / 1000.0,
        cam_jitter_s=params["cam_jitter_s"],
        cam_clock_bias_s=eff_cam_bias_s,
        seed=seed,
        enable_dsp=False,
    )

    # Advance online clock in realistic 20 ms ticks until stream finishes
    t_cursor = 0.0
    while t_cursor < eff_duration:
        t_cursor = min(eff_duration, t_cursor + 0.02)
        streamer.step_to(t_cursor, drain_all_remaining=False)
    streamer.step_to(eff_duration + 0.5, drain_all_remaining=True)

    summary = engine.get_live_metrics_summary()
    summary["dataset_label"] = label
    summary["duration_s"] = eff_duration

    if save_fig_path:
        _plot_benchmark_comparison(summary, label, save_fig_path, show_plot=show_plot)

    return summary


def _plot_benchmark_comparison(
    results: Dict[str, Any],
    dataset_label: str,
    save_fig_path: str,
    show_plot: bool = False,
) -> None:
    """Generates a 4-panel 300 DPI publication figure for 5-mode OOSM benchmark results."""
    ma, mb, mc, md, me = (
        results["mode_a"],
        results["mode_b"],
        results["mode_c"],
        results["mode_d"],
        results["mode_e"],
    )
    fig, axes = plt.subplots(4, 1, figsize=(14, 13.5), sharex=True)
    fig.patch.set_facecolor("#F8F9FA")

    colors = {
        "A": "#1F77B4",
        "B": "#D62728",
        "C": "#2CA02C",
        "D": "#9467BD",
        "E": "#FF7F0E",
    }

    # Panel 1: 3D Position Error
    ax1 = axes[0]
    ax1.set_facecolor("#FFFFFF")
    ax1.plot(mb["t_arr"], mb["p_err"], color=colors["B"], lw=1.6, alpha=0.85, label=f"Mod B (Naive) - RMSE: {mb['ss_pos_rmse']:.2f}m")
    ax1.plot(me["t_arr"], me["p_err"], color=colors["E"], lw=1.5, ls="-.", alpha=0.85, label=f"Mod E (Kalman Predictor) - RMSE: {me['ss_pos_rmse']:.2f}m")
    ax1.plot(md["t_arr"], md["p_err"], color=colors["D"], lw=1.7, ls="--", alpha=0.90, label=f"Mod D (Modifiye EKF) - RMSE: {md['ss_pos_rmse']:.2f}m")
    ax1.plot(mc["t_arr"], mc["p_err"], color=colors["C"], lw=2.0, alpha=0.95, label=f"Mod C (Rollback/Replay) - RMSE: {mc['ss_pos_rmse']:.2f}m")
    ax1.plot(ma["t_arr"], ma["p_err"], color=colors["A"], lw=1.3, ls=":", alpha=0.85, label=f"Mod A (İdeal) - RMSE: {ma['ss_pos_rmse']:.2f}m")
    ax1.set_title(f"1. 3B Konum Hatası ({dataset_label})", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Konum Hatası (m)")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5)

    # Panel 2: OSPA
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(mb["t_arr"], mb["ospa_arr"], color=colors["B"], lw=1.6, label=f"Mod B OSPA: {mb['ss_ospa']:.2f}m | IDF1: {mb['idf1_score']:.3f}")
    ax2.plot(me["t_arr"], me["ospa_arr"], color=colors["E"], lw=1.5, ls="-.", label=f"Mod E OSPA: {me['ss_ospa']:.2f}m | IDF1: {me['idf1_score']:.3f}")
    ax2.plot(md["t_arr"], md["ospa_arr"], color=colors["D"], lw=1.7, ls="--", label=f"Mod D OSPA: {md['ss_ospa']:.2f}m | IDF1: {md['idf1_score']:.3f}")
    ax2.plot(mc["t_arr"], mc["ospa_arr"], color=colors["C"], lw=2.0, label=f"Mod C OSPA: {mc['ss_ospa']:.2f}m | IDF1: {mc['idf1_score']:.3f}")
    ax2.set_title("2. OSPA (Optimal SubPattern Assignment) ve İz Sürekliliği", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("OSPA (m)")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5)

    # Panel 3: NEES
    ax3 = axes[2]
    ax3.set_facecolor("#FFFFFF")
    ax3.plot(mb["t_arr"], mb["nees_arr"], color=colors["B"], lw=1.5, alpha=0.75, label=f"Mod B Ort. NEES: {mb['ss_nees']:.2f}")
    ax3.plot(me["t_arr"], me["nees_arr"], color=colors["E"], lw=1.5, ls="-.", label=f"Mod E Ort. NEES: {me['ss_nees']:.2f}")
    ax3.plot(md["t_arr"], md["nees_arr"], color=colors["D"], lw=1.6, ls="--", label=f"Mod D Ort. NEES: {md['ss_nees']:.2f}")
    ax3.plot(mc["t_arr"], mc["nees_arr"], color=colors["C"], lw=1.9, label=f"Mod C Ort. NEES: {mc['ss_nees']:.2f}")
    ax3.axhline(6.0, color="#1F77B4", ls="--", lw=1.2, label="İdeal Beklenen NEES (6.0)")
    ax3.axhline(14.45, color="#7F8C8D", ls=":", lw=1.1, label="95% Chi-Square Üst Sınır (14.45)")
    ax3.set_title("3. Filtre Tutarlılığı Analizi (NEES)", fontsize=11.5, fontweight="bold")
    ax3.set_ylabel("NEES")
    ax3.grid(True, ls=":", alpha=0.6)
    ax3.legend(loc="upper right", ncol=2, fontsize=8.5)
    upper_nees = max(25.0, min(60.0, float(np.nanpercentile(mb["nees_arr"], 95))))
    ax3.set_ylim(0, upper_nees)

    # Panel 4: Velocity Error
    ax4 = axes[3]
    ax4.set_facecolor("#FFFFFF")
    ax4.plot(mb["t_arr"], mb["v_err"], color=colors["B"], lw=1.5, label=f"Mod B Hız RMSE: {mb['ss_vel_rmse']:.2f} m/s")
    ax4.plot(me["t_arr"], me["v_err"], color=colors["E"], lw=1.5, ls="-.", label=f"Mod E Hız RMSE: {me['ss_vel_rmse']:.2f} m/s")
    ax4.plot(md["t_arr"], md["v_err"], color=colors["D"], lw=1.6, ls="--", label=f"Mod D Hız RMSE: {md['ss_vel_rmse']:.2f} m/s")
    ax4.plot(mc["t_arr"], mc["v_err"], color=colors["C"], lw=1.9, label=f"Mod C Hız RMSE: {mc['ss_vel_rmse']:.2f} m/s")
    ax4.set_title("4. 3B Hız Kestirim Hatası", fontsize=11.5, fontweight="bold")
    ax4.set_xlabel("Uçuş Zamanı (s)")
    ax4.set_ylabel("Hız Hatası (m/s)")
    ax4.grid(True, ls=":", alpha=0.6)
    ax4.legend(loc="upper right", ncol=2, fontsize=8.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_fig_path) or ".", exist_ok=True)
    plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def run_monte_carlo(
    dataset_source: str = "ntu_viral_eee_01",
    num_runs: int = 20,
    duration: float = 20.0,
    base_seed: int = 42,
    radar_latency_ms: float = 8.0,
    cam_latency_ms: float = 40.0,
    cam_bias_ms: Optional[float] = None,
    save_csv_path: Optional[str] = "results/monte_carlo_summary.csv",
    save_latex_path: Optional[str] = "results/monte_carlo_table.tex",
) -> Dict[str, Any]:
    """
    Executes N independent Monte Carlo trials and aggregates mean +- std across all 5 modes.
    Exports publication-ready CSV and LaTeX Booktabs table.
    """
    mode_keys = ["mode_a", "mode_b", "mode_c", "mode_d", "mode_e"]
    metric_keys = [
        "ss_pos_rmse",
        "ss_rmse_x",
        "ss_rmse_y",
        "ss_rmse_z",
        "total_pos_rmse",
        "ss_pos_mae",
        "ss_ospa",
        "ss_vel_rmse",
        "ss_nees",
        "nees_consistency_pct",
        "ss_nis",
        "track_continuity_pct",
        "idf1_score",
        "exec_us_per_pkt",
        "exec_time_ms",
    ]

    collected: Dict[str, Dict[str, List[float]]] = {mk: {m: [] for m in metric_keys} for mk in mode_keys}
    oosm_counts: List[int] = []
    label = str(dataset_source)

    for run_idx in range(int(num_runs)):
        res = run_dataset_benchmark(
            dataset_source=dataset_source,
            duration=duration,
            seed=base_seed + run_idx,
            radar_latency_ms=radar_latency_ms,
            cam_latency_ms=cam_latency_ms,
            cam_bias_ms=cam_bias_ms,
            save_fig_path=None,
            show_plot=False,
        )
        label = res.get("dataset_label", label)
        oosm_counts.append(int(res.get("oosm_count", 0)))
        for mk in mode_keys:
            for m in metric_keys:
                collected[mk][m].append(float(res[mk][m]))

    stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for mk in mode_keys:
        stats[mk] = {}
        for m in metric_keys:
            arr = np.asarray(collected[mk][m], dtype=np.float64)
            stats[mk][m] = (float(np.mean(arr)), float(np.std(arr)))

    imp_c = (1.0 - stats["mode_c"]["ss_pos_rmse"][0] / stats["mode_b"]["ss_pos_rmse"][0]) * 100.0
    imp_d = (1.0 - stats["mode_d"]["ss_pos_rmse"][0] / stats["mode_b"]["ss_pos_rmse"][0]) * 100.0
    imp_e = (1.0 - stats["mode_e"]["ss_pos_rmse"][0] / stats["mode_b"]["ss_pos_rmse"][0]) * 100.0

    if save_csv_path:
        os.makedirs(os.path.dirname(save_csv_path) or ".", exist_ok=True)
        with open(save_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Metric", "Mode_A_Mean", "Mode_A_Std", "Mode_B_Mean", "Mode_B_Std",
                             "Mode_C_Mean", "Mode_C_Std", "Mode_D_Mean", "Mode_D_Std", "Mode_E_Mean", "Mode_E_Std"])
            for m in metric_keys:
                row = [m]
                for mk in mode_keys:
                    mu, sd = stats[mk][m]
                    row.extend([f"{mu:.6f}", f"{sd:.6f}"])
                writer.writerow(row)

    if save_latex_path:
        os.makedirs(os.path.dirname(save_latex_path) or ".", exist_ok=True)
        pretty_names = [
            ("ss_pos_rmse", "Steady-State 3D Pos RMSE (m)", 3),
            ("ss_pos_mae", "3D Pos MAE (m)", 3),
            ("ss_ospa", "OSPA Score (m)", 3),
            ("ss_vel_rmse", "3D Vel RMSE (m/s)", 3),
            ("ss_nees", "Mean NEES (Ideal $\\approx 6$)", 2),
            ("track_continuity_pct", "Track Continuity (\\%)", 1),
            ("idf1_score", "IDF1 Score", 3),
            ("exec_us_per_pkt", "Exec Time ($\\mu$s/pkt)", 1),
        ]
        lines = [
            "% Auto-generated Monte Carlo Summary Table (mean +- std)",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Monte Carlo Performance Comparison ($N={num_runs}$) on {label}}}",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Metric & Mode A (Ideal) & Mode B (Naive) & Mode C (Rollback) & Mode D (Mod-EKF) & Mode E (Predictor) \\\\",
            "\\midrule",
        ]
        for key, title, dec in pretty_names:
            cells = []
            for mk in mode_keys:
                mu, sd = stats[mk][key]
                cells.append(f"${mu:.{dec}f} \\pm {sd:.{dec}f}$")
            lines.append(f"{title} & " + " & ".join(cells) + " \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        with open(save_latex_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    return {
        "dataset_label": label,
        "num_runs": int(num_runs),
        "stats": stats,
        "mean_oosm_count": float(np.mean(oosm_counts)),
        "pos_improvement_vs_naive": imp_c,
        "pos_improvement_d_vs_naive": imp_d,
        "pos_improvement_e_vs_naive": imp_e,
        "csv_path": save_csv_path,
        "latex_path": save_latex_path,
    }


def run_latency_sweep(
    dataset_source: str = "ntu_viral_eee_01",
    latencies_ms: Sequence[float] = (20.0, 50.0, 100.0, 150.0, 250.0),
    num_runs_per_level: int = 5,
    duration: float = 20.0,
    base_seed: int = 42,
    save_fig_path: Optional[str] = "results/latency_stress_sweep.png",
    save_csv_path: Optional[str] = "results/latency_stress_sweep.csv",
) -> Dict[str, Any]:
    """
    Sweeps camera processing latency across multiple stress levels and measures
    degradation of Naive EKF vs robustness of OOSM compensation methods (Modes C, D, E).
    """
    lat_list = [float(x) for x in latencies_ms]
    mode_keys = ["mode_a", "mode_b", "mode_c", "mode_d", "mode_e"]
    tracked_metrics = ["ss_pos_rmse", "ss_ospa", "ss_nees", "idf1_score", "exec_us_per_pkt"]

    curves: Dict[str, Dict[str, List[float]]] = {mk: {m: [] for m in tracked_metrics} for mk in mode_keys}
    label = str(dataset_source)

    for lat_ms in lat_list:
        level_acc: Dict[str, Dict[str, List[float]]] = {mk: {m: [] for m in tracked_metrics} for mk in mode_keys}
        for r in range(int(num_runs_per_level)):
            res = run_dataset_benchmark(
                dataset_source=dataset_source,
                duration=duration,
                seed=base_seed + r,
                radar_latency_ms=8.0,
                cam_latency_ms=lat_ms,
                cam_bias_ms=None,
                save_fig_path=None,
                show_plot=False,
            )
            label = res.get("dataset_label", label)
            for mk in mode_keys:
                for m in tracked_metrics:
                    level_acc[mk][m].append(float(res[mk][m]))

        for mk in mode_keys:
            for m in tracked_metrics:
                curves[mk][m].append(float(np.mean(level_acc[mk][m])))

    if save_csv_path:
        os.makedirs(os.path.dirname(save_csv_path) or ".", exist_ok=True)
        with open(save_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Latency_ms", "Mode", "RMSE_m", "OSPA_m", "NEES", "IDF1", "Exec_us_per_pkt"])
            for idx, lat in enumerate(lat_list):
                for mk in mode_keys:
                    writer.writerow([
                        f"{lat:.1f}",
                        mk.upper(),
                        f"{curves[mk]['ss_pos_rmse'][idx]:.4f}",
                        f"{curves[mk]['ss_ospa'][idx]:.4f}",
                        f"{curves[mk]['ss_nees'][idx]:.3f}",
                        f"{curves[mk]['idf1_score'][idx]:.4f}",
                        f"{curves[mk]['exec_us_per_pkt'][idx]:.2f}",
                    ])

    if save_fig_path:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.patch.set_facecolor("#F8F9FA")
        styles = [
            ("mode_b", "Mod B (Naive)", "#D62728", "-", "o"),
            ("mode_e", "Mod E (Kalman Predictor)", "#FF7F0E", "-.", "s"),
            ("mode_d", "Mod D (Modifiye EKF)", "#9467BD", "--", "^"),
            ("mode_c", "Mod C (Rollback/Replay)", "#2CA02C", "-", "D"),
            ("mode_a", "Mod A (İdeal 0ms)", "#1F77B4", ":", "x"),
        ]
        panels = [
            (axes[0, 0], "ss_pos_rmse", "3B Konum RMSE (m)", "1. Gecikme Artışına Göre 3B Konum Hatası"),
            (axes[0, 1], "ss_ospa", "OSPA Skoru (m)", "2. Gecikme Artışına Göre OSPA Skoru"),
            (axes[1, 0], "ss_nees", "Ortalama NEES (İdeal ~6)", "3. Filtre Tutarlılığı (NEES)"),
            (axes[1, 1], "idf1_score", "IDF1 Skoru", "4. İz Kimlik Koruma Başarısı (IDF1)"),
        ]
        for ax, mkey, ylabel, title in panels:
            ax.set_facecolor("#FFFFFF")
            for mk, name, col, ls, marker in styles:
                ax.plot(lat_list, curves[mk][mkey], color=col, linestyle=ls, marker=marker, linewidth=2.0, label=name)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Kamera İşleme Gecikmesi (ms)")
            ax.set_ylabel(ylabel)
            ax.grid(True, ls=":", alpha=0.6)
            ax.legend(fontsize=8.0)

        fig.suptitle(f"Gecikme Stres Testi (Latency Sweep) — {label}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_fig_path) or ".", exist_ok=True)
        plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return {
        "dataset_label": label,
        "latencies_ms": lat_list,
        "curves": curves,
        "fig_path": save_fig_path,
        "csv_path": save_csv_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Real-Dataset Benchmark, Monte Carlo & Latency Sweep")
    parser.add_argument("--dataset", default="ntu_viral_eee_01", help="Dataset ID, CSV path, or CV/CT/EVASIVE")
    parser.add_argument("--mode", choices=["benchmark", "montecarlo", "sweep", "all"], default="all")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--mc-runs", type=int, default=20)
    args = parser.parse_args()

    if args.mode in ("benchmark", "all"):
        res = run_dataset_benchmark(args.dataset, duration=args.duration, save_fig_path="results/real_dataset_benchmark.png")
        print(f"[BENCHMARK] {res['dataset_label']} | Mod B={res['mode_b']['ss_pos_rmse']:.3f}m, "
              f"Mod C={res['mode_c']['ss_pos_rmse']:.3f}m (+%{res['pos_improvement_vs_naive']:.1f}), "
              f"Mod D={res['mode_d']['ss_pos_rmse']:.3f}m, Mod E={res['mode_e']['ss_pos_rmse']:.3f}m")

    if args.mode in ("montecarlo", "all"):
        mc = run_monte_carlo(args.dataset, num_runs=args.mc_runs, duration=args.duration)
        s = mc["stats"]
        print(f"[MONTE CARLO N={mc['num_runs']}] Mod B={s['mode_b']['ss_pos_rmse'][0]:.3f}+-{s['mode_b']['ss_pos_rmse'][1]:.3f}m | "
              f"Mod C={s['mode_c']['ss_pos_rmse'][0]:.3f}+-{s['mode_c']['ss_pos_rmse'][1]:.3f}m | "
              f"Mod D={s['mode_d']['ss_pos_rmse'][0]:.3f}+-{s['mode_d']['ss_pos_rmse'][1]:.3f}m")

    if args.mode in ("sweep", "all"):
        sw = run_latency_sweep(args.dataset, duration=args.duration)
        print(f"[LATENCY SWEEP] 20ms->250ms Mod B RMSE: {sw['curves']['mode_b']['ss_pos_rmse'][0]:.2f}m -> {sw['curves']['mode_b']['ss_pos_rmse'][-1]:.2f}m | "
              f"Mod C RMSE: {sw['curves']['mode_c']['ss_pos_rmse'][0]:.2f}m -> {sw['curves']['mode_c']['ss_pos_rmse'][-1]:.2f}m")


if __name__ == "__main__":
    main()
