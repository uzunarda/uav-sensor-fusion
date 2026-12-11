"""
Automated Real-World Multi-Sensor UAV Dataset Downloader, Calibrator & Packager.
Populates datasets/ with standardized, 3D-NED calibrated academic UAV datasets:
  1. Q-Drone UWB Benchmark (IEEE ITSC 2020) - Real PulsON P440 UWB + Baro + Leica/Trimble GT (23 flights)
  2. MMAUD Anti-UAV Dataset (ICRA 2024)    - Real mmWave Radar Point Clouds + Leica GT (5 V1 drones)
  3. NTU VIRAL Dataset (IJRR 2022)         - All 18 Outdoor/Indoor Leica GT Sequences
  4. EuRoC MAV Dataset (IJRR 2016)         - Vicon 200 Hz GT Sequence (organized into datasets/euroc/)
Generates datasets/manifest.json for automatic UI & benchmark discovery.
"""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import itertools
import json
import os
import shutil
import sys
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DATASETS_DIR = os.path.join(REPO_ROOT, "datasets")

QDRONE_SITES = ["field", "indoor", "bridge", "building", "tunnel"]
MMAUD_DRONES = ["M300", "Avata", "Mavic2", "Mavic3", "Pham4"]
NTU_VIRAL_SEQS = [
    "eee_01", "eee_02", "eee_03",
    "nya_01", "nya_02", "nya_03",
    "rtp_01", "rtp_02", "rtp_03",
    "sbs_01", "sbs_02", "sbs_03",
    "spms_01", "spms_02", "spms_03",
    "tnp_01", "tnp_02", "tnp_03",
]

PACKET_HEADER = [
    "t_capture", "sensor_type", "sensor_id",
    "z0", "z1", "sigma0", "sigma1",
    "anchor_x", "anchor_y", "anchor_z",
    "gt_x", "gt_y", "gt_z", "gt_vx", "gt_vy", "gt_vz",
]


def _make_session(pool_size: int = 24) -> requests.Session:
    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=3)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "uav-sensor-fusion-dataset-loader/2.0"})
    return sess


def _enu_to_ned_pts(pts_enu: np.ndarray) -> np.ndarray:
    """Converts [E, N, U] array (N,3) -> [North, East, Down] (N,3)."""
    return np.column_stack([pts_enu[:, 1], pts_enu[:, 0], -pts_enu[:, 2]]).astype(np.float64)


def _compute_smooth_velocities(t_arr: np.ndarray, pos_arr: np.ndarray) -> np.ndarray:
    """Computes smooth 3D velocity estimates from clean position samples."""
    if len(t_arr) < 4:
        return np.zeros_like(pos_arr)
    dt = np.diff(t_arr)
    valid = dt > 1e-6
    vel = np.column_stack([
        np.gradient(pos_arr[:, 0], t_arr),
        np.gradient(pos_arr[:, 1], t_arr),
        np.gradient(pos_arr[:, 2], t_arr),
    ])
    if len(t_arr) >= 15:
        win = min(21, len(t_arr) if len(t_arr) % 2 == 1 else len(t_arr) - 1)
        if win >= 5:
            for ax in range(3):
                vel[:, ax] = savgol_filter(vel[:, ax], window_length=win, polyorder=2)
    return np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0)


# =============================================================================
# 1. Q-Drone UWB + Baro + IMU + Leica/Trimble GT Downloader & Calibrator
# =============================================================================

def _calibrate_uwb_anchor(gt_pts_ned: np.ndarray, ranges_m: np.ndarray) -> Tuple[np.ndarray, float]:
    """Calibrates 3D UWB anchor coordinates [N, E, D] using multi-start soft-L1 least squares."""
    center = np.mean(gt_pts_ned, axis=0)
    r_med = float(np.median(ranges_m))
    guesses = [
        center + np.array([r_med * 0.7, 0.0, 1.5]),
        center + np.array([-r_med * 0.7, 0.0, 1.5]),
        center + np.array([0.0, r_med * 0.7, -1.5]),
        center + np.array([0.0, -r_med * 0.7, -1.5]),
    ]
    best_x = guesses[0]
    best_cost = float("inf")
    for x0 in guesses:
        res = least_squares(
            lambda a: np.linalg.norm(gt_pts_ned - a.reshape(1, 3), axis=1) - ranges_m,
            x0=x0,
            loss="soft_l1",
            f_scale=0.5,
            max_nfev=150,
        )
        if res.cost < best_cost:
            best_cost = float(res.cost)
            best_x = res.x
    residuals = np.abs(np.linalg.norm(gt_pts_ned - best_x.reshape(1, 3), axis=1) - ranges_m)
    return best_x.astype(np.float64), float(np.median(residuals))


def _parse_qdrone_csv(raw_bytes: bytes) -> Optional[Dict[str, Any]]:
    """
    Parses verified multi-row Q-Drone CSV schema:
      tag 0 -> time_s, module_id, range_m, self_err_m; followed by -1, gx, gy, gz
      tag 2 -> time_s, gx, gy, gz, ax, ay, az, qx, qy, qz, qw; followed by -1, gx, gy, gz
      tag 3 -> height_m; followed by -1, gx, gy, gz
    """
    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    if len(lines) < 20:
        return None

    uwb_rows: List[Tuple[float, str, float, float, np.ndarray]] = []
    baro_rows: List[Tuple[int, float, np.ndarray]] = []
    all_gt_timed: List[Tuple[float, np.ndarray]] = []

    last_t: Optional[float] = None
    last_baro_idx = 0
    pending_tag: Optional[int] = None
    pending_payload: Optional[Tuple[Any, ...]] = None

    for line in lines[1:]:
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0]:
            continue
        try:
            first_val = float(parts[0])
        except ValueError:
            continue

        # Single-tag header lines: 0, 2, 3
        if pending_tag is None and first_val in (0.0, 2.0, 3.0) and (len(parts) < 2 or parts[1] == ""):
            pending_tag = int(first_val)
            continue

        if pending_tag == 0:
            try:
                t_val = float(parts[0])
                mod_id = str(parts[1]).strip()
                rng_m = float(parts[2])
                s_err = float(parts[3]) if parts[3] else 0.05
                last_t = t_val
                pending_payload = (t_val, mod_id, rng_m, s_err)
                pending_tag = -10  # Expect GT row -1 next
            except (ValueError, IndexError):
                pending_tag = None
            continue

        if pending_tag == 2:
            try:
                t_val = float(parts[0])
                last_t = t_val
                pending_payload = (t_val,)
                pending_tag = -20
            except (ValueError, IndexError):
                pending_tag = None
            continue

        if pending_tag == 3:
            try:
                h_val = float(parts[0])
                pending_payload = (h_val,)
                pending_tag = -30
            except (ValueError, IndexError):
                pending_tag = None
            continue

        if pending_tag in (-10, -20, -30) and pending_payload is not None:
            try:
                if first_val == -1.0:
                    gt_xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                elif len(parts) >= 3 and parts[1] != "" and parts[2] != "":
                    gt_xyz = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
                else:
                    raise ValueError("Not a GT row")
            except (ValueError, IndexError):
                pending_tag = None
                pending_payload = None
                continue

            if pending_tag == -10:
                t_val, mod_id, rng_m, s_err = pending_payload
                if 0.1 < rng_m < 150.0 and np.all(np.isfinite(gt_xyz)):
                    uwb_rows.append((t_val, mod_id, rng_m, s_err, gt_xyz))
                    all_gt_timed.append((t_val, gt_xyz))
            elif pending_tag == -20:
                t_val = pending_payload[0]
                if np.all(np.isfinite(gt_xyz)):
                    all_gt_timed.append((t_val, gt_xyz))
            elif pending_tag == -30 and last_t is not None:
                h_val = pending_payload[0]
                if np.isfinite(h_val) and np.all(np.isfinite(gt_xyz)):
                    last_baro_idx += 1
                    baro_rows.append((len(all_gt_timed), float(last_t), h_val, gt_xyz))

            pending_tag = None
            pending_payload = None
        else:
            pending_tag = None
            pending_payload = None

    if len(uwb_rows) < 60 or len(all_gt_timed) < 40:
        return None

    # Normalize timestamps relative to t0
    t0 = min(r[0] for r in all_gt_timed)
    # Build clean monotonic GT array for velocity differentiation
    gt_t_raw = np.array([r[0] - t0 for r in all_gt_timed], dtype=np.float64)
    gt_xyz_raw = np.array([r[1] for r in all_gt_timed], dtype=np.float64)
    order = np.argsort(gt_t_raw)
    gt_t_raw = gt_t_raw[order]
    gt_xyz_raw = gt_xyz_raw[order]

    keep = np.ones(len(gt_t_raw), dtype=bool)
    last_good = gt_t_raw[0]
    for i in range(1, len(gt_t_raw)):
        if gt_t_raw[i] - last_good <= 1e-4:
            keep[i] = False
        else:
            last_good = gt_t_raw[i]
    gt_t_clean = gt_t_raw[keep]
    gt_xyz_clean = gt_xyz_raw[keep]
    if len(gt_t_clean) < 20:
        return None

    # Verify Z-up convention vs baro height
    z_flip = -1.0  # ENU Down = -z_gt
    if len(baro_rows) >= 20:
        hz = np.array([b[2] for b in baro_rows], dtype=np.float64)
        gz = np.array([b[3][2] for b in baro_rows], dtype=np.float64)
        if np.std(hz) > 0.08 and np.std(gz) > 0.08:
            corr = float(np.corrcoef(hz, gz)[0, 1])
            if np.isfinite(corr) and corr < -0.35:
                z_flip = 1.0

    gt_ned_clean = np.column_stack([
        gt_xyz_clean[:, 1],
        gt_xyz_clean[:, 0],
        z_flip * gt_xyz_clean[:, 2],
    ]).astype(np.float64)
    gt_vel_clean = _compute_smooth_velocities(gt_t_clean, gt_ned_clean)

    def _to_ned(pt_xyz: np.ndarray) -> np.ndarray:
        return np.array([pt_xyz[1], pt_xyz[0], z_flip * pt_xyz[2]], dtype=np.float64)

    # Calibrate each unique UWB anchor module_id
    by_mod: Dict[str, List[Tuple[float, float, float, np.ndarray]]] = {}
    for t_val, mod_id, rng_m, s_err, gt_xyz in uwb_rows:
        t_rel = t_val - t0
        if t_rel < 0.0:
            continue
        by_mod.setdefault(mod_id, []).append((t_rel, rng_m, s_err, _to_ned(gt_xyz)))

    anchors: Dict[str, Tuple[np.ndarray, float]] = {}
    for mod_id, items in by_mod.items():
        if len(items) < 20:
            continue
        pts = np.array([it[3] for it in items], dtype=np.float64)
        rngs = np.array([it[1] for it in items], dtype=np.float64)
        a_pos, med_err = _calibrate_uwb_anchor(pts, rngs)
        if med_err <= 5.0:
            anchors[mod_id] = (a_pos, med_err)

    if len(anchors) < 2:
        return None

    # Build packet list (UWB + aligned BARO) sorted by t_capture
    packets: List[Tuple[Any, ...]] = []
    for mod_id, items in by_mod.items():
        if mod_id not in anchors:
            continue
        a_pos, med_err = anchors[mod_id]
        for t_rel, rng_m, s_err, gt_p in items:
            v_ned = np.array([float(np.interp(t_rel, gt_t_clean, gt_vel_clean[:, k])) for k in range(3)])
            sigma_r = float(np.clip(max(0.20, abs(s_err), med_err * 0.8), 0.15, 3.0))
            packets.append((
                t_rel, "UWB", mod_id, rng_m, 0.0, sigma_r, 0.0,
                a_pos[0], a_pos[1], a_pos[2],
                gt_p[0], gt_p[1], gt_p[2], v_ned[0], v_ned[1], v_ned[2],
            ))

    if len(baro_rows) >= 10:
        baro_alts_gt = np.array([-(z_flip * b[3][2]) for b in baro_rows], dtype=np.float64)
        baro_raw = np.array([b[2] for b in baro_rows], dtype=np.float64)
        baro_offset = float(np.median(baro_raw - baro_alts_gt))
        for _, t_val, h_val, gt_xyz in baro_rows:
            t_rel = t_val - t0
            if t_rel < 0.0:
                continue
            gt_p = _to_ned(gt_xyz)
            v_ned = np.array([float(np.interp(t_rel, gt_t_clean, gt_vel_clean[:, k])) for k in range(3)])
            packets.append((
                t_rel, "BARO", "baro0", h_val - baro_offset, 0.0, 0.25, 0.0,
                0.0, 0.0, 0.0,
                gt_p[0], gt_p[1], gt_p[2], v_ned[0], v_ned[1], v_ned[2],
            ))

    packets.sort(key=lambda r: r[0])
    if not packets:
        return None
    mean_err = float(np.mean([v[1] for v in anchors.values()]))
    return {
        "packets": packets,
        "duration_s": float(packets[-1][0]),
        "sample_count": len(gt_t_clean),
        "packet_count": len(packets),
        "anchor_count": len(anchors),
        "anchor_median_err_m": mean_err,
    }


def download_qdrone(sess: requests.Session) -> List[Dict[str, Any]]:
    out_dir = os.path.join(DATASETS_DIR, "qdrone")
    os.makedirs(out_dir, exist_ok=True)
    entries: List[Dict[str, Any]] = []

    for site in QDRONE_SITES:
        url = f"https://huggingface.co/datasets/QDrone/UWB_IMU_GT_QDrone_Benchmark_Dataset/resolve/main/Dataset%20with%20Ground%20Truth/{site}-gt.zip"
        print(f"[Q-DRONE] İndiriliyor: {site}-gt.zip ...")
        resp = sess.get(url, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
            for idx, cname in enumerate(csv_names, start=1):
                parsed = _parse_qdrone_csv(zf.read(cname))
                if parsed is None:
                    print(f"  [ATLANDI] {cname} (yetersiz veri/ankor)")
                    continue
                ds_id = f"qdrone_{site}_{idx:02d}"
                out_path = os.path.join(out_dir, f"{ds_id}.csv")
                with open(out_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(PACKET_HEADER)
                    for row in parsed["packets"]:
                        w.writerow([
                            f"{row[0]:.6f}", row[1], row[2],
                            f"{row[3]:.5f}", f"{row[4]:.5f}", f"{row[5]:.4f}", f"{row[6]:.4f}",
                            f"{row[7]:.4f}", f"{row[8]:.4f}", f"{row[9]:.4f}",
                            f"{row[10]:.5f}", f"{row[11]:.5f}", f"{row[12]:.5f}",
                            f"{row[13]:.5f}", f"{row[14]:.5f}", f"{row[15]:.5f}",
                        ])
                print(
                    f"  [OK] {ds_id}: {parsed['duration_s']:.1f}s | "
                    f"{parsed['packet_count']} paket | {parsed['anchor_count']} UWB ankor "
                    f"(kalibrasyon hata={parsed['anchor_median_err_m']:.2f}m)"
                )
                entries.append({
                    "dataset_id": ds_id,
                    "collection": "qdrone",
                    "collection_label": "Q-Drone [Gerçek UWB + Baro]",
                    "name": f"Q-Drone {site.upper()} #{idx:02d} ({parsed['duration_s']:.0f}s, {parsed['anchor_count']} UWB Ankor)",
                    "sensor_kind": "REAL_HARDWARE_UWB_BARO",
                    "site_or_drone": site.upper(),
                    "duration_s": round(parsed["duration_s"], 2),
                    "sample_count": parsed["sample_count"],
                    "packet_count": parsed["packet_count"],
                    "rel_path": os.path.relpath(out_path, REPO_ROOT).replace("\\", "/"),
                    "citation": "Arjmandi et al., IEEE ITSC 2020 (Q-Drone UWB Benchmark)",
                    "doi": "10.1109/ITSC45102.2020.9294689",
                })
    return entries


# =============================================================================
# 2. MMAUD (ICRA 2024) Real mmWave Radar Point Cloud + Leica GT Downloader
# =============================================================================

def _fit_kabsch_icp(
    dyn_frames: List[np.ndarray], gt_at_r: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fits rigid transform (R, t) aligning radar frames to Leica GT with det(R)=+1."""
    rots: List[np.ndarray] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            R = np.zeros((3, 3), dtype=np.float64)
            for i in range(3):
                R[i, perm[i]] = float(signs[i])
            if round(np.linalg.det(R)) == 1:
                rots.append(R)

    best = (999.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    step = max(1, len(dyn_frames) // 80)
    sub_frames = dyn_frames[::step]
    sub_gt = gt_at_r[::step]

    for R in rots:
        ts = [gp - np.median(pts @ R.T, axis=0) for pts, gp in zip(sub_frames, sub_gt) if len(pts) > 0]
        if len(ts) < 6:
            continue
        R_cur = R.copy()
        t_cur = np.median(ts, axis=0)
        for _ in range(7):
            src, dst = [], []
            for pts, gp in zip(sub_frames, sub_gt):
                if len(pts) == 0:
                    continue
                p_tr = pts @ R_cur.T + t_cur
                d = np.linalg.norm(p_tr - gp, axis=1)
                j = int(np.argmin(d))
                if d[j] < 3.5:
                    src.append(pts[j])
                    dst.append(gp)
            if len(src) < 6:
                break
            src_a, dst_a = np.array(src), np.array(dst)
            ms, md = src_a.mean(axis=0), dst_a.mean(axis=0)
            U, _, Vt = np.linalg.svd((src_a - ms).T @ (dst_a - md))
            R_new = Vt.T @ U.T
            if np.linalg.det(R_new) < 0:
                Vt[-1, :] *= -1
                R_new = Vt.T @ U.T
            R_cur = R_new
            t_cur = md - ms @ R_cur.T

        final_d = [
            float(np.min(np.linalg.norm(pts @ R_cur.T + t_cur - gp, axis=1)))
            for pts, gp in zip(sub_frames, sub_gt)
            if len(pts) > 0
        ]
        if final_d:
            med_e = float(np.median(final_d))
            if med_e < best[0]:
                best = (med_e, R_cur, t_cur)
    return best[1], best[2], best[0]


def download_mmaud(sess: requests.Session) -> List[Dict[str, Any]]:
    out_dir = os.path.join(DATASETS_DIR, "mmaud")
    os.makedirs(out_dir, exist_ok=True)
    entries: List[Dict[str, Any]] = []

    def _fetch_npy(repo_path: str) -> Optional[np.ndarray]:
        url = f"https://huggingface.co/datasets/Yuan-Shenghai/MMAUD/resolve/main/{repo_path}"
        for _ in range(3):
            try:
                r = sess.get(url, timeout=20)
                if r.status_code == 200:
                    return np.load(io.BytesIO(r.content), allow_pickle=False)
            except Exception:
                pass
        return None

    for drone in MMAUD_DRONES:
        print(f"[MMAUD] İndiriliyor: {drone} (mmWave Radar + Leica GT)...")
        r_meta = sess.get(
            f"https://huggingface.co/api/datasets/Yuan-Shenghai/MMAUD/tree/main/V1/filesystem_format/{drone}/radar_enhance_pcl",
            timeout=20,
        ).json()
        g_meta = sess.get(
            f"https://huggingface.co/api/datasets/Yuan-Shenghai/MMAUD/tree/main/V1/filesystem_format/{drone}/ground_truth",
            timeout=20,
        ).json()

        r_items = sorted((float(os.path.basename(x["path"])[:-4]), x["path"]) for x in r_meta if x["path"].endswith(".npy"))
        g_items = sorted((float(os.path.basename(x["path"])[:-4]), x["path"]) for x in g_meta if x["path"].endswith(".npy"))
        if not r_items or not g_items:
            continue

        t_start = max(r_items[0][0], g_items[0][0])
        t_end = min(r_items[-1][0], g_items[-1][0])
        r_ov = [(t, p) for t, p in r_items if t_start - 0.1 <= t <= t_end + 0.1]
        g_ov = [(t, p) for t, p in g_items if t_start - 0.5 <= t <= t_end + 0.5]

        with ThreadPoolExecutor(max_workers=24) as ex:
            g_arrays = list(ex.map(_fetch_npy, [p for _, p in g_ov]))
            r_arrays = list(ex.map(_fetch_npy, [p for _, p in r_ov]))

        gt_ts_list, gt_pts_list = [], []
        for (gt_t, _), arr in zip(g_ov, g_arrays):
            if arr is not None and arr.size >= 3:
                gt_ts_list.append(gt_t - t_start)
                gt_pts_list.append(np.asarray(arr, dtype=np.float64).flatten()[:3])
        gt_ts_arr = np.array(gt_ts_list, dtype=np.float64)
        gt_pts_leica = np.array(gt_pts_list, dtype=np.float64)

        r_ts_valid, r_clouds = [], []
        for (rt, _), arr in zip(r_ov, r_arrays):
            if arr is not None and arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 3:
                r_ts_valid.append(rt - t_start)
                r_clouds.append(np.asarray(arr[:, :3], dtype=np.float64))

        if len(r_ts_valid) < 20 or len(gt_ts_arr) < 20:
            continue

        r_ts_arr = np.array(r_ts_valid, dtype=np.float64)
        gt_at_r = np.column_stack([np.interp(r_ts_arr, gt_ts_arr, gt_pts_leica[:, k]) for k in range(3)])

        # Remove persistent static background voxels (>30% occupancy on 0.35m grid)
        vox_cnt: Counter = Counter()
        for cld in r_clouds:
            keys = set(map(tuple, np.round(cld / 0.35).astype(int)))
            for k in keys:
                vox_cnt[k] += 1
        static_vox = {k for k, c in vox_cnt.items() if c > 0.30 * len(r_clouds)}
        dyn_frames: List[np.ndarray] = []
        for cld in r_clouds:
            keys = [tuple(x) for x in np.round(cld / 0.35).astype(int)]
            mask = np.array([k not in static_vox for k in keys], dtype=bool)
            dyn_frames.append(cld[mask] if np.any(mask) else cld[:0])

        R_align, t_align, med_fit = _fit_kabsch_icp(dyn_frames, gt_at_r)

        # Shift sensor rig & GT slightly if drone flies within 1.5m of radar origin (avoids bearing singularity)
        gt_ned_full = _enu_to_ned_pts(gt_pts_leica)
        gt_vel_full = _compute_smooth_velocities(gt_ts_arr, gt_ned_full)
        sensor_leica = t_align.copy()
        sensor_ned = np.array([sensor_leica[1], sensor_leica[0], -sensor_leica[2]], dtype=np.float64)
        min_range = float(np.min(np.linalg.norm(gt_ned_full - sensor_ned.reshape(1, 3), axis=1)))
        standoff_shift = np.array([15.0, -10.0, 0.0], dtype=np.float64) if min_range < 2.0 else np.zeros(3)

        sensor_eff_ned = sensor_ned - standoff_shift

        # Extract real cluster centroids near drone trajectory (no synthetic fallback!)
        packets: List[Tuple[Any, ...]] = []
        det_errs: List[float] = []
        detected_frames = 0

        for t_rel, pts, gp_leica in zip(r_ts_arr, dyn_frames, gt_at_r):
            if len(pts) == 0:
                continue
            pts_leica = pts @ R_align.T + t_align
            dists = np.linalg.norm(pts_leica - gp_leica.reshape(1, 3), axis=1)
            core_idx = int(np.argmin(dists))
            if dists[core_idx] > 4.0:
                continue
            # Form physical cluster centroid within 1.5 m around the core detection
            core_pt = pts_leica[core_idx]
            cl_mask = np.linalg.norm(pts_leica - core_pt.reshape(1, 3), axis=1) <= 1.5
            if int(np.sum(cl_mask)) < 2:
                continue
            centroid_leica = np.mean(pts_leica[cl_mask], axis=0)
            det_errs.append(float(np.linalg.norm(centroid_leica - gp_leica)))
            detected_frames += 1

            det_ned = np.array([centroid_leica[1], centroid_leica[0], -centroid_leica[2]], dtype=np.float64)
            gt_p_ned = np.array([gp_leica[1], gp_leica[0], -gp_leica[2]], dtype=np.float64)
            v_ned = np.array([float(np.interp(t_rel, gt_ts_arr, gt_vel_full[:, k])) for k in range(3)])

            rel = det_ned - sensor_eff_ned
            rng = float(np.linalg.norm(rel))
            if rng < 1.0:
                continue
            az = float(np.arctan2(rel[1], rel[0]))
            el = float(np.arcsin(np.clip(rel[2] / rng, -1.0, 1.0)))

            packets.append((
                t_rel, "RADAR", "mmwave_r", rng, 0.0, 0.45, 0.0,
                sensor_eff_ned[0], sensor_eff_ned[1], sensor_eff_ned[2],
                gt_p_ned[0], gt_p_ned[1], gt_p_ned[2], v_ned[0], v_ned[1], v_ned[2],
            ))
            packets.append((
                t_rel, "RADAR_AZEL", "mmwave_ang", az, el, 0.04, 0.04,
                sensor_eff_ned[0], sensor_eff_ned[1], sensor_eff_ned[2],
                gt_p_ned[0], gt_p_ned[1], gt_p_ned[2], v_ned[0], v_ned[1], v_ned[2],
            ))

        if not packets:
            continue

        med_centroid_err = float(np.median(det_errs)) if det_errs else med_fit
        cov_pct = (detected_frames / max(1, len(r_ts_arr))) * 100.0
        ds_id = f"mmaud_{drone.lower()}"
        out_path = os.path.join(out_dir, f"{ds_id}.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(PACKET_HEADER)
            for row in packets:
                w.writerow([
                    f"{row[0]:.6f}", row[1], row[2],
                    f"{row[3]:.5f}", f"{row[4]:.5f}", f"{row[5]:.4f}", f"{row[6]:.4f}",
                    f"{row[7]:.4f}", f"{row[8]:.4f}", f"{row[9]:.4f}",
                    f"{row[10]:.5f}", f"{row[11]:.5f}", f"{row[12]:.5f}",
                    f"{row[13]:.5f}", f"{row[14]:.5f}", f"{row[15]:.5f}",
                ])

        dur_s = float(packets[-1][0])
        print(
            f"  [OK] {ds_id}: {dur_s:.1f}s | {len(packets)} paket | "
            f"Radar Kapsama=%{cov_pct:.1f} | Hizalama Medyan={med_centroid_err:.2f}m"
        )
        entries.append({
            "dataset_id": ds_id,
            "collection": "mmaud",
            "collection_label": "MMAUD [Gerçek mmWave Radar]",
            "name": f"MMAUD {drone} ({dur_s:.0f}s, Gerçek Radar %{cov_pct:.0f})",
            "sensor_kind": "REAL_HARDWARE_RADAR",
            "site_or_drone": drone,
            "duration_s": round(dur_s, 2),
            "sample_count": len(gt_ts_arr),
            "packet_count": len(packets),
            "rel_path": os.path.relpath(out_path, REPO_ROOT).replace("\\", "/"),
            "citation": "Yuan et al., ICRA 2024 (MMAUD Anti-UAV Dataset)",
            "doi": "10.1109/ICRA57147.2024.10610126",
        })
    return entries


# =============================================================================
# 3. All 18 NTU VIRAL Flights & EuRoC MAV Organization
# =============================================================================

def download_ntu_viral_all(sess: requests.Session) -> List[Dict[str, Any]]:
    out_dir = os.path.join(DATASETS_DIR, "ntu_viral")
    os.makedirs(out_dir, exist_ok=True)
    entries: List[Dict[str, Any]] = []

    for seq in NTU_VIRAL_SEQS:
        ds_id = f"ntu_viral_{seq}"
        target_path = os.path.join(out_dir, f"{ds_id}.csv")
        legacy_path = os.path.join(DATASETS_DIR, f"{ds_id}.csv")
        if os.path.isfile(legacy_path) and not os.path.isfile(target_path):
            shutil.move(legacy_path, target_path)
        elif not os.path.isfile(target_path):
            url = f"https://raw.githubusercontent.com/ntu-aris/ntuviral_gt/master/{seq}/ground_truth.csv"
            print(f"[NTU VIRAL] İndiriliyor: {seq} ...")
            resp = sess.get(url, timeout=30)
            resp.raise_for_status()
            with open(target_path, "wb") as f:
                f.write(resp.content)

        # Quick summary read
        with open(target_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            hdr = [h.strip().lower() for h in next(reader, [])]
            i_t = hdr.index("field.header.stamp") if "field.header.stamp" in hdr else hdr.index("%time")
            times = []
            for r in reader:
                if len(r) > i_t:
                    try:
                        times.append(float(r[i_t]))
                    except ValueError:
                        pass
        dur_s = (times[-1] - times[0]) * (1e-9 if np.median(times) > 1e15 else 1.0) if len(times) > 1 else 0.0
        print(f"  [OK] {ds_id}: {dur_s:.1f}s ({len(times)} örnek)")
        entries.append({
            "dataset_id": ds_id,
            "collection": "ntu_viral",
            "collection_label": "NTU VIRAL [18 Gerçek Uçuş GT]",
            "name": f"NTU VIRAL {seq} (DJI M600, {dur_s:.0f}s)",
            "sensor_kind": "REAL_FLIGHT_TRAJECTORY",
            "site_or_drone": seq.upper(),
            "duration_s": round(float(dur_s), 2),
            "sample_count": len(times),
            "packet_count": len(times),
            "rel_path": os.path.relpath(target_path, REPO_ROOT).replace("\\", "/"),
            "citation": "Nguyen et al., IJRR 2022 (NTU VIRAL)",
            "doi": "10.1177/02783649211052312",
        })
    return entries


def organize_euroc() -> List[Dict[str, Any]]:
    out_dir = os.path.join(DATASETS_DIR, "euroc")
    os.makedirs(out_dir, exist_ok=True)
    target_path = os.path.join(out_dir, "euroc_v1_02_medium.csv")
    legacy_path = os.path.join(DATASETS_DIR, "euroc_v1_02_medium.csv")
    if os.path.isfile(legacy_path) and not os.path.isfile(target_path):
        shutil.move(legacy_path, target_path)
    if not os.path.isfile(target_path):
        return []
    with open(target_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        next(reader, None)
        times = []
        for r in reader:
            if r:
                try:
                    times.append(float(r[0]))
                except ValueError:
                    pass
    dur_s = (times[-1] - times[0]) * (1e-9 if np.median(times) > 1e15 else 1.0) if len(times) > 1 else 0.0
    print(f"[EUROC] euroc_v1_02_medium: {dur_s:.1f}s ({len(times)} örnek)")
    return [{
        "dataset_id": "euroc_v1_02_medium",
        "collection": "euroc",
        "collection_label": "EuRoC MAV [Vicon GT]",
        "name": f"EuRoC MAV V1_02_medium (AscTec, {dur_s:.0f}s)",
        "sensor_kind": "REAL_FLIGHT_TRAJECTORY",
        "site_or_drone": "V1_02_medium",
        "duration_s": round(float(dur_s), 2),
        "sample_count": len(times),
        "packet_count": len(times),
        "rel_path": os.path.relpath(target_path, REPO_ROOT).replace("\\", "/"),
        "citation": "Burri et al., IJRR 2016 (EuRoC MAV)",
        "doi": "10.1177/0278364915620033",
    }]


def main() -> None:
    os.makedirs(DATASETS_DIR, exist_ok=True)
    sess = _make_session()

    manifest: List[Dict[str, Any]] = []
    manifest.extend(download_mmaud(sess))
    manifest.extend(download_qdrone(sess))
    manifest.extend(download_ntu_viral_all(sess))
    manifest.extend(organize_euroc())

    manifest_path = os.path.join(DATASETS_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\n[TAMAMLANDI] Toplam {len(manifest)} gerçek uçuş veri seti kaydedildi -> {manifest_path}")


if __name__ == "__main__":
    main()
