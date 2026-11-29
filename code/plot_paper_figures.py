"""Generate publication-grade academic journal figures directly from measured data."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import torch

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from anchor_probe import DEPTH_OFFSETS, photometric_profile, retained_indices, score_margin
from run_controlled_baseline import make_view
from run_frozen_dtu import load_views, measure_pair


# --- Academic Journal Typography & Color Palette ---
mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

COLORS = {
    "original": "#6E7781",    # Neutral slate
    "confidence": "#235789",  # Deep academic blue
    "angle": "#D17A22",       # Warm ochre/amber
    "margin": "#B8332A",      # Vermilion crimson
    "shared": "#8D99AE",      # Muted blue-gray
    "covered": "#1D6F8A",     # Deep teal-blue
    "missing": "#D98276",     # Muted coral for excluded >=20mm scan
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_mesh_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast binary little-endian PLY reader for Open3D triangle meshes."""
    with path.open("rb") as fp:
        n_verts = n_faces = 0
        vert_props = []
        section = None
        while True:
            line = fp.readline().decode("ascii").strip()
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element":
                section = parts[1]
                if section == "vertex":
                    n_verts = int(parts[2])
                elif section == "face":
                    n_faces = int(parts[2])
            elif parts[0] == "property" and section == "vertex":
                dtype_map = {"float": "<f4", "double": "<f8", "uchar": "u1"}
                vert_props.append((parts[2], dtype_map[parts[1]]))
            elif parts[0] == "end_header":
                break
        v_data = np.fromfile(fp, dtype=np.dtype(vert_props), count=n_verts)
        verts = np.column_stack([v_data["x"], v_data["y"], v_data["z"]]).astype(np.float32)
        face_dt = np.dtype([("count", "u1"), ("idx", "<u4", (3,))])
        f_data = np.fromfile(fp, dtype=face_dt, count=n_faces)
        faces = f_data["idx"].astype(np.int32)
    return verts, faces


def read_stl_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast binary PLY reader for DTU structured-light scan point clouds."""
    with path.open("rb") as fp:
        n_verts = 0
        while True:
            line = fp.readline().decode("ascii").strip()
            parts = line.split()
            if parts and parts[0] == "element" and parts[1] == "vertex":
                n_verts = int(parts[2])
            elif line == "end_header":
                break
        dt = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        data = np.fromfile(fp, dtype=dt, count=n_verts)
    xyz = np.column_stack([data["x"], data["y"], data["z"]])
    normals = np.column_stack([data["nx"], data["ny"], data["nz"]])
    return xyz, normals


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    v_norm = np.zeros_like(verts)
    np.add.at(v_norm, faces[:, 0], fn)
    np.add.at(v_norm, faces[:, 1], fn)
    np.add.at(v_norm, faces[:, 2], fn)
    v_len = np.linalg.norm(v_norm, axis=1, keepdims=True)
    v_norm = v_norm / np.maximum(v_len, 1e-8)
    f_len = np.linalg.norm(fn, axis=1, keepdims=True)
    f_norm = fn / np.maximum(f_len, 1e-8)
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    return v_norm, centroids, f_norm


def render_point_splats(
    points_cam: np.ndarray,
    normals_cam: np.ndarray,
    k_mat: np.ndarray,
    width: int,
    height: int,
    colors_rgb: np.ndarray | None = None,
    splat_radius: int = 1,
    base_color: tuple[float, float, float] = (0.80, 0.84, 0.89),
) -> np.ndarray:
    """Anti-aliased z-buffer studio renderer in camera coordinates."""
    valid = np.isfinite(points_cam).all(axis=1) & (points_cam[:, 2] > 0.05)
    pts = points_cam[valid]
    nrm = normals_cam[valid].copy()
    cols = colors_rgb[valid] if colors_rgb is not None else None

    # Orient normals toward camera (-z in OpenCV camera frame)
    ray_dir = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-8)
    flip = (nrm * ray_dir).sum(axis=1) > 0
    nrm[flip] *= -1.0

    # Studio three-point directional shading in camera space
    key_dir = np.array([-0.32, -0.42, -0.85], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([0.48, 0.20, -0.85], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    diff_key = np.clip((nrm * key_dir).sum(axis=1), 0.0, 1.0)
    diff_fill = np.clip((nrm * fill_dir).sum(axis=1), 0.0, 1.0)
    shade = 0.26 + 0.56 * diff_key + 0.22 * diff_fill

    if cols is None:
        albedo = np.array(base_color, dtype=np.float32)[None, :]
        rgb = np.clip(albedo * shade[:, None], 0.0, 1.0)
    else:
        rgb = np.clip(cols * (0.42 + 0.62 * shade[:, None]), 0.0, 1.0)

    proj = (pts @ k_mat.T)[:, :2] / pts[:, 2:3]
    px = np.rint(proj[:, 0]).astype(np.int32)
    py = np.rint(proj[:, 1]).astype(np.int32)
    z = pts[:, 2]

    # Sort far-to-near so nearer splats overwrite farther ones cleanly
    order = np.argsort(z)[::-1]
    px, py, z, rgb = px[order], py[order], z[order], rgb[order]

    canvas = np.ones((height, width, 3), dtype=np.float32)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)

    offsets = [(dx, dy) for dy in range(-splat_radius, splat_radius + 1)
               for dx in range(-splat_radius, splat_radius + 1)
               if dx * dx + dy * dy <= splat_radius * splat_radius + 1]
    for dx, dy in offsets:
        x_i = px + dx
        y_i = py + dy
        in_b = (x_i >= 0) & (x_i < width) & (y_i >= 0) & (y_i < height)
        xi, yi, zi, ci = x_i[in_b], y_i[in_b], z[in_b], rgb[in_b]
        # Since sorted far-to-near, closer points come last; guard against slight splat overlap
        mask = zi <= zbuf[yi, xi] + 0.004
        xi, yi, zi, ci = xi[mask], yi[mask], zi[mask], ci[mask]
        zbuf[yi, xi] = np.minimum(zbuf[yi, xi], zi)
        canvas[yi, xi] = ci

    return canvas


def downsample_aa(image: np.ndarray, factor: int = 2) -> np.ndarray:
    h, w, c = image.shape
    h2, w2 = h // factor, w // factor
    return image[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor, c).mean(axis=(1, 3))


def save_dual_formats(fig: plt.Figure, stem: Path) -> None:
    """Save 600-DPI PNG with Times New Roman + SimSun fallback and PDF with SimSun Type-42 embedding."""
    out_png = stem.with_suffix(".png")
    out_pdf = stem.with_suffix(".pdf")
    fig.savefig(out_png, dpi=600)
    prev_family = mpl.rcParams["font.family"]
    try:
        mpl.rcParams["font.family"] = ["SimSun"]
        for text_obj in fig.findobj(mpl.text.Text):
            if "$" not in text_obj.get_text():
                text_obj.set_fontfamily(["SimSun"])
        fig.savefig(out_pdf)
    finally:
        mpl.rcParams["font.family"] = prev_family
    print(f"Saved {out_png.name} & {out_pdf.name}")


# ==============================================================================
# FIGURE 1: Controlled Baseline Cost Profiles & Selection Performance
# ==============================================================================
def make_figure_1(results_dir: Path, out_dir: Path, device: str) -> None:
    offsets_arr = np.array(DEPTH_OFFSETS, dtype=np.float64)
    sort_idx = np.argsort(offsets_arr)
    offsets_pct = offsets_arr[sort_idx] * 100.0

    # Compute real cost profiles via anchor_probe on controlled seed=11 (aperiodic)
    ref_0 = make_view(0.0, 0, 11, "aperiodic", device)
    inv_k = torch.linalg.inv(ref_0.intrinsic)
    valid_coords = torch.nonzero(ref_0.truth_mask)
    ys, xs = valid_coords[:, 0], valid_coords[:, 1]
    pixels = torch.stack([xs.float(), ys.float()], dim=-1)
    z_cand = ref_0.depth[ys, xs]
    n_cand = ref_0.normal[ys, xs]
    rel_err = (z_cand - 1.0).abs()

    def eval_baseline(b_val: float):
        src = make_view(b_val, 2, 11, "aperiodic", device)
        rot = src.rotation @ ref_0.rotation.T
        trans = src.translation - rot @ ref_0.translation
        costs, sup, _, _ = photometric_profile(
            ref_0.rgb, src.rgb, pixels, z_cand, n_cand, inv_k,
            src.intrinsic, rot, trans, plane_distance=ref_0.plane_distance[ys, xs],
        )
        conf = 1.0 - 0.5 * costs[:, 0]
        marg = score_margin(costs)
        return costs.cpu().numpy(), sup.cpu().numpy(), conf.cpu().numpy(), marg.cpu().numpy()

    c_00, s_00, conf_00, _ = eval_baseline(0.00)
    c_09, s_09, conf_09, m_09 = eval_baseline(0.09)
    c_20, s_20, conf_20, m_20 = eval_baseline(0.20)
    err_np = rel_err.cpu().numpy()
    z_np = z_cand.cpu().numpy()

    common_sup = s_00 & s_09 & s_20
    # Pick a real wrong anchor (z0 > 1.022, so true depth z=1.0 lies near delta ~ -2% to -3%)
    wrong_candidates = np.flatnonzero(common_sup & (z_np > 1.021) & (z_np < 1.026) & (conf_00 > 0.85))
    wrong_idx = int(wrong_candidates[len(wrong_candidates) // 2])
    # Pick a real accurate anchor (|z0 - 1.0| < 0.001) with clear unimodal profile
    good_candidates = np.flatnonzero(common_sup & (err_np < 0.0012) & (m_20 > 0.08) & (m_09 > 0.025))
    good_idx = int(good_candidates[len(good_candidates) // 2])

    prof_zero_wrong = c_00[wrong_idx][sort_idx]
    prof_wide_wrong = c_20[wrong_idx][sort_idx]
    prof_sub_good = c_09[good_idx][sort_idx]
    prof_wide_good = c_20[good_idx][sort_idx]

    # Load measured CSV statistics for panels (b) and (c)
    pools = read_csv_rows(results_dir / "controlled_baseline/candidate_pools.csv")
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    ctrl = summary["controlled"]
    baselines = [0.0, 0.03, 0.09, 0.20]
    b_keys = ["0.0", "0.03", "0.09", "0.2"]

    gate_means = [ctrl[k]["gate_pass_pct"] for k in b_keys]
    orig_wrong = [ctrl[k]["original_wrong_pct"] for k in b_keys]
    shifts_px = [ctrl[k]["median_pair_shift_px"] for k in b_keys]

    # Per-pair gate pass SD across the 36 directed pairs at each baseline
    gate_stds = []
    for b in baselines:
        sub = [100.0 * int(r["absolute_gate"]) / int(r["scored"]) for r in pools if math.isclose(float(r["baseline_m"]), b)]
        gate_stds.append(float(np.std(sub)))

    fig = plt.figure(figsize=(6.85, 2.48), dpi=600)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.0, 1.08], wspace=0.33)

    # --- Panel (a): Cost profiles ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0, color="#DDDDDD", lw=0.5, zorder=0)
    ax_a.axvline(0, color="#CCCCCC", lw=0.6, ls=":", zorder=1)
    err_pct_str = f"{err_np[wrong_idx]*100:.1f}%"
    ax_a.plot(offsets_pct, prof_zero_wrong, "--s", color=COLORS["original"], lw=1.2, ms=3.6, mfc="white", mew=1.0,
              label=f"零基线错锚 (B = 0, ε = {err_pct_str})")
    ax_a.plot(offsets_pct, prof_wide_wrong, "-.^", color=COLORS["angle"], lw=1.2, ms=3.8,
              label=f"宽基线错锚 (B = 0.20 m, ε = {err_pct_str})")
    ax_a.plot(offsets_pct, prof_sub_good, "-o", color=COLORS["confidence"], lw=1.25, ms=3.5,
              label="亚像素正锚 (B = 0.09 m)")
    ax_a.plot(offsets_pct, prof_wide_good, "-D", color=COLORS["margin"], lw=1.35, ms=3.5,
              label="宽基线正锚 (B = 0.20 m)")

    # Annotate cost margin m(p) on wide_good curve (pure math string -> stix)
    e0_val = float(prof_wide_good[3])
    non_zero_vals = np.delete(prof_wide_good, 3)
    min_pos = int(np.argmin(non_zero_vals))
    emin_val = float(non_zero_vals[min_pos])
    ax_a.hlines([e0_val, emin_val], xmin=0.0, xmax=1.55, colors=COLORS["margin"], linestyles=":", lw=0.75)
    arr = FancyArrowPatch((1.42, e0_val), (1.42, emin_val), arrowstyle="<->", mutation_scale=7,
                          lw=0.85, color=COLORS["margin"])
    ax_a.add_patch(arr)
    ax_a.text(1.62, 0.5 * (e0_val + emin_val), "$m(\\mathbf{p})$", color=COLORS["margin"],
              fontsize=7.8, va="center", ha="left")

    ax_a.set_xticks([-4, -2, 0, 2, 4])
    ax_a.set_xlim(-4.5, 4.5)
    y_top = max(prof_wide_good.max(), prof_wide_wrong.max(), prof_sub_good.max()) * 1.65
    ax_a.set_ylim(-0.03, y_top)
    ax_a.set_xlabel("视线深度扰动比例 δ / %")
    ax_a.set_ylabel("图像块匹配代价 E(δ)")
    ax_a.set_title("(a) 实测候选点的扰动代价曲线", pad=6)
    ax_a.grid(True, ls="--", lw=0.45, alpha=0.28)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#DCDCDC", fontsize=6.2, handlelength=1.75, borderpad=0.26, labelspacing=0.20)

    # --- Panel (b): Gate pass rate & original error ---
    ax_b = fig.add_subplot(gs[0, 1])
    x_pos = np.arange(len(baselines))
    gm = np.array(gate_means)
    gsd = np.array(gate_stds)
    ax_b.fill_between(x_pos, np.clip(gm - gsd, 0, 100), np.clip(gm + gsd, 0, 100),
                      color=COLORS["margin"], alpha=0.14, lw=0)
    ax_b.plot(x_pos, gm, "-D", color=COLORS["margin"], lw=1.4, ms=4.0,
              label="门槛通过率 (m > 0.02)")
    ax_b.plot(x_pos, orig_wrong, "--o", color=COLORS["original"], lw=1.25, ms=4.0, mfc="white", mew=1.1,
              label="原候选错锚率 (C0 > 0.6)")

    for xi, (gv, ov) in enumerate(zip(gm, orig_wrong)):
        if xi == 0:
            ax_b.annotate("0.00%", (xi, gv), xytext=(3, 5), textcoords="offset points",
                          fontsize=6.6, color=COLORS["margin"], fontweight="bold")
        elif xi in (2, 3):
            ax_b.annotate(f"{gv:.1f}%", (xi, gv), xytext=(-14 if xi == 3 else -8, 6 if xi == 2 else -12),
                          textcoords="offset points", fontsize=6.5, color=COLORS["margin"])
        if xi in (0, 3):
            ax_b.annotate(f"{ov:.1f}%", (xi, ov), xytext=(2 if xi == 0 else -14, 5),
                          textcoords="offset points", fontsize=6.5, color=COLORS["original"])

    ax_b.set_xticks(x_pos)
    ax_b.set_xlim(-0.32, 3.38)
    ax_b.set_xticklabels([f"{b:.2f}\n({s:.2f} px)" if s >= 0.01 else f"{b:.2f}\n(0 px)"
                          for b, s in zip(baselines, shifts_px)], fontsize=6.9)
    ax_b.set_ylim(-2.5, 63.0)
    ax_b.set_xlabel("平移基线 B / m（1%扰动中位位移）")
    ax_b.set_ylabel("比率 / %")
    ax_b.set_title("(b) 退化门控通过率与初始错锚率", pad=6)
    ax_b.grid(True, ls="--", lw=0.45, alpha=0.28)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#DCDCDC", fontsize=6.3, handlelength=1.65, borderpad=0.28)

    # --- Panel (c): 70% Equal-budget comparison ---
    ax_c = fig.add_subplot(gs[0, 2])
    width_bar = 0.24
    methods = [("confidence", "原置信度"), ("angle", "三角化角"), ("margin", "代价间隔")]
    for m_idx, (m_key, m_label) in enumerate(methods):
        vals = [ctrl[k]["risk_at_70"][m_key]["wrong_pct"] for k in b_keys]
        ax_c.bar(x_pos + (m_idx - 1) * width_bar, vals, width=width_bar * 0.92,
                 color=COLORS[m_key], edgecolor="white", linewidth=0.4, label=m_label, zorder=3)
        for bi, v in enumerate(vals):
            if bi == 3 and m_key in ("confidence", "margin"):
                ax_c.text(bi + (m_idx - 1) * width_bar, v + 1.1, f"{v:.2f}",
                          ha="center", va="bottom", fontsize=6.0, color=COLORS[m_key], rotation=45)
            elif bi == 1 and m_key == "margin":
                ax_c.text(bi + (m_idx - 1) * width_bar + 0.04, v + 1.0, f"{v:.1f}",
                          ha="center", va="bottom", fontsize=6.2, color=COLORS[m_key])

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([f"{b:.2f}" for b in baselines])
    ax_c.set_ylim(0, 56.0)
    ax_c.set_xlabel("相机平移基线 B / m")
    ax_c.set_ylabel("70%等量保留错锚率 / %")
    ax_c.set_title("(c) 三种排序的等预算错锚率对比", pad=6)
    ax_c.grid(True, axis="y", ls="--", lw=0.45, alpha=0.28, zorder=0)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#DCDCDC", fontsize=6.5, borderpad=0.28)

    save_dual_formats(fig, out_dir / "fig1_controlled_mechanism")
    plt.close(fig)


# ==============================================================================
# FIGURE 2: DTU Subpixel-Displacement Retention Sensitivity & Seed Distribution
# ==============================================================================
def make_figure_2(results_dir: Path, out_dir: Path, device: str, loader) -> None:
    risk_rows = read_csv_rows(results_dir / "frozen_colmap_low_shift/risk.csv")
    retentions = [0.30, 0.50, 0.70, 0.90]
    ret_pct = [30, 50, 70, 90]

    def get_curve(scan_id: str, method: str):
        pcts, wrongs, totals = [], [], []
        for r_val in retentions:
            sub = [row for row in risk_rows
                   if row["scan"] == scan_id and row["stratum"] == "all"
                   and math.isclose(float(row["retention"]), r_val) and row["method"] == method]
            sel = sum(int(x["selected"]) for x in sub)
            bad = sum(int(x["wrong"]) for x in sub)
            pcts.append(100.0 * bad / sel)
            wrongs.append(bad)
            totals.append(sel)
        return pcts, wrongs, totals

    fig = plt.figure(figsize=(6.85, 4.65), dpi=600)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.16], hspace=0.35, wspace=0.26)

    method_specs = [
        ("confidence", "原置信度排序", "-o"),
        ("angle", "三角化角排序", "--^"),
        ("margin", "代价间隔排序", "-D"),
    ]

    # --- Panel (a): scan24 retention curve ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvline(70, color="#B0B0B0", lw=0.7, ls=":", zorder=1)
    for m_key, m_lbl, style in method_specs:
        pcts, wrongs, _ = get_curve("24", m_key)
        ax_a.plot(ret_pct, pcts, style, color=COLORS[m_key], lw=1.35, ms=4.2, label=m_lbl, zorder=3)
        for rx, py, w_cnt in zip(ret_pct, pcts, wrongs):
            if m_key == "margin":
                ax_a.annotate(f"{w_cnt}个", (rx, py), xytext=(0, -10), textcoords="offset points",
                              ha="center", fontsize=6.5, color=COLORS[m_key], fontweight="bold")
            elif m_key == "angle" and rx in (70, 90):
                ax_a.annotate(f"{w_cnt}个", (rx, py), xytext=(0, 5), textcoords="offset points",
                              ha="center", fontsize=6.3, color=COLORS[m_key])
    ax_a.set_xticks(ret_pct)
    ax_a.set_xlim(24, 96)
    ax_a.set_ylim(-0.010, 0.132)
    ax_a.set_xlabel("锚点保留比例 / %")
    ax_a.set_ylabel("错锚率 / %")
    ax_a.set_title("(a) scan24 亚像素位移组错锚率随保留比例变化", pad=5)
    ax_a.grid(True, ls="--", lw=0.45, alpha=0.28)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#DCDCDC", fontsize=6.8)

    # --- Panel (b): scan83 retention curve ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axvline(30, color=COLORS["margin"], lw=0.65, ls=":", alpha=0.65, zorder=1)
    ax_b.axvline(70, color="#B0B0B0", lw=0.7, ls=":", zorder=1)
    for m_key, m_lbl, style in method_specs:
        pcts, wrongs, _ = get_curve("83", m_key)
        ax_b.plot(ret_pct, pcts, style, color=COLORS[m_key], lw=1.35, ms=4.2, label=m_lbl, zorder=3)
        for rx, py, w_cnt in zip(ret_pct, pcts, wrongs):
            if rx == 30 and m_key == "margin":
                ax_b.annotate(f"最优: {w_cnt}个\n({py:.3f}%)", (rx, py), xytext=(4, -18), textcoords="offset points",
                              ha="left", fontsize=6.4, color=COLORS[m_key], fontweight="bold")
            elif rx == 70:
                dy = 5 if m_key == "margin" else (-10 if m_key == "angle" else 4)
                dx = -4 if m_key == "confidence" else 0
                ax_b.annotate(f"{w_cnt}个", (rx, py), xytext=(dx, dy), textcoords="offset points",
                              ha="center", fontsize=6.4, color=COLORS[m_key])
    ax_b.set_xticks(ret_pct)
    ax_b.set_xlim(24, 96)
    ax_b.set_ylim(0.28, 0.73)
    ax_b.set_xlabel("锚点保留比例 / %")
    ax_b.set_ylabel("错锚率 / %")
    ax_b.set_title("(b) scan83 亚像素位移组错锚率反转趋势", pad=5)
    ax_b.grid(True, ls="--", lw=0.45, alpha=0.28)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#DCDCDC", fontsize=6.8)

    # --- Panels (c) & (d): Spatial seed distribution on reference view 0023 -> 0024 (mesh pipeline seed) ---
    for col_idx, (scan_num, panel_tag) in enumerate([(24, "(c)"), (83, "(d)")]):
        ax = fig.add_subplot(gs[1, col_idx])
        views, _ = load_views(ROOT / "data", "large_overlap", scan_num, 8, device, loader, None)
        ref, src = views[0], views[1]  # 0023 -> 0024 (exact pair and seed used in run_frozen_mesh.py)
        vals = measure_pair(ref, src, 20261124 + scan_num * 10 + 0)
        elig = torch.nonzero(vals["eligible"]).flatten()
        unscored = torch.nonzero(vals["unscored"]).flatten()
        cnt = round(len(elig) * 0.70)

        sel_margin = set(elig[retained_indices(vals["margin"][elig], cnt)].cpu().tolist()) | set(unscored.cpu().tolist())
        sel_angle = set(elig[retained_indices(vals["angle"][elig], cnt)].cpu().tolist()) | set(unscored.cpu().tolist())
        assert len(sel_margin) == len(sel_angle), "Matched retention count mismatch"
        total_kept = len(sel_margin)

        both_ids = sorted(sel_margin & sel_angle)
        only_margin_ids = sorted(sel_margin - sel_angle)
        only_angle_ids = sorted(sel_angle - sel_margin)
        assert len(both_ids) + len(only_margin_ids) == total_kept
        assert len(both_ids) + len(only_angle_ids) == total_kept

        xy_np = vals["xy"].cpu().numpy()  # (row=y, col=x)
        rgb_img = ref.rgb.permute(1, 2, 0).cpu().numpy()
        # Softened high-key grayscale + subtle RGB tint background so seeds stand out crisply
        gray = rgb_img.mean(axis=2, keepdims=True)
        bg = np.clip(0.32 * (0.65 * gray + 0.35 * rgb_img) + 0.68, 0.0, 1.0)
        ax.imshow(bg, interpolation="bilinear")

        if both_ids:
            pts_b = xy_np[both_ids]
            ax.scatter(pts_b[:, 1], pts_b[:, 0], s=1.1, c=COLORS["shared"], alpha=0.42, linewidths=0, rasterized=True)
        if only_angle_ids:
            pts_a = xy_np[only_angle_ids]
            ax.scatter(pts_a[:, 1], pts_a[:, 0], s=2.6, c=COLORS["angle"], alpha=0.88, linewidths=0, rasterized=True)
        if only_margin_ids:
            pts_m = xy_np[only_margin_ids]
            ax.scatter(pts_m[:, 1], pts_m[:, 0], s=2.6, c=COLORS["margin"], alpha=0.88, linewidths=0, rasterized=True)

        ax.set_xticks([])
        ax.set_yticks([])
        kept_fmt = f"{total_kept:,}".replace(",", " ")
        ax.set_title(f"{panel_tag} scan{scan_num}（视图 0023→0024，等量保留 {kept_fmt} 点）", pad=5, fontsize=8.3)
        ax.text(
            0.02, 0.03,
            f"共同保留: {len(both_ids)}  |  仅代价间隔: {len(only_margin_ids)}  |  仅三角化角: {len(only_angle_ids)}",
            transform=ax.transAxes, fontsize=6.5, color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.88, edgecolor="#CCCCCC", lw=0.5),
        )

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="两法共同保留锚点",
               markerfacecolor=COLORS["shared"], markersize=5.0, alpha=0.75),
        Line2D([0], [0], marker="o", color="w", label="仅代价间隔保留锚点",
               markerfacecolor=COLORS["margin"], markersize=5.2),
        Line2D([0], [0], marker="o", color="w", label="仅三角化角保留锚点",
               markerfacecolor=COLORS["angle"], markersize=5.2),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035),
               frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=7.2)

    save_dual_formats(fig, out_dir / "fig2_dtu_retention_spatial")
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Frozen-Depth TSDF Mesh Renders & 20 mm Scan Coverage Audit
# ==============================================================================
def make_figure_3(results_dir: Path, out_dir: Path, loader) -> None:
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((results_dir / "evaluation_audit.json").read_text(encoding="utf-8"))

    def load_camera_23(scan_num: int, render_w: int = 800, render_h: int = 600):
        scene = ROOT / "data/large_overlap" / f"scan{scan_num}"
        with np.load(scene / "cameras.npz", allow_pickle=False) as cal:
            scale_mat = np.asarray(cal["scale_mat_0"], dtype=np.float32)
        extr = loader.read_extrinsics_binary(str(scene / "sparse/0/images.bin"))
        intr = loader.read_intrinsics_binary(str(scene / "sparse/0/cameras.bin"))
        img = sorted(extr.values(), key=lambda x: x.name)[1]  # 0024 central balanced view
        cam = intr[img.camera_id]
        fx = cam.params[0] * render_w / cam.width
        fy = cam.params[int(cam.model == "PINHOLE")] * render_h / cam.height
        k = np.array([[fx, 0, render_w / 2.0], [0, fy, render_h / 2.0], [0, 0, 1]], dtype=np.float32)
        r = loader.qvec2rotmat(img.qvec).astype(np.float32)
        t = img.tvec.astype(np.float32)
        return scale_mat, k, r, t

    def world_to_cam(xyz_world: np.ndarray, nrm_world: np.ndarray, scale_mat, r, t):
        scale = float(scale_mat[0, 0])
        xyz_norm = (xyz_world - scale_mat[:3, 3]) / scale
        pts_cam = xyz_norm @ r.T + t
        nrm_cam = nrm_world @ r.T
        return pts_cam, nrm_cam

    def render_mesh_case(scan_num: int, method: str, rw: int = 960, rh: int = 720,
                         ghost_pts_cam: np.ndarray | None = None) -> np.ndarray:
        scale_mat, k, r, t = load_camera_23(scan_num, rw, rh)
        ply_path = results_dir / f"frozen_tsdf/scan{scan_num}/{method}/mesh_world.ply"
        verts, faces = read_mesh_ply(ply_path)
        v_norm, centroids, f_norm = compute_vertex_normals(verts, faces)
        all_xyz = np.vstack([verts, centroids])
        all_nrm = np.vstack([v_norm, f_norm])
        pts_cam, nrm_cam = world_to_cam(all_xyz, all_nrm, scale_mat, r, t)
        img = render_point_splats(pts_cam, nrm_cam, k, rw, rh, splat_radius=1,
                                  base_color=(0.76, 0.82, 0.89))
        if ghost_pts_cam is not None:
            # Draw subtle silhouette reference of ground-truth scan where mesh is absent
            valid_g = ghost_pts_cam[:, 2] > 0.05
            gp = ghost_pts_cam[valid_g]
            proj = (gp @ k.T)[:, :2] / gp[:, 2:3]
            gx = np.rint(proj[:, 0]).astype(np.int32)
            gy = np.rint(proj[:, 1]).astype(np.int32)
            ib = (gx >= 0) & (gx < rw) & (gy >= 0) & (gy < rh)
            sil = np.zeros((rh, rw), dtype=np.float32)
            sil[gy[ib], gx[ib]] = 1.0
            sil = gaussian_filter(sil, sigma=1.2) > 0.08
            is_bg = (img > 0.995).all(axis=2)
            ghost_mask = sil & is_bg
            img[ghost_mask] = np.array([0.93, 0.94, 0.955], dtype=np.float32)
        return downsample_aa(img, factor=2)

    # Load scan83 ground-truth STL above table plane for exact 20 mm coverage visualization
    stl83_xyz, stl83_nrm = read_stl_ply(ROOT / "data/Points/stl/stl083_total.ply")
    plane83 = loadmat(ROOT / "data/ObsMask/Plane83.mat")["P"].reshape(4)
    above83 = (stl83_xyz @ plane83[:3] + plane83[3]) > 0
    # Subsample 1-in-3 of the 1.50M above-plane STL points (~500k points, >8 pts/pixel at 480x360) for fast single-thread KDTree
    stl83_above = stl83_xyz[above83][::3]
    stl83_nrm_above = stl83_nrm[above83][::3]

    obs83 = loadmat(ROOT / "data/ObsMask/ObsMask83_10.mat")
    bb83 = obs83["BB"].astype(np.float32)
    patch = 60.0

    def compute_s2d_audit_render(method: str, rw: int = 960, rh: int = 720) -> tuple[np.ndarray, float]:
        ply_path = results_dir / f"frozen_tsdf/scan83/{method}/mesh_world.ply"
        verts, faces = read_mesh_ply(ply_path)
        _, centroids, _ = compute_vertex_normals(verts, faces)
        dense_pts = np.vstack([verts[::2], centroids[::2]])
        inbound = ((dense_pts >= bb83[:1] - patch) & (dense_pts < bb83[1:] + patch * 2)).all(axis=1)
        tree = cKDTree(dense_pts[inbound])
        dists, _ = tree.query(stl83_above, k=1, workers=1)
        cov_pct = 100.0 * float(np.mean(dists < 20.0))

        # Colorize: < 20 mm mapped smoothly from deep teal-blue (0 mm) to light sky-cyan (20 mm);
        # >= 20 mm (excluded by DTU truncation!) colored in muted coral-pink
        cmap = plt.get_cmap("YlGnBu_r")
        norm_d = np.clip(dists / 20.0, 0.0, 1.0)
        cols = cmap(0.15 + 0.68 * norm_d)[:, :3].astype(np.float32)
        excluded = dists >= 20.0
        cols[excluded] = np.array([0.87, 0.53, 0.49], dtype=np.float32)

        scale_mat, k, r, t = load_camera_23(83, rw, rh)
        pts_cam, nrm_cam = world_to_cam(stl83_above, stl83_nrm_above, scale_mat, r, t)
        img = render_point_splats(pts_cam, nrm_cam, k, rw, rh, colors_rgb=cols, splat_radius=1)
        return downsample_aa(img, factor=2), cov_pct

    # Prepare ghost silhouette for scan83 so fragmented mesh location is immediately clear
    sm83, _, r83, t83 = load_camera_23(83, 960, 720)
    ghost83_cam, _ = world_to_cam(stl83_above[::6], stl83_nrm_above[::6], sm83, r83, t83)

    img_24_margin = render_mesh_case(24, "margin")
    img_24_angle = render_mesh_case(24, "angle")
    img_83_margin = render_mesh_case(83, "margin", ghost_pts_cam=ghost83_cam)
    img_83_angle = render_mesh_case(83, "angle", ghost_pts_cam=ghost83_cam)
    img_83_cov_margin, cov_m_check = compute_s2d_audit_render("margin")
    img_83_cov_angle, cov_a_check = compute_s2d_audit_render("angle")
    print(f"Verified scan83 <20mm coverage: margin={cov_m_check:.2f}%, angle={cov_a_check:.2f}%")

    # Crop uniform whitespace margins for clean framing
    def crop_frame(im: np.ndarray, y0=0.05, y1=0.95, x0=0.08, x1=0.92) -> np.ndarray:
        h, w, _ = im.shape
        return im[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]

    fig = plt.figure(figsize=(6.85, 3.72), dpi=600)
    outer_gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.14], hspace=0.28)
    gs_top = outer_gs[0].subgridspec(1, 4, wspace=0.14)
    gs_bot = outer_gs[1].subgridspec(1, 4, width_ratios=[1.0, 1.0, 0.24, 1.95], wspace=0.18)

    top_panels = [
        (0, img_24_margin, "(a) scan24 代价间隔网格", "CD = 1.086 mm | 覆盖 96.82%", COLORS["margin"]),
        (1, img_24_angle,  "(b) scan24 三角化角网格", "CD = 1.017 mm | 覆盖 96.84%", COLORS["angle"]),
        (2, img_83_margin, "(c) scan83 代价间隔网格", "CD = 1.362 mm | 覆盖 8.29%", COLORS["margin"]),
        (3, img_83_angle,  "(d) scan83 三角化角网格", "CD = 2.197 mm | 覆盖 71.60%", COLORS["angle"]),
    ]
    for col_i, im, title_txt, badge_txt, col_accent in top_panels:
        ax = fig.add_subplot(gs_top[0, col_i])
        ax.imshow(crop_frame(im))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D0D5DD")
            sp.set_linewidth(0.65)
        ax.set_title(title_txt, fontsize=7.6, pad=4)
        ax.text(0.5, 0.04, badge_txt, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.0, color=col_accent, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.9, edgecolor=col_accent, lw=0.55))
        if col_i == 2:
            ax.text(0.05, 0.87, "浅灰轮廓: 真值范围", transform=ax.transAxes,
                    fontsize=5.6, color="#555555", ha="left")

    # Bottom-left two panels: scan83 ground-truth scan coverage audit
    bot_renders = [
        (0, img_83_cov_margin, "(e) scan83 代价间隔覆盖审计", "91.71% 真值点 ≥20 mm 被剔除"),
        (1, img_83_cov_angle,  "(f) scan83 三角化角覆盖审计", "71.60% 真值点 <20 mm 计入均值"),
    ]
    for col_i, im, title_txt, note_txt in bot_renders:
        ax = fig.add_subplot(gs_bot[0, col_i])
        ax.imshow(crop_frame(im))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D0D5DD")
            sp.set_linewidth(0.65)
        ax.set_title(title_txt, fontsize=7.3, pad=4)
        ax.text(0.5, 0.04, note_txt, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=5.8, color="#222222",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.9, edgecolor="#BBBBBB", lw=0.5))

        if col_i == 0:
            p1 = Patch(facecolor="#1D6F8A", label="<20 mm (计入CD)")
            p2 = Patch(facecolor="#DE877D", label="≥20 mm (截断剔除)")
            ax.legend(handles=[p1, p2], loc="upper left", fontsize=5.4, frameon=True,
                      facecolor="white", framealpha=0.90, edgecolor="#DDDDDD", borderpad=0.20, handlelength=0.95)

    # Bottom-right: CD vs Scan Coverage scatter trade-off across all 8 cases
    ax_g = fig.add_subplot(gs_bot[0, 3])
    ax_g.axvspan(0, 21, color="#FDECEC", alpha=0.55, zorder=0)
    ax_g.text(10.5, 2.50, "低覆盖残片区\n(截断均值失真)", ha="center", va="top",
              fontsize=5.8, color="#9E2A2B")

    markers_map = {"original": "s", "confidence": "o", "angle": "^", "margin": "D"}
    labels_map = {
        "original": "原候选全保留",
        "confidence": "原置信度排序",
        "angle": "三角化角排序",
        "margin": "代价间隔排序",
    }

    for scan_num, face_fill in [(24, False), (83, True)]:
        for m_key in ("original", "confidence", "angle", "margin"):
            case_key = f"scan{scan_num}/{m_key}"
            cd_val = summary["frozen_tsdf"][case_key]["metrics"]["overall"]
            cov_val = 100.0 - audit[case_key]["s2d"]["excluded_pct"]
            ax_g.scatter(
                cov_val, cd_val, s=36, marker=markers_map[m_key],
                facecolors=COLORS[m_key] if face_fill else "white",
                edgecolors=COLORS[m_key], linewidths=1.25, zorder=4,
            )

    ax_g.annotate("scan83 代价间隔\n(CD = 1.362, 覆盖 8.29%)", (8.29, 1.362),
                  xytext=(24, 1.56), arrowprops=dict(arrowstyle="->", lw=0.65, color=COLORS["margin"]),
                  fontsize=5.8, color=COLORS["margin"], fontweight="bold")
    ax_g.annotate("scan83 原置信度/全保留\n(覆盖 8.67%–8.82%)", (8.75, 1.99),
                  xytext=(24, 1.94), arrowprops=dict(arrowstyle="->", lw=0.6, color="#555555"),
                  fontsize=5.7, color="#444444")
    ax_g.annotate("scan83 三角化角\n(CD = 2.197, 覆盖 71.60%)", (71.60, 2.197),
                  xytext=(36, 2.34), arrowprops=dict(arrowstyle="->", lw=0.65, color=COLORS["angle"]),
                  fontsize=5.8, color=COLORS["angle"], fontweight="bold")
    ax_g.annotate("scan24 四组配置\n(CD = 1.017–1.099,\n 覆盖 96.78%–96.84%)", (95.8, 1.10),
                  xytext=(64, 1.62), arrowprops=dict(arrowstyle="->", lw=0.65, color="#333333"),
                  fontsize=5.7, color="#222222")

    legend_g = [
        Line2D([0], [0], marker=markers_map[k], color="w", label=labels_map[k],
               markerfacecolor=COLORS[k], markeredgecolor=COLORS[k], markersize=4.6)
        for k in ("original", "confidence", "angle", "margin")
    ] + [
        Line2D([0], [0], marker="o", color="w", label="空心: scan24",
               markerfacecolor="white", markeredgecolor="#444444", markersize=4.4),
        Line2D([0], [0], marker="o", color="w", label="实心: scan83",
               markerfacecolor="#444444", markeredgecolor="#444444", markersize=4.4),
    ]
    ax_g.legend(handles=legend_g, loc="lower left", ncol=2, bbox_to_anchor=(0.21, 0.02), frameon=True,
                facecolor="white", framealpha=0.94, edgecolor="#DCDCDC", fontsize=5.4,
                borderpad=0.22, labelspacing=0.16, columnspacing=0.7, handletextpad=0.3)

    ax_g.set_xlim(0, 103)
    ax_g.set_ylim(0.86, 2.60)
    ax_g.set_xlabel("20 mm 真值扫描覆盖率 / %")
    ax_g.set_ylabel("截断 CD / mm", labelpad=3)
    ax_g.set_title("(g) 两景冻结深度网格的距离—覆盖率分布", fontsize=7.6, pad=4)
    ax_g.grid(True, ls="--", lw=0.45, alpha=0.28, zorder=1)

    save_dual_formats(fig, out_dir / "fig3_mesh_coverage_audit")
    plt.close(fig)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="Directory containing summary.json, evaluation_audit.json, CSVs and frozen_tsdf meshes")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory for figures (defaults to <results>/paper_figures)")
    parser.add_argument("--only", type=int, choices=(1, 2, 3), help="Optionally render a single figure")
    args = parser.parse_args()

    results_dir = args.results.resolve()
    out_dir = (args.output if args.output is not None else results_dir / "paper_figures").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loader_path = CODE_DIR / "upstream/scene/colmap_loader.py"
    spec = importlib.util.spec_from_file_location("official_colmap_loader", loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    if args.only in (None, 1):
        make_figure_1(results_dir, out_dir, device)
    if args.only in (None, 2):
        make_figure_2(results_dir, out_dir, device, loader)
    if args.only in (None, 3):
        make_figure_3(results_dir, out_dir, loader)
    print(f"All requested academic journal figures generated in {out_dir}")


if __name__ == "__main__":
    main()
