"""
Minimalist Scanpy-style plotting functions (`sx.pl`) — ONE focused plot per function.

Design principles:
  - Clean Scanpy aesthetic (no blind bolding, light spines, clear hierarchy of color)
  - Defaults are clutter-free: NO gene text labels on `gene_cone` (`label_genes=False`)
    and NO text clutter on `tree` (`show_genes=False`); opt in cleanly whenever desired
  - Universal `color=` resolver works with `None`, any `adata.obs` column (cell types, QC),
    any gene in `adata.var_names`, any vertex (`V0` / `Beta`), clade (`C1`), or cross-program (`X1`)
  - Every function accepts `ax=None, figsize=None, title=None, show=True, save=None`
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from ._core import margin_ratio, to_dense_float32
from .tl import _ensure_hierarchy, _ensure_simplex, clade_members, score_module


# Clean Scanpy / Okabe-Ito inspired palette; violet (#7c3aed) reserved strictly for shared-face parent genes!
PALETTE = [
    "#1f77b4", "#e15759", "#2ca02c", "#f28e2b",
    "#17becf", "#8c564b", "#e377c2", "#d97706",
    "#059669", "#3b82f6", "#be123c", "#65a30d",
]
SHARED_COLOR = "#7c3aed"
NOISE_COLOR = "#d1d5db"
INK_MAIN = "#000000"
INK_SUB = "#000000"
SPINE_COL = "#000000"


def _style_ax(ax: plt.Axes, hide_ticks: bool = False):
    ax.set_facecolor("#ffffff")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE_COL)
        ax.spines[s].set_linewidth(0.9)
    ax.tick_params(colors=INK_MAIN, labelsize=8.5, length=3.5, width=0.8)
    if hide_ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def _finish(fig: plt.Figure, ax, created_fig: bool, save: Optional[str], show: bool):
    """Scanpy-authentic return convention: returns None when show=True (no ugly [<Axes:...>] in Jupyter!)."""
    if created_fig:
        fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=220, bbox_inches="tight", facecolor="#ffffff")
    if show and created_fig:
        plt.show()
        return None
    return ax


def _resolve_vertices(adata, vertices: Optional[Sequence[Union[int, str]]], key: str = "simplexcone") -> Tuple[int, ...]:
    info = _ensure_simplex(adata, key=key)
    K = int(info["k"])
    vnames = list(info["vertex_names"])
    if vertices is None:
        n_pick = min(3, K)
        A_c = np.asarray(info["A_c"])
        norms = np.linalg.norm(A_c, axis=1)
        order = np.argsort(-norms)[:n_pick]
        return tuple(int(x) for x in sorted(order))
    out = []
    for v in vertices:
        if isinstance(v, (int, np.integer)):
            idx = int(v)
        elif str(v) in vnames:
            idx = vnames.index(str(v))
        elif isinstance(v, str) and v.startswith("V") and v[1:].isdigit():
            idx = int(v[1:])
        else:
            raise KeyError(f"Unknown vertex '{v}'. Available: {vnames}")
        if idx < 0 or idx >= K:
            raise IndexError(f"Vertex index {idx} out of range for k={K}.")
        out.append(idx)
    if len(out) not in (3, 4):
        raise ValueError(f"`vertices` must select 3 (2D) or 4 (3D) vertices, got {len(out)}.")
    if len(set(out)) != len(out):
        raise ValueError("`vertices` must be distinct.")
    return tuple(out)


def _resolve_cell_color(
    adata,
    color: Optional[str],
    key: str = "simplexcone",
) -> Tuple[str, np.ndarray, Optional[List[str]], str]:
    """
    Resolve `color` into `(kind, values, categories, label)`:
      - `kind == "categorical"` -> integer codes + category names
      - `kind == "continuous"`  -> float array
    Supports: None, obs column, var_names gene, vertex name, clade ID ('C1'), cross ID ('X1').
    """
    info = adata.uns.get(key, {})
    vnames = list(info.get("vertex_names", []))

    if color is None:
        if "simplex_leaf" in adata.obs:
            cat = pd.Categorical(adata.obs["simplex_leaf"])
            return "categorical", np.asarray(cat.codes), list(cat.categories.astype(str)), "simplex_leaf"
        return "continuous", np.zeros(adata.n_obs), None, ""

    c_str = str(color)
    # 1. Exact column in adata.obs
    if c_str in adata.obs.columns:
        ser = adata.obs[c_str]
        if isinstance(ser.dtype, pd.CategoricalDtype):
            return "categorical", np.asarray(ser.cat.codes, dtype=int), [str(c) for c in ser.cat.categories], c_str
        if ser.dtype == object or ser.dtype == bool:
            cat = pd.Categorical(ser)
            return "categorical", np.asarray(cat.codes, dtype=int), [str(c) for c in cat.categories], c_str
        return "continuous", ser.to_numpy(dtype=np.float64), None, c_str

    # 2. Exact gene in adata.var_names
    if c_str in adata.var_names:
        g_idx = int(adata.var_names.get_loc(c_str))
        vals = to_dense_float32(adata.X[:, g_idx]).ravel().astype(np.float64)
        return "continuous", vals, None, c_str

    # 3. Vertex name -> barycentric weight H[:, k]
    if c_str in vnames and "X_simplex" in adata.obsm:
        k_idx = vnames.index(c_str)
        return "continuous", np.asarray(adata.obsm["X_simplex"][:, k_idx], dtype=np.float64), None, f"H({c_str})"

    # 4. Internal clade ID -> exact additive H_{i, C}
    h = info.get("hierarchy", None)
    if h is not None:
        clade_ids = list(h.get("clade_ids", []))
        cross_ids = list(h.get("cross_ids", []))
        if c_str in clade_ids and "X_clade_weights" in adata.obsm:
            j = clade_ids.index(c_str)
            sup = [int(x) for x in h["nodes"][c_str]["support"]]
            m_txt = "+".join(vnames[x] for x in sup[:3]) + ("…" if len(sup) > 3 else "")
            return "continuous", np.asarray(adata.obsm["X_clade_weights"][:, j], dtype=np.float64), None, f"{c_str} ({m_txt})"
        if c_str in cross_ids and "X_cross_scores" in adata.obsm:
            j = cross_ids.index(c_str)
            return "continuous", np.asarray(adata.obsm["X_cross_scores"][:, j], dtype=np.float64), None, f"{c_str} (cross-lineage)"

    raise KeyError(
        f"Could not find '{color}' in adata.obs, adata.var_names, vertex names, clade IDs, or cross-lineage IDs."
    )


def _canonical_2d_rotation(V2: np.ndarray) -> np.ndarray:
    """Rotate 3 vertices consistently so vertex 0 points straight up (+y)."""
    v0 = V2[0]
    ang = np.arctan2(v0[1], v0[0])
    rot = 0.5 * np.pi - ang
    c, s = np.cos(rot), np.sin(rot)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    Vr = V2 @ R.T
    if Vr.shape[0] >= 3 and Vr[1, 0] > Vr[2, 0]:
        R = np.array([[-1.0, 0.0], [0.0, 1.0]]) @ R
    return R


def _project_slice_2d(adata, sel: Tuple[int, int, int], key: str = "simplexcone") -> Dict[str, np.ndarray]:
    info = _ensure_simplex(adata, key=key)
    sel_list = list(sel)
    Y_c = np.asarray(adata.obsm["X_sc_pca"], dtype=np.float64)
    Y_g = np.asarray(adata.varm["X_gene_cone"], dtype=np.float64)
    H = np.asarray(adata.obsm["X_simplex"], dtype=np.float64)
    A_c = np.asarray(info["A_c"], dtype=np.float64)
    A_g = np.asarray(info["A_g"], dtype=np.float64)

    A_sel = A_c[sel_list]
    origin_c = A_sel.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(A_sel - origin_c, full_matrices=False)
    Q2 = Vt[:2].T
    R_rot = _canonical_2d_rotation((A_sel - origin_c) @ Q2)
    P = Q2 @ R_rot.T  # Exact shared r x 2 plane (zero Procrustes!)

    return {
        "V_cell": (A_sel - origin_c) @ P,
        "C_2d": (Y_c - origin_c) @ P,
        "R_gene": A_g[sel_list] @ P,
        "G_2d": Y_g @ P,
        "in_plane_mass": H[:, sel_list].sum(axis=1),
        "sub_angles": np.asarray(info["ray_angles"])[np.ix_(sel_list, sel_list)],
    }


def _project_slice_3d(adata, sel: Tuple[int, int, int, int], key: str = "simplexcone") -> Dict[str, np.ndarray]:
    info = _ensure_simplex(adata, key=key)
    sel_list = list(sel)
    Y_c = np.asarray(adata.obsm["X_sc_pca"], dtype=np.float64)
    Y_g = np.asarray(adata.varm["X_gene_cone"], dtype=np.float64)
    H = np.asarray(adata.obsm["X_simplex"], dtype=np.float64)
    A_c = np.asarray(info["A_c"], dtype=np.float64)
    A_g = np.asarray(info["A_g"], dtype=np.float64)

    A_sel = A_c[sel_list]
    origin_c = A_sel.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(A_sel - origin_c, full_matrices=False)
    P3 = Vt[:3].T

    return {
        "V_cell": (A_sel - origin_c) @ P3,
        "C_3d": (Y_c - origin_c) @ P3,
        "R_gene": A_g[sel_list] @ P3,
        "G_3d": Y_g @ P3,
        "in_plane_mass": H[:, sel_list].sum(axis=1),
        "sub_angles": np.asarray(info["ray_angles"])[np.ix_(sel_list, sel_list)],
    }


def _classify_slice_genes(adata, sel: Tuple[int, ...], key: str = "simplexcone"):
    info = _ensure_simplex(adata, key=key)
    dW = np.asarray(adata.varm["dW_simplex"], dtype=np.float64)
    norms_g = np.asarray(info["norms_g"], dtype=np.float64)
    noise_floor = float(info["noise_floor"])
    margin_min = float(info.get("margin_min", 0.67))

    is_noise = norms_g <= noise_floor
    margin_all = margin_ratio(dW)
    arg_all = np.argmax(dW, axis=1)
    rel_all = dW / np.maximum(dW.max(axis=1, keepdims=True), 1e-12)

    pure_masks = []
    any_pure = np.zeros(len(norms_g), dtype=bool)
    for k in sel:
        mk = (~is_noise) & (arg_all == k) & (margin_all[:, k] >= margin_min)
        pure_masks.append(mk)
        any_pure |= mk

    sub_rel = rel_all[:, list(sel)]
    active_in_sel = (sub_rel >= 0.42).sum(axis=1)
    quiet_in_sel = (sub_rel < 0.25).sum(axis=1)
    is_shared = (~is_noise) & (~any_pure) & (active_in_sel >= 2) & (quiet_in_sel >= 1)
    is_other = (~is_noise) & (~any_pure) & (~is_shared)
    return is_noise, pure_masks, is_shared, is_other


def _place_non_overlapping_labels(
    ax,
    items,
    xlim,
    ylim,
    avoid_pts: Optional[Sequence[Tuple[float, float]]] = None,
    min_dy: float = 0.082,
    min_dx: float = 0.21,
):
    """2D ring-search collision-free label placement avoiding both peer labels and ray vertex tags."""
    placed: List[Tuple[float, float]] = list(avoid_pts) if avoid_pts else []
    xr = max(xlim[1] - xlim[0], 1e-6)
    yr = max(ylim[1] - ylim[0], 1e-6)
    # Candidate angle offsets (radians) and radii around each gene dot
    ang_offsets = [0.0, 0.55, -0.55, 1.15, -1.15, 1.85, -1.85, 2.55, -2.55, np.pi]
    radii = [0.065, 0.115, 0.165, 0.22]

    for x, y, txt, col in items:
        base_ang = np.arctan2(y, x)
        best_pos = None
        best_pen = 1e18
        for r_fac in radii:
            for d_ang in ang_offsets:
                ang = base_ang + d_ang
                tx = float(np.clip(x + r_fac * xr * np.cos(ang), xlim[0] + 0.08 * xr, xlim[1] - 0.08 * xr))
                ty = float(np.clip(y + r_fac * yr * np.sin(ang), ylim[0] + 0.07 * yr, ylim[1] - 0.07 * yr))
                clash = False
                min_dist = 1e9
                for px, py in placed:
                    dx = abs(tx - px) / (min_dx * xr)
                    dy = abs(ty - py) / (min_dy * yr)
                    if dx < 1.0 and dy < 1.0:
                        clash = True
                    min_dist = min(min_dist, np.hypot(dx, dy))
                pen = (100.0 if clash else 0.0) + r_fac * 8.0 - min(min_dist, 2.5) * 0.6
                if pen < best_pen:
                    best_pen = pen
                    best_pos = (tx, ty)
                if not clash:
                    break
            if best_pen < 50.0:
                break
        tx, ty = best_pos
        placed.append((tx, ty))
        ax.annotate(
            txt, xy=(x, y), xytext=(tx, ty),
            fontsize=8.0, style="italic", color=col,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.06", fc="#ffffff", ec="none", alpha=0.78),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.60),
            zorder=9,
        )


# =============================================================================
# PUBLIC PLOTTING FUNCTIONS (ONE SIMPLE PLOT PER FUNCTION)
# =============================================================================

def rmt(
    adata,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (5.2, 3.4),
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """Simple Marchenko-Pastur eigenvalue scree plot."""
    if key not in adata.uns or "rmt" not in adata.uns[key]:
        raise KeyError("Run `sx.tl.rmt(adata)` or `sx.tl.simplex(adata)` first.")
    rinfo = adata.uns[key]["rmt"]
    evals = np.asarray(rinfo["evals"])
    thr = float(rinfo["threshold"])
    n_sig = int(rinfo["n_sig"])

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize, dpi=150)
    else:
        fig = ax.figure

    xs = np.arange(1, len(evals) + 1)
    cols = [PALETTE[0] if e > thr else "#cbd5e1" for e in evals]
    ax.plot(xs, evals, color="#94a3b8", lw=0.9, zorder=2)
    ax.scatter(xs, evals, c=cols, s=28, edgecolor="#ffffff", lw=0.5, zorder=3)
    ax.axhline(thr, color="#e15759", ls="--", lw=1.0, label=f"1.10 × MP edge ({thr:.1f})")
    ax.set_xlabel(xlabel if xlabel is not None else "Eigenvalue rank", fontsize=9.2, color=INK_MAIN)
    ax.set_ylabel(ylabel if ylabel is not None else "λ(Corr − I)", fontsize=9.2, color=INK_MAIN)
    ax.set_title(title if title is not None else f"Marchenko–Pastur spectrum ({n_sig} signal PCs)", fontsize=10.2, color=INK_MAIN)
    ax.legend(frameon=False, fontsize=8.3)
    _style_ax(ax)
    return _finish(fig, ax, created, save, show)


def k_selection(
    adata,
    figsize: Tuple[float, float] = (9.6, 3.6),
    xlabel: Optional[str] = None,
    ylabels: Optional[Tuple[Optional[str], Optional[str]]] = None,
    titles: Optional[Tuple[Optional[str], Optional[str]]] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Automatic K selection diagnostics (from `sx.tl.simplex(adata, k='auto')`):
      - Left : Mean & Min Bootstrap Stability across candidate K (with acceptance threshold lines)
      - Right: Min Within-Module Pearson r & Mean Between-Module r across candidate K
    """
    info = _ensure_simplex(adata, key=key)
    if "k_scan" not in info:
        raise KeyError("No automatic K scan found. Run `sx.tl.simplex(adata, k='auto')` first.")
    sc = info["k_scan"]
    ks = np.asarray(sc["ks"], dtype=int)
    mst = np.asarray(sc["mean_stab"], dtype=float)
    minst = np.asarray(sc["min_stab"], dtype=float)
    dr = np.asarray(sc["min_diag_r"], dtype=float)
    off = np.asarray(sc["mean_off_r"], dtype=float)
    passed = np.asarray(sc["passed"], dtype=bool)
    k_star = int(sc["selected_k"])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=figsize, dpi=150)

    # Panel 1: Stability
    ax0.axvline(k_star, color=SHARED_COLOR, lw=1.4, ls=":", alpha=0.75, zorder=1)
    ax0.plot(ks, mst, "-o", color=PALETTE[0], lw=1.5, ms=5.5, label="Mean stability", zorder=3)
    ax0.plot(ks, minst, "-s", color=PALETTE[3], lw=1.2, ms=4.8, label="Min module stability", zorder=3)
    ax0.axhline(float(sc["min_mean_stab"]), color=PALETTE[0], ls="--", lw=0.85, alpha=0.65, label=f"Mean thr ({sc['min_mean_stab']:.2f})")
    ax0.axhline(float(sc["min_mod_stab"]), color=PALETTE[3], ls="--", lw=0.85, alpha=0.65, label=f"Min thr ({sc['min_mod_stab']:.2f})")
    idx_star = int(np.where(ks == k_star)[0][0])
    ax0.scatter([k_star], [mst[idx_star]], s=110, marker="*", color=SHARED_COLOR, zorder=5, label=f"Selected K* = {k_star}")
    yl0, yl1 = ylabels if ylabels is not None else (None, None)
    tt0, tt1 = titles if titles is not None else (None, None)
    ax0.set_xticks(ks)
    ax0.set_ylim(0.0, 1.05)
    ax0.set_xlabel(xlabel if xlabel is not None else "Candidate K (archetypes)", fontsize=9.0, color=INK_MAIN)
    ax0.set_ylabel(yl0 if yl0 is not None else "Subsample cosine stability", fontsize=9.0, color=INK_MAIN)
    ax0.set_title(tt0 if tt0 is not None else "Consensus stability across K", fontsize=10.0, color=INK_MAIN)
    ax0.legend(frameon=False, fontsize=7.6, loc="lower left")
    _style_ax(ax0)

    # Panel 2: Within- vs Between-module Pearson r
    ax1.axvline(k_star, color=SHARED_COLOR, lw=1.4, ls=":", alpha=0.75, zorder=1)
    ax1.axhline(0.0, color="#94a3b8", lw=0.7, zorder=1)
    ax1.plot(ks, dr, "-o", color=PALETTE[2], lw=1.5, ms=5.5, label="Min within-module r", zorder=3)
    ax1.plot(ks, off, "-d", color=PALETTE[1], lw=1.3, ms=5.0, label="Mean between-module r", zorder=3)
    ax1.axhline(float(sc["min_within_r"]), color=PALETTE[2], ls="--", lw=0.85, alpha=0.65, label=f"Within-r thr ({sc['min_within_r']:.2f})")
    for kv, ok in zip(ks, passed):
        if ok:
            ax1.scatter([kv], [dr[ks == kv][0]], s=46, facecolors="none", edgecolors=SHARED_COLOR, lw=1.1, zorder=4)
    ax1.set_xticks(ks)
    ax1.set_xlabel(xlabel if xlabel is not None else "Candidate K (archetypes)", fontsize=9.0, color=INK_MAIN)
    ax1.set_ylabel(yl1 if yl1 is not None else "Gene–gene Pearson r", fontsize=9.0, color=INK_MAIN)
    ax1.set_title(tt1 if tt1 is not None else "Module cohesion & antagonism across K", fontsize=10.0, color=INK_MAIN)
    ax1.legend(frameon=False, fontsize=7.6, loc="best")
    _style_ax(ax1)

    if title:
        fig.suptitle(title, fontsize=10.8, color=INK_MAIN, y=1.02)
    return _finish(fig, (ax0, ax1), True, save, show)


def cell_simplex(
    adata,
    vertices: Optional[Sequence[Union[int, str]]] = None,
    color: Optional[str] = None,
    s: float = 10.0,
    alpha: float = 0.80,
    cmap: str = "viridis",
    show_edges: bool = True,
    show_vertices: bool = True,
    legend: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    zlabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Single clean Cell Simplex plot on any 3 vertices (2D) or 4 vertices (3D).
    - `color=None` colors cells by simplex leaf vertex (`simplex_leaf`).
    - `color="clusters"` (or any `adata.obs` column, gene name, vertex name, or clade ID) colors cells accordingly.
    """
    info = _ensure_simplex(adata, key=key)
    sel = _resolve_vertices(adata, vertices, key=key)
    vnames = list(info["vertex_names"])
    K = int(info["k"])
    is_3d = len(sel) == 4
    ckind, cvals, cats, clbl = _resolve_cell_color(adata, color, key=key)

    created = ax is None
    if created:
        if is_3d:
            fig = plt.figure(figsize=figsize or (5.6, 4.9), dpi=150)
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig, ax = plt.subplots(figsize=figsize or (5.2, 4.6), dpi=150)
    else:
        fig = ax.figure

    if not is_3d:
        sl = _project_slice_2d(adata, sel, key=key)
        C2, V2, mass = sl["C_2d"], sl["V_cell"], sl["in_plane_mass"]
        active = mass >= 0.35 if K > 3 else np.ones(adata.n_obs, dtype=bool)
        bg = ~active

        if bg.any():
            ax.scatter(C2[bg, 0], C2[bg, 1], s=s * 0.55, c="#e5e7eb", alpha=0.35, lw=0, rasterized=True, zorder=1)

        if ckind == "categorical":
            # Keep vertex color consistent when plotting default simplex_leaf
            if clbl == "simplex_leaf":
                col_map = {i: PALETTE[i % len(PALETTE)] for i in range(len(cats))}
            else:
                col_map = {i: PALETTE[i % len(PALETTE)] for i in range(len(cats))}
            for ci, cname in enumerate(cats):
                m = active & (cvals == ci)
                if not m.any():
                    continue
                ax.scatter(
                    C2[m, 0], C2[m, 1], s=s, c=col_map[ci], alpha=alpha, lw=0,
                    label=cname, rasterized=True, zorder=3,
                )
            if legend:
                ax.legend(
                    frameon=False, fontsize=7.8, markerscale=1.4,
                    loc="center left", bbox_to_anchor=(1.01, 0.5),
                )
        else:
            order = np.argsort(cvals[active])
            idx_act = np.where(active)[0][order]
            sc = ax.scatter(
                C2[idx_act, 0], C2[idx_act, 1], s=s, c=cvals[idx_act], cmap=cmap,
                alpha=alpha, lw=0, rasterized=True, zorder=3,
            )
            cb = fig.colorbar(sc, ax=ax, fraction=0.038, pad=0.02)
            cb.ax.tick_params(colors=INK_MAIN, labelsize=7.5)
            cb.set_label(clbl, fontsize=8.2, color=INK_MAIN)

        if show_edges:
            tri = np.vstack([V2, V2[0]])
            ax.plot(tri[:, 0], tri[:, 1], color="#000000", lw=1.0, ls="-", alpha=0.55, zorder=4)
        if show_vertices:
            for loc_i, k_idx in enumerate(sel):
                vx, vy = V2[loc_i]
                col_v = PALETTE[k_idx % len(PALETTE)]
                ax.scatter([vx], [vy], s=68, c=col_v, edgecolor="#ffffff", lw=1.1, zorder=6)
                r = np.hypot(vx, vy) + 1e-8
                ax.text(
                    vx * 1.24, vy * 1.24, vnames[k_idx],
                    fontsize=9.2, fontweight="semibold", color=col_v, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.80),
                    zorder=7,
                )
        x_lo = min(float(np.quantile(C2[active, 0], 0.003)), float(V2[:, 0].min()))
        x_hi = max(float(np.quantile(C2[active, 0], 0.997)), float(V2[:, 0].max()))
        y_lo = min(float(np.quantile(C2[active, 1], 0.003)), float(V2[:, 1].min()))
        y_hi = max(float(np.quantile(C2[active, 1], 0.997)), float(V2[:, 1].max()))
        pad_x = 0.25 * (x_hi - x_lo + 1e-6)
        pad_y = 0.25 * (y_hi - y_lo + 1e-6)
        ax.set_xlim(x_lo - pad_x, x_hi + pad_x)
        ax.set_ylim(y_lo - pad_y, y_hi + pad_y)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(xlabel if xlabel is not None else "Axis 1", fontsize=8.8, color=INK_MAIN)
        ax.set_ylabel(ylabel if ylabel is not None else "Axis 2", fontsize=8.8, color=INK_MAIN)
        _style_ax(ax, hide_ticks=False)
    else:
        sl = _project_slice_3d(adata, sel, key=key)
        C3, V3, mass = sl["C_3d"], sl["V_cell"], sl["in_plane_mass"]
        active = mass >= 0.35 if K > 4 else np.ones(adata.n_obs, dtype=bool)
        if (~active).any():
            ax.scatter(C3[~active, 0], C3[~active, 1], C3[~active, 2], s=s * 0.4, c="#e5e7eb", alpha=0.25, depthshade=False)
        if ckind == "categorical":
            for ci, cname in enumerate(cats):
                m = active & (cvals == ci)
                if not m.any():
                    continue
                ax.scatter(C3[m, 0], C3[m, 1], C3[m, 2], s=s, c=PALETTE[ci % len(PALETTE)], alpha=alpha, label=cname, depthshade=False)
            if legend:
                ax.legend(frameon=False, fontsize=7.5, markerscale=1.3, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        else:
            sc = ax.scatter(C3[active, 0], C3[active, 1], C3[active, 2], s=s, c=cvals[active], cmap=cmap, alpha=alpha, depthshade=False)
            cb = fig.colorbar(sc, ax=ax, fraction=0.036, pad=0.06)
            cb.ax.tick_params(colors=INK_MAIN, labelsize=7.5)
            cb.set_label(clbl, fontsize=8.0, color=INK_MAIN)
        if show_edges:
            for a in range(4):
                for b in range(a + 1, 4):
                    ax.plot([V3[a, 0], V3[b, 0]], [V3[a, 1], V3[b, 1]], [V3[a, 2], V3[b, 2]], color="#000000", lw=0.9, alpha=0.50)
        if show_vertices:
            for loc_i, k_idx in enumerate(sel):
                vx, vy, vz = V3[loc_i]
                col_v = PALETTE[k_idx % len(PALETTE)]
                ax.scatter([vx], [vy], [vz], s=60, c=col_v, edgecolor="#ffffff", lw=0.9, depthshade=False)
                ax.text(vx * 1.12, vy * 1.12, vz * 1.12, vnames[k_idx], fontsize=8.8, color=col_v)
        ax.set_xlabel(xlabel if xlabel is not None else "Axis 1", fontsize=7.8, color=INK_MAIN)
        ax.set_ylabel(ylabel if ylabel is not None else "Axis 2", fontsize=7.8, color=INK_MAIN)
        ax.set_zlabel(zlabel if zlabel is not None else "Axis 3", fontsize=7.8, color=INK_MAIN)
        ax.tick_params(colors=INK_MAIN, labelsize=7.0)

    sub_lbl = " / ".join(vnames[k] for k in sel)
    ax.set_title(title if title is not None else f"Cell simplex ({sub_lbl})", fontsize=10.2, color=INK_MAIN, pad=8)
    return _finish(fig, ax, created, save, show)


def gene_cone(
    adata,
    vertices: Optional[Sequence[Union[int, str]]] = None,
    label_genes: bool = False,
    highlight_genes: Optional[Sequence[str]] = None,
    n_label: int = 3,
    show_noise_circle: bool = True,
    show_angles: bool = False,
    s: float = 11.0,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    zlabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Single clean Gene Cone plot on the exact same 3 (2D) or 4 (3D) vertices.
    - Displays the dashed MAD noise-sphere boundary (`show_noise_circle=True`) and pairwise ray angles (`show_angles=True`).
    - By default `label_genes=False` (clean scatter + rays only, NO text clutter!).
    - Set `label_genes=True` to annotate top `n_label` pure & shared-edge genes,
      OR pass `highlight_genes=["Ins1", "Gcg", "Chga"]` to highlight and label only specific genes.
    """
    info = _ensure_simplex(adata, key=key)
    sel = _resolve_vertices(adata, vertices, key=key)
    vnames = list(info["vertex_names"])
    gnames = np.asarray(adata.var_names, dtype=str)
    norms_g = np.asarray(info["norms_g"], dtype=np.float64)
    is_3d = len(sel) == 4
    is_noise, pure_masks, is_shared, is_other = _classify_slice_genes(adata, sel, key=key)

    created = ax is None
    if created:
        if is_3d:
            fig = plt.figure(figsize=figsize or (5.6, 4.9), dpi=150)
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig, ax = plt.subplots(figsize=figsize or (5.2, 4.6), dpi=150)
    else:
        fig = ax.figure

    if not is_3d:
        sl = _project_slice_2d(adata, sel, key=key)
        G2, R2 = sl["G_2d"], sl["R_gene"]
        sub_ang = sl["sub_angles"]

        # Background noise ball & outside-slice genes + dashed MAD noise-sphere circle
        noise_r2d = float(np.percentile(np.linalg.norm(G2[is_noise], axis=1), 98.0)) if is_noise.any() else 0.15
        bg = is_noise | is_other
        ax.scatter(G2[bg, 0], G2[bg, 1], s=s * 0.45, c=NOISE_COLOR, alpha=0.42, lw=0, rasterized=True, zorder=1)
        if show_noise_circle and noise_r2d > 1e-6:
            ax.add_patch(Circle(
                (0.0, 0.0), radius=noise_r2d, facecolor="none",
                edgecolor="#000000", alpha=0.55, lw=0.95, ls="--", zorder=2.5,
            ))

        # Shared parent-face genes in violet
        if is_shared.any():
            ax.scatter(
                G2[is_shared, 0], G2[is_shared, 1], s=s * 1.35, c=SHARED_COLOR,
                alpha=0.82, lw=0, label=f"Shared face ({int(is_shared.sum())})", rasterized=True, zorder=3,
            )

        # Pure ray markers per chosen vertex
        for loc_i, k_idx in enumerate(sel):
            mk = pure_masks[loc_i]
            col_v = PALETTE[k_idx % len(PALETTE)]
            if mk.any():
                ax.scatter(
                    G2[mk, 0], G2[mk, 1], s=s * 1.25, c=col_v, alpha=0.85, lw=0,
                    label=f"{vnames[k_idx]} ({int(mk.sum())})", rasterized=True, zorder=4,
                )

        # Closed-form gene rays + frame limits that NEVER clip real pure/shared/highlighted markers
        sig_mask = is_shared.copy()
        for mk in pure_masks:
            sig_mask |= mk
        if highlight_genes is not None:
            sig_mask |= np.isin(gnames, [str(g) for g in highlight_genes])
        max_sig = float(np.max(np.abs(G2[sig_mask]))) if sig_mask.any() else 0.35
        rad = max(float(np.quantile(np.linalg.norm(G2, axis=1), 0.996)), max_sig * 0.92, noise_r2d * 1.5, 0.35)
        ray_label_pts: List[Tuple[float, float]] = []
        ray_degs: List[float] = []
        for loc_i, k_idx in enumerate(sel):
            col_v = PALETTE[k_idx % len(PALETTE)]
            rv = R2[loc_i]
            rn = float(np.linalg.norm(rv))
            if rn > 1e-8:
                ux, uy = float(rv[0] / rn), float(rv[1] / rn)
                ray_degs.append(float(np.degrees(np.arctan2(uy, ux))) % 360.0)
                tip = np.array([ux, uy]) * (rad * 0.92)
                if show_noise_circle and noise_r2d < rad * 0.85:
                    ax.plot([0.0, noise_r2d * ux], [0.0, noise_r2d * uy], color=col_v, lw=0.85, ls=":", alpha=0.55, zorder=4.5)
                    start_xy = (noise_r2d * ux, noise_r2d * uy)
                else:
                    start_xy = (0.0, 0.0)
                ax.annotate(
                    "", xy=(tip[0], tip[1]), xytext=start_xy,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", color=col_v, lw=1.45),
                    zorder=5,
                )
                lx, ly = float(tip[0] * 1.18), float(tip[1] * 1.18)
                ray_label_pts.append((lx, ly))
                ax.text(
                    lx, ly, vnames[k_idx],
                    fontsize=9.2, fontweight="semibold", color=col_v, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.80),
                    zorder=6,
                )

        # Clean dotted angle arcs right outside the dashed noise circle
        if show_angles and len(ray_degs) == 3:
            rad_arc = min(noise_r2d + 0.09 * rad, rad * 0.52)
            for i_l, j_l in [(0, 1), (0, 2), (1, 2)]:
                a1, a2 = ray_degs[i_l], ray_degs[j_l]
                diff = (a2 - a1) % 360.0
                t1, t2 = (a1, a1 + diff) if diff <= 180.0 else (a2, a2 + (360.0 - diff))
                ax.add_patch(Arc(
                    (0.0, 0.0), 2.0 * rad_arc, 2.0 * rad_arc, angle=0.0,
                    theta1=t1, theta2=t2, color="#000000", alpha=0.55, lw=0.85, ls=":", zorder=4.8,
                ))
                mr = np.deg2rad(0.5 * (t1 + t2))
                ax.text(
                    (rad_arc + 0.09 * rad) * np.cos(mr), (rad_arc + 0.09 * rad) * np.sin(mr),
                    f"{sub_ang[i_l, j_l]:.0f}°", fontsize=7.3, color=INK_MAIN, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.08", fc="#ffffff", ec="none", alpha=0.78), zorder=6.5,
                )

        ax.scatter([0.0], [0.0], s=22, c="#ffffff", edgecolor="#000000", lw=0.9, zorder=6)
        lim = max(rad * 1.22, max_sig * 1.14)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")

        # Optional gene annotations (OFF by default!)
        label_items = []
        if highlight_genes is not None:
            gset = {str(g) for g in highlight_genes}
            for idx_g in np.where(np.isin(gnames, list(gset)))[0]:
                col = SHARED_COLOR if is_shared[idx_g] else INK_MAIN
                for loc_i, k_idx in enumerate(sel):
                    if pure_masks[loc_i][idx_g]:
                        col = PALETTE[k_idx % len(PALETTE)]
                        break
                ax.scatter([G2[idx_g, 0]], [G2[idx_g, 1]], s=34, c=col, edgecolor="#ffffff", lw=0.8, zorder=8)
                label_items.append((G2[idx_g, 0], G2[idx_g, 1], gnames[idx_g], col))
        elif label_genes:
            for loc_i, k_idx in enumerate(sel):
                idx = np.where(pure_masks[loc_i])[0]
                if len(idx) > 0:
                    top = idx[np.argsort(-norms_g[idx])[: int(n_label)]]
                    col_v = PALETTE[k_idx % len(PALETTE)]
                    for g in top:
                        label_items.append((G2[g, 0], G2[g, 1], gnames[g], col_v))
            idx_sh = np.where(is_shared)[0]
            if len(idx_sh) > 0:
                top_sh = idx_sh[np.argsort(-norms_g[idx_sh])[: int(n_label)]]
                for g in top_sh:
                    label_items.append((G2[g, 0], G2[g, 1], gnames[g], SHARED_COLOR))

        if label_items:
            _place_non_overlapping_labels(ax, label_items, ax.get_xlim(), ax.get_ylim(), avoid_pts=ray_label_pts)

        if show_angles and len(ray_degs) != 3:
            a01, a02, a12 = sub_ang[0, 1], sub_ang[0, 2], sub_ang[1, 2]
            ax.text(
                0.02, 0.02, f"Ray angles: {a01:.0f}° · {a02:.0f}° · {a12:.0f}°",
                transform=ax.transAxes, fontsize=7.8, color=INK_SUB,
            )
        ax.legend(frameon=False, fontsize=7.6, markerscale=1.3, loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.set_xlabel(xlabel if xlabel is not None else r"$\mathrm{Corr}(x_g,\ \mathrm{Axis\ 1})$", fontsize=8.8, color=INK_MAIN)
        ax.set_ylabel(ylabel if ylabel is not None else r"$\mathrm{Corr}(x_g,\ \mathrm{Axis\ 2})$", fontsize=8.8, color=INK_MAIN)
        _style_ax(ax, hide_ticks=False)
    else:
        sl = _project_slice_3d(adata, sel, key=key)
        G3, R3 = sl["G_3d"], sl["R_gene"]
        bg = is_noise | is_other
        ax.scatter(G3[bg, 0], G3[bg, 1], G3[bg, 2], s=s * 0.35, c=NOISE_COLOR, alpha=0.25, depthshade=False)
        if is_shared.any():
            ax.scatter(G3[is_shared, 0], G3[is_shared, 1], G3[is_shared, 2], s=s * 1.2, c=SHARED_COLOR, alpha=0.8, label=f"Shared ({int(is_shared.sum())})", depthshade=False)
        for loc_i, k_idx in enumerate(sel):
            mk = pure_masks[loc_i]
            col_v = PALETTE[k_idx % len(PALETTE)]
            if mk.any():
                ax.scatter(G3[mk, 0], G3[mk, 1], G3[mk, 2], s=s * 1.1, c=col_v, alpha=0.85, label=vnames[k_idx], depthshade=False)
        rad = max(float(np.quantile(np.linalg.norm(G3, axis=1), 0.996)), 0.35)
        for loc_i, k_idx in enumerate(sel):
            col_v = PALETTE[k_idx % len(PALETTE)]
            rv = R3[loc_i]
            rn = float(np.linalg.norm(rv))
            if rn > 1e-8:
                tip = (rv / rn) * (rad * 0.92)
                ax.plot([0, tip[0]], [0, tip[1]], [0, tip[2]], color=col_v, lw=1.6)
                ax.text(tip[0] * 1.1, tip[1] * 1.1, tip[2] * 1.1, vnames[k_idx], fontsize=8.8, color=col_v)
        if highlight_genes is not None:
            gset = {str(g) for g in highlight_genes}
            for idx_g in np.where(np.isin(gnames, list(gset)))[0]:
                ax.text(G3[idx_g, 0], G3[idx_g, 1], G3[idx_g, 2], gnames[idx_g], fontsize=7.8, style="italic", color=INK_MAIN)
        ax.set_xlabel(xlabel if xlabel is not None else r"$\mathrm{Corr}(x_g,\ \mathrm{Axis\ 1})$", fontsize=7.8, color=INK_MAIN)
        ax.set_ylabel(ylabel if ylabel is not None else r"$\mathrm{Corr}(x_g,\ \mathrm{Axis\ 2})$", fontsize=7.8, color=INK_MAIN)
        ax.set_zlabel(zlabel if zlabel is not None else r"$\mathrm{Corr}(x_g,\ \mathrm{Axis\ 3})$", fontsize=7.8, color=INK_MAIN)
        ax.tick_params(colors=INK_MAIN, labelsize=7.0)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    sub_lbl = " / ".join(vnames[k] for k in sel)
    ax.set_title(title if title is not None else f"Gene cone ({sub_lbl})", fontsize=10.2, color=INK_MAIN, pad=8)
    return _finish(fig, ax, created, save, show)


def slice(
    adata,
    vertices: Optional[Sequence[Union[int, str]]] = None,
    color: Optional[str] = None,
    label_genes: bool = False,
    highlight_genes: Optional[Sequence[str]] = None,
    n_label: int = 3,
    show_angles: bool = False,
    title: Optional[str] = None,
    titles: Optional[Tuple[Optional[str], Optional[str]]] = None,
    xlabels: Optional[Tuple[Optional[str], Optional[str]]] = None,
    ylabels: Optional[Tuple[Optional[str], Optional[str]]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """Convenience 1x2 side-by-side plot calling `cell_simplex` and `gene_cone` on the same vertices."""
    sel = _resolve_vertices(adata, vertices, key=key)
    is_3d = len(sel) == 4
    if is_3d:
        fig = plt.figure(figsize=figsize or (11.4, 4.9), dpi=150)
        ax0 = fig.add_subplot(121, projection="3d")
        ax1 = fig.add_subplot(122, projection="3d")
    else:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=figsize or (11.0, 4.4), dpi=150)

    t0, t1 = titles if titles is not None else (None, None)
    xl0, xl1 = xlabels if xlabels is not None else (None, None)
    yl0, yl1 = ylabels if ylabels is not None else (None, None)
    cell_simplex(adata, vertices=sel, color=color, xlabel=xl0, ylabel=yl0, title=t0, ax=ax0, key=key, show=False)
    gene_cone(
        adata, vertices=sel, label_genes=label_genes, highlight_genes=highlight_genes,
        n_label=n_label, show_angles=show_angles, xlabel=xl1, ylabel=yl1, title=t1, ax=ax1, key=key, show=False,
    )
    if title:
        fig.suptitle(title, fontsize=11.0, color=INK_MAIN, y=1.02)
    return _finish(fig, (ax0, ax1), True, save, show)


def _ordered_children(nodes: Dict[str, dict], nid: str) -> List[str]:
    """
    Order children of a hierarchy node so direct leaf children sit immediately
    adjacent to their parent clade in both trees and 1D module layouts:
      - At Root: multi-member clades first, then standalone singleton leaves.
      - Inside any clade: direct leaf children first, followed by nested sub-clades.
    """
    children = [str(ch) for ch in nodes[nid]["children"]]
    if nodes[nid]["is_root"]:
        return [c for c in children if not nodes[c]["is_leaf"]] + [c for c in children if nodes[c]["is_leaf"]]
    return [c for c in children if nodes[c]["is_leaf"]] + [c for c in children if not nodes[c]["is_leaf"]]


def _ordered_hierarchy_modules(
    adata,
    include_clades: bool = True,
    include_leaves: bool = True,
    include_cross: Union[bool, int] = True,
    key: str = "simplexcone",
) -> List[Union[int, str]]:
    """Pre-order traversal placing direct leaf children immediately after their parent clade."""
    info = _ensure_simplex(adata, key=key)
    h = info.get("hierarchy", None)
    out: List[Union[int, str]] = []
    if h is not None:
        nodes = h["nodes"]

        def _dfs(nid: str):
            nd = nodes[nid]
            if not nd["is_root"]:
                if nd["is_leaf"] and include_leaves:
                    out.append(nid)
                elif (not nd["is_leaf"]) and include_clades:
                    out.append(nid)
            for ch in _ordered_children(nodes, nid):
                _dfs(ch)

        _dfs("Root")
        cross_ids = list(h["cross_ids"])
        if include_cross is True:
            out.extend(cross_ids)
        elif isinstance(include_cross, int) and include_cross > 0:
            out.extend(cross_ids[: int(include_cross)])
    elif include_leaves:
        out = [f"V{j}" for j in range(int(info["k"]))]
    return out


def _resolve_module_specs(
    adata,
    modules: Optional[Union[str, Sequence[Union[int, str]]]],
    clade: Optional[str],
    include_clades: bool,
    include_leaves: bool,
    include_cross: Union[bool, int],
    key: str = "simplexcone",
) -> List[Union[int, str]]:
    """
    Unified, ergonomic module selector for `gene_corr_heatmap` and `module_score`.
    Supports:
      - `modules=None` -> all hierarchy modules in parent -> direct-leaf -> sub-clade order
      - group keywords: `'all'`, `'clades'`, `'leaves'`, `'cross'`
      - set expressions with `+` / `-`: e.g. `'leaves+C1'`, `'leaves+C1+C2'`, `'leaves+C1+X1'`, `'all-X1'`
      - mixed lists: e.g. `['leaves', 'C1']` (auto-placed in tree order so `C1` sits right above its leaves!)
      - explicit module/gene lists: e.g. `['C1', 'Type_B1', 'Type_B2']` (preserves exact user order!)
    """
    info = _ensure_simplex(adata, key=key)
    h = info.get("hierarchy", None)
    vnames = list(info["vertex_names"])
    clade_ids = list(h["clade_ids"]) if h is not None else []
    cross_ids = list(h["cross_ids"]) if h is not None else []
    var_set = set(map(str, adata.var_names))
    full_order = _ordered_hierarchy_modules(adata, True, True, True, key=key)

    # Case-insensitive lookup for known hierarchy IDs / vertex names (e.g. 'c1' -> 'C1', 'v0' -> 'V0')
    canon_map: Dict[str, str] = {}
    for cid in clade_ids + cross_ids:
        canon_map[cid.lower()] = cid
    for i, vn in enumerate(vnames):
        canon_map[f"v{i}"] = f"V{i}"
        canon_map[vn.lower()] = f"V{i}" if h is not None and f"V{i}" in h["nodes"] else vn

    def _canon_token(tok: Union[int, str], map_vertex_id: bool = False) -> Union[int, str]:
        if isinstance(tok, (int, np.integer)):
            return f"V{int(tok)}" if (map_vertex_id and h is not None and f"V{int(tok)}" in h["nodes"]) else int(tok)
        s = str(tok).strip()
        if map_vertex_id and h is not None and s in vnames:
            vid = f"V{vnames.index(s)}"
            if vid in h["nodes"]:
                return vid
        if s in var_set or s in clade_ids or s in cross_ids or s in vnames or (h is not None and s in h["nodes"]):
            return s
        return canon_map.get(s.lower(), s)

    def _expand_kw(kw: str) -> List[Union[int, str]]:
        k = kw.lower()
        if k == "all":
            return _ordered_hierarchy_modules(adata, True, True, True, key=key)
        if k == "clades":
            return _ordered_hierarchy_modules(adata, True, False, False, key=key)
        if k == "leaves":
            return _ordered_hierarchy_modules(adata, False, True, False, key=key)
        if k == "cross":
            return _ordered_hierarchy_modules(adata, False, False, True, key=key)
        return [_canon_token(kw, map_vertex_id=True)]

    _KWS = {"all", "clades", "leaves", "cross"}

    if modules is None:
        if clade is not None:
            return clade_members(adata, clade, include_parent=True, key=key)
        return _ordered_hierarchy_modules(adata, include_clades, include_leaves, include_cross, key=key)

    # Parse string expressions (e.g., 'leaves+C1', 'leaves + c1 + x1', 'all - X1')
    # Never split exact gene/vertex/clade names that legitimately contain '-' (e.g. 'HLA-DRA')!
    if isinstance(modules, str):
        raw_s = modules.strip()
        if raw_s in var_set or raw_s in clade_ids or raw_s in cross_ids or raw_s in vnames:
            return [raw_s]
        if raw_s.lower() in _KWS:
            return _expand_kw(raw_s)
        if ("+" in raw_s) or ("-" in raw_s):
            import re
            parts = re.split(r"\s*([+-])\s*", raw_s)
            add_items: List[Union[int, str]] = []
            sub_items: set = set()
            op = "+"
            for p in parts:
                if p in ("+", "-"):
                    op = p
                    continue
                if not p:
                    continue
                exp = _expand_kw(p)
                if op == "+":
                    add_items.extend(exp)
                else:
                    sub_items.update(exp)
            kept_set = [x for x in add_items if x not in sub_items]
            # Order hierarchy items cleanly in tree order so parents sit immediately before their leaves!
            kept_unique = set(kept_set)
            ordered = [m for m in full_order if m in kept_unique]
            extras = [x for x in kept_set if x not in ordered]
            dedup_extras: List[Union[int, str]] = []
            for x in extras:
                if x not in dedup_extras:
                    dedup_extras.append(x)
            return ordered + dedup_extras
        return [_canon_token(raw_s)]

    # Sequence input: preserve exact user order unless group keywords (e.g. ['leaves', 'C1']) are used
    seq = list(modules)
    has_kw = any(isinstance(x, str) and (x.strip().lower() in _KWS or "+" in x) for x in seq)
    if not has_kw:
        return [_canon_token(x) for x in seq]

    expanded: List[Union[int, str]] = []
    for item in seq:
        if isinstance(item, str) and ("+" in item or "-" in item) and item.strip() not in var_set:
            expanded.extend(_resolve_module_specs(adata, item, None, True, True, True, key=key))
        elif isinstance(item, str) and item.strip().lower() in _KWS:
            expanded.extend(_expand_kw(item.strip()))
        else:
            expanded.append(_canon_token(item, map_vertex_id=True))
    exp_set = set(expanded)
    ordered = [m for m in full_order if m in exp_set]
    extras = []
    for x in expanded:
        if x not in ordered and x not in extras:
            extras.append(x)
    return ordered + extras


def tree(
    adata,
    color_by: Optional[str] = None,
    show_genes: bool = False,
    n_genes: int = 3,
    max_cross: int = 2,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Clean multifurcating simplex-face hierarchy tree + dashed cross-lineage strip.
    - `show_genes=False` (default): minimal, crisp node cards without gene-name clutter.
    - `show_genes=True`: displays top `n_genes` marker genes on every leaf, parent clade, and cross-program.
    - `color_by="clusters"`: optionally shows the dominant annotation per leaf from `adata.obs[color_by]`.
    """
    info = _ensure_simplex(adata, key=key)
    h = _ensure_hierarchy(adata, key=key)
    nodes = h["nodes"]
    vnames = list(info["vertex_names"])
    gnames = np.asarray(adata.var_names, dtype=str)
    H = np.asarray(adata.obsm["X_simplex"])
    pred = np.argmax(H, axis=1)
    n_total = adata.n_obs
    ref_arr = adata.obs[color_by].astype(str).to_numpy() if (color_by is not None and color_by in adata.obs) else None

    # Compute tree depth & x coordinates
    depth_of: Dict[str, int] = {}
    def calc_depth(nid: str, d: int):
        depth_of[nid] = d
        for ch in nodes[nid]["children"]:
            calc_depth(ch, d + 1)
    calc_depth("Root", 0)
    max_d = max(depth_of.values())

    leaf_x = [0]
    coords: Dict[str, Tuple[float, float]] = {}
    def assign_xy(nid: str) -> float:
        nd = nodes[nid]
        if nd["is_leaf"]:
            x = float(leaf_x[0])
            leaf_x[0] += 1
            coords[nid] = (x, float(-max_d))
            return x
        cxs = [assign_xy(ch) for ch in _ordered_children(nodes, nid)]
        x = 0.5 * (min(cxs) + max(cxs))
        coords[nid] = (x, float(-depth_of[nid]))
        return x
    assign_xy("Root")
    n_leaves = max(leaf_x[0], 1)

    branch_col: Dict[str, str] = {}
    for bi, top_id in enumerate(_ordered_children(nodes, "Root")):
        col = PALETTE[bi % len(PALETTE)]
        def mark_c(nid: str, c: str):
            branch_col[nid] = c
            for ch in nodes[nid]["children"]:
                mark_c(ch, c)
        mark_c(top_id, col)

    show_cross = [
        h["cross_programs"][xid]
        for xid in list(h["cross_ids"])[: int(max_cross)]
        if len(h["cross_programs"][xid]["genes"]) >= 2
    ]
    extra_bot = 0.54 * len(show_cross) if show_cross else 0.0

    created = ax is None
    if created:
        if figsize is None:
            figsize = (max(1.55 * n_leaves, 9.6), max(1.55 * (max_d + 1) + 0.85 * len(show_cross), 5.2))
        fig, ax = plt.subplots(figsize=figsize, dpi=160)
    else:
        fig = ax.figure

    box_w = 0.86
    box_h = 0.48 if show_genes else 0.40

    # Orthogonal connectors
    for nid, nd in nodes.items():
        if len(nd["children"]) == 0:
            continue
        px, py = coords[nid]
        child_ys = [coords[c][1] for c in nd["children"]]
        ym = 0.5 * (py - box_h * 0.5 + max(child_ys) + box_h * 0.5)
        for ch in nd["children"]:
            cx, cy = coords[ch]
            col = branch_col.get(ch, SPINE_COL)
            ax.plot(
                [px, px, cx, cx], [py - box_h * 0.5, ym, ym, cy + box_h * 0.5],
                color=col, lw=1.15, alpha=0.80, solid_joinstyle="round", zorder=2,
            )

    # Node cards
    for nid, nd in nodes.items():
        x, y = coords[nid]
        if nd["is_root"]:
            w_cur = min(box_w * 2.1, max(1.6, 0.28 * n_leaves))
            ax.add_patch(FancyBboxPatch(
                (x - w_cur / 2, y - box_h / 2), w_cur, box_h,
                boxstyle="round,pad=0.02,rounding_size=0.07",
                facecolor="#1f2937", edgecolor="#1f2937", lw=0.9, zorder=4,
            ))
            ax.text(x, y + 0.075, f"Root · {n_total:,} cells", fontsize=8.8, color="#ffffff", ha="center", va="center", zorder=5)
            ax.text(x, y - 0.085, f"K={info['k']} · {len(nd['children'])}-way split", fontsize=7.5, color="#d1d5db", ha="center", va="center", zorder=5)
        elif nd["is_leaf"]:
            k = int(nd["vertex_index"])
            m = (pred == k)
            cnt = int(m.sum())
            pct = 100.0 * cnt / max(n_total, 1)
            is_rare = pct < 4.5
            ec = "#d97706" if is_rare else branch_col.get(nid, PALETTE[k % len(PALETTE)])
            fc = "#fffbeb" if is_rare else "#ffffff"
            ax.add_patch(FancyBboxPatch(
                (x - box_w / 2, y - box_h / 2), box_w, box_h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=fc, edgecolor=ec, lw=1.1 if is_rare else 0.9, zorder=4,
            ))
            hdr = vnames[k]
            if ref_arr is not None and cnt > 0:
                u, c = np.unique(ref_arr[m], return_counts=True)
                dom = u[int(np.argmax(c))]
                if dom != hdr:
                    hdr = f"{hdr} ({dom})"
            if len(hdr) > 16:
                hdr = hdr[:15] + "…"
            if show_genes:
                ax.text(x, y + 0.135, hdr, fontsize=7.6, color="#b45309" if is_rare else ec, ha="center", va="center", zorder=5)
                top_g = ", ".join(gnames[nd["genes"][: min(2, n_genes)]]) if len(nd["genes"]) else "—"
                if len(top_g) > 17:
                    top_g = top_g[:16] + "…"
                ax.text(x, y + 0.0, top_g, fontsize=7.2, style="italic", color=INK_MAIN, ha="center", va="center", zorder=5)
                ax.text(x, y - 0.135, f"n={cnt} ({pct:.1f}%)", fontsize=6.8, color=INK_SUB, ha="center", va="center", zorder=5)
            else:
                ax.text(x, y + 0.075, hdr, fontsize=8.0, color="#b45309" if is_rare else ec, ha="center", va="center", zorder=5)
                ax.text(x, y - 0.085, f"n={cnt} ({pct:.1f}%)", fontsize=7.0, color=INK_SUB, ha="center", va="center", zorder=5)
        else:
            w_cur = max(box_w * 1.35, min(box_w * 2.0, 0.40 * len(nd["support"])))
            ax.add_patch(FancyBboxPatch(
                (x - w_cur / 2, y - box_h / 2), w_cur, box_h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#faf5ff", edgecolor=SHARED_COLOR, lw=0.95, zorder=4,
            ))
            hdr = f"{nid} · {len(nd['children'])}-way"
            if show_genes:
                ax.text(x, y + 0.135, hdr, fontsize=7.8, color=SHARED_COLOR, ha="center", va="center", zorder=5)
                top_g = ", ".join(gnames[nd["genes"][: int(n_genes)]]) if len(nd["genes"]) else "—"
                if len(top_g) > 25:
                    top_g = top_g[:24] + "…"
                ax.text(x, y + 0.0, top_g, fontsize=7.2, style="italic", color=INK_MAIN, ha="center", va="center", zorder=5)
                ax.text(x, y - 0.135, f"{nd['n_genes']}g · r={nd['within_r']:.2f}", fontsize=6.9, color=INK_SUB, ha="center", va="center", zorder=5)
            else:
                ax.text(x, y + 0.075, hdr, fontsize=8.2, color=SHARED_COLOR, ha="center", va="center", zorder=5)
                ax.text(x, y - 0.085, f"{nd['n_genes']} shared genes · r={nd['within_r']:.2f}", fontsize=7.0, color=INK_SUB, ha="center", va="center", zorder=5)

    # Dashed cross-lineage combinatorial programs underneath leaves
    for ci, cp in enumerate(show_cross):
        y_arc = -max_d - 0.54 - 0.44 * ci
        xs = sorted(coords[f"V{int(k)}"][0] for k in cp["support"])
        ax.plot([xs[0], xs[-1]], [y_arc, y_arc], color=SHARED_COLOR, lw=1.1, ls="--", alpha=0.82, zorder=3)
        for lx in xs:
            ax.plot([lx, lx], [-max_d - box_h * 0.52, y_arc], color=SHARED_COLOR, lw=0.85, ls=":", alpha=0.72, zorder=3)
            ax.scatter([lx], [y_arc], s=20, color=SHARED_COLOR, edgecolor="#ffffff", lw=0.5, zorder=5)
        mid_x = 0.5 * (xs[0] + xs[-1])
        lbl = f"{cp['id']} · Cross-lineage ({int(cp['n_genes'])}g, r={float(cp['within_r']):.2f})"
        if show_genes and len(cp["genes"]):
            lbl += ": " + ", ".join(gnames[cp["genes"][: int(n_genes)]])
        ax.text(
            mid_x, y_arc - 0.15, lbl,
            fontsize=7.5, style="italic" if show_genes else "normal", color=SHARED_COLOR,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.9), zorder=6,
        )

    ax.set_xlim(-0.72, n_leaves - 0.28)
    ax.set_ylim(-max_d - 0.42 - extra_bot - (0.16 if show_cross else 0.0), 0.42)
    ax.axis("off")
    ax.set_title(title if title is not None else "Multifurcating simplex-face hierarchy", fontsize=10.6, color=INK_MAIN, pad=8)
    return _finish(fig, ax, created, save, show)


def embedding(
    adata,
    color: Union[None, str, Sequence[str]] = None,
    basis: str = "umap",
    components: Tuple[int, int] = (0, 1),
    groups: Optional[Union[str, Sequence[str]]] = None,
    na_color: str = "#e2e8f0",
    s: float = 9.0,
    alpha: float = 0.85,
    cmap: str = "viridis",
    ncols: int = 3,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    titles: Optional[Sequence[Optional[str]]] = None,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Scanpy-style scatter plot on `adata.obsm[f"X_{basis}"]` (e.g. `umap`, `topoforce`, `fle_harmony`, `sc_pca`).
    `color` can be a single string OR a list of strings (any obs column, gene, vertex, clade `C1`, or cross `X1`).
    `components` selects which 2 axes of a 2D/3D embedding to display (default `(0, 1)`).
    `groups` highlights only selected categories on a soft grey manifold background (like `sc.pl.embedding(..., groups=...)`).
    """
    bkey = basis if basis in adata.obsm else f"X_{basis}"
    if bkey not in adata.obsm:
        if "X_sc_pca" in adata.obsm:
            bkey = "X_sc_pca"
        else:
            raise KeyError(f"Basis '{basis}' not found in `adata.obsm`. Available: {list(adata.obsm.keys())}")
    c0, c1 = int(components[0]), int(components[1])
    xy = np.asarray(adata.obsm[bkey])[:, [c0, c1]]

    colors = [color] if (color is None or isinstance(color, str)) else list(color)
    n_panels = len(colors)
    created = ax is None
    if created:
        if n_panels == 1:
            fig, axes_arr = plt.subplots(1, 1, figsize=figsize or (4.8, 4.1), dpi=150)
            axes = [axes_arr]
        else:
            nc = min(int(ncols), n_panels)
            nr = int(np.ceil(n_panels / nc))
            fig, axes_grid = plt.subplots(nr, nc, figsize=figsize or (4.3 * nc, 3.7 * nr), dpi=150)
            axes = list(np.asarray(axes_grid).ravel())
            for extra in axes[n_panels:]:
                extra.axis("off")
    else:
        fig = ax.figure
        axes = [ax]

    for idx_p, (panel_ax, col_spec) in enumerate(zip(axes[:n_panels], colors)):
        ckind, cvals, cats, clbl = _resolve_cell_color(adata, col_spec, key=key)
        if ckind == "categorical":
            grp_norm = None
            if groups is not None:
                g_list = [groups] if isinstance(groups, str) else list(groups)
                grp_norm = {str(g).replace("–", "-").strip() for g in g_list}
            bg_mask = cvals < 0
            if grp_norm is not None:
                sel_codes = {ci for ci, cname in enumerate(cats) if cname.replace("–", "-").strip() in grp_norm}
                bg_mask = bg_mask | (~np.isin(cvals, list(sel_codes)))
            else:
                sel_codes = set(range(len(cats)))
            if bg_mask.any():
                panel_ax.scatter(
                    xy[bg_mask, 0], xy[bg_mask, 1], s=s * 0.72, c=na_color, alpha=0.55, lw=0,
                    rasterized=True, zorder=1,
                )
            for ci, cname in enumerate(cats):
                if ci not in sel_codes:
                    continue
                m = cvals == ci
                if not m.any():
                    continue
                panel_ax.scatter(
                    xy[m, 0], xy[m, 1], s=s * (1.35 if grp_norm is not None else 1.0),
                    c=PALETTE[ci % len(PALETTE)], alpha=alpha, lw=0,
                    label=cname, rasterized=True, zorder=3,
                )
            panel_ax.legend(frameon=False, fontsize=7.4, markerscale=1.35, loc="center left", bbox_to_anchor=(1.01, 0.5))
        else:
            order = np.argsort(cvals)
            sc = panel_ax.scatter(
                xy[order, 0], xy[order, 1], s=s, c=cvals[order], cmap=cmap, alpha=alpha, lw=0, rasterized=True,
            )
            cb = fig.colorbar(sc, ax=panel_ax, fraction=0.040, pad=0.02)
            cb.ax.tick_params(colors=INK_MAIN, labelsize=7.4)
        p_title = (
            titles[idx_p] if (titles is not None and idx_p < len(titles) and titles[idx_p] is not None)
            else (title if (title is not None and n_panels == 1) else clbl)
        )
        panel_ax.set_title(p_title, fontsize=9.8, color=INK_MAIN)
        panel_ax.set_xlabel(xlabel if xlabel is not None else f"{bkey} {c0 + 1}", fontsize=8.2, color=INK_MAIN)
        panel_ax.set_ylabel(ylabel if ylabel is not None else f"{bkey} {c1 + 1}", fontsize=8.2, color=INK_MAIN)
        _style_ax(panel_ax, hide_ticks=True)
    if title is not None and n_panels > 1:
        fig.suptitle(title, fontsize=10.8, color=INK_MAIN, y=1.01)

    ret = axes[0] if n_panels == 1 else axes[:n_panels]
    return _finish(fig, ret, created, save, show)


def module_corr(
    adata,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """Simple leaf-module block Pearson correlation matrix."""
    info = _ensure_simplex(adata, key=key)
    B = np.asarray(info["block_corr"])
    vnames = list(info["vertex_names"])
    K = len(vnames)

    created = ax is None
    if created:
        side = max(4.2, 0.48 * K + 1.4)
        fig, ax = plt.subplots(figsize=figsize or (side, side * 0.88), dpi=150)
    else:
        fig = ax.figure

    vmax = max(0.35, float(np.abs(B).max()))
    im = ax.imshow(B, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(vnames, rotation=35, ha="right", fontsize=8.2, color=INK_MAIN)
    ax.set_yticklabels(vnames, fontsize=8.2, color=INK_MAIN)
    for i in range(K):
        for j in range(K):
            val = B[i, j]
            txt_c = "#ffffff" if abs(val) > 0.55 * vmax else INK_MAIN
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=txt_c)
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cb.ax.tick_params(colors=INK_MAIN, labelsize=7.5)
    cb.set_label("Mean gene Pearson r", fontsize=8.2, color=INK_MAIN)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=8.8, color=INK_MAIN)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=8.8, color=INK_MAIN)
    ax.set_title(title if title is not None else "Leaf-module gene correlation matrix", fontsize=10.2, color=INK_MAIN, pad=8)
    return _finish(fig, ax, created, save, show)


def _resolve_gene_module(
    adata,
    spec: Union[int, str],
    key: str = "simplexcone",
) -> Tuple[str, str, np.ndarray, str]:
    """
    Resolve a module selector (`0`, `'V0'`, `'Beta'`, `'C1'`, `'X1'`) into:
      `(display_name, role, gene_indices, strip_color)` where `role` in `{'leaf', 'clade', 'cross'}`.
    Always returns ALL passing genes (`all_genes`) for that module!
    """
    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    h = info.get("hierarchy", None)

    # 1. Vertex index or vertex name
    v_idx = None
    if isinstance(spec, (int, np.integer)):
        v_idx = int(spec)
    elif str(spec) in vnames:
        v_idx = vnames.index(str(spec))
    elif isinstance(spec, str) and spec.startswith("V") and spec[1:].isdigit():
        v_idx = int(spec[1:])

    if v_idx is not None:
        if h is not None and f"V{v_idx}" in h["nodes"]:
            pool = h["nodes"][f"V{v_idx}"]["all_genes"]
        else:
            pool = info["modules_all"][f"V{v_idx}"] if "modules_all" in info else info["modules"][f"V{v_idx}"]
        return vnames[v_idx], "leaf", np.asarray(pool, dtype=np.int64), PALETTE[v_idx % len(PALETTE)]

    s_str = str(spec)
    if h is not None:
        if s_str in h["nodes"] and not h["nodes"][s_str]["is_root"]:
            nd = h["nodes"][s_str]
            pool = nd["all_genes"] if "all_genes" in nd else nd["genes"]
            return s_str, "clade", np.asarray(pool, dtype=np.int64), SHARED_COLOR
        if s_str in h["cross_programs"]:
            cp = h["cross_programs"][s_str]
            pool = cp["all_genes"] if "all_genes" in cp else cp["genes"]
            return s_str, "cross", np.asarray(pool, dtype=np.int64), "#d97706"

    raise KeyError(
        f"Unknown module '{spec}'. Pass a vertex index/name ({vnames}), clade ID (e.g. 'C1'), or cross ID (e.g. 'X1')."
    )


def gene_corr_heatmap(
    adata,
    modules: Optional[Union[str, Sequence[Union[int, str]]]] = None,
    clade: Optional[str] = None,
    within_clade: Optional[str] = None,
    min_cell_weight: float = 0.50,
    include_clades: bool = True,
    include_leaves: bool = True,
    include_cross: Union[bool, int] = 1,
    include_background: Union[bool, int] = False,
    shuffle: bool = False,
    seed: int = 42,
    max_genes_per_module: Optional[int] = None,
    show_gene_names: bool = False,
    show_counts: bool = True,
    cmap: str = "RdBu_r",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    layer: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Gene x Gene Pearson correlation heatmap across selected hierarchy modules (ALL genes by default!).

    Highlights the core hierarchical signature:
      - Parent clade vs its child subtypes -> positive correlation (red blocks)
      - Same-level mutually exclusive siblings / clades -> negative correlation (blue blocks)
      - Cross-lineage combinatorial programs (e.g. X1 Cell Cycle) -> positive off-diagonal bridges
      - Block widths directly reflect true gene counts of each module!

    Optional presentation / diagnostic switches:
      - `include_background=True` (or an integer cap like `200`): appends unassigned background
        (housekeeping + noise) genes at the bottom-right as a neutral `Background` block.
      - `shuffle=True`: randomly permutes the exact same gene set (hiding module annotations) to
        show the raw unordered gene-gene correlation matrix before SimplexCone ordering!
      - `within_clade='C1'`: computes correlation conditioned on cells inside that parent clade,
        revealing sharp negative sibling antagonism.
    """
    from matplotlib.patches import Rectangle

    info = _ensure_simplex(adata, key=key)
    h = info.get("hierarchy", None)
    gnames = np.asarray(adata.var_names, dtype=str)

    # 1. Build ordered module list (supports None, 'leaves', 'leaves+C1', 'all-X1', ['leaves', 'C1'], or explicit list)
    chosen_specs = _resolve_module_specs(
        adata, modules, clade, include_clades, include_leaves, include_cross, key=key,
    )

    # 2. Gather gene indices per module (ALL genes unless max_genes_per_module is specified)
    blocks = []  # (label, role, strip_color, start, end, gene_idx_array)
    all_gene_idx: List[int] = []
    for sp_item in chosen_specs:
        lbl, role, g_arr, scol = _resolve_gene_module(adata, sp_item, key=key)
        if max_genes_per_module is not None:
            g_arr = g_arr[: int(max_genes_per_module)]
        if len(g_arr) == 0:
            continue
        start = len(all_gene_idx)
        all_gene_idx.extend([int(g) for g in g_arr])
        end = len(all_gene_idx)
        blocks.append((lbl, role, scol, start, end, g_arr))

    n_sig_genes = len(all_gene_idx)
    if include_background:
        used_set = set(all_gene_idx)
        bg_idx = [int(g) for g in range(adata.n_vars) if g not in used_set]
        if isinstance(include_background, int) and not isinstance(include_background, bool):
            n_keep_bg = max(0, int(include_background))
            if len(bg_idx) > n_keep_bg:
                rng_bg = np.random.default_rng(int(seed))
                bg_idx = sorted(int(g) for g in rng_bg.choice(bg_idx, size=n_keep_bg, replace=False))
        if bg_idx:
            start = len(all_gene_idx)
            all_gene_idx.extend(bg_idx)
            end = len(all_gene_idx)
            blocks.append(("Background", "background", NOISE_COLOR, start, end, np.asarray(bg_idx, dtype=np.int64)))

    if len(all_gene_idx) < 2:
        raise ValueError("Selected modules contain fewer than 2 genes in total.")

    # 3. Compute exact gene x gene Pearson correlation on selected genes (optionally conditioned on within_clade!)
    X_src = adata.layers[layer] if layer is not None else adata.X
    scope_note = ""
    if within_clade is not None:
        h_req = _ensure_hierarchy(adata, key=key)
        if str(within_clade) not in h_req["nodes"]:
            raise KeyError(f"Unknown `within_clade` '{within_clade}'. Available: {list(h_req['clade_ids'])}")
        sup_c = [int(k) for k in h_req["nodes"][str(within_clade)]["support"]]
        H_all = np.asarray(adata.obsm["X_simplex"])
        cell_mask = H_all[:, sup_c].sum(axis=1) >= float(min_cell_weight)
        cell_idx_c = np.where(cell_mask)[0]
        X_sub = to_dense_float32(X_src[np.ix_(cell_idx_c, all_gene_idx)])
        scope_note = f" · within {within_clade} (n={len(cell_idx_c)})"
    else:
        X_sub = to_dense_float32(X_src[:, all_gene_idx])
    Xc = X_sub - X_sub.mean(axis=0, keepdims=True)
    std = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
    Z = Xc / std
    R = (Z.T @ Z) / np.float32(X_sub.shape[0])
    R = np.clip(R, -1.0, 1.0)
    np.fill_diagonal(R, 1.0)

    n_g = len(all_gene_idx)
    if vmin is None or vmax is None:
        # Compute color scale from signal genes so `shuffle=True` and `shuffle=False` share identical contrast!
        R_ref = R[:n_sig_genes, :n_sig_genes] if n_sig_genes >= 2 else R
        off = R_ref[~np.eye(R_ref.shape[0], dtype=bool)]
        vlim = float(np.clip(np.quantile(np.abs(off), 0.99), 0.35, 0.75)) if off.size else 0.55
        vmin = -vlim if vmin is None else float(vmin)
        vmax = vlim if vmax is None else float(vmax)

    if shuffle:
        rng_sh = np.random.default_rng(int(seed))
        perm = rng_sh.permutation(n_g)
        R = R[np.ix_(perm, perm)]

    created = ax is None
    if created:
        if figsize is None:
            if show_gene_names and not shuffle:
                side = float(np.clip(0.19 * n_g + 2.2, 6.2, 16.0))
            else:
                side = float(np.clip(0.42 * len(blocks) + 4.4, 6.0, 10.2))
            figsize = (side + 0.8, side)
        fig, ax = plt.subplots(figsize=figsize, dpi=160)
    else:
        fig = ax.figure

    im = ax.imshow(R, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")

    # 4. Crisp block dividers + role color strips along top and left edges (omitted when `shuffle=True`)
    if shuffle:
        ax.set_xlim(-0.5, n_g - 0.5)
        ax.set_ylim(n_g - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(xlabel if xlabel is not None else f"Genes (random order, n={n_g})", fontsize=8.8, color=INK_MAIN)
        ax.set_ylabel(ylabel if ylabel is not None else f"Genes (random order, n={n_g})", fontsize=8.8, color=INK_MAIN)
    else:
        strip_w = max(0.022 * n_g, 0.55)
        for bi, (lbl, role, scol, start, end, _) in enumerate(blocks):
            if bi > 0:
                prev_role = blocks[bi - 1][1]
                is_major_border = ((role == "cross") != (prev_role == "cross")) or (role == "background")
                lw = 1.35 if is_major_border else 0.65
                col_ln = "#374151" if is_major_border else "#1f2937"
                alp = 0.85 if is_major_border else 0.35
                ax.axhline(start - 0.5, color=col_ln, lw=lw, alpha=alp, zorder=4)
                ax.axvline(start - 0.5, color=col_ln, lw=lw, alpha=alp, zorder=4)
            # Left & top color bars identifying module role/vertex
            ax.add_patch(Rectangle(
                (-0.5 - strip_w, start - 0.5), strip_w * 0.82, end - start,
                facecolor=scol, edgecolor="none", clip_on=False, zorder=5,
            ))
            ax.add_patch(Rectangle(
                (start - 0.5, -0.5 - strip_w), end - start, strip_w * 0.82,
                facecolor=scol, edgecolor="none", clip_on=False, zorder=5,
            ))

        ax.set_xlim(-0.5 - strip_w, n_g - 0.5)
        ax.set_ylim(n_g - 0.5, -0.5 - strip_w)

        # 5. Clean ticks: module-level labels by default, OR individual gene names when show_gene_names=True
        role_txt_col = {"clade": SHARED_COLOR, "leaf": INK_MAIN, "cross": "#b45309", "background": INK_SUB}
        if show_gene_names:
            fs = float(np.clip(110.0 / max(n_g, 12), 5.2, 8.2))
            tick_lbls = [gnames[g] for g in all_gene_idx]
            ax.set_xticks(range(n_g))
            ax.set_yticks(range(n_g))
            ax.set_xticklabels(tick_lbls, rotation=90, fontsize=fs, style="italic", color=INK_MAIN)
            ax.set_yticklabels(tick_lbls, fontsize=fs, style="italic", color=INK_MAIN)
            ax.tick_params(length=2, width=0.5, pad=3)
            # Subtle module headers along right edge so module groupings stay obvious
            for lbl, role, _, start, end, _ in blocks:
                mid = 0.5 * (start + end - 1)
                tag = f"{lbl} ({end - start})" if show_counts else lbl
                ax.text(
                    n_g + 0.015 * n_g, mid, tag,
                    fontsize=7.6, color=role_txt_col[role], ha="left", va="center", clip_on=False,
                )
        else:
            raw_mids = [0.5 * (s + e - 1) for _, _, _, s, e, _ in blocks]
            # Gently nudge ultra-narrow adjacent module labels so labels never collide on 1,500+ gene heatmaps
            min_gap = max(0.032 * n_g, 1.0)
            mids = list(raw_mids)
            for _ in range(10):
                for i in range(1, len(mids)):
                    if mids[i] - mids[i - 1] < min_gap:
                        d = 0.5 * (min_gap - (mids[i] - mids[i - 1]))
                        mids[i - 1] = max(0.0, mids[i - 1] - d)
                        mids[i] = min(float(n_g - 1), mids[i] + d)
            fs_blk = 7.4 if len(blocks) >= 12 else 8.2
            lbls = [f"{lbl} ({e - s})" if show_counts else lbl for lbl, _, _, s, e, _ in blocks]
            ax.set_xticks(mids)
            ax.set_yticks(mids)
            ax.set_xticklabels(lbls, rotation=42, ha="right", fontsize=fs_blk)
            ax.set_yticklabels(lbls, fontsize=fs_blk)
            for tick, (_, role, _, _, _, _) in zip(ax.get_xticklabels(), blocks):
                tick.set_color(role_txt_col[role])
            for tick, (_, role, _, _, _, _) in zip(ax.get_yticklabels(), blocks):
                tick.set_color(role_txt_col[role])
            ax.tick_params(length=0, pad=5)
        if xlabel is not None:
            ax.set_xlabel(xlabel, fontsize=8.8, color=INK_MAIN)
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=8.8, color=INK_MAIN)

    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.14 if (show_gene_names and not shuffle) else 0.03)
    cb.ax.tick_params(colors=INK_MAIN, labelsize=7.6)
    cb.set_label("Gene–gene Pearson r", fontsize=8.4, color=INK_MAIN)

    if shuffle:
        default_t = f"Raw unordered gene-gene correlation{scope_note}"
    else:
        default_t = f"Gene-gene correlation hierarchy{scope_note}"
    ax.set_title(title if title is not None else default_t, fontsize=10.4, color=INK_MAIN, pad=12)
    return _finish(fig, ax, created, save, show)


def module_score(
    adata,
    modules: Optional[Union[str, Sequence[Union[int, str]]]] = None,
    clade: Optional[str] = None,
    basis: str = "umap",
    include_clades: bool = True,
    include_leaves: bool = True,
    include_cross: Union[bool, int] = True,
    max_genes: Optional[int] = None,
    s: float = 9.0,
    alpha: float = 0.88,
    cmap: str = "viridis",
    ncols: int = 4,
    components: Tuple[int, int] = (0, 1),
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    titles: Optional[Sequence[Optional[str]]] = None,
    title: Optional[str] = None,
    layer: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Standalone gene-module expression score plot on any 2D/3D embedding (`basis='umap'`, `'topoforce'`, `'fle_harmony'`, `'sc_pca'`).

    Ideal for visually checking hierarchical containment on the cell embedding:
      - `sx.pl.module_score(adata, basis='umap')` -> plots ALL modules (clades + leaves + cross programs) in exact tree order!
      - `sx.pl.module_score(adata, modules='clades' | 'leaves' | 'cross' | 'all')` -> convenient group shortcuts.
      - `sx.pl.module_score(adata, clade='C4')` -> plots parent clade `C4` gene score alongside all its child subtypes!
      - `sx.pl.module_score(adata, modules=['C5', 'V1', 'V5', 'C6', 'V0', 'V8', 'X1'])` -> custom clades, leaves, cross-lineage, or individual genes!
    """
    info = _ensure_simplex(adata, key=key)
    h = info.get("hierarchy", None)

    bkey = basis if basis in adata.obsm else f"X_{basis}"
    if bkey not in adata.obsm:
        if "X_sc_pca" in adata.obsm:
            bkey = "X_sc_pca"
        else:
            raise KeyError(f"Basis '{basis}' not found in `adata.obsm`. Available: {list(adata.obsm.keys())}")
    c0, c1 = int(components[0]), int(components[1])
    xy = np.asarray(adata.obsm[bkey])[:, [c0, c1]]

    # Resolve target list cleanly (supports None, 'leaves', 'leaves+C1', 'all-X1', ['leaves', 'C1'], or explicit list)
    targets = _resolve_module_specs(
        adata, modules, clade, include_clades, include_leaves, include_cross, key=key,
    )
    if not targets:
        targets = list(info["vertex_names"])

    n_panels = len(targets)
    created = ax is None
    if created:
        if n_panels == 1:
            fig, axes_arr = plt.subplots(1, 1, figsize=figsize or (4.6, 4.0), dpi=150)
            axes = [axes_arr]
        else:
            nc = min(int(ncols), n_panels)
            nr = int(np.ceil(n_panels / nc))
            fig, axes_grid = plt.subplots(nr, nc, figsize=figsize or (3.85 * nc, 3.45 * nr), dpi=150)
            axes = list(np.asarray(axes_grid).ravel())
            for extra in axes[n_panels:]:
                extra.axis("off")
    else:
        fig = ax.figure
        axes = [ax]

    clade_set = set(list(h["clade_ids"])) if h is not None else set()
    cross_set = set(list(h["cross_ids"])) if h is not None else set()

    for idx_p, (panel_ax, tgt) in enumerate(zip(axes[:n_panels], targets)):
        vals, n_g, lbl = score_module(adata, tgt, max_genes=max_genes, layer=layer, key=key)
        order = np.argsort(vals)
        lo = float(np.quantile(vals, 0.01))
        hi = float(np.quantile(vals, 0.99))
        if hi <= lo + 1e-8:
            lo, hi = float(vals.min()), float(vals.max()) + 1e-6
        sc = panel_ax.scatter(
            xy[order, 0], xy[order, 1], s=s, c=vals[order], cmap=cmap,
            vmin=lo, vmax=hi, alpha=alpha, lw=0, rasterized=True,
        )
        cb = fig.colorbar(sc, ax=panel_ax, fraction=0.042, pad=0.02)
        cb.ax.tick_params(colors=INK_MAIN, labelsize=7.2)

        t_col = SHARED_COLOR if lbl in clade_set else ("#b45309" if lbl in cross_set else INK_MAIN)
        default_t = f"{lbl} ({n_g}g)" if n_g > 1 else lbl
        t_txt = (
            titles[idx_p] if (titles is not None and idx_p < len(titles) and titles[idx_p] is not None)
            else (title if (title is not None and n_panels == 1) else default_t)
        )
        panel_ax.set_title(t_txt, fontsize=9.8, color=t_col)
        panel_ax.set_xlabel(xlabel if xlabel is not None else f"{bkey} {c0 + 1}", fontsize=8.0, color=INK_MAIN)
        panel_ax.set_ylabel(ylabel if ylabel is not None else f"{bkey} {c1 + 1}", fontsize=8.0, color=INK_MAIN)
        _style_ax(panel_ax, hide_ticks=True)
    if title is not None and n_panels > 1:
        fig.suptitle(title, fontsize=10.8, color=INK_MAIN, y=1.01)

    ret = axes[0] if n_panels == 1 else axes[:n_panels]
    return _finish(fig, ret, created, save, show)


def cell_states(
    adata,
    basis: str = "umap",
    components: Tuple[int, int] = (0, 1),
    s: float = 9.0,
    alpha: float = 0.85,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    titles: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (13.4, 3.8),
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    3-panel visualization of the Simplex Dirichlet Mixture Model (`sx.tl.cell_states`):
      - Panel 1: MAP cell state (`Stable` / `Transition` / `Interior`)
      - Panel 2: Posterior probability of Stable state (`prob_stable`)
      - Panel 3: Posterior probability of Transition + Interior (`1 - prob_stable` / `prob_transition`)
    """
    _ensure_simplex(adata, key=key)
    if "cell_state" not in adata.obs:
        raise KeyError("Run `sx.tl.cell_states(adata)` first.")

    bkey = basis if basis in adata.obsm else f"X_{basis}"
    if bkey not in adata.obsm:
        bkey = "X_sc_pca"
    c0, c1 = int(components[0]), int(components[1])
    xy = np.asarray(adata.obsm[bkey])[:, [c0, c1]]

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=figsize, dpi=150)

    # Panel 1: Discrete MAP states with dedicated semantic colors
    st_arr = adata.obs["cell_state"].astype(str).to_numpy()
    st_cols = {"Stable": "#2563eb", "Transition": "#ea580c", "Interior": "#7c3aed"}
    for st_lbl in ["Stable", "Transition", "Interior"]:
        m = st_arr == st_lbl
        if not m.any():
            continue
        pct = 100.0 * m.sum() / max(len(st_arr), 1)
        ax0.scatter(
            xy[m, 0], xy[m, 1], s=s, c=st_cols[st_lbl], alpha=alpha, lw=0,
            label=f"{st_lbl} ({pct:.1f}%)", rasterized=True,
        )
    tt0, tt1, tt2 = titles if titles is not None else (None, None, None)
    xl = xlabel if xlabel is not None else f"{bkey} {c0 + 1}"
    yl = ylabel if ylabel is not None else f"{bkey} {c1 + 1}"
    ax0.legend(frameon=False, fontsize=8.0, markerscale=1.4, loc="best")
    ax0.set_title(tt0 if tt0 is not None else "Simplex Dirichlet state (MAP)", fontsize=10.0, color=INK_MAIN)
    ax0.set_xlabel(xl, fontsize=8.2, color=INK_MAIN)
    ax0.set_ylabel(yl, fontsize=8.2, color=INK_MAIN)
    _style_ax(ax0, hide_ticks=True)

    # Panel 2: P(Stable | h_i)
    p_st = np.asarray(adata.obs["prob_stable"], dtype=np.float64)
    o1 = np.argsort(p_st)
    sc1 = ax1.scatter(xy[o1, 0], xy[o1, 1], s=s, c=p_st[o1], cmap="viridis", vmin=0.0, vmax=1.0, alpha=alpha, lw=0, rasterized=True)
    cb1 = fig.colorbar(sc1, ax=ax1, fraction=0.042, pad=0.02)
    cb1.ax.tick_params(colors=INK_MAIN, labelsize=7.4)
    ax1.set_title(tt1 if tt1 is not None else "P(Stable | h)", fontsize=10.0, color=INK_MAIN)
    ax1.set_xlabel(xl, fontsize=8.2, color=INK_MAIN)
    ax1.set_ylabel(yl, fontsize=8.2, color=INK_MAIN)
    _style_ax(ax1, hide_ticks=True)

    # Panel 3: P(Transition | h_i)
    p_tr = np.asarray(adata.obs["prob_transition"], dtype=np.float64)
    o2 = np.argsort(p_tr)
    sc2 = ax2.scatter(xy[o2, 0], xy[o2, 1], s=s, c=p_tr[o2], cmap="magma_r", vmin=0.0, vmax=1.0, alpha=alpha, lw=0, rasterized=True)
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.042, pad=0.02)
    cb2.ax.tick_params(colors=INK_MAIN, labelsize=7.4)
    ax2.set_title(tt2 if tt2 is not None else "P(Transition bridge | h)", fontsize=10.0, color=INK_MAIN)
    ax2.set_xlabel(xl, fontsize=8.2, color=INK_MAIN)
    ax2.set_ylabel(yl, fontsize=8.2, color=INK_MAIN)
    _style_ax(ax2, hide_ticks=True)
    if title is not None:
        fig.suptitle(title, fontsize=10.8, color=INK_MAIN, y=1.01)

    return _finish(fig, (ax0, ax1, ax2), True, save, show)


def heatmap(
    adata,
    groupby: Optional[str] = None,
    genes: Optional[Sequence[str]] = None,
    n_genes: int = 5,
    max_cells_per_group: int = 80,
    layer: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """Simple cell x marker gene expression heatmap (z-scored per gene)."""
    grp_col = groupby or ("simplex_leaf" if "simplex_leaf" in adata.obs else None)
    if grp_col is None or grp_col not in adata.obs:
        raise KeyError("Specify `groupby` (an `adata.obs` column) or run `sx.tl.simplex(adata)` first.")

    cats = pd.Categorical(adata.obs[grp_col])
    groups = list(cats.categories)
    codes = np.asarray(cats.codes)

    # Subsample cells cleanly in group order
    cell_idx, group_bounds = [], []
    for gi in range(len(groups)):
        loc = np.where(codes == gi)[0]
        if len(loc) > int(max_cells_per_group):
            step = max(1, len(loc) // int(max_cells_per_group))
            loc = loc[::step][: int(max_cells_per_group)]
        start = len(cell_idx)
        cell_idx.extend(loc.tolist())
        group_bounds.append((start, len(cell_idx), str(groups[gi])))

    # Select marker genes cleanly
    if genes is not None:
        g_idx = [int(adata.var_names.get_loc(g)) for g in genes if g in adata.var_names]
    elif key in adata.uns and "modules" in adata.uns[key]:
        info = adata.uns[key]
        g_idx = []
        for j in range(int(info["k"])):
            g_idx.extend(info["modules"][f"V{j}"][: int(n_genes)])
        if "hierarchy" in info:
            h = info["hierarchy"]
            for cid in list(h["clade_ids"]):
                g_idx.extend([int(g) for g in h["nodes"][cid]["genes"][: int(n_genes)]])
            for xid in list(h["cross_ids"]):
                g_idx.extend([int(g) for g in h["cross_programs"][xid]["genes"][: int(n_genes)]])
        seen = set()
        g_idx = [g for g in g_idx if not (g in seen or seen.add(g))]
    else:
        # Fallback: pick top variance genes per group
        X_all = to_dense_float32(adata.layers[layer] if layer is not None else adata.X)
        g_idx = []
        for gi in range(len(groups)):
            m = codes == gi
            if not m.any():
                continue
            diff = X_all[m].mean(axis=0) - X_all[~m].mean(axis=0)
            g_idx.extend(np.argsort(-diff)[: int(n_genes)].tolist())
        seen = set()
        g_idx = [g for g in g_idx if not (g in seen or seen.add(g))]

    X_sub = to_dense_float32((adata.layers[layer] if layer is not None else adata.X)[np.ix_(cell_idx, g_idx)])
    X_z = (X_sub - X_sub.mean(axis=0, keepdims=True)) / np.maximum(X_sub.std(axis=0, keepdims=True), 1e-8)
    X_z = np.clip(X_z, -2.5, 2.5)

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize or (7.2, 4.4), dpi=150)
    else:
        fig = ax.figure

    im = ax.imshow(X_z, aspect="auto", cmap="viridis", interpolation="nearest")
    for start, end, glbl in group_bounds:
        if start > 0:
            ax.axhline(start - 0.5, color="#ffffff", lw=0.7, alpha=0.85)
    ax.set_yticks([0.5 * (s + e) for s, e, _ in group_bounds])
    ax.set_yticklabels([g for _, _, g in group_bounds], fontsize=8.0, color=INK_MAIN)
    ax.set_xticks([])
    ax.set_xlabel(xlabel if xlabel is not None else f"Genes ({len(g_idx)})", fontsize=8.8, color=INK_MAIN)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=8.8, color=INK_MAIN)
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cb.ax.tick_params(colors=INK_MAIN, labelsize=7.5)
    cb.set_label("z-score", fontsize=8.0, color=INK_MAIN)
    ax.set_title(title if title is not None else f"Expression heatmap by {grp_col}", fontsize=10.2, color=INK_MAIN, pad=8)
    return _finish(fig, ax, created, save, show)


def diagnostics(
    adata,
    color: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (5.2, 4.0),
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """Simple QC diagnostic scatter: Simplex weight entropy vs total_counts (spots doublets & ambient droplets)."""
    _ensure_simplex(adata, key=key)
    ent = np.asarray(adata.obs["simplex_entropy"], dtype=np.float64)
    if "total_counts" not in adata.obs:
        tc = to_dense_float32(adata.X).sum(axis=1).astype(np.float64)
    else:
        tc = np.asarray(adata.obs["total_counts"], dtype=np.float64)

    ckind, cvals, cats, clbl = _resolve_cell_color(adata, color, key=key)
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize, dpi=150)
    else:
        fig = ax.figure

    if ckind == "categorical":
        for ci, cname in enumerate(cats):
            m = cvals == ci
            if not m.any():
                continue
            ax.scatter(ent[m], tc[m], s=9, c=PALETTE[ci % len(PALETTE)], alpha=0.75, lw=0, label=cname, rasterized=True)
        ax.legend(frameon=False, fontsize=7.5, markerscale=1.4, loc="center left", bbox_to_anchor=(1.01, 0.5))
    else:
        sc = ax.scatter(ent, tc, s=9, c=cvals, cmap="viridis", alpha=0.75, lw=0, rasterized=True)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(colors=INK_MAIN, labelsize=7.5)
        cb.set_label(clbl, fontsize=8.0, color=INK_MAIN)

    ax.set_xlabel(xlabel if xlabel is not None else "Simplex weight entropy (0 = pure vertex, 1 = diffuse)", fontsize=8.8, color=INK_MAIN)
    ax.set_ylabel(ylabel if ylabel is not None else "Total UMI counts", fontsize=8.8, color=INK_MAIN)
    ax.set_title(title if title is not None else "Simplex QC diagnostics (entropy vs UMI)", fontsize=10.2, color=INK_MAIN)
    _style_ax(ax)
    return _finish(fig, ax, created, save, show)


def priming_heatmap(
    adata,
    modules: Optional[Sequence[Union[int, str]]] = None,
    module_labels: Optional[Sequence[str]] = None,
    extra_genes: Optional[Sequence[str]] = None,
    obs_strip: Optional[str] = None,
    subset_obs: Optional[Tuple[str, Sequence[str]]] = None,
    reference_obs: Optional[Tuple[str, Sequence[str]]] = None,
    z_thr: float = 0.50,
    min_group_cells: int = 12,
    max_groups: int = 12,
    max_cells_per_group: int = 55,
    max_genes_per_module: int = 30,
    obs_key: Optional[str] = "priming_group",
    cmap: str = "RdBu_r",
    vmin: float = -2.2,
    vmax: float = 2.2,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    layer: Optional[str] = None,
    key: str = "simplexcone",
    show: bool = True,
    save: Optional[str] = None,
):
    """
    Publication-grade Cell x Module multi-priming & hybrid-transition heatmap:
      - Columns: SimplexCone gene-module Z-scores + optional `extra_genes` (e.g., key TFs/epigenetic regulators)
                 + optional categorical `obs_strip` (e.g., `predicted_phase` or `celltype`)
      - Rows   : Cells automatically grouped into Unprimed/Pure single-module states, 2-way Hybrid/Co-primed
                 states, and >=3-way Multi-primed states (plus optional bottom Differentiated Reference rows).
    """
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    K = int(info["k"])

    # 1. Resolve target SimplexCone modules (skip empty modules automatically)
    if modules is None:
        mods_use = [vnames[j] for j in range(K) if len(info["modules"].get(f"V{j}", [])) >= 2][:8]
    else:
        mods_use = list(modules)
    if not mods_use:
        raise ValueError("No valid non-empty modules found for `priming_heatmap`.")

    mod_scores = []
    mod_lbls = []
    for idx_m, tgt in enumerate(mods_use):
        vals, _, lbl = score_module(adata, tgt, max_genes=max_genes_per_module, layer=layer, key=key)
        vals = (vals - vals.mean()) / max(float(vals.std()), 1e-8)
        mod_scores.append(vals)
        mod_lbls.append(str(module_labels[idx_m]) if module_labels is not None else str(lbl))
    Z_mod = np.column_stack(mod_scores)  # (n_cells, M)
    n_mod = Z_mod.shape[1]

    # 2. Optional extra individual genes (Z-scored identically across cells)
    X_src = adata.layers[layer] if layer is not None else adata.X
    eg_names: List[str] = []
    eg_cols = []
    if extra_genes:
        vmap = {str(g): i for i, g in enumerate(adata.var_names)}
        for g in extra_genes:
            if str(g) in vmap:
                col_raw = to_dense_float32(X_src[:, [vmap[str(g)]]]).ravel().astype(np.float64)
                col_z = (col_raw - col_raw.mean()) / max(float(col_raw.std()), 1e-8)
                eg_cols.append(col_z)
                eg_names.append(str(g))
    Z_eg = np.column_stack(eg_cols) if eg_cols else np.empty((adata.n_obs, 0), dtype=np.float64)
    n_eg = Z_eg.shape[1]
    Z_full = np.hstack([Z_mod, Z_eg]) if n_eg > 0 else Z_mod
    n_val_cols = Z_full.shape[1]

    # 3. Optional right categorical strip
    has_strip = obs_strip is not None and obs_strip in adata.obs.columns
    strip_cats: List[str] = []
    strip_codes = None
    strip_cmap_dict: Dict[str, str] = {}
    if has_strip:
        ser = adata.obs[obs_strip].astype(str)
        strip_cats = list(pd.Categorical(ser).categories)
        strip_codes = np.array([strip_cats.index(x) for x in ser], dtype=int)
        # Semantic phase colors if cell-cycle phase column detected
        phase_preset = {"G0": "#4daf4a", "G1": "#4daf4a", "G1/S": "#377eb8", "S": "#377eb8", "G2/M": "#e41a1c", "G2M": "#e41a1c"}
        for ci, cname in enumerate(strip_cats):
            strip_cmap_dict[cname] = phase_preset.get(cname, PALETTE[ci % len(PALETTE)])

    # 4. Determine primary cells (all cells or subset_obs) and standardize Z-scores on primary reference frame
    #    (so progenitor priming bands span the full colormap AND differentiated reference rows saturate crisply!)
    if subset_obs is not None:
        sub_col, sub_vals = subset_obs
        sub_mask = adata.obs[sub_col].astype(str).isin([str(v) for v in sub_vals]).to_numpy()
        prim_idx = np.where(sub_mask)[0]
        mu_m = Z_mod[prim_idx].mean(axis=0, keepdims=True)
        sd_m = np.maximum(Z_mod[prim_idx].std(axis=0, keepdims=True), 1e-8)
        Z_mod = (Z_mod - mu_m) / sd_m
        if n_eg > 0:
            mu_e = Z_eg[prim_idx].mean(axis=0, keepdims=True)
            sd_e = np.maximum(Z_eg[prim_idx].std(axis=0, keepdims=True), 1e-8)
            Z_eg = (Z_eg - mu_e) / sd_e
            Z_full = np.hstack([Z_mod, Z_eg])
        else:
            Z_full = Z_mod
        Z_detect = Z_mod[prim_idx]
    else:
        prim_idx = np.arange(adata.n_obs)
        Z_detect = Z_mod

    # Classify every primary cell by active module combination (Z >= z_thr)
    combo_buckets: Dict[Tuple[int, ...], List[int]] = {}
    for loc_i, cell_i in enumerate(prim_idx):
        act = tuple(int(j) for j in range(n_mod) if Z_detect[loc_i, j] >= float(z_thr))
        combo_buckets.setdefault(act, []).append(int(cell_i))

    # Build ordered row groups: Unprimed/1-module -> 2-way Hybrid -> >=3-way Multi-primed
    def _combo_label(act: Tuple[int, ...]) -> str:
        if len(act) == 0:
            return "Unprimed"
        if len(act) == 1:
            return mod_lbls[act[0]]
        return " - ".join(mod_lbls[j] for j in act)

    # Collapse rare >=3-way combinations into one "Multi-primed (3+)" group if individual triples are small
    kept_combos: List[Tuple[int, Tuple[int, ...], str, List[int]]] = []  # (tier, key, label, cells)
    multi_pool: List[int] = []
    for act, cids in combo_buckets.items():
        if len(act) >= 3:
            if len(cids) >= int(min_group_cells):
                kept_combos.append((3, act, _combo_label(act), cids))
            else:
                multi_pool.extend(cids)
        elif len(cids) >= int(min_group_cells):
            kept_combos.append((len(act), act, _combo_label(act), cids))
    if len(multi_pool) >= max(6, int(min_group_cells) // 2):
        kept_combos.append((3, (999,), "Multi-primed (3+)", multi_pool))

    # Sort cleanly: tier 0 (Unprimed), tier 1 (Pure single-module by module order), tier 2 (2-way by size), tier 3 (3+ multi-primed by size)
    def _sort_key(item):
        tier, act, _, cids = item
        if tier == 0:
            return (0, 0, -len(cids))
        if tier == 1:
            return (1, act[0], -len(cids))
        return (tier, -len(cids), act)

    kept_combos.sort(key=_sort_key)
    # Trim excess groups while keeping all tiers represented cleanly
    if len(kept_combos) > int(max_groups):
        t01 = [g for g in kept_combos if g[0] <= 1]
        t2 = [g for g in kept_combos if g[0] == 2]
        t3 = [g for g in kept_combos if g[0] >= 3]
        keep_n3 = min(len(t3), max(2, int(max_groups) // 4))
        keep_n1 = min(len(t01), max(3, int(max_groups) // 2))
        keep_n2 = max(1, int(max_groups) - keep_n1 - keep_n3)
        kept_combos = t01[:keep_n1] + t2[:keep_n2] + t3[:keep_n3]

    # Save exact 1-to-1 priming group & tier labels back into `adata.obs` so users can immediately plot
    # any heatmap group onto TopoForce/UMAP via `sc.pl.embedding` or `sx.pl.embedding(..., color="priming_group", groups=[...])`!
    if obs_key:
        grp_arr = np.full(adata.n_obs, None, dtype=object)
        tier_arr = np.full(adata.n_obs, None, dtype=object)
        tier_names = {0: "Unprimed", 1: "Single (1)", 2: "2-way Hybrid", 3: "Multi-primed (3+)"}
        grp_cats: List[str] = []
        for tier, _, lbl, cids in kept_combos:
            grp_cats.append(lbl)
            t_lbl = tier_names.get(min(int(tier), 3), "Multi-primed (3+)")
            for ci_cell in cids:
                grp_arr[int(ci_cell)] = lbl
                tier_arr[int(ci_cell)] = t_lbl
        adata.obs[str(obs_key)] = pd.Categorical(grp_arr, categories=grp_cats)
        adata.obs[f"{obs_key}_tier"] = pd.Categorical(
            tier_arr, categories=["Unprimed", "Single (1)", "2-way Hybrid", "Multi-primed (3+)"],
        )
        print(f"[simplexcone.pl.priming_heatmap] added: .obs['{obs_key}', '{obs_key}_tier'] ({len(grp_cats)} groups)")

    # Sample/order cells within each row group
    rng = np.random.default_rng(0)
    top_groups: List[Tuple[str, int, np.ndarray]] = []  # (label, tier, cell_indices)
    for tier, act, lbl, cids in kept_combos:
        arr = np.asarray(cids, dtype=int)
        if len(arr) > int(max_cells_per_group):
            # Take evenly spaced quantiles along primary score to preserve full gradient!
            sc_ord = Z_mod[arr][:, list(act)].mean(axis=1) if (len(act) > 0 and act[0] < n_mod) else Z_mod[arr].max(axis=1)
            ord_idx = np.argsort(-sc_ord)
            pick = np.linspace(0, len(arr) - 1, int(max_cells_per_group), dtype=int)
            arr = arr[ord_idx[pick]]
        else:
            sc_ord = Z_mod[arr][:, list(act)].mean(axis=1) if (len(act) > 0 and act[0] < n_mod) else Z_mod[arr].max(axis=1)
            arr = arr[np.argsort(-sc_ord)]
        top_groups.append((f"{lbl} (n={len(cids)})", tier, arr))

    # 5. Optional bottom Differentiated Reference rows
    ref_groups: List[Tuple[str, np.ndarray]] = []
    if reference_obs is not None:
        rcol, rvals = reference_obs
        rser = adata.obs[rcol].astype(str).to_numpy()
        for rv in rvals:
            cids = np.where(rser == str(rv))[0]
            if len(cids) == 0:
                continue
            if len(cids) > min(24, int(max_cells_per_group)):
                pick = rng.choice(cids, size=min(24, int(max_cells_per_group)), replace=False)
            else:
                pick = cids
            # Sort by max module score
            pick = pick[np.argsort(-Z_mod[pick].max(axis=1))]
            ref_groups.append((str(rv), pick))

    # 6. Build crisp GridSpec layout (1 header row + top_groups + optional divider + ref_groups)
    n_top = len(top_groups)
    n_ref = len(ref_groups)
    n_cols_total = n_val_cols + (1 if has_strip else 0)

    # Row height ratios proportional to compressed cell count (with clean floor so small multi-primed blocks stay clearly readable!)
    row_ratios = [0.42]  # header banner
    for _, _, arr in top_groups:
        row_ratios.append(max(0.55, min(2.2, len(arr) / 24.0)))
    has_divider = n_ref > 0
    if has_divider:
        row_ratios.append(0.32)  # divider label row
        for _, arr in ref_groups:
            row_ratios.append(max(0.50, min(0.95, len(arr) / 26.0)))

    max_lbl_len = max([len(lbl) for lbl, _, _ in top_groups] + [len(rlbl) for rlbl, _ in ref_groups] + [18])
    left_margin = float(np.clip(0.0076 * max_lbl_len + 0.04, 0.22, 0.34))
    total_h = max(4.6, 0.50 * sum(row_ratios) + 0.8)
    total_w = max(8.8, 0.92 * n_val_cols + (1.7 if has_strip else 0.9) + 2.8 + max(0.0, (max_lbl_len - 24) * 0.06))
    fig = plt.figure(figsize=figsize or (total_w, total_h), dpi=160)
    col_ratios = [1.0] * n_val_cols + ([0.62] if has_strip else [])
    gs = GridSpec(
        len(row_ratios), n_cols_total, figure=fig,
        height_ratios=row_ratios, width_ratios=col_ratios,
        hspace=0.14, wspace=0.06,
        left=left_margin, right=0.84 if has_strip else 0.89, top=0.92, bottom=0.05,
    )

    # Header banners
    mod_hdr_cols = ["#2b6cb0", "#c05621", "#6b7280", "#6b46c1", "#0d9488", "#b83280", "#2f855a", "#b7791f", "#4c51bf", "#9b2c2c"]
    for c in range(n_cols_total):
        ax_h = fig.add_subplot(gs[0, c])
        if c < n_mod:
            bg = mod_hdr_cols[c % len(mod_hdr_cols)]
            txt = mod_lbls[c]
            italic = False
        elif c < n_val_cols:
            bg = "#475569"
            txt = eg_names[c - n_mod]
            italic = True
        else:
            bg = "#94a3b8"
            txt = str(obs_strip).replace("predicted_", "").capitalize()
            italic = False
        ax_h.set_facecolor(bg)
        ax_h.text(
            0.5, 0.5, txt, ha="center", va="center", color="#ffffff",
            fontsize=8.0 if len(txt) <= 8 else (6.9 if len(txt) <= 11 else 6.1),
            style="italic" if italic else "normal",
            weight="bold", transform=ax_h.transAxes,
        )
        ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values():
            sp.set_visible(False)

    # Helper to draw one horizontal cell-group row across all columns
    im_ref = None

    def _draw_row(row_i: int, label_txt: str, cell_ids: np.ndarray, label_color: str = INK_MAIN):
        nonlocal im_ref
        # Use within-progenitor standardized Z on modules if subset_obs is active?
        # Keep global Z_full so bottom Differentiated Reference & top progenitors share ONE exact Z-score scale!
        sub_mat = Z_full[cell_ids]
        for c in range(n_val_cols):
            ax_c = fig.add_subplot(gs[row_i, c])
            im_ref = ax_c.imshow(
                sub_mat[:, c : c + 1], aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                interpolation="nearest",
            )
            ax_c.set_xticks([]); ax_c.set_yticks([])
            for sp in ax_c.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.45)
            if c == 0:
                ax_c.set_ylabel(
                    label_txt, rotation=0, ha="right", va="center", labelpad=8,
                    fontsize=8.4, color=label_color,
                )
        if has_strip:
            ax_s = fig.add_subplot(gs[row_i, n_val_cols])
            codes = strip_codes[cell_ids]
            rgb = np.zeros((len(codes), 1, 3), dtype=np.float64)
            from matplotlib.colors import to_rgb
            for ri_s, cd in enumerate(codes):
                rgb[ri_s, 0, :] = to_rgb(strip_cmap_dict[strip_cats[cd]])
            ax_s.imshow(rgb, aspect="auto", interpolation="nearest")
            ax_s.set_xticks([]); ax_s.set_yticks([])
            for sp in ax_s.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.45)

    # Render primary priming groups
    cur_r = 1
    for lbl, tier, arr in top_groups:
        lcol = SHARED_COLOR if tier >= 3 else ("#c2410c" if tier == 2 else INK_MAIN)
        _draw_row(cur_r, lbl, arr, label_color=lcol)
        cur_r += 1

    # Render optional divider + Differentiated Reference rows
    if has_divider:
        ax_div = fig.add_subplot(gs[cur_r, :])
        ax_div.text(
            0.5, 0.5, "— Differentiated Reference —",
            ha="center", va="center", fontsize=8.4, style="italic", color=INK_MAIN,
            transform=ax_div.transAxes,
        )
        ax_div.axis("off")
        cur_r += 1
        for rlbl, rarr in ref_groups:
            _draw_row(cur_r, rlbl, rarr, label_color=INK_MAIN)
            cur_r += 1

    # Colorbar & optional obs_strip legend cleanly positioned on the right
    cax = fig.add_axes([0.875 if has_strip else 0.915, 0.22, 0.016, 0.36])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("Mean Z-score", fontsize=8.5, color=INK_MAIN)
    cb.ax.tick_params(colors=INK_MAIN, labelsize=7.5)

    if has_strip:
        handles = [Patch(facecolor=strip_cmap_dict[c], edgecolor="#cbd5e1", lw=0.5, label=c) for c in strip_cats[:12]]
        fig.legend(
            handles=handles, title=str(obs_strip).replace("predicted_", "").capitalize(),
            frameon=False, fontsize=7.8, title_fontsize=8.6,
            loc="upper left", bbox_to_anchor=(0.865, 0.90),
        )

    if title:
        fig.suptitle(title, fontsize=10.8, color=INK_MAIN, y=0.985)
    if save:
        fig.savefig(save, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    if show:
        plt.show()
        return None
    return fig.axes
