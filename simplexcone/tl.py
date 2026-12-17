"""
Analysis tools (`sx.tl`) operating directly on AnnData (Scanpy-inspired).

Core 3-step workflow:
  1. `sx.pp.prepare(adata)`           # optional zero-HVG prep
  2. `sx.tl.simplex(adata, k=...)`    # Single-SVD + Capped PCHA + Closed-Form Gene Cone + NNLS
  3. `sx.tl.hierarchy(adata)`         # Multifurcating Simplex-Face Hasse Tree + Cross-Lineage + Additive Cells
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from ._core import (
    _centered_sparse_op,
    _col_mean_std,
    block_correlation,
    closed_form_gene_cone,
    extract_multifurcating_hierarchy,
    fit_capped_pcha,
    fit_nnls_attribution,
    fit_simplex_dirichlet_mixture,
    hungarian_stability,
    marchenko_pastur_eigs,
    margin_ratio,
    to_dense_float32,
    unified_svd,
)


def _get_X(adata, layer: Optional[str] = None):
    """Return raw expression matrix (preserving sparse CSR for zero-copy large-atlas scaling)."""
    return adata.layers[layer] if layer is not None else adata.X


def _ensure_simplex(adata, key: str = "simplexcone") -> Dict[str, object]:
    if key not in adata.uns or "k" not in adata.uns[key]:
        raise KeyError(f"Simplex fit not found in `adata.uns['{key}']`. Run `sx.tl.simplex(adata, ...)` first.")
    return adata.uns[key]


def _ensure_hierarchy(adata, key: str = "simplexcone") -> Dict[str, object]:
    info = _ensure_simplex(adata, key=key)
    if "hierarchy" not in info:
        raise KeyError(f"Hierarchy not found in `adata.uns['{key}']`. Run `sx.tl.hierarchy(adata)` first.")
    return info["hierarchy"]


def rmt(
    adata,
    max_pcs: int = 25,
    tw_margin: float = 1.10,
    layer: Optional[str] = None,
    key: str = "simplexcone",
    seed: int = 42,
):
    """
    Marchenko-Pastur spectral null gate (exact on standardized Z without forming p x p matrix R).
    Stores results in `adata.uns[key]["rmt"]`.
    """
    X = _get_X(adata, layer=layer)
    res = marchenko_pastur_eigs(X, max_r=max_pcs, tw_margin=tw_margin, seed=seed)
    adata.uns.setdefault(key, {})
    adata.uns[key]["rmt"] = res
    print(
        f"[simplexcone.tl.rmt] n_sig = {res['n_sig']} above 1.10*MP_edge ({res['threshold']:.2f}); "
        f"suggested n_pcs = {res['suggested_n_pcs']}"
    )
    print(f"  added: .uns['{key}']['rmt']")
    return None


def _build_leaf_modules(
    dW: np.ndarray,
    R2: np.ndarray,
    margin: np.ndarray,
    corr_gH: np.ndarray,
    r2_min: float,
    margin_min: float,
    corr_min: float,
    max_genes_per_mod: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Return `(top_modules, all_modules)` — top `max_genes_per_mod` for block_corr + ALL passing genes."""
    K = dW.shape[1]
    top_mods: List[List[int]] = []
    all_mods: List[List[int]] = []
    for k in range(K):
        mask = (R2 >= r2_min) & (margin[:, k] >= margin_min) & (corr_gH[:, k] >= corr_min)
        idx = np.where(mask)[0]
        if len(idx) > 0:
            order = np.argsort(-(corr_gH[idx, k] * margin[idx, k]))
            idx = idx[order]
        all_mods.append([int(g) for g in idx])
        top_mods.append([int(g) for g in idx[: int(max_genes_per_mod)]])
    return top_mods, all_mods


def simplex(
    adata,
    k: Union[int, str] = "auto",
    n_pcs: Union[int, str] = "auto",
    k_range: Sequence[int] = (2, 3, 4, 5, 6, 7, 8, 9, 10),
    min_vertex_mass: float = 0.006,
    max_vertex_cells: int = 35,
    margin_min: float = 0.67,
    r2_min: float = 0.04,
    corr_min: float = 0.16,
    max_genes_per_mod: int = 20,
    min_within_r: float = 0.15,
    min_mean_stab: float = 0.78,
    min_mod_stab: float = 0.62,
    stability: Optional[bool] = None,
    n_boot: int = 5,
    subsample_frac: float = 0.80,
    n_iter: int = 65,
    n_restarts: int = 3,
    use_rep: Optional[str] = None,
    layer: Optional[str] = None,
    key: str = "simplexcone",
    seed: int = 42,
):
    """
    Core unified Single-SVD Simplex-Cone decomposition directly on AnnData:
      1. Marchenko-Pastur RMT gate (returns k = 0 safely on pure noise)
      2. Single truncated SVD of unstandardized centered X -> cell PCA `X_sc_pca` & gene cone `X_gene_cone`
         (or pass `use_rep="X_pca_harmony"` on multi-batch atlases to fit the cell simplex in a
          batch-corrected low-D representation while still projecting ALL genes of X into the dual cone!)
      3. Capped-Support PCHA cell simplex -> barycentric weights `X_simplex` (H)
      4. Closed-form virtual-marker gene rays + baseline-subtracted NNLS (`W_simplex`, `dW_simplex`)

    Pass `k="auto"` for consensus-stability automatic K selection, or an integer (e.g. `k=10, n_pcs=20`)
    for fast single-pass subtype-resolution fitting (~10s on pancreas).
    """
    X = _get_X(adata, layer=layer)
    n, p = X.shape
    k_fixed = None if (k is None or k == "auto") else int(k)

    # 1. RMT null gate (on X)
    max_r_probe = max(20, (max(k_range) + 4) if k_fixed is None else (k_fixed + 6))
    rmt_res = marchenko_pastur_eigs(X, max_r=max_r_probe, seed=seed)
    adata.uns.setdefault(key, {})
    adata.uns[key]["rmt"] = rmt_res

    if rmt_res["n_sig"] == 0 and use_rep is None:
        adata.uns[key].update({"k": 0, "n_pcs": 0, "vertex_names": [], "modules": []})
        print("[simplexcone.tl.simplex] Marchenko-Pastur null gate triggered -> k = 0 (no significant structure).")
        print(f"  added: .uns['{key}']")
        return None

    # 2. Subspace dimensionality
    if n_pcs == "auto" or n_pcs is None:
        if k_fixed is not None:
            r_use = int(max(min(max(rmt_res["n_sig"], k_fixed + 4), 24), min(k_fixed + 2, 12)))
        else:
            r_use = int(np.clip(rmt_res["n_sig"], 8, 16))
    else:
        r_use = int(n_pcs)

    # 3. Unified Single-SVD (or orthonormalized batch-corrected `use_rep` + exact dual gene projection)
    if use_rep is not None:
        rkey = use_rep if use_rep in adata.obsm else f"X_{use_rep}"
        if rkey not in adata.obsm:
            raise KeyError(f"`use_rep='{use_rep}'` not found in `adata.obsm`. Available: {list(adata.obsm.keys())}")
        Y_ext = np.asarray(adata.obsm[rkey], dtype=np.float64)
        r_use = min(r_use, Y_ext.shape[1], n - 2)
        Y_ext = Y_ext[:, :r_use] - Y_ext[:, :r_use].mean(axis=0, keepdims=True)
        U_ext, S_ext, _ = np.linalg.svd(Y_ext, full_matrices=False)
        keep_r = int(np.sum(S_ext > 1e-8))
        U = U_ext[:, :keep_r].astype(np.float64)
        S = S_ext[:keep_r].astype(np.float64)
        Y_c = U * S[None, :]
        r_use = keep_r
        # Exact dual gene coordinates Y_g = (X_std^T @ U) / sqrt(n) (zero-copy sparse or dense!)
        mean_g, std_g, _ = _col_mean_std(X)
        import scipy.sparse as _sp
        if _sp.issparse(X):
            op = _centered_sparse_op(X.tocsr(), mean_g)
            XtU = op.rmatmat(U).astype(np.float64)
        else:
            Xf = np.asarray(X, dtype=np.float64)
            XtU = (Xf.T @ U) - np.outer(mean_g, U.sum(axis=0))
        Y_g = (XtU / np.sqrt(float(n))) / std_g[:, None]
    else:
        r_use = min(r_use, n - 2, p - 2)
        svd_full = unified_svd(X, n_pcs=r_use, seed=seed)
        Y_c, Y_g, U = svd_full["Y_c"], svd_full["Y_g"], svd_full["U"]

    ks_to_run = (
        [k_fixed]
        if k_fixed is not None
        else [int(kv) for kv in k_range if int(kv) <= min(max(k_range), max(rmt_res["n_sig"], r_use) + 2)]
    )
    if not ks_to_run:
        ks_to_run = [2]

    rng = np.random.default_rng(seed)
    run_stab = ((k_fixed is None) if stability is None else bool(stability)) and (int(n_boot) > 0)
    sub_idx = []
    Y_boots = []
    if run_stab:
        sub_size = max(int(subsample_frac * n), 20)
        sub_idx = [rng.choice(n, size=sub_size, replace=False) for _ in range(int(n_boot))]
        if use_rep is not None:
            Y_boots = [Y_c[idx] - Y_c[idx].mean(axis=0, keepdims=True) for idx in sub_idx]
        else:
            Y_boots = [unified_svd(X[idx], n_pcs=r_use, seed=seed)["Y_c"] for idx in sub_idx]

    candidates: Dict[int, Dict[str, object]] = {}
    for k_cur in ks_to_run:
        H, loss, m_min = fit_capped_pcha(
            Y_c, k=k_cur, min_vertex_mass=min_vertex_mass, max_vertex_cells=max_vertex_cells,
            n_iter=n_iter, n_restarts=n_restarts, seed=seed,
        )
        nnls = fit_nnls_attribution(X, H)
        mods, mods_all = _build_leaf_modules(
            nnls["dW"], nnls["R2"], nnls["margin"], nnls["corr_gH"],
            r2_min=r2_min, margin_min=margin_min, corr_min=corr_min, max_genes_per_mod=max_genes_per_mod,
        )
        B = block_correlation(X, mods)
        stabs = np.full(k_cur, np.nan, dtype=np.float64)
        if run_stab:
            m_full = margin_ratio(nnls["dW"])
            U_full = nnls["dW"] * (m_full >= 0.55)
            U_full = U_full / np.maximum(np.linalg.norm(U_full, axis=0, keepdims=True), 1e-8)
            U_boots = []
            for b, idx_b in enumerate(sub_idx):
                Hb, _, _ = fit_capped_pcha(
                    Y_boots[b], k=k_cur, min_vertex_mass=min_vertex_mass, max_vertex_cells=max_vertex_cells,
                    n_iter=max(40, n_iter - 20), n_restarts=min(2, n_restarts), seed=seed + 100 + b,
                )
                nnls_b = fit_nnls_attribution(X[idx_b], Hb)
                mb = margin_ratio(nnls_b["dW"])
                Ub = nnls_b["dW"] * (mb >= 0.55)
                Ub = Ub / np.maximum(np.linalg.norm(Ub, axis=0, keepdims=True), 1e-8)
                U_boots.append(Ub)
            stabs = hungarian_stability(U_full, U_boots)

        candidates[k_cur] = {
            "k": k_cur, "H": H, "loss": loss, "m_min": m_min,
            "nnls": nnls, "modules": mods, "modules_all": mods_all, "block_corr": B, "stabilities": stabs,
        }

    # Pick chosen k & record complete k_scan diagnostics (for sx.pl.k_selection!)
    k_scan_dict = None
    if k_fixed is not None:
        chosen = candidates[k_fixed]
    else:
        chosen = None
        scan_ks, scan_mst, scan_minst, scan_dr, scan_off, scan_loss, scan_pass = [], [], [], [], [], [], []
        for k_cur in ks_to_run:
            cand = candidates[k_cur]
            B = cand["block_corr"]
            diag = np.diag(B)
            off = B[~np.eye(k_cur, dtype=bool)]
            mean_st = float(np.nanmean(cand["stabilities"]))
            min_st = float(np.nanmin(cand["stabilities"]))
            min_dr = float(diag.min()) if diag.size else 0.0
            mean_off = float(off.mean()) if off.size else 0.0
            ok = (
                (not any(len(m) < 4 for m in cand["modules"]))
                and mean_st >= min_mean_stab
                and min_st >= min_mod_stab
                and min_dr >= min_within_r
                and mean_off < (-0.04 / max(k_cur - 1, 1))
            )
            scan_ks.append(int(k_cur))
            scan_mst.append(mean_st)
            scan_minst.append(min_st)
            scan_dr.append(min_dr)
            scan_off.append(mean_off)
            scan_loss.append(float(cand["loss"]))
            scan_pass.append(bool(ok))
            if ok:
                chosen = cand
        if chosen is None:
            chosen = max(candidates.values(), key=lambda c: float(np.nanmean(c["stabilities"])))
        k_scan_dict = {
            "ks": np.asarray(scan_ks, dtype=np.int64),
            "mean_stab": np.asarray(scan_mst, dtype=np.float64),
            "min_stab": np.asarray(scan_minst, dtype=np.float64),
            "min_diag_r": np.asarray(scan_dr, dtype=np.float64),
            "mean_off_r": np.asarray(scan_off, dtype=np.float64),
            "pcha_loss": np.asarray(scan_loss, dtype=np.float64),
            "passed": np.asarray(scan_pass, dtype=bool),
            "selected_k": int(chosen["k"]),
            "min_mean_stab": float(min_mean_stab),
            "min_mod_stab": float(min_mod_stab),
            "min_within_r": float(min_within_r),
        }

    K = int(chosen["k"])
    H = chosen["H"]
    nnls = chosen["nnls"]
    mods = chosen["modules"]
    mods_all = chosen["modules_all"]
    B = chosen["block_corr"]
    stabs = chosen["stabilities"]
    cone = closed_form_gene_cone(U, Y_c, Y_g, H)

    vertex_names = [f"V{j}" for j in range(K)]

    # Store clean AnnData fields
    adata.obsm["X_sc_pca"] = Y_c.astype(np.float32)
    adata.obsm["X_simplex"] = H.astype(np.float32)
    adata.varm["X_gene_cone"] = Y_g.astype(np.float32)
    adata.varm["W_simplex"] = nnls["W"].astype(np.float32)
    adata.varm["dW_simplex"] = nnls["dW"].astype(np.float32)

    leaf_idx = np.argmax(H, axis=1)
    max_w = H[np.arange(n), leaf_idx]
    H_clip = np.clip(H, 1e-12, 1.0)
    ent = -np.sum(H_clip * np.log(H_clip), axis=1) / max(np.log(float(K)), 1e-8)

    adata.obs["simplex_leaf"] = pd.Categorical([vertex_names[i] for i in leaf_idx], categories=vertex_names)
    adata.obs["simplex_max_weight"] = max_w.astype(np.float32)
    adata.obs["simplex_entropy"] = ent.astype(np.float32)

    gene_leaf = np.full(p, "", dtype=object)
    for j, m_list in enumerate(mods_all):
        for g in m_list:
            gene_leaf[g] = vertex_names[j]
    adata.var["simplex_r2"] = nnls["R2"].astype(np.float32)
    adata.var["simplex_margin"] = nnls["margin"].max(axis=1).astype(np.float32)
    adata.var["simplex_leaf"] = pd.Categorical(gene_leaf)

    # Clear stale hierarchy if simplex was re-fitted
    adata.uns[key].pop("hierarchy", None)
    if k_scan_dict is not None:
        adata.uns[key]["k_scan"] = k_scan_dict
    else:
        adata.uns[key].pop("k_scan", None)
    adata.uns[key].update({
        "k": K,
        "n_pcs": int(r_use),
        "m_min": int(chosen["m_min"]),
        "pcha_loss": float(chosen["loss"]),
        "vertex_names": vertex_names,
        "A_c": cone["A_c"].astype(np.float64),
        "A_g": cone["A_g"].astype(np.float64),
        "ray_angles": cone["ray_angles"].astype(np.float64),
        "noise_floor": float(cone["noise_floor"]),
        "norms_g": cone["norms_g"].astype(np.float64),
        "modules": {f"V{j}": np.asarray(mods[j], dtype=np.int64) for j in range(K)},
        "modules_all": {f"V{j}": np.asarray(mods_all[j], dtype=np.int64) for j in range(K)},
        "block_corr": B.astype(np.float64),
        "stabilities": stabs.astype(np.float64),
        "corr_gH": nnls["corr_gH"].astype(np.float32),
        "margin_min": float(margin_min),
        "r2_min": float(r2_min),
    })

    stab_txt = f", mean_stab={np.nanmean(stabs):.3f}" if not np.all(np.isnan(stabs)) else ""
    print(
        f"[simplexcone.tl.simplex] fitted k={K} archetypes in {r_use} PCs "
        f"(m_min={chosen['m_min']}, diag_r=[{np.diag(B).min():.2f}, {np.diag(B).max():.2f}]{stab_txt})"
    )
    print(
        f"  added: .obs['simplex_leaf', 'simplex_max_weight', 'simplex_entropy'], "
        f".obsm['X_simplex', 'X_sc_pca'], .varm['X_gene_cone', 'W_simplex', 'dW_simplex'], .uns['{key}']"
    )
    return None


def hierarchy(
    adata,
    gene_ratio: float = 2.0,
    cos_min: float = 0.72,
    r2_min: float = 0.03,
    min_face_genes: int = 8,
    min_within_r: float = 0.08,
    min_child_corr: float = 0.03,
    min_leaf_corr: float = 0.15,
    max_ray_cos: float = 0.82,
    max_nested_corr: float = 0.78,
    max_sibling_corr: float = -0.10,
    shadow_overlap: float = 0.70,
    cross_min_genes: int = 12,
    max_genes_per_clade: int = 20,
    commit_ratio: float = 2.0,
    layer: Optional[str] = None,
    key: str = "simplexcone",
):
    """
    Unified Pure-Geometric Dual-Cone Hierarchy (Gene Cone <-> Cell Simplex):
      - Applies one unshifted `2:1` non-negative cone law (`mean_in(W) >= gene_ratio * max_out(W)`)
        with subspace ray cosine alignment (`cos_sub >= cos_min`) and positive dual-cone support
        (`Corr(x_g, h_k) > 0.02` for every k in S) across leaves, clades, and cross-programs.
      - Selects the optimal non-redundant multifurcating tree T via exact L2-energy MWIS with
        ray-angle separation (`max_ray_cos`), leaf inclusion (`min_leaf_corr`), and within-clade
        sibling antagonism (`max_sibling_corr < 0`), isolating orthogonal cross-lineage programs (`X1`, ...).
      - Partitions all eligible signal genes via exact zero-duplicate Spherical Voronoi assignment
        (`argmax cos_W(g, S)`) onto `{Leaves} U {Clades} U {Cross}` -> `adata.var['simplex_module']`.
      - Assigns coupled hierarchical cell labels on the EXACT same tree T via symmetric top-down
        `2:1` commitment (`H_{i, c1} >= commit_ratio * H_{i, c2}` and `>= 0.5 * H_{i, parent}`):
          * `adata.obs['simplex_clade']`   : exact deepest committed node (leaf, internal clade, or Root)
          * `adata.obs['simplex_lineage']` : Level-1 major branch directly beneath Root (or Root)
          * `adata.obsm['X_clade_weights']`: exact additive weights H_{i, C} = sum_{k in C} H_{ik}
    """
    info = _ensure_simplex(adata, key=key)
    K = int(info["k"])
    if K < 2:
        raise ValueError("Cannot build hierarchy when k < 2.")

    X = _get_X(adata, layer=layer)
    H = np.asarray(adata.obsm["X_simplex"], dtype=np.float64)
    W = np.asarray(adata.varm["W_simplex"], dtype=np.float64)
    dW = np.asarray(adata.varm["dW_simplex"], dtype=np.float64)
    R2 = np.asarray(adata.var["simplex_r2"], dtype=np.float64)
    corr_gH = np.asarray(info["corr_gH"], dtype=np.float64) if "corr_gH" in info else None
    norms_g = np.asarray(info["norms_g"], dtype=np.float64) if "norms_g" in info else None
    noise_floor = float(info["noise_floor"]) if "noise_floor" in info else None
    mods = [info["modules"][f"V{j}"] for j in range(K)]
    mods_all = [info["modules_all"][f"V{j}"] for j in range(K)] if "modules_all" in info else mods
    B = np.asarray(info["block_corr"], dtype=np.float64)

    hres = extract_multifurcating_hierarchy(
        X=X, dW=dW, R2=R2, H=H, modules=mods, modules_all=mods_all, block_corr=B,
        corr_gH=corr_gH, W=W, norms_g=norms_g, noise_floor=noise_floor,
        gene_ratio=gene_ratio, cos_min=cos_min, r2_min=r2_min,
        min_face_genes=min_face_genes, min_within_r=min_within_r,
        min_child_corr=min_child_corr, min_leaf_corr=min_leaf_corr,
        max_ray_cos=max_ray_cos, max_nested_corr=max_nested_corr,
        max_sibling_corr=max_sibling_corr, shadow_overlap=shadow_overlap,
        cross_min_genes=cross_min_genes, max_genes_per_clade=max_genes_per_clade,
        commit_ratio=commit_ratio,
    )

    vnames = list(info["vertex_names"])
    id_to_display = {f"V{j}": vnames[j] for j in range(K)}
    clade_ids_l = list(hres["clade_ids"])
    cross_ids_l = list(hres["cross_ids"])

    clade_labels = [id_to_display.get(lbl, lbl) for lbl in hres["cell_clade_ids"]]
    cats_clade = vnames + clade_ids_l + ["Root"]
    adata.obs["simplex_clade"] = pd.Categorical(clade_labels, categories=cats_clade)

    root_children = [str(ch) for ch in hres["nodes"]["Root"]["children"]]
    lineage_cats = [id_to_display.get(ch, ch) for ch in root_children] + ["Root"]
    lineage_labels = [id_to_display.get(lbl, lbl) for lbl in hres["cell_lineage_ids"]]
    adata.obs["simplex_lineage"] = pd.Categorical(lineage_labels, categories=lineage_cats)

    # Sync exact Voronoi gene ownership cleanly to var['simplex_module'] and var['simplex_leaf']
    p = adata.n_vars
    gene_mod = np.full(p, "", dtype=object)
    gene_leaf = np.full(p, "", dtype=object)
    for j in range(K):
        gs_k = hres["nodes"][f"V{j}"]["all_genes"]
        gene_mod[gs_k] = vnames[j]
        gene_leaf[gs_k] = vnames[j]
    for cid in clade_ids_l:
        gene_mod[hres["nodes"][cid]["all_genes"]] = cid
    for xid in cross_ids_l:
        gene_mod[hres["cross_programs"][xid]["all_genes"]] = xid
    adata.var["simplex_leaf"] = pd.Categorical(gene_leaf)
    adata.var["simplex_module"] = pd.Categorical(gene_mod)

    adata.obsm["X_clade_weights"] = hres["X_clade_weights"].astype(np.float32)
    adata.obsm["X_cross_scores"] = hres["X_cross_scores"].astype(np.float32)

    info["hierarchy"] = {
        "nodes": hres["nodes"],
        "clade_ids": hres["clade_ids"],
        "cross_programs": hres["cross_programs"],
        "cross_ids": hres["cross_ids"],
        "gene_ratio": float(gene_ratio),
        "commit_ratio": float(commit_ratio),
        "cos_min": float(cos_min),
    }

    n_clades = len(clade_ids_l)
    n_cross = len(cross_ids_l)
    n_internal = int(sum(lbl in clade_ids_l for lbl in clade_labels))
    n_root = int(sum(lbl == "Root" for lbl in clade_labels))
    print(
        f"[simplexcone.tl.hierarchy] found {n_clades} primary clade(s), "
        f"{n_cross} cross-lineage program(s); cells: {adata.n_obs - n_internal - n_root} leaf, "
        f"{n_internal} internal-clade, {n_root} Root"
    )
    print(
        f"  added: .obs['simplex_clade', 'simplex_lineage'], .var['simplex_module'], "
        f".obsm['X_clade_weights', 'X_cross_scores'], .uns['{key}']['hierarchy']"
    )
    return None


def rename_vertices(
    adata,
    names: Union[Sequence[str], Dict[Union[int, str], str]],
    key: str = "simplexcone",
):
    """
    Assign human-readable biological names to archetype vertices (e.g. `{0: 'Beta', 1: 'Alpha'}`).
    Cleanly updates `obs['simplex_leaf']`, `obs['simplex_clade']`, `var['simplex_leaf']`, and `uns`.
    """
    info = _ensure_simplex(adata, key=key)
    K = int(info["k"])
    old_names = list(info["vertex_names"])
    if isinstance(names, dict):
        new_names = list(old_names)
        for k_ref, val in names.items():
            if isinstance(k_ref, int):
                new_names[k_ref] = str(val)
            elif k_ref in old_names:
                new_names[old_names.index(k_ref)] = str(val)
            elif isinstance(k_ref, str) and k_ref.startswith("V") and k_ref[1:].isdigit():
                new_names[int(k_ref[1:])] = str(val)
            else:
                raise KeyError(f"Unknown vertex reference: {k_ref}")
    else:
        new_names = [str(x) for x in names]
        if len(new_names) != K:
            raise ValueError(f"Expected {K} names, got {len(new_names)}.")

    mapping = dict(zip(old_names, new_names))
    info["vertex_names"] = new_names

    if "simplex_leaf" in adata.obs:
        mapped = [mapping.get(str(x), str(x)) for x in adata.obs["simplex_leaf"]]
        adata.obs["simplex_leaf"] = pd.Categorical(mapped, categories=new_names)

    if "simplex_leaf" in adata.var:
        mapped_g = [mapping.get(str(x), str(x)) for x in adata.var["simplex_leaf"]]
        adata.var["simplex_leaf"] = pd.Categorical(mapped_g)

    if "simplex_module" in adata.var:
        mapped_m = [mapping.get(str(x), str(x)) for x in adata.var["simplex_module"]]
        adata.var["simplex_module"] = pd.Categorical(mapped_m)

    if "simplex_clade" in adata.obs and "hierarchy" in info:
        h = info["hierarchy"]
        mapped_c = [mapping.get(str(x), str(x)) for x in adata.obs["simplex_clade"]]
        cats = new_names + list(h["clade_ids"]) + ["Root"]
        adata.obs["simplex_clade"] = pd.Categorical(mapped_c, categories=cats)

    if "simplex_lineage" in adata.obs and "hierarchy" in info:
        h = info["hierarchy"]
        id_to_new = {f"V{j}": new_names[j] for j in range(K)}
        root_children = [str(ch) for ch in h["nodes"]["Root"]["children"]]
        lin_cats = [id_to_new.get(ch, ch) for ch in root_children] + ["Root"]
        mapped_l = [mapping.get(str(x), str(x)) for x in adata.obs["simplex_lineage"]]
        adata.obs["simplex_lineage"] = pd.Categorical(mapped_l, categories=lin_cats)

    if "state_detail" in adata.obs:
        mapped_sd = []
        for s in adata.obs["state_detail"].astype(str):
            if " <-> " in s:
                a, b = s.split(" <-> ")
                mapped_sd.append(f"{mapping.get(a, a)} <-> {mapping.get(b, b)}")
            else:
                mapped_sd.append(mapping.get(s, s))
        adata.obs["state_detail"] = pd.Categorical(mapped_sd)

    updated = [
        f".obs['{c}']"
        for c in ("simplex_leaf", "simplex_clade", "simplex_lineage", "state_detail")
        if c in adata.obs
    ]
    for vc in ("simplex_leaf", "simplex_module"):
        if vc in adata.var:
            updated.append(f".var['{vc}']")
    print(f"[simplexcone.tl.rename_vertices] vertex_names -> {new_names}")
    if updated:
        print(f"  updated: {', '.join(updated)}")
    return None


def summary(
    adata,
    kind: str = "vertices",
    top_n: int = 5,
    key: str = "simplexcone",
) -> pd.DataFrame:
    """
    Return a clean summary DataFrame.
      - `kind="vertices"` : K leaf archetypes (cell counts, fraction, within-r, top markers)
      - `kind="clades"`   : discovered multifurcating parent clades (members, branching, genes, within-r, markers)
      - `kind="cross"`    : discovered non-nested cross-lineage combinatorial programs (e.g., Cell Cycle)
    """
    info = _ensure_simplex(adata, key=key)
    gnames = np.asarray(adata.var_names, dtype=str)
    vnames = list(info["vertex_names"])
    K = int(info["k"])

    if kind == "vertices":
        H = np.asarray(adata.obsm["X_simplex"])
        pred = np.argmax(H, axis=1)
        B = np.asarray(info["block_corr"])
        stabs = np.asarray(info["stabilities"])
        rows = []
        h = info.get("hierarchy", None)
        for j in range(K):
            cnt = int((pred == j).sum())
            if h is not None and f"V{j}" in h["nodes"]:
                nd_j = h["nodes"][f"V{j}"]
                mods_j = nd_j["all_genes"]
                in_r_j = float(nd_j["within_r"])
                cpl_j = float(nd_j.get("coupling", np.nan))
            else:
                mods_j = info["modules_all"][f"V{j}"] if "modules_all" in info else info["modules"][f"V{j}"]
                in_r_j = float(B[j, j]) if B.size else np.nan
                cpl_j = np.nan
            row = {
                "vertex": j,
                "name": vnames[j],
                "n_cells": cnt,
                "pct": round(100.0 * cnt / max(adata.n_obs, 1), 2),
                "n_markers": int(len(mods_j)),
                "within_r": round(in_r_j, 3) if not np.isnan(in_r_j) else np.nan,
            }
            if h is not None:
                row["coupling"] = round(cpl_j, 3) if not np.isnan(cpl_j) else np.nan
            row["top_markers"] = ", ".join(gnames[mods_j[:top_n]]) if len(mods_j) else "—"
            if not np.all(np.isnan(stabs)):
                row["stability"] = round(float(stabs[j]), 3)
            rows.append(row)
        return pd.DataFrame(rows)

    if kind == "transitions":
        if "cell_states" not in info:
            raise KeyError("Run `sx.tl.cell_states(adata)` first.")
        cs = info["cell_states"]
        eu, ev = cs["edge_u"], cs["edge_v"]
        ec, ep = cs["edge_counts"], cs["edge_mean_prob"]
        rows = []
        for u, v, cnt, mp in zip(eu, ev, ec, ep):
            if int(cnt) == 0:
                continue
            rows.append({
                "bridge": f"{vnames[int(u)]} <-> {vnames[int(v)]}",
                "v_a": vnames[int(u)],
                "v_b": vnames[int(v)],
                "n_cells": int(cnt),
                "pct": round(100.0 * int(cnt) / max(adata.n_obs, 1), 2),
                "mean_prob": round(float(mp), 3),
            })
        rows.sort(key=lambda r: -r["n_cells"])
        return pd.DataFrame(rows)

    h = _ensure_hierarchy(adata, key=key)
    if kind == "clades":
        rows = []
        for cid in h["clade_ids"]:
            nd = h["nodes"][cid]
            members = [vnames[j] for j in nd["support"]]
            cpl_c = float(nd.get("coupling", np.nan))
            rows.append({
                "clade": cid,
                "members": ", ".join(members),
                "branching": f"{len(nd['children'])}-way",
                "n_genes": int(nd["n_genes"]),
                "within_r": round(float(nd["within_r"]), 3),
                "coupling": round(cpl_c, 3) if not np.isnan(cpl_c) else np.nan,
                "top_markers": ", ".join(gnames[nd["genes"][:top_n]]) if len(nd["genes"]) else "—",
            })
        return pd.DataFrame(rows)

    if kind == "cross":
        rows = []
        for xid in list(h["cross_ids"]):
            cp = h["cross_programs"][xid]
            members = [vnames[int(j)] for j in cp["support"]]
            cpl_x = float(cp.get("coupling", np.nan))
            rows.append({
                "program": str(cp["id"]),
                "spans": ", ".join(members),
                "n_genes": int(cp["n_genes"]),
                "within_r": round(float(cp["within_r"]), 3),
                "coupling": round(cpl_x, 3) if not np.isnan(cpl_x) else np.nan,
                "top_markers": ", ".join(gnames[cp["genes"][:top_n]]) if len(cp["genes"]) else "—",
            })
        return pd.DataFrame(rows)

    raise ValueError("`kind` must be one of 'vertices', 'clades', 'cross', or 'transitions'.")


def markers(
    adata,
    target: Union[int, str],
    top_n: int = 15,
    key: str = "simplexcone",
) -> pd.DataFrame:
    """Inspect top marker genes for any vertex (`0`, `'V0'`, `'Beta'`), clade (`'C1'`), or cross-program (`'X1'`)."""
    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    gnames = np.asarray(adata.var_names, dtype=str)
    dW = np.asarray(adata.varm["dW_simplex"])
    W = np.asarray(adata.varm["W_simplex"])
    R2 = np.asarray(adata.var["simplex_r2"])
    corr_gH = np.asarray(info["corr_gH"])

    # Vertex?
    v_idx = None
    if isinstance(target, int):
        v_idx = target
    elif str(target) in vnames:
        v_idx = vnames.index(str(target))
    elif isinstance(target, str) and target.startswith("V") and target[1:].isdigit():
        v_idx = int(target[1:])

    if v_idx is not None:
        h = info.get("hierarchy", None)
        if h is not None and f"V{v_idx}" in h["nodes"]:
            pool = h["nodes"][f"V{v_idx}"]["all_genes"]
        else:
            pool = info["modules_all"][f"V{v_idx}"] if "modules_all" in info else info["modules"][f"V{v_idx}"]
        gs = pool[:top_n] if top_n is not None else pool
        return pd.DataFrame({
            "gene": gnames[gs],
            "dW": np.round(dW[gs, v_idx], 3),
            "W": np.round(W[gs, v_idx], 3),
            "R2": np.round(R2[gs], 3),
            "corr_H": np.round(corr_gH[gs, v_idx], 3),
        })

    h = _ensure_hierarchy(adata, key=key)
    t_str = str(target)
    if t_str in h["nodes"]:
        nd = h["nodes"][t_str]
        sup = [int(x) for x in nd["support"]]
        pool = nd["all_genes"] if "all_genes" in nd else nd["genes"]
        gs = pool[:top_n] if top_n is not None else pool
        return pd.DataFrame({
            "gene": gnames[gs],
            "mean_dW_in": np.round(dW[gs][:, sup].mean(axis=1), 3),
            "R2": np.round(R2[gs], 3),
        })
    if t_str in h["cross_programs"]:
        cp = h["cross_programs"][t_str]
        sup = [int(x) for x in cp["support"]]
        pool = cp["all_genes"] if "all_genes" in cp else cp["genes"]
        gs = pool[:top_n] if top_n is not None else pool
        return pd.DataFrame({
            "gene": gnames[gs],
            "mean_dW_in": np.round(dW[gs][:, sup].mean(axis=1), 3),
            "R2": np.round(R2[gs], 3),
        })
    raise KeyError(f"Unknown target '{target}'. Pass a vertex index/name, clade ID ('C1'), or cross ID ('X1').")


def subset_clade(
    adata,
    target: Union[str, Sequence[Union[int, str]]],
    min_weight: float = 0.50,
    key: str = "simplexcone",
):
    """
    Extract cells belonging to a clade (e.g. `'C1'`) or a list of vertices (`[0, 1]` or `['Beta', 'Alpha']`)
    using exact additive weight H_{i,C} >= min_weight. Returns a clean AnnData copy ready for local zooming.
    """
    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    H = np.asarray(adata.obsm["X_simplex"])

    if isinstance(target, str):
        h = _ensure_hierarchy(adata, key=key)
        if target in h["nodes"]:
            sup = list(h["nodes"][target]["support"])
        elif target in vnames:
            sup = [vnames.index(target)]
        else:
            raise KeyError(f"Unknown clade or vertex: '{target}'.")
    else:
        sup = []
        for item in target:
            if isinstance(item, int):
                sup.append(item)
            elif str(item) in vnames:
                sup.append(vnames.index(str(item)))
            elif isinstance(item, str) and item.startswith("V") and item[1:].isdigit():
                sup.append(int(item[1:]))
            else:
                raise KeyError(f"Unknown vertex reference: {item}")

    w = H[:, sup].sum(axis=1)
    mask = w >= float(min_weight)
    sub = adata[mask].copy()
    sub.uns.pop(key, None)
    print(f"[simplexcone.tl.subset_clade] selected {sub.n_obs:,} / {adata.n_obs:,} cells (H_C >= {min_weight})")
    return sub


def find_vertex(
    adata,
    gene: str,
    key: str = "simplexcone",
) -> str:
    """Return the vertex name (`'V4'` or renamed `'Beta'`) with highest delta-W expression for `gene`."""
    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    g_str = str(gene)
    if g_str not in adata.var_names:
        raise KeyError(f"Gene '{gene}' not found in `adata.var_names`.")
    g_idx = int(adata.var_names.get_loc(g_str))
    # First check leaf marker membership, else fall back to argmax of dW_simplex
    mods = info.get("modules_all", info["modules"])
    for j in range(int(info["k"])):
        if g_idx in set(int(x) for x in mods[f"V{j}"]):
            return vnames[j]
    dW = np.asarray(adata.varm["dW_simplex"])
    return vnames[int(np.argmax(dW[g_idx]))]


def find_vertices(
    adata,
    genes: Sequence[str],
    key: str = "simplexcone",
) -> Tuple[str, ...]:
    """Convenience 1-liner: map a list of marker genes (e.g. `['Ins1', 'Gcg', 'Sst']`) to vertex names."""
    return tuple(find_vertex(adata, g, key=key) for g in genes)


def clade_members(
    adata,
    clade: str,
    include_parent: bool = False,
    key: str = "simplexcone",
) -> List[str]:
    """
    Return the display vertex names belonging to clade `clade` (e.g. `'C4'` -> `['V2', 'V4', 'V7', 'V9']`).
    Set `include_parent=True` to prepend the clade ID itself (`['C4', 'V2', ...]`).
    """
    info = _ensure_simplex(adata, key=key)
    h = _ensure_hierarchy(adata, key=key)
    vnames = list(info["vertex_names"])
    c_str = str(clade)
    if c_str in h["nodes"]:
        sup = [vnames[int(k)] for k in h["nodes"][c_str]["support"]]
    elif c_str in h["cross_programs"]:
        sup = [vnames[int(k)] for k in h["cross_programs"][c_str]["support"]]
    else:
        raise KeyError(f"Unknown clade or cross-program '{clade}'.")
    return ([c_str] + sup) if include_parent else sup


def score_module(
    adata,
    target: Union[int, str],
    max_genes: Optional[int] = None,
    layer: Optional[str] = None,
    key: str = "simplexcone",
) -> Tuple[np.ndarray, int, str]:
    """
    Compute the mean z-scored gene-expression score across a module's genes (or a single gene).
    Returns `(scores_per_cell, n_genes, display_label)`.
    """
    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    h = info.get("hierarchy", None)
    X_src = adata.layers[layer] if layer is not None else adata.X

    t_str = str(target)
    # 1. Vertex index / name
    v_idx = None
    if isinstance(target, (int, np.integer)):
        v_idx = int(target)
    elif t_str in vnames:
        v_idx = vnames.index(t_str)
    elif t_str.startswith("V") and t_str[1:].isdigit():
        v_idx = int(t_str[1:])

    g_arr = None
    label = t_str
    if v_idx is not None:
        if h is not None and f"V{v_idx}" in h["nodes"]:
            pool = h["nodes"][f"V{v_idx}"]["all_genes"]
        else:
            pool = info["modules_all"][f"V{v_idx}"] if "modules_all" in info else info["modules"][f"V{v_idx}"]
        g_arr = np.asarray(pool, dtype=np.int64)
        label = vnames[v_idx]
    elif h is not None and t_str in h["nodes"] and not h["nodes"][t_str]["is_root"]:
        nd = h["nodes"][t_str]
        g_arr = np.asarray(nd["all_genes"] if "all_genes" in nd else nd["genes"], dtype=np.int64)
        label = t_str
    elif h is not None and t_str in h["cross_programs"]:
        cp = h["cross_programs"][t_str]
        g_arr = np.asarray(cp["all_genes"] if "all_genes" in cp else cp["genes"], dtype=np.int64)
        label = t_str
    elif t_str in adata.var_names:
        g_idx = int(adata.var_names.get_loc(t_str))
        vals = to_dense_float32(X_src[:, g_idx]).ravel().astype(np.float64)
        return vals, 1, t_str
    else:
        raise KeyError(
            f"Unknown module or gene '{target}'. Pass a vertex ({vnames}), clade ('C1'), cross ('X1'), or gene name."
        )

    if max_genes is not None:
        g_arr = g_arr[: int(max_genes)]
    if len(g_arr) == 0:
        return np.zeros(adata.n_obs, dtype=np.float64), 0, label

    sub = to_dense_float32(X_src[:, g_arr])
    sub_z = (sub - sub.mean(axis=0, keepdims=True)) / np.maximum(sub.std(axis=0, keepdims=True), 1e-8)
    return sub_z.mean(axis=1).astype(np.float64), int(len(g_arr)), label


def cell_states(
    adata,
    min_edge_cells: int = 12,
    smooth_eps: float = 0.01,
    alpha_bg: float = 1.0,
    n_iter: int = 40,
    key: str = "simplexcone",
):
    """
    Fit a 3-tier Simplex Dirichlet Mixture Model (SDMM) on `X_simplex` (H) to probabilistically separate:
      - Stable vertex states (`Stable`, concentrated near pure archetypes e_k)
      - Binary transition bridges (`Transition`, lying along populated edges u <-> v)
      - Diffuse / multipotent interior cells (`Interior`, spread across >= 3 archetypes)

    Writes calibrated posteriors `prob_stable`, `prob_transition`, `prob_interior`,
    MAP label `cell_state`, and exact bridge identity `state_detail` into `adata.obs`.
    """
    info = _ensure_simplex(adata, key=key)
    K = int(info["k"])
    if K < 2:
        raise ValueError("`cell_states` requires k >= 2 archetypes.")
    H = np.asarray(adata.obsm["X_simplex"], dtype=np.float64)
    res = fit_simplex_dirichlet_mixture(
        H, min_edge_cells=min_edge_cells, smooth_eps=smooth_eps, alpha_bg=alpha_bg, n_iter=n_iter,
    )
    vnames = list(info["vertex_names"])
    # Map V{k} labels cleanly to current vertex names
    detail_mapped = []
    for s in res["state_detail"]:
        if " <-> " in s:
            a, b = s.split(" <-> ")
            detail_mapped.append(f"{vnames[int(a[1:])]} <-> {vnames[int(b[1:])]}")
        elif s.startswith("V") and s[1:].isdigit():
            detail_mapped.append(vnames[int(s[1:])])
        else:
            detail_mapped.append(s)

    adata.obs["prob_stable"] = res["prob_stable"].astype(np.float32)
    adata.obs["prob_transition"] = res["prob_transition"].astype(np.float32)
    adata.obs["prob_interior"] = res["prob_interior"].astype(np.float32)
    adata.obs["cell_state"] = pd.Categorical(res["cell_state"], categories=["Stable", "Transition", "Interior"])
    adata.obs["state_detail"] = pd.Categorical(detail_mapped)

    info["cell_states"] = {
        "edge_u": res["edge_u"],
        "edge_v": res["edge_v"],
        "edge_counts": res["edge_counts"],
        "edge_mean_prob": res["edge_mean_prob"],
        "kappa": res["kappa"],
        "gamma": res["gamma"],
        "eta": res["eta"],
        "log_likelihood": res["log_likelihood"],
    }
    n_st = int(sum(x == "Stable" for x in res["cell_state"]))
    n_tr = int(sum(x == "Transition" for x in res["cell_state"]))
    n_in = int(sum(x == "Interior" for x in res["cell_state"]))
    n_br = int(np.sum(res["edge_counts"] > 0))
    print(
        f"[simplexcone.tl.cell_states] Stable={n_st} ({100*n_st/adata.n_obs:.1f}%), "
        f"Transition={n_tr} ({100*n_tr/adata.n_obs:.1f}% across {n_br} bridge(s)), "
        f"Interior={n_in} ({100*n_in/adata.n_obs:.1f}%)"
    )
    print(
        f"  added: .obs['cell_state', 'state_detail', 'prob_stable', 'prob_transition', 'prob_interior'], "
        f".uns['{key}']['cell_states']"
    )
    return None


def ray_angles(adata, key: str = "simplexcone") -> pd.DataFrame:
    """Return a tidy K x K DataFrame of pairwise closed-form gene-ray angles (in degrees)."""
    info = _ensure_simplex(adata, key=key)
    vnames = list(info["vertex_names"])
    ang = np.round(np.asarray(info["ray_angles"], dtype=np.float64), 1)
    return pd.DataFrame(ang, index=vnames, columns=vnames)
