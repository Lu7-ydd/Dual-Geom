"""
Preprocessing utilities (`sx.pp`) — clean, zero-HVG preparation directly on AnnData.
"""

from __future__ import annotations

from typing import Optional, Union
import numpy as np
import scipy.sparse as sp


def _looks_like_raw_counts(X) -> bool:
    """
    Detect raw integer UMI counts cleanly across the whole matrix:
    normalized + log1p matrices contain non-integer floats (e.g. log1p(1e4 * c / N)),
    whereas raw UMI matrices are non-negative integers reaching >= 2.
    """
    if sp.issparse(X):
        data = X.data
        if data.size == 0:
            return False
        step = max(1, data.size // 50000)
        sample = data[::step]
        max_v = float(np.nanmax(data))
    else:
        arr = np.asarray(X)
        if arr.size == 0:
            return False
        flat = arr.ravel()
        step = max(1, flat.size // 50000)
        sample = flat[::step]
        max_v = float(np.nanmax(sample))
    if float(np.nanmin(sample)) < -1e-6:
        return False
    is_int = bool(np.all(np.abs(sample - np.round(sample)) < 1e-4))
    return bool(is_int and max_v >= 2.0)


def prepare(
    adata,
    min_cells: int = 25,
    normalize: Union[bool, str] = "auto",
    target_sum: float = 1e4,
    log1p: bool = True,
    layer: Optional[str] = None,
    copy: bool = False,
):
    """
    Clean zero-HVG, zero-kNN preprocessing for SimplexCone on an AnnData object.

    Steps:
      1. Records `adata.obs["total_counts"]` (if not already present).
      2. Filters out genes detected in fewer than `min_cells` cells (keeps all other expressed genes; no HVG!).
      3. Applies library-size normalization (`target_sum`) + `log1p` ONLY if the matrix looks like raw counts
         (prevents accidentally double-logging already-normalized AnnData objects).

    Parameters
    ----------
    adata : anndata.AnnData
        Input single-cell dataset.
    min_cells : int, default 25
        Minimum number of expressing cells required to retain a gene.
    target_sum : float, default 1e4
        Library-size normalization scale (used when normalizing raw counts).
    log1p : bool, default True
        Whether to apply `log(1 + x)` after library-size normalization.
    layer : str or None, default None
        Optional layer to inspect instead of `adata.X`.
    copy : bool, default False
        If True, returns a modified copy; otherwise modifies `adata` in place and returns `None` (Scanpy convention).
    """
    ad = adata.copy() if copy else adata
    X = ad.layers[layer] if layer is not None else ad.X

    # 1. Record total counts before normalization (useful for doublet/ambient QC diagnostics)
    added_tc = "total_counts" not in ad.obs.columns
    if added_tc:
        tc = np.asarray(X.sum(axis=1)).ravel() if sp.issparse(X) else np.asarray(X, dtype=np.float64).sum(axis=1)
        ad.obs["total_counts"] = tc.astype(np.float64)

    # 2. Filter ultra-rare genes (NO HVG selection!)
    if min_cells is not None and min_cells > 0:
        nnz_per_gene = (
            np.asarray((X > 0).sum(axis=0)).ravel()
            if sp.issparse(X)
            else np.sum(np.asarray(X) > 0, axis=0)
        )
        keep = nnz_per_gene >= int(min_cells)
        if int(keep.sum()) < ad.n_vars:
            ad._inplace_subset_var(keep)
            X = ad.layers[layer] if layer is not None else ad.X

    # 3. Normalize + log1p (auto-detects raw counts unless explicitly True / False)
    did_norm = False
    should_norm = _looks_like_raw_counts(X) if normalize == "auto" else bool(normalize)
    if should_norm:
        if sp.issparse(X):
            X_csr = X.tocsr().astype(np.float32, copy=True)
            row_sums = np.asarray(X_csr.sum(axis=1)).ravel()
            scale = np.where(row_sums > 0, float(target_sum) / np.maximum(row_sums, 1e-12), 0.0).astype(np.float32)
            X_csr = sp.diags(scale) @ X_csr
            if log1p:
                X_csr.data = np.log1p(X_csr.data)
            X_out = X_csr
        else:
            Xf = np.asarray(X, dtype=np.float32)
            row_sums = Xf.sum(axis=1, keepdims=True)
            scale = np.where(row_sums > 0, float(target_sum) / np.maximum(row_sums, 1e-12), 0.0).astype(np.float32)
            X_out = Xf * scale
            if log1p:
                X_out = np.log1p(X_out)
        if layer is not None:
            ad.layers[layer] = X_out
        else:
            ad.X = X_out
        did_norm = True

    ad.uns.setdefault("simplexcone", {})
    ad.uns["simplexcone"]["prep"] = {
        "min_cells": int(min_cells),
        "normalized_and_log1p": bool(did_norm),
        "n_obs": int(ad.n_obs),
        "n_vars": int(ad.n_vars),
    }
    status = "normalized + log1p" if did_norm else "already normalized (kept as-is)"
    added_cols = [".obs['total_counts']"] if added_tc else []
    added_cols.append(".uns['simplexcone']['prep']")
    print(f"[simplexcone.pp] {ad.n_obs:,} cells x {ad.n_vars:,} genes ({status}, zero HVG)")
    print(f"  added: {', '.join(added_cols)}")
    return ad if copy else None
