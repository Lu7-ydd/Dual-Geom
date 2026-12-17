"""
Realistic negative-binomial AnnData simulation generators (`sx.sim`) for testing
multifurcating hierarchies, orthogonal cross-lineage programs (cell cycle),
continuous transition bridges, and messy cells (outliers, doublets, ambient droplets).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import anndata as ad
import numpy as np
import pandas as pd


def hierarchy(
    structure: Sequence[int] = (2, 3, 4),
    n_cells_per_sub: int = 220,
    n_major_genes: int = 30,
    n_sub_genes: int = 25,
    n_hk_genes: int = 45,
    n_noise_genes: int = 800,
    add_cell_cycle: bool = True,
    n_cycle_genes: int = 45,
    cycle_subtypes: Optional[Sequence[int]] = None,
    cycle_frac: float = 0.45,
    bridge_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    n_bridge: int = 80,
    n_outliers: int = 0,
    n_doublets: int = 0,
    n_ambient: int = 0,
    major_fold: float = 8.0,
    sub_fold: float = 9.0,
    cycle_fold: float = 10.0,
    nb_disp: float = 2.0,
    seed: int = 42,
) -> ad.AnnData:
    """
    Generate a realistic negative-binomial UMI-count AnnData with known hierarchical ground truth.

    Default (`structure=(2, 3, 4)`, `add_cell_cycle=True`) creates:
      - 3 major lineages branching asymmetrically into 2 + 3 + 4 = 9 sister subtypes
      - True major-lineage parent genes + pure subtype genes + housekeeping + noise genes
      - Optional orthogonal cross-lineage Cell Cycle program spanning multiple lineages
      - Optional continuous transition bridges, extreme outliers, doublets, and ambient droplets

    Returns an `AnnData` with raw integer UMI counts in `.X`, ground-truth cell annotations in `.obs`,
    and ground-truth gene group annotations in `.var`.
    """
    rng = np.random.default_rng(seed)
    n_majors = len(structure)
    n_subs = int(sum(structure))

    # Map each global subtype index s -> (major_idx, local_idx, name)
    sub_meta = []
    letters = "abcdefghij"
    for m_idx, n_ch in enumerate(structure):
        for loc in range(int(n_ch)):
            sub_meta.append((m_idx, loc, f"Major{m_idx + 1}", f"S{m_idx + 1}{letters[loc]}"))

    # Build gene layout & names
    gene_names, gene_groups = [], []
    major_slices = []
    cur = 0
    for m_idx in range(n_majors):
        major_slices.append(slice(cur, cur + n_major_genes))
        for j in range(n_major_genes):
            gene_names.append(f"Maj{m_idx + 1}_g{j + 1}")
            gene_groups.append(f"Major{m_idx + 1}")
        cur += n_major_genes

    sub_slices = []
    for s_idx, (_, _, _, s_name) in enumerate(sub_meta):
        sub_slices.append(slice(cur, cur + n_sub_genes))
        for j in range(n_sub_genes):
            gene_names.append(f"{s_name}_g{j + 1}")
            gene_groups.append(s_name)
        cur += n_sub_genes

    cyc_slice = None
    if add_cell_cycle and n_cycle_genes > 0:
        cyc_slice = slice(cur, cur + n_cycle_genes)
        for j in range(n_cycle_genes):
            gene_names.append(f"Cyc_g{j + 1}")
            gene_groups.append("CellCycle")
        cur += n_cycle_genes

    hk_slice = slice(cur, cur + n_hk_genes)
    for j in range(n_hk_genes):
        gene_names.append(f"HK_g{j + 1}")
        gene_groups.append("Housekeeping")
    cur += n_hk_genes

    for j in range(n_noise_genes):
        gene_names.append(f"Noise_g{j + 1}")
        gene_groups.append("Noise")
    cur += n_noise_genes
    p = cur

    # Base mean expression profile per subtype (n_subs x p)
    base_rate = 0.22
    mu_sub = np.full((n_subs, p), base_rate, dtype=np.float64)
    mu_sub[:, hk_slice] = 3.8
    for s_idx, (m_idx, _, _, _) in enumerate(sub_meta):
        mu_sub[s_idx, major_slices[m_idx]] = base_rate * float(major_fold)
        mu_sub[s_idx, sub_slices[s_idx]] = base_rate * float(sub_fold)

    # Assemble clean subtype cells
    if cycle_subtypes is None:
        # Pick 1 subtype from each of the first 2 majors (cross-lineage!)
        first_of_major = []
        off = 0
        for n_ch in structure:
            first_of_major.append(off)
            off += int(n_ch)
        cycle_subtypes = first_of_major[: min(2, n_majors)]
    cycle_set = set(int(x) for x in cycle_subtypes)

    mu_rows = []
    obs_major, obs_sub, obs_kind, obs_cyc = [], [], [], []
    for s_idx, (m_idx, _, m_name, s_name) in enumerate(sub_meta):
        n_c = int(n_cells_per_sub)
        lib = rng.lognormal(0.0, 0.22, size=(n_c, 1))
        rates = np.repeat(mu_sub[s_idx:s_idx + 1], n_c, axis=0)
        cyc_flags = np.zeros(n_c, dtype=bool)
        if add_cell_cycle and cyc_slice is not None and s_idx in cycle_set:
            n_cyc = int(round(n_c * float(cycle_frac)))
            cyc_flags[:n_cyc] = True
            rates[:n_cyc, cyc_slice] = base_rate * float(cycle_fold)
        mu_rows.append(rates * lib)
        obs_major.extend([m_name] * n_c)
        obs_sub.extend([s_name] * n_c)
        obs_kind.extend(["clean"] * n_c)
        obs_cyc.extend(["Cycling" if f else "G0/G1" for f in cyc_flags])

    # Optional continuous bridges between subtype pairs
    if bridge_pairs:
        for (sa, sb) in bridge_pairs:
            t = rng.uniform(0.15, 0.85, size=(int(n_bridge), 1))
            rates = (1.0 - t) * mu_sub[int(sa)] + t * mu_sub[int(sb)]
            lib = rng.lognormal(0.0, 0.20, size=(int(n_bridge), 1))
            mu_rows.append(rates * lib)
            m_lbl = sub_meta[int(sa)][2] if sub_meta[int(sa)][0] == sub_meta[int(sb)][0] else "CrossBridge"
            b_lbl = f"{sub_meta[int(sa)][3]}<->{sub_meta[int(sb)][3]}"
            obs_major.extend([m_lbl] * int(n_bridge))
            obs_sub.extend([b_lbl] * int(n_bridge))
            obs_kind.extend(["bridge"] * int(n_bridge))
            obs_cyc.extend(["G0/G1"] * int(n_bridge))

    # Optional extreme outliers (realistic aberrant single cells)
    if n_outliers > 0:
        out_rates = np.full((int(n_outliers), p), base_rate, dtype=np.float64)
        out_rates[:, hk_slice] = 3.8
        for i in range(int(n_outliers)):
            spike = rng.choice(p, size=min(25, p), replace=False)
            out_rates[i, spike] = rng.uniform(4.5, 9.0, size=len(spike))
        mu_rows.append(out_rates)
        obs_major.extend(["Outlier"] * int(n_outliers))
        obs_sub.extend(["Outlier"] * int(n_outliers))
        obs_kind.extend(["outlier"] * int(n_outliers))
        obs_cyc.extend(["G0/G1"] * int(n_outliers))

    # Optional physical doublets (sum of 2 cells from different majors)
    if n_doublets > 0:
        dbl_rates = np.zeros((int(n_doublets), p), dtype=np.float64)
        for i in range(int(n_doublets)):
            sa = int(rng.integers(0, n_subs))
            others = [s for s in range(n_subs) if sub_meta[s][0] != sub_meta[sa][0]]
            sb = int(rng.choice(others)) if others else (sa + 1) % n_subs
            dbl_rates[i] = mu_sub[sa] + mu_sub[sb]
        mu_rows.append(dbl_rates)
        obs_major.extend(["Doublet"] * int(n_doublets))
        obs_sub.extend(["Doublet"] * int(n_doublets))
        obs_kind.extend(["doublet"] * int(n_doublets))
        obs_cyc.extend(["G0/G1"] * int(n_doublets))

    # Optional low-UMI ambient droplets
    if n_ambient > 0:
        amb_profile = mu_sub.mean(axis=0, keepdims=True) * 0.28
        amb_rates = np.repeat(amb_profile, int(n_ambient), axis=0) * rng.lognormal(0.0, 0.15, size=(int(n_ambient), 1))
        mu_rows.append(amb_rates)
        obs_major.extend(["Ambient"] * int(n_ambient))
        obs_sub.extend(["Ambient"] * int(n_ambient))
        obs_kind.extend(["ambient"] * int(n_ambient))
        obs_cyc.extend(["G0/G1"] * int(n_ambient))

    MU = np.vstack(mu_rows)
    # Sample negative binomial via Gamma-Poisson mixture
    gamma_rate = rng.gamma(shape=float(nb_disp), scale=MU / float(nb_disp))
    counts = rng.poisson(gamma_rate).astype(np.float32)

    obs = pd.DataFrame(
        {
            "major": pd.Categorical(obs_major),
            "subtype": pd.Categorical(obs_sub),
            "cell_cycle": pd.Categorical(obs_cyc),
            "cell_kind": pd.Categorical(obs_kind),
            "total_counts": counts.sum(axis=1).astype(np.float64),
        },
        index=[f"cell_{i}" for i in range(counts.shape[0])],
    )
    var = pd.DataFrame(
        {"gene_group": pd.Categorical(gene_groups)},
        index=gene_names,
    )
    adata = ad.AnnData(X=counts, obs=obs, var=var)
    adata.uns["simulation"] = {
        "structure": list(structure),
        "add_cell_cycle": bool(add_cell_cycle),
        "n_subs": n_subs,
        "seed": int(seed),
    }
    return adata
