"""
SimplexCone: Unified Single-SVD Cell-Simplex & Gene-Cone Dual Framework for Single-Cell Analysis.

Scanpy-inspired API:
  import simplexcone as sx

  sx.pp.prepare(adata)                 # Zero-HVG, zero-kNN preparation
  sx.tl.simplex(adata, k=10, n_pcs=20) # Single-SVD + Capped Simplex + Closed-Form Gene Cone + NNLS
  sx.tl.hierarchy(adata)               # Multifurcating Face Poset + Cross-Lineage + Additive Cell Hierarchy

  sx.pl.tree(adata)                    # Multifurcating hierarchy tree
  sx.pl.cell_simplex(adata, vertices=(0, 1, 2))
  sx.pl.gene_cone(adata, vertices=(0, 1, 2))
"""

from . import pp, tl, pl, sim

__version__ = "0.1.0"
__all__ = ["pp", "tl", "pl", "sim", "__version__"]
