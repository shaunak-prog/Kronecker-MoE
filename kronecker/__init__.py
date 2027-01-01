"""kronecker-moe: Kronecker-factorized Mixture-of-Experts FFN banks.

Public API:
    KroneckerMoEMLP   -- the MoE SwiGLU FFN with Kronecker expert banks
    MiniLM            -- tiny transformer used by the trainability gates
    kronecker_apply   -- the zero-materialization forward identity
    dims.profile      -- parameter accounting for any (d, E, r) config
"""

from .device import pick_device, setup_cpu_threads
from .dims import factor_pair, factor_triple, kron_pair, kron_triple, profile, profile_hier
from .init import (
    calibrated_bank_scales,
    calibrated_triple_scales,
    dense_default_std,
    init_kron_banks,
    init_kron_triple,
)
from .kron import (
    kronecker_apply,
    kronecker_apply3,
    kronecker_apply_sliced,
    reference_kron_matrix,
    reference_kron_matrix3,
)
from .layer import KroneckerMoEMLP
from .layer3 import HierarchicalKroneckerMoEMLP, Kronecker3MoEMLP
from .layer4 import CalibratedKroneckerMoEMLP
from .peer import ProductKeyMemory, hash_collisions
from .router import load_balance_loss, topk_gating
from .transformer import MiniLM
from .variants import (
    HybridKroneckerMoEMLP,
    MonarchKroneckerMoEMLP,
    ResidualKroneckerMoEMLP,
    ScaledKroneckerMoEMLP,
)

__version__ = "0.1.0"

__all__ = [
    "KroneckerMoEMLP",
    "Kronecker3MoEMLP",
    "HierarchicalKroneckerMoEMLP",
    "CalibratedKroneckerMoEMLP",
    "HybridKroneckerMoEMLP",
    "ResidualKroneckerMoEMLP",
    "MonarchKroneckerMoEMLP",
    "ScaledKroneckerMoEMLP",
    "MiniLM",
    "ProductKeyMemory",
    "hash_collisions",
    "kronecker_apply",
    "kronecker_apply3",
    "kronecker_apply_sliced",
    "reference_kron_matrix",
    "reference_kron_matrix3",
    "factor_pair",
    "factor_triple",
    "kron_pair",
    "kron_triple",
    "profile",
    "profile_hier",
    "init_kron_banks",
    "init_kron_triple",
    "calibrated_bank_scales",
    "calibrated_triple_scales",
    "dense_default_std",
    "topk_gating",
    "load_balance_loss",
    "pick_device",
    "setup_cpu_threads",
    "__version__",
]
