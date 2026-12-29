"""kronecker-moe: Kronecker-factorized Mixture-of-Experts FFN banks.

Public API:
    KroneckerMoEMLP   -- the MoE SwiGLU FFN with Kronecker expert banks
    MiniLM            -- tiny transformer used by the trainability gates
    kronecker_apply   -- the zero-materialization forward identity
    dims.profile      -- parameter accounting for any (d, E, r) config
"""

from .device import pick_device, setup_cpu_threads
from .dims import factor_pair, kron_pair, profile
from .kron import kronecker_apply, kronecker_apply_sliced, reference_kron_matrix
from .layer import KroneckerMoEMLP
from .peer import ProductKeyMemory, hash_collisions
from .router import load_balance_loss, topk_gating
from .transformer import MiniLM

__version__ = "0.1.0"

__all__ = [
    "KroneckerMoEMLP",
    "MiniLM",
    "ProductKeyMemory",
    "hash_collisions",
    "kronecker_apply",
    "kronecker_apply_sliced",
    "reference_kron_matrix",
    "factor_pair",
    "kron_pair",
    "profile",
    "topk_gating",
    "load_balance_loss",
    "pick_device",
    "setup_cpu_threads",
    "__version__",
]
