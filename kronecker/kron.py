"""Core zero-materialization Kronecker ops.

Convention used repo-wide (see ``kronecker.dims`` for shapes):

    A in R^(m1 x n1), B in R^(m2 x n2)  ->  W = kron(A, B) in R^(m1*m2 x n1*n2)
    d_out = m1 * m2,  d_in = n1 * n2

For a vector ``x`` of length ``d_in``, reshaped ROW-MAJOR to ``X`` of shape
``(n1, n2)::

    y = W @ x   ==   reshape_row_major( A @ X @ B^T )      (length d_out)

A sum of Kronecker products ``W = sum_r kron(A_r, B_r)`` is applied by
computing each term with the identity above and summing. The full matrix
``W`` is never materialized.
"""

from __future__ import annotations

import torch


def kronecker_apply(
    A: torch.Tensor,
    B: torch.Tensor,
    x: torch.Tensor,
    n2: int,
) -> torch.Tensor:
    """Apply ``sum_r kron(A_r, B_r)`` to each row of ``x``.

    Args:
        A: ``(r, m1, n1)`` rank bank (one expert's A slices).
        B: ``(r, m2, n2)`` rank bank (one expert's B slices).
        x: ``(N, d_in)`` with ``d_in = n1 * n2``.
        n2: inner reshape width (``d_in // n1``).

    Returns:
        ``(N, d_out)`` with ``d_out = m1 * m2``. Never builds ``(m1*m2, n1*n2)``.
    """
    r, m1, n1 = A.shape
    m2 = B.shape[1]
    X = x.reshape(-1, n1, n2).unsqueeze(0)            # (1, N, n1, n2)
    Y = torch.matmul(A.unsqueeze(1), X)               # (r, N, m1, n2)
    Y = torch.matmul(Y, B.unsqueeze(1).transpose(-1, -2))  # (r, N, m1, m2)
    return Y.sum(dim=0).reshape(-1, m1 * m2)


def kronecker_apply_sliced(
    A: torch.Tensor,
    B: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Per-token sliced version (batched gather form).

    Kept for tests and for routers that emit (a, b) index pairs directly
    (Cartesian routing). Equivalent to ``kronecker_apply`` when every row of
    ``A``/``B`` is the same slice.

    Args:
        A: ``(N, r, m1, n1)``
        B: ``(N, r, m2, n2)``
        x: ``(N, d_in)`` with ``d_in = n1 * n2``

    Returns:
        ``(N, m1 * m2)``

    Note:
        This duplicates the tiny blocks across ``N`` and is memory-wasteful;
        prefer the sort-and-group path (``kronecker_apply`` per expert) in
        production code. This function exists to prove equivalence.
    """
    n1, n2 = A.shape[3], B.shape[3]
    X = x.reshape(x.shape[0], n1, n2)               # (N, n1, n2)
    Y = torch.einsum("brij,bjk,brlk->bil", A, X, B)  # sum over r, j, k
    return Y.reshape(Y.shape[0], -1)                   # (N, m1 * m2)


def kronecker_apply3(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    x: torch.Tensor,
    n2: int,
    n3: int,
) -> torch.Tensor:
    """Apply ``sum_r kron(A_r, kron(B_r, C_r))`` — the 3-factor extension (V1).

    Mathematically this is a multilinear operator: reshape ``x`` (row-major)
    to a 3-D tensor ``X[n1, n2, n3]`` and take one mode-product per factor:
    ``Y = X x1 A x2 B x3 C``. With ``torch.kron``'s block order, nesting is
    associative and row-major flattening of ``Y`` equals ``W @ x``, exactly as
    in the 2-factor case (see tests for the pinned equivalence).

    Args:
        A: ``(r, m1, n1)``;  B: ``(r, m2, n2)``;  C: ``(r, m3, n3)``
        x: ``(N, d_in)`` with ``d_in = n1 * n2 * n3``

    Returns:
        ``(N, m1 * m2 * m3)`` — the 3x3 effective matrix is never built.
    """
    m1, m2, m3 = A.shape[1], B.shape[1], C.shape[1]
    X = x.reshape(-1, A.shape[2], n2, n3)             # (N, n1, n2, n3)
    Z = torch.einsum("tij,njkl->ntikl", A, X)         # mode-1: (N,r,m1,n2,n3)
    Z = torch.einsum("tmk,ntikl->ntiml", B, Z)        # mode-2: (N,r,m1,m2,n3)
    Z = torch.einsum("tpl,ntiml->ntimp", C, Z)        # mode-3: (N,r,m1,m2,m3)
    return Z.sum(dim=1).reshape(-1, m1 * m2 * m3)


def reference_kron_matrix3(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Materialize ``sum_r A_r (x) B_r (x) C_r`` (reference / tests ONLY)."""
    W = torch.kron(A[0], torch.kron(B[0], C[0]))
    for t in range(1, A.shape[0]):
        W = W + torch.kron(A[t], torch.kron(B[t], C[t]))
    return W


def reference_kron_matrix(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Materialize ``sum_r kron(A_r, B_r)`` (reference / tests ONLY)."""
    W = torch.kron(A[0], B[0])
    for i in range(1, A.shape[0]):
        W = W + torch.kron(A[i], B[i])
    return W
