"""V1/V2 math: the 3-factor identity, rank broadcasting, and gradients.

All checks are against NESTED torch.kron(A, kron(B, C)) -- PyTorch's own
ground truth -- in FP64, proving kronecker_apply3 adds no structural error
and that kron associativity + row-major flattening hold as claimed in
ARCHITECTURE.md §9.
"""

import pytest
import torch

from kronecker.dims import kron_triple
from kronecker.kron import kronecker_apply3, reference_kron_matrix3

SIZES = [(64, 64), (128, 256), (256, 32), (36, 48), (128, 352)]


@pytest.mark.parametrize("d_out,d_in", SIZES)
@pytest.mark.parametrize("rank", [1, 3])
def test_apply3_matches_nested_torch_kron(d_out, d_in, rank):
    torch.manual_seed(0)
    (m1, n1), (m2, n2), (m3, n3) = kron_triple(d_out, d_in)
    assert m1 * m2 * m3 == d_out and n1 * n2 * n3 == d_in
    A = torch.randn(rank, m1, n1, dtype=torch.float64)
    B = torch.randn(rank, m2, n2, dtype=torch.float64)
    C = torch.randn(rank, m3, n3, dtype=torch.float64)
    x = torch.randn(4, d_in, dtype=torch.float64)
    ref = x @ reference_kron_matrix3(A, B, C).T
    got = kronecker_apply3(A, B, C, x, n2, n3)
    assert torch.allclose(got, ref, atol=1e-10)


def test_factor_triple_products():
    for d in [1, 64, 128, 256, 352, 36, 48, 4096, 14336, 7]:
        a, b, c = None, None, None
        from kronecker.dims import factor_triple
        a, b, c = factor_triple(d)
        assert a * b * c == d


def test_cube_like_factorizations_match_notes():
    from kronecker.dims import factor_triple
    assert factor_triple(4096) == (16, 16, 16)
    assert factor_triple(64) == (4, 4, 4)
    m = factor_triple(14336)
    assert m[0] * m[1] * m[2] == 14336
    # 3-factor storage per rank at the flagship 4096x4096 square case
    (m1, n1), (m2, n2), (m3, n3) = kron_triple(4096, 4096)
    assert m1 * n1 + m2 * n2 + m3 * n3 == 768          # vs 8192 for 2-factor


def test_rank_broadcast_path_matches_manual_sum():
    """V2 form: (sum_t A_t) (x) B (x) C with rank-1 B/C == manual kron sum."""
    torch.manual_seed(1)
    (m1, n1), (m2, n2), (m3, n3) = kron_triple(64, 64)
    A = torch.randn(3, m1, n1, dtype=torch.float64)
    B = torch.randn(m2, n2, dtype=torch.float64)
    C = torch.randn(m3, n3, dtype=torch.float64)
    x = torch.randn(5, 64, dtype=torch.float64)
    from kronecker.layer3 import _apply3
    got = _apply3(A, B, C, x, n2, n3)
    ref = x @ torch.kron(A.sum(0), torch.kron(B, C)).T
    assert torch.allclose(got, ref, atol=1e-10)


def test_apply3_gradients_match_dense():
    torch.manual_seed(2)
    (m1, n1), (m2, n2), (m3, n3) = kron_triple(64, 128)
    bA, bB, bC = (torch.randn(2, m1, n1, dtype=torch.float64),
                  torch.randn(2, m2, n2, dtype=torch.float64),
                  torch.randn(2, m3, n3, dtype=torch.float64))
    x = torch.randn(3, 128, dtype=torch.float64)
    tgt = torch.randn(3, 64, dtype=torch.float64)

    A1, B1, C1 = bA.clone().requires_grad_(), bB.clone().requires_grad_(), bC.clone().requires_grad_()
    torch.nn.functional.mse_loss(kronecker_apply3(A1, B1, C1, x, n2, n3), tgt).backward()

    A2, B2, C2 = bA.clone().requires_grad_(), bB.clone().requires_grad_(), bC.clone().requires_grad_()
    W = reference_kron_matrix3(A2, B2, C2)
    torch.nn.functional.mse_loss(x @ W.T, tgt).backward()

    for g1, g2 in ((A1.grad, A2.grad), (B1.grad, B2.grad), (C1.grad, C2.grad)):
        assert torch.allclose(g1, g2, atol=1e-10)
