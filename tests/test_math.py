"""Core math: the zero-materialization identity and its gradient equivalence.

These mirror verify_math.py but at pytest granularity for CI.
"""

import pytest
import torch

from kronecker.dims import kron_pair
from kronecker.kron import (
    kronecker_apply,
    kronecker_apply_sliced,
    reference_kron_matrix,
)

SIZES = [(64, 64), (128, 256), (256, 32), (36, 48), (12, 1)]


@pytest.mark.parametrize("d_out,d_in", SIZES)
@pytest.mark.parametrize("rank", [1, 2, 4])
def test_identity_matches_torch_kron(d_out, d_in, rank):
    torch.manual_seed(0)
    (m1, n1), (m2, n2) = kron_pair(d_out, d_in)
    A = torch.randn(rank, m1, n1, dtype=torch.float64)
    B = torch.randn(rank, m2, n2, dtype=torch.float64)
    x = torch.randn(5, d_in, dtype=torch.float64)
    ref = x @ reference_kron_matrix(A, B).T
    got = kronecker_apply(A, B, x, n2)
    assert torch.allclose(got, ref, atol=1e-10)


@pytest.mark.parametrize("d_out,d_in", SIZES)
def test_sliced_form_matches_grouped(d_out, d_in):
    torch.manual_seed(1)
    (m1, n1), (m2, n2) = kron_pair(d_out, d_in)
    N, r = 6, 3
    A = torch.randn(N, r, m1, n1, dtype=torch.float64)
    B = torch.randn(N, r, m2, n2, dtype=torch.float64)
    x = torch.randn(N, d_in, dtype=torch.float64)
    y_sliced = kronecker_apply_sliced(A, B, x)
    y_grouped = torch.stack(
        [kronecker_apply(A[i], B[i], x[i:i + 1], n2)[0] for i in range(N)]
    )
    assert torch.allclose(y_sliced, y_grouped, atol=1e-10)


@pytest.mark.parametrize("d_out,d_in", SIZES)
def test_gradients_match_dense_path(d_out, d_in):
    torch.manual_seed(2)
    (m1, n1), (m2, n2) = kron_pair(d_out, d_in)
    baseA = torch.randn(2, m1, n1, dtype=torch.float64)
    baseB = torch.randn(2, m2, n2, dtype=torch.float64)
    x = torch.randn(4, d_in, dtype=torch.float64)
    tgt = torch.randn(4, d_out, dtype=torch.float64)

    A1, B1 = baseA.clone().requires_grad_(), baseB.clone().requires_grad_()
    torch.nn.functional.mse_loss(kronecker_apply(A1, B1, x, n2), tgt).backward()

    A2, B2 = baseA.clone().requires_grad_(), baseB.clone().requires_grad_()
    W = reference_kron_matrix(A2, B2)
    torch.nn.functional.mse_loss(x @ W.T, tgt).backward()

    assert torch.allclose(A1.grad, A2.grad, atol=1e-10)
    assert torch.allclose(B1.grad, B2.grad, atol=1e-10)


def test_identity_in_bf16_within_quantization_noise():
    """BF16 factored path must not be worse than dense BF16 (+slack for the
    extra rounding of two chained bf16 matmuls)."""
    torch.manual_seed(3)
    (m1, n1), (m2, n2) = kron_pair(128, 128)
    A = torch.randn(2, m1, n1, dtype=torch.float64)
    B = torch.randn(2, m2, n2, dtype=torch.float64)
    x = torch.randn(3, 128, dtype=torch.float64)
    ref = (x @ reference_kron_matrix(A, B).T).float()

    Ab, Bb, xb = A.float().bfloat16(), B.float().bfloat16(), x.float().bfloat16()
    dense_bf = (xb.double() @ reference_kron_matrix(Ab.double(), Bb.double()).T).float()
    kron_bf = kronecker_apply(Ab, Bb, xb, n2)

    def relerr(t):
        return ((t - ref).abs() / (ref.abs() + 1)).max().item()

    assert relerr(kron_bf) <= max(3.0 * relerr(dense_bf), 2e-2)
