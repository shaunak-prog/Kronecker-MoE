import pytest
import torch

from kronecker.layer import KroneckerMoEMLP


CFG = dict(d_model=64, d_ff=128, n_experts=6, rank=2, r_shared=1, top_k=2)


def test_forward_shape_and_finiteness():
    layer = KroneckerMoEMLP(**CFG)
    x = torch.randn(2, 7, 64)
    y = layer(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_gradients_reach_every_bank_slice():
    layer = KroneckerMoEMLP(**CFG)
    x = torch.randn(16, 64) * 3.0
    layer(x).sum().backward()
    for name, p in list(layer.A.items()) + list(layer.B.items()):
        assert p.grad is not None, name
        # banks whose slices were never routed to can have zero grad; shared
        # ranks must always receive gradient:
        if name.endswith("_shared"):
            assert p.grad.abs().max() > 0, name
    assert layer.router.weight.grad is not None
    assert layer.router.weight.grad.abs().max() > 0


def test_asymmetric_init_makes_ffn_output_tiny_at_step0():
    asym = KroneckerMoEMLP(**CFG, init="asymmetric")
    kaiming = KroneckerMoEMLP(**CFG, init="kaiming")
    x = torch.randn(16, 64)
    with torch.no_grad():
        a, b = asym(x).norm(), kaiming(x).norm()
    assert a < 0.1 * b  # B ~ 0 at init -> near-zero contribution, LoRA-style


def test_asymmetric_init_boosts_bank_B_gradient_at_step0():
    """The bilinear coupling (dL/dB ~ A-proportional, dL/dA ~ B-proportional)
    makes the init choice decisive, and it is exactly measurable:

    - symmetric std=0.02 noise on BOTH banks: every product-gradient starts
      ~0.02-scale and the pair escapes the saddle slowly (the notes' trap --
      Adam can paper over it at toy scale, larger runs see stalls/NaNs).
    - LoRA-style asymmetric (A ~ 1/sqrt(n1), B ~ 1e-3): B's step-0 gradient is
      ~14x larger (it scales with |A|), so B moves immediately; A is
      intentionally quiet until B grows. Phase-ordered learning, not paralysis.
    """
    CFGS = dict(d_model=64, d_ff=128, n_experts=6, rank=2, r_shared=1, top_k=2)
    ratios_B, ratios_A = [], []
    for seed in range(4):
        torch.manual_seed(seed)
        x, tgt = torch.randn(16, 64) * 3.0, torch.randn(16, 64)
        g = {}
        for mode in ("symmetric", "asymmetric"):
            torch.manual_seed(100 + seed)
            layer = KroneckerMoEMLP(**CFGS, init=mode)
            torch.nn.functional.mse_loss(layer(x), tgt).backward()
            g[mode] = (layer.B["gate"].grad.abs().mean().item(),
                       layer.A["gate"].grad.abs().mean().item())
        ratios_B.append(g["asymmetric"][0] / g["symmetric"][0])
        ratios_A.append(g["asymmetric"][1] / g["symmetric"][1])
    assert min(ratios_B) > 8.0     # B unlocked by big A
    assert max(ratios_A) < 0.2     # A quiet until B grows (by design)


def test_aux_loss_bounded_and_differentiable():
    layer = KroneckerMoEMLP(**CFG)
    x = torch.randn(32, 64)
    layer(x).sum().backward()
    assert 1.0 - 1e-5 <= float(layer.last_aux) <= CFG["n_experts"] + 1e-5
    assert layer.last_aux.requires_grad or layer.last_aux.grad_fn is not None


def test_bank_params_are_not_dense_matrices():
    layer = KroneckerMoEMLP(**CFG)
    bank_total = sum(p.numel() for p in layer.A.parameters()) + \
        sum(p.numel() for p in layer.B.parameters())
    dense_equivalent = 6 * 3 * (64 * 128)  # E experts x SwiGLU projections
    assert bank_total < dense_equivalent / 10
