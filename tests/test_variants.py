"""Tests for V4 architectural variants over the calibrated two-factor core.

Covers the shared contract (parameters, forward/backward, telemetry,
eval determinism, active-MAC accounting) plus the algebra/initialization
specifics of each variant: dense shared branch, low-rank residual, fixed
rank-wise Monarch permutations, and learnable per-projection output scales.
"""

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kronecker.baselines import DenseSwiGLUMLP
from kronecker.dims import swiglu_shapes
from kronecker.kron import kronecker_apply
from kronecker.layer4 import CalibratedKroneckerMoEMLP
from kronecker.variants import (
    HybridKroneckerMoEMLP,
    MonarchKroneckerMoEMLP,
    ResidualKroneckerMoEMLP,
    ScaledKroneckerMoEMLP,
)
import sweep_lm
import train_lm


COMMON_TELEMETRY = (
    "aux_loss", "routing_entropy", "routing_entropy_max",
    "min_expert_load", "max_expert_load", "dead_experts",
    "bank_A_rms", "bank_B_rms", "effective_product_rms",
    "init_effective_product_rms",
)


def test_v4_variants_forward_backward_telemetry_and_eval_determinism():
    torch.manual_seed(0)
    d_model, d_ff, n_experts = 64, 128, 4
    cases = [
        (CalibratedKroneckerMoEMLP, dict(rank=2), (), ()),
        (HybridKroneckerMoEMLP, dict(rank=2, dense_shared_ff=10),
         (), ("dense_shared_params",)),
        (ResidualKroneckerMoEMLP,
         dict(rank=1, res_rank=1, res_init_scale=0.1),
         ("res_U_rms", "res_V_rms"), ("residual_params",)),
        (MonarchKroneckerMoEMLP, dict(rank=2), (), ()),
        (ScaledKroneckerMoEMLP, dict(rank=2),
         ("proj_scale_gate", "proj_scale_up", "proj_scale_down"),
         ("output_scale_params",)),
    ]
    x = torch.randn(16, d_model)
    for cls, extra, extra_tel_keys, extra_prof_keys in cases:
        layer = cls(d_model, d_ff, n_experts=n_experts, r_shared=1,
                    top_k=2, jitter=0.1, **extra)
        layer.train()
        y = layer(x)
        assert y.shape == x.shape and torch.isfinite(y).all(), cls.__name__
        y.pow(2).mean().backward()
        for name, p in layer.named_parameters():
            assert p.grad is not None, f"{cls.__name__}: no grad for {name}"
            assert torch.isfinite(p.grad).all(), \
                f"{cls.__name__}: non-finite grad for {name}"
        if cls is HybridKroneckerMoEMLP:
            assert all(p.grad.abs().sum() > 0
                       for p in layer.dense_shared.parameters())
        if cls is ResidualKroneckerMoEMLP:
            assert any(p.grad.abs().sum() > 0
                       for p in layer.res_U.values())
            assert any(p.grad.abs().sum() > 0
                       for p in layer.res_V.values())
        if cls is ScaledKroneckerMoEMLP:
            for p in layer.proj_scale.values():
                assert p.grad.abs().sum() > 0
        t = layer.telemetry()
        for key in COMMON_TELEMETRY + extra_tel_keys:
            assert key in t, f"{cls.__name__} telemetry missing {key}"
        layer.eval()
        with torch.no_grad():
            assert torch.equal(layer(x), layer(x))
        prof = layer.param_profile()
        for key in extra_prof_keys:
            assert key in prof, f"{cls.__name__} profile missing {key}"
        actual = sum(p.numel() for p in layer.parameters())
        if cls is CalibratedKroneckerMoEMLP:
            assert prof["kronecker_ffn_params"] == actual
        else:
            assert prof["total_ffn_params"] == actual


def test_v4_benchmark_storage_matches_calibrated_r6():
    base_kw = dict(d_model=128, d_ff=352, n_experts=8, r_shared=1,
                   top_k=2, jitter=0.1)
    base = CalibratedKroneckerMoEMLP(**base_kw, rank=6)
    base_params = sum(p.numel() for p in base.parameters())
    assert base_params == 71_584

    hybrid = HybridKroneckerMoEMLP(**base_kw, rank=5, dense_shared_ff=30)
    residual = ResidualKroneckerMoEMLP(**base_kw, rank=4, res_rank=2,
                                       res_init_scale=0.1)
    monarch = MonarchKroneckerMoEMLP(**base_kw, rank=6)
    scaled = ScaledKroneckerMoEMLP(**base_kw, rank=6)
    for layer in (hybrid, residual, monarch):
        assert sum(p.numel() for p in layer.parameters()) == base_params
    assert sum(p.numel() for p in scaled.parameters()) == base_params + 3
    assert hybrid.param_profile()["dense_shared_params"] == 11_520
    assert residual.param_profile()["residual_params"] == 23_040
    assert scaled.param_profile()["output_scale_params"] == 3
    # Monarch permutations are non-persistent buffers, not stored weights.
    assert not any("perm" in k or "scatter" in k
                   for k in monarch.state_dict().keys())


def test_residual_math_and_zero_rank_matches_base():
    torch.manual_seed(1)
    base = CalibratedKroneckerMoEMLP(
        64, 128, n_experts=3, rank=3, r_shared=1, top_k=2)
    zero = ResidualKroneckerMoEMLP(
        64, 128, n_experts=3, rank=3, r_shared=1, top_k=2, res_rank=0)
    zero.load_state_dict(base.state_dict(), strict=False)
    base.eval(); zero.eval()
    x = torch.randn(9, 64)
    with torch.no_grad():
        assert torch.allclose(base(x), zero(x), atol=1e-6)
        assert zero.telemetry()["res_U_rms"] == 0.0

    res = ResidualKroneckerMoEMLP(
        64, 128, n_experts=3, rank=2, r_shared=1, top_k=2,
        res_rank=2, res_init_scale=0.2)
    for pname, shape in swiglu_shapes(64, 128).items():
        t = x if shape.d_in == 64 else torch.randn(5, 128)
        V = res.res_V[pname][1]          # (res_rank, d_in)
        U = res.res_U[pname][1]          # (d_out, res_rank)
        got = res._residual(pname, 1, t)
        assert got.shape == (t.shape[0], shape.d_out)
        assert torch.allclose(got, F.linear(F.linear(t, V), U), atol=1e-6)
        # Effective residual variance scales with res_init_scale^2.
        assert res.res_U[pname].shape == (3, shape.d_out, 2)
        assert res.res_V[pname].shape == (3, 2, shape.d_in)


def test_hybrid_zero_branch_and_dense_contribution():
    torch.manual_seed(2)
    base = CalibratedKroneckerMoEMLP(
        64, 128, n_experts=3, rank=3, r_shared=1, top_k=2)
    zero = HybridKroneckerMoEMLP(
        64, 128, n_experts=3, rank=3, r_shared=1, top_k=2,
        dense_shared_ff=0)
    zero.load_state_dict(base.state_dict(), strict=False)
    x = torch.randn(11, 64)
    base.eval(); zero.eval()
    with torch.no_grad():
        assert torch.allclose(base(x), zero(x), atol=1e-6)
        assert zero.dense_shared is None

    hy = HybridKroneckerMoEMLP(
        64, 128, n_experts=3, rank=3, r_shared=1, top_k=2,
        dense_shared_ff=16)
    hy.load_state_dict(base.state_dict(), strict=False)
    hy.eval()
    with torch.no_grad():
        assert hy.dense_shared is not None
        assert isinstance(hy.dense_shared, DenseSwiGLUMLP)
        assert torch.allclose(
            hy(x), base(x) + hy.dense_shared(x), atol=1e-6)


def test_monarch_permutation_reference_and_determinism():
    torch.manual_seed(3)
    layer = MonarchKroneckerMoEMLP(
        64, 128, n_experts=3, rank=2, r_shared=1, top_k=2)
    # Buffers are deterministic and rank-sized for routed + shared ranks.
    other = MonarchKroneckerMoEMLP(
        64, 128, n_experts=3, rank=2, r_shared=1, top_k=2)
    for pname, shape in swiglu_shapes(64, 128).items():
        pin = getattr(layer, f"perm_in_{pname}")
        pout = getattr(layer, f"scatter_out_{pname}")
        assert torch.equal(pin, getattr(other, f"perm_in_{pname}"))
        assert torch.equal(pout, getattr(other, f"scatter_out_{pname}"))
        assert pin.shape == (2, shape.d_in)
        assert pout.shape == (2, shape.d_out)
        assert all(sorted(row.tolist()) == list(range(shape.d_in))
                   for row in pin)
        assert all(sorted(row.tolist()) == list(range(shape.d_out))
                   for row in pout)

        A = torch.randn(2, *layer.A[pname].shape[2:])
        B = torch.randn(2, *layer.B[pname].shape[2:])
        t = torch.randn(5, shape.d_in)
        got = layer._proj(pname, A, B, t)
        ref = torch.zeros(5, shape.d_out)
        for r in range(2):
            W = torch.kron(A[r], B[r])
            xr = t[:, pin[r]]
            ref.scatter_add_(1, pout[r].unsqueeze(0).expand(5, -1),
                             xr @ W.T)
        assert torch.allclose(got, ref, atol=1e-5)

    # With identity permutations the variant reduces to plain Kronecker.
    for pname, shape in swiglu_shapes(64, 128).items():
        pin = getattr(layer, f"perm_in_{pname}")
        pout = getattr(layer, f"scatter_out_{pname}")
        pin.data[:, :] = torch.arange(shape.d_in).expand_as(pin)
        pout.data[:, :] = torch.arange(shape.d_out).expand_as(pout)
        A = torch.randn(2, *layer.A[pname].shape[2:])
        B = torch.randn(2, *layer.B[pname].shape[2:])
        t = torch.randn(6, shape.d_in)
        assert torch.allclose(
            layer._proj(pname, A, B, t),
            kronecker_apply(A, B, t, layer._n2[pname]), atol=1e-5)


def test_scaled_projection_scale_behavior():
    torch.manual_seed(4)
    base = CalibratedKroneckerMoEMLP(
        64, 128, n_experts=3, rank=2, r_shared=1, top_k=2)
    scaled = ScaledKroneckerMoEMLP(
        64, 128, n_experts=3, rank=2, r_shared=1, top_k=2)
    scaled.load_state_dict(base.state_dict(), strict=False)
    x = torch.randn(7, 64)
    base.eval(); scaled.eval()
    with torch.no_grad():
        assert torch.allclose(base(x), scaled(x), atol=1e-6)
        for p in scaled.proj_scale.values():
            assert torch.equal(p, torch.ones(1))
        scaled.proj_scale["gate"].fill_(2.0)
        assert not torch.allclose(base(x), scaled(x), atol=1e-4)
        # The scale multiplies that projection's output only.
        A = scaled.A["gate"][0]
        B = scaled.B["gate"][0]
        t = x[:4]
        assert torch.allclose(
            scaled._proj("gate", A, B, t),
            2.0 * kronecker_apply(A, B, t, scaled._n2["gate"]),
            atol=1e-6)


def test_v4_variants_through_minilm_and_macs_accounting():
    from kronecker.transformer import MiniLM
    configs = [
        ("kronecker-cal", dict(n_experts=4, rank=2, r_shared=1,
                               top_k=2, jitter=0.1)),
        ("kronecker-hybrid", dict(n_experts=4, rank=1, r_shared=1,
                                  top_k=2, jitter=0.1,
                                  dense_shared_ff=8)),
        ("kronecker-res", dict(n_experts=4, rank=1, r_shared=1,
                               top_k=2, jitter=0.1, res_rank=1,
                               res_init_scale=0.1)),
        ("kronecker-monarch", dict(n_experts=4, rank=2, r_shared=1,
                                   top_k=2, jitter=0.1)),
        ("kronecker-scale", dict(n_experts=4, rank=2, r_shared=1,
                                 top_k=2, jitter=0.1)),
    ]
    for ffn, kw in configs:
        model = MiniLM(vocab_size=48, d_model=64, n_layers=2, n_heads=4,
                       d_ff=128, ffn=ffn, ffn_kwargs=kw)
        ids = torch.randint(2, 48, (4, 8))
        _, losses = model(ids, ids)
        assert torch.isfinite(losses["total"]), ffn
        losses["total"].backward()
        assert model.blocks[0].ffn.router.weight.grad is not None, ffn
        macs = sweep_lm.active_macs_per_token(ffn, 128, 352, kw)
        assert macs > 0
        flags = sweep_lm.backend_flags(ffn, kw)
        args = train_lm.build_parser().parse_args(
            ["--ffn", ffn, "--d-ff", "352"] + flags)
        assert train_lm.ffn_kwargs_from_args(args) == kw

    kw6 = dict(n_experts=8, rank=6, r_shared=1, top_k=2, jitter=0.1)
    base = sweep_lm.active_macs_per_token("kronecker-cal", 128, 352, kw6)
    pair = sweep_lm._pair_macs_per_rank(128, 352)
    assert sweep_lm.active_macs_per_token(
        "kronecker-monarch", 128, 352, kw6) == base
    assert sweep_lm.active_macs_per_token(
        "kronecker-scale", 128, 352, kw6) == base
    kw_hy = dict(kw6, rank=5, dense_shared_ff=30)
    assert sweep_lm.active_macs_per_token(
        "kronecker-hybrid", 128, 352, kw_hy) == \
        base - 2 * pair + 3 * 128 * 30
    kw_res = dict(kw6, rank=4, res_rank=2)
    assert sweep_lm.active_macs_per_token(
        "kronecker-res", 128, 352, kw_res) == \
        base - 2 * 2 * pair + 2 * 2 * 3 * (128 + 352)
    # Storage accounting through model_stats includes variant extras.
    st_hy = sweep_lm.model_stats("kronecker-hybrid", 352, kw_hy)
    assert st_hy["ffn_params"] == 143_168
    st_res = sweep_lm.model_stats("kronecker-res", 352, kw_res)
    assert st_res["ffn_params"] == 143_168
    # 3 output-scale scalars per block x 2 blocks.
    st_scale = sweep_lm.model_stats("kronecker-scale", 352, kw6)
    assert st_scale["ffn_params"] == 143_174


def test_train_lm_v4_flags_and_bank_param_detection():
    args = train_lm.build_parser().parse_args([])
    assert args.dense_shared_ff == 0
    assert args.res_rank == 0
    assert args.res_init_scale == 0.1
    hy = train_lm.build_parser().parse_args(
        ["--ffn", "kronecker-hybrid", "--rank", "5",
         "--dense-shared-ff", "30"])
    assert train_lm.ffn_kwargs_from_args(hy) == dict(
        n_experts=8, rank=5, r_shared=1, top_k=2,
        dense_shared_ff=30, jitter=0.1)
    res = train_lm.build_parser().parse_args(
        ["--ffn", "kronecker-res", "--rank", "4", "--res-rank", "2",
         "--res-init-scale", "0.05"])
    assert train_lm.ffn_kwargs_from_args(res) == dict(
        n_experts=8, rank=4, r_shared=1, top_k=2, res_rank=2,
        res_init_scale=0.05, jitter=0.1)
    assert train_lm._is_bank_param("blocks.0.ffn.res_U.gate")
    assert train_lm._is_bank_param("blocks.0.ffn.res_V.down")
    assert not train_lm._is_bank_param("blocks.0.ffn.proj_scale.gate")
