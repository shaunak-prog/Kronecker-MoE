"""Tests for V3 calibrated asymmetric init (+) iso-storage low-rank control."""

import math

import pytest
import torch

from kronecker.dims import kron_pair
from kronecker.init import (
    calibrated_bank_scales,
    calibrated_triple_scales,
    dense_default_std,
    init_kron_banks,
    init_kron_triple,
)
from kronecker.kron import reference_kron_matrix
from kronecker.layer import KroneckerMoEMLP
from kronecker.layer3 import Kronecker3MoEMLP
from kronecker.layer4 import CalibratedKroneckerMoEMLP
from kronecker.baselines import LowRankMoEMLP


def test_calibrated_2factor_scales_match_dense_variance():
    for d_out, d_in, rank in [(352, 128, 2), (352, 128, 6), (128, 352, 6),
                              (64, 128, 4), (128, 64, 3)]:
        (m1, n1), (m2, n2) = kron_pair(d_out, d_in)
        std_a, std_b = calibrated_bank_scales(n1, n2, rank)
        eff_var = rank * (std_a ** 2) * (std_b ** 2)
        assert eff_var == pytest.approx(dense_default_std(n1 * n2) ** 2)
        # still asymmetric: trailing factor and leading factor differ in scale
        assert std_a > std_b


def test_calibrated_3factor_scales_match_dense_variance():
    for d_out, d_in, rank in [(352, 128, 2), (128, 352, 5)]:
        # use the repo's triple geometry
        from kronecker.dims import kron_triple
        (m1, n1), (m2, n2), (m3, n3) = kron_triple(d_out, d_in)
        sa, sb, sc = calibrated_triple_scales(n1, n2, n3, rank)
        eff_var = rank * (sa ** 2) * (sb ** 2) * (sc ** 2)
        assert eff_var == pytest.approx(dense_default_std(n1 * n2 * n3) ** 2)


def test_calibrated_2factor_empirical_product_rms():
    torch.manual_seed(0)
    rank, m1, n1, m2, n2 = 4, 16, 8, 22, 16
    A = torch.empty(rank, m1, n1)
    B = torch.empty(rank, m2, n2)
    init_kron_banks(A, B, mode="calibrated")
    W = reference_kron_matrix(A, B)
    rms = W.pow(2).mean().sqrt().item()
    assert rms == pytest.approx(dense_default_std(n1 * n2), rel=0.15)
    # much larger than the asymmetric mode's 1e-3 trailing factor
    A2 = torch.empty(rank, m1, n1)
    B2 = torch.empty(rank, m2, n2)
    init_kron_banks(A2, B2, mode="asymmetric")
    assert W.pow(2).mean().sqrt().item() > 20 * reference_kron_matrix(A2, B2).pow(2).mean().sqrt().item()


def test_calibrated_3factor_empirical_product_rms():
    torch.manual_seed(1)
    rank, m1, n1, m2, n2, m3, n3 = 2, 4, 4, 8, 4, 11, 8
    A, B, C = torch.empty(rank, m1, n1), torch.empty(rank, m2, n2), torch.empty(rank, m3, n3)
    init_kron_triple(A, B, C, mode="calibrated")
    W = torch.kron(A[0], torch.kron(B[0], C[0]))
    for t in range(1, rank):
        W = W + torch.kron(A[t], torch.kron(B[t], C[t]))
    assert W.pow(2).mean().sqrt().item() == pytest.approx(
        dense_default_std(n1 * n2 * n3), rel=0.2)


def test_v3_param_count_and_forward_backward_and_telemetry():
    kw = dict(d_model=64, d_ff=128, n_experts=4, rank=2, r_shared=1, top_k=2)
    core = KroneckerMoEMLP(**kw)
    v3 = CalibratedKroneckerMoEMLP(**kw)
    assert sum(p.numel() for p in v3.parameters()) == \
        sum(p.numel() for p in core.parameters())
    x = torch.randn(16, 64)
    y = v3(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert v3.router.weight.grad is not None
    t = v3.telemetry()
    for key in ("aux_loss", "routing_entropy", "routing_entropy_max",
                "dead_experts", "bank_A_rms", "bank_B_rms",
                "effective_product_rms", "init_effective_product_rms"):
        assert key in t
    assert t["init_effective_product_rms"] > 0
    # calibrated branch is not born at near-zero output like asymmetric init
    torch.manual_seed(0)
    core2 = KroneckerMoEMLP(**kw, init="asymmetric")
    torch.manual_seed(0)
    v32 = CalibratedKroneckerMoEMLP(**kw)
    with torch.no_grad():
        xn = torch.randn(64, 64)
        assert v32(xn).norm() > 5 * core2(xn).norm()


def test_lowrank_moe_exact_storage_match_and_contract():
    kw = dict(d_model=128, d_ff=352, n_experts=8, rank=6, r_shared=1, top_k=2)
    kron = KroneckerMoEMLP(**kw)
    lr = LowRankMoEMLP(**kw)
    kron_ffn = sum(p.numel() for n, p in kron.named_parameters())
    lr_ffn = sum(p.numel() for n, p in lr.named_parameters())
    assert lr_ffn == kron_ffn == 71_584
    x = torch.randn(12, 128)
    lr.train()
    y = lr(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert lr.router.weight.grad is not None
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in lr.shared.parameters())
    lr.eval()
    with torch.no_grad():
        assert torch.equal(lr(x), lr(x))
    tel = lr.telemetry()
    for key in ("aux_loss", "routing_entropy", "routing_entropy_max",
                "dead_experts"):
        assert key in tel
    prof = lr.param_profile()
    assert prof["lowrank_ffn_params"] == kron_ffn
    assert prof["active_lowrank_bank_per_token"] == 18_720


def test_new_backends_through_minilm_and_macs_accounting():
    import sweep_lm
    from kronecker.transformer import MiniLM
    for ffn, kw in [
        ("kronecker-cal", dict(n_experts=4, rank=2, r_shared=1, top_k=2, jitter=0.1)),
        ("lowrank-moe", dict(n_experts=4, rank=2, r_shared=1, top_k=2, jitter=0.1)),
    ]:
        model = MiniLM(vocab_size=48, d_model=64, n_layers=2, n_heads=4,
                       d_ff=128, ffn=ffn, ffn_kwargs=kw)
        ids = torch.randint(2, 48, (4, 8))
        _, losses = model(ids, ids)
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        macs = sweep_lm.active_macs_per_token(ffn, 128, 352, kw)
        assert macs > 0
    # low-rank control is far cheaper in active MACs at identical storage
    kw = dict(n_experts=8, rank=6, r_shared=1, top_k=2, jitter=0.1)
    assert sweep_lm.active_macs_per_token("kronecker-cal", 128, 352, kw) == \
        sweep_lm.active_macs_per_token("kronecker", 128, 352, kw)
    lr_macs = sweep_lm.active_macs_per_token("lowrank-moe", 128, 352, kw)
    assert lr_macs == (2 * 6 + 1) * 3 * (128 + 352) + 128 * 8


def test_train_lm_new_flags_defaults_and_ffn_kwargs():
    import train_lm
    args = train_lm.build_parser().parse_args([])
    assert args.bank_lr_mult == 1.0
    assert args.bank_wd is None
    assert args.warmup_frac == 0.05
    assert args.weight_decay == train_lm.WEIGHT_DECAY
    assert args.out_dir == "results"
    # locked defaults unchanged
    assert train_lm.ffn_kwargs_from_args(args) == dict(
        n_experts=8, rank=2, r_shared=1, top_k=2, jitter=0.1)
    a = train_lm.build_parser().parse_args(
        ["--ffn", "kronecker-cal", "--rank", "6", "--d-ff", "352"])
    assert a.ffn == "kronecker-cal"
    assert train_lm.ffn_kwargs_from_args(a) == dict(
        n_experts=8, rank=6, r_shared=1, top_k=2, jitter=0.1)
    b = train_lm.build_parser().parse_args(
        ["--ffn", "lowrank-moe", "--rank", "6", "--d-ff", "352"])
    assert b.ffn == "lowrank-moe"
    assert train_lm.ffn_kwargs_from_args(b) == dict(
        n_experts=8, top_k=2, rank=6, r_shared=1, jitter=0.1)
    assert train_lm._is_bank_param("blocks.0.ffn.A.gate")
    assert train_lm._is_bank_param("blocks.0.ffn.B.up_shared")
    assert train_lm._is_bank_param("blocks.0.ffn.experts.0.gate.U")
    assert not train_lm._is_bank_param("blocks.0.ffn.router.weight")
