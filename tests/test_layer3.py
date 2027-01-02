"""V1 (flat 3-factor) and V2 (hierarchical) layer behaviour."""

import pytest
import torch

from kronecker.layer3 import HierarchicalKroneckerMoEMLP, Kronecker3MoEMLP

V1 = dict(d_model=64, d_ff=128, n_experts=6, rank=2, r_shared=1, top_k=2)
V2 = dict(d_model=64, d_ff=128, n_domains=4, n_specialists=4, r_base=1,
          top_k_domains=1, top_k_specialists=2)


def test_v1_forward_and_grad_flow():
    layer = Kronecker3MoEMLP(**V1)
    x = torch.randn(12, 64) * 3
    layer(x).sum().backward()
    for p in list(layer.A["gate"].flatten(1)) + list(layer.B["gate"].flatten(1)):
        assert p.numel() > 0
    # shared base ranks are always applied -> always receive gradient
    assert layer.A["gate_shared"].grad.abs().max() > 0
    assert layer.router.weight.grad is not None
    assert 1.0 - 1e-5 <= float(layer.last_aux) <= V1["n_experts"] + 1e-5


def test_v2_forward_and_grad_flow():
    layer = HierarchicalKroneckerMoEMLP(**V2)
    x = torch.randn(12, 64) * 3
    layer(x).sum().backward()
    assert layer.A["gate"].grad.abs().max() > 0        # base always on
    assert layer.B["gate"].grad is not None            # some domains routed
    assert layer.C["gate"].grad is not None            # some specialists used
    assert layer.coarse.weight.grad is not None
    assert layer.fine.grad is not None                 # fine router trains


def test_v2_asymmetric_init_near_zero_output_and_unlocked_C_gradient():
    asym = HierarchicalKroneckerMoEMLP(**V2, init="asymmetric")
    kaiming = HierarchicalKroneckerMoEMLP(**V2, init="kaiming")
    x = torch.randn(12, 64)
    assert asym(x).norm() < 0.1 * kaiming(x).norm()
    # C's step-0 gradient must dwarf the symmetric 0.02-noise baseline (the
    # last factor moves first and the product escapes the saddle). Note the
    # tiny absolute scales: with THREE multiplicands, products shrink even
    # faster than in the 2-factor case -- asymmetric init buys ~6 orders of
    # magnitude of gradient here, which is exactly why deep factorizations
    # need it.
    trap = HierarchicalKroneckerMoEMLP(**V2, init="symmetric")
    torch.nn.functional.mse_loss(trap(x), torch.randn_like(x)).backward()
    layer = HierarchicalKroneckerMoEMLP(**V2, init="asymmetric")
    torch.nn.functional.mse_loss(layer(x), torch.randn_like(x)).backward()
    gC_asym = layer.C["gate"].grad.abs().mean()
    gC_trap = trap.C["gate"].grad.abs().mean()
    assert gC_asym > 100 * gC_trap


def test_v2_routing_respects_hierarchy():
    """Specialists of a domain may only be selected when that domain was
    chosen by the coarse router (structural property of the tree)."""
    layer = HierarchicalKroneckerMoEMLP(**V2)
    x = torch.randn(16, 64) * 5
    layer(x)
    chosen_domains = layer.last_coarse_ids[:, 0]
    used = layer.last_specialist_load
    assert (used.sum(0) > 0).nonzero().numel() >= 1
    # no load on specialists of never-chosen domains
    for d in range(layer.n_domains):
        if int((chosen_domains == d).sum()) == 0:
            assert used[d].sum() == 0


def test_param_profiles_compress():
    from kronecker.dims import profile
    p3 = Kronecker3MoEMLP(**V1).param_profile()
    p2f = profile(V1["d_model"], V1["d_ff"], V1["n_experts"], V1["rank"],
                  V1["r_shared"], V1["top_k"], factors=2)
    assert p3["factors"] == 3
    assert p3["block_params_per_rank"] < p2f["block_params_per_rank"]  # V1 smaller
    ph = HierarchicalKroneckerMoEMLP(**V2).param_profile()
    assert ph["virtual_experts"] == V2["n_domains"] * V2["n_specialists"]
    assert ph["param_blocks"] < ph["virtual_experts"] * 2


def test_mini_lm_accepts_extension_backends():
    from kronecker.transformer import MiniLM
    for ffn, kw in [("kronecker3", dict(n_experts=4, rank=2, r_shared=1, top_k=2)),
                    ("kronecker-hier", dict(n_domains=4, n_specialists=4))]:
        model = MiniLM(vocab_size=48, d_model=64, n_layers=2, n_heads=4,
                       d_ff=128, ffn=ffn, ffn_kwargs=kw)
        ids = torch.randint(2, 48, (4, 8))
        _, losses = model(ids, ids)
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        assert model.embed.weight.grad is not None


def test_all_backends_expose_standard_telemetry_contract():
    """train_toy.py / bench.py log a shared key set for every backend
    (aux_loss, routing_entropy(_max), dead_experts); a KeyError here is
    exactly the CI bug that motivated this test."""
    from kronecker.layer import KroneckerMoEMLP
    from kronecker.layer3 import HierarchicalKroneckerMoEMLP, Kronecker3MoEMLP

    layers = [
        KroneckerMoEMLP(d_model=64, d_ff=128, n_experts=4, rank=2,
                        r_shared=1, top_k=2),
        Kronecker3MoEMLP(**V1),
        HierarchicalKroneckerMoEMLP(**V2),
    ]
    x = torch.randn(16, 64) * 3
    for layer in layers:
        layer(x)
        t = layer.telemetry()
        for key in ("aux_loss", "routing_entropy", "routing_entropy_max",
                    "dead_experts"):
            assert key in t, f"{type(layer).__name__}.telemetry() missing '{key}'"
        assert t["routing_entropy"] <= t["routing_entropy_max"] + 1e-6
