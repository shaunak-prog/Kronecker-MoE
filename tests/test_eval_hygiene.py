"""Eval hygiene: router jitter is training-only for every backend, and the
hierarchical layer's telemetry stays on the activation device."""

import pytest
import torch

from kronecker.baselines import DenseMoEMLP
from kronecker.layer import KroneckerMoEMLP
from kronecker.layer3 import HierarchicalKroneckerMoEMLP, Kronecker3MoEMLP


def _make(name: str, jitter: float):
    if name == "kronecker":
        return KroneckerMoEMLP(64, 128, n_experts=4, rank=1, r_shared=1,
                               top_k=2, jitter=jitter)
    if name == "kronecker3":
        return Kronecker3MoEMLP(64, 128, n_experts=4, rank=1, r_shared=1,
                                top_k=2, jitter=jitter)
    if name == "kronecker-hier":
        return HierarchicalKroneckerMoEMLP(
            64, 128, n_domains=2, n_specialists=3, r_base=1,
            top_k_domains=1, top_k_specialists=2, jitter=jitter)
    if name == "dense-moe":
        return DenseMoEMLP(64, 128, n_experts=4, top_k=2, jitter=jitter)
    raise ValueError(name)


LAYERS = ["kronecker", "kronecker3", "kronecker-hier", "dense-moe"]


@pytest.mark.parametrize("name", LAYERS)
def test_eval_disables_router_jitter(name):
    torch.manual_seed(0)
    layer = _make(name, jitter=0.5)
    x = torch.randn(32, 64)
    layer.eval()
    with torch.no_grad():
        a = layer(x)
        b = layer(x)
    assert torch.equal(a, b)


@pytest.mark.parametrize("name", LAYERS)
def test_train_keeps_router_jitter(name):
    torch.manual_seed(0)
    layer = _make(name, jitter=0.5)
    x = torch.randn(64, 64)
    layer.train()
    with torch.no_grad():
        a = layer(x)
        b = layer(x)
    assert not torch.allclose(a, b)


def test_hier_telemetry_tracks_activation_device():
    layer = HierarchicalKroneckerMoEMLP(
        64, 128, n_domains=2, n_specialists=3, r_base=1,
        top_k_domains=1, top_k_specialists=2, jitter=0.0)
    x = torch.randn(16, 64)
    layer(x)
    assert layer.last_specialist_load.device == x.device
    assert layer.last_specialist_load.sum() == 32.0  # one domain x 2 specs/tok
