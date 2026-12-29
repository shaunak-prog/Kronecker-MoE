import torch

from kronecker.router import load_balance_loss, routing_entropy, topk_gating


def test_topk_selects_exactly_k_per_token():
    logits = torch.randn(32, 8)
    g = topk_gating(logits, k=2)
    assert g.mask.sum(-1).eq(2).all()
    assert g.ids.shape == (32, 2)
    assert g.weights.shape == (32, 2)
    assert torch.allclose(g.weights.sum(-1), torch.ones(32), atol=1e-6)


def test_aux_loss_minimal_when_balanced():
    probs = torch.full((64, 8), 1 / 8)
    mask = torch.zeros_like(probs)
    mask[:, 0] = 1.0  # first column; with uniform probs the loss is scale-fixed
    # rebuild a perfectly balanced hard mask: each expert gets 8 tokens
    idx = torch.arange(64) % 8
    mask = torch.zeros_like(probs).scatter_(1, idx[:, None], 1.0)
    loss = load_balance_loss(probs, mask)
    assert abs(float(loss) - 1.0) < 1e-6


def test_aux_loss_penalizes_collapse():
    probs = torch.zeros(64, 8)
    probs[:, 0] = 1.0
    mask = probs.clone()
    loss = load_balance_loss(probs, mask)
    assert float(loss) > 7.0  # collapse -> E (8 here)


def test_entropy_uniform_vs_collapsed():
    probs = torch.full((16, 8), 1 / 8)
    mask = torch.zeros_like(probs)
    mask[:, :2] = 1.0
    ent_bal = routing_entropy(probs, mask)
    collapsed = torch.zeros(16, 8)
    collapsed[:, 0] = 1.0
    mask2 = torch.zeros_like(collapsed)
    mask2[:, 0] = 1.0
    ent_bad = routing_entropy(collapsed, mask2)
    assert float(ent_bal) > float(ent_bad)
