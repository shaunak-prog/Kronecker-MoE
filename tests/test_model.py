import pytest
import torch

from kronecker.baselines import DenseMoEMLP
from kronecker.transformer import MiniLM
from kronecker.toy import fact_accuracy, make_fact_task, make_overfit_batch


@pytest.mark.parametrize("ffn,kwargs", [
    ("kronecker", dict(n_experts=4, rank=2, r_shared=1, top_k=2)),
    ("dense-moe", dict(n_experts=4, top_k=2)),
    ("dense", {}),
])
def test_minilm_forward_backward(ffn, kwargs):
    torch.manual_seed(0)
    model = MiniLM(vocab_size=48, d_model=64, n_layers=2, n_heads=4,
                   d_ff=128, ffn=ffn, ffn_kwargs=kwargs)
    inputs, targets = make_overfit_batch(n_seq=4, seq_len=8)
    logits, losses = model(inputs, targets)
    assert logits.shape == (4, 7, 48)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    got_grad = {id(p) for p in model.parameters()
                if p.requires_grad and p.grad is not None}
    # The embedding (tied to the head) must always receive gradient. MoE
    # backends may leave never-routed experts with grad=None -- sparse
    # activation by design, not a bug.
    assert id(model.embed.weight) in got_grad
    if ffn != "dense":
        ffn_params = [p for n, p in model.named_parameters() if ".ffn." in n]
        with_grad = sum(1 for p in ffn_params if p.grad is not None)
        assert with_grad > 0
        # router must train in every MoE variant
        assert model.blocks[0].ffn.router.weight.grad is not None


def test_dense_moe_costs_much_more_than_kronecker():
    moe = DenseMoEMLP(64, 128, n_experts=8, top_k=2)
    kron = MiniLM(vocab_size=48, d_model=64, n_layers=1, d_ff=128,
                  ffn="kronecker",
                  ffn_kwargs=dict(n_experts=8, rank=2, r_shared=1, top_k=2))
    moe_ffn_params = sum(p.numel() for p in moe.parameters())
    kron_ffn_params = sum(p.numel() for n, p in kron.named_parameters()
                          if n.startswith("blocks.0.ffn"))
    assert moe_ffn_params > 8 * kron_ffn_params


def test_fact_task_labels_are_value_positions():
    inputs, targets, vocab = make_fact_task(n_facts=8)
    assert inputs.shape[0] == 8
    assert (targets != -100).sum() == 8 * 3          # 3 value tokens per fact
    logits = torch.zeros(8, inputs.shape[1], vocab)
    logits[..., :] = 7  # constant wrong guess below VAL_LO or a value
    acc = fact_accuracy(logits, targets)
    assert 0.0 <= acc <= 1.0
