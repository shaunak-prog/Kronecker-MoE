import torch

from kronecker.peer import ProductKeyMemory, hash_collisions


def test_pkm_output_shape_and_sparse_grad():
    pkm = ProductKeyMemory(d_model=32, n_keys_1=16, n_keys_2=16, d_mem=16,
                           top_k=3, trainable_table=True)
    x = torch.randn(5, 32, requires_grad=True)
    y, info = pkm(x)
    assert y.shape == (5, 32)
    assert info["slots"].shape == (5, 3)
    y.sum().backward()
    grad = pkm.table.weight.grad
    assert grad is not None
    assert grad.is_sparse  # only fetched rows receive gradient


def test_pkm_gate_is_differentiable_through_scores():
    pkm = ProductKeyMemory(d_model=32, n_keys_1=16, n_keys_2=16, d_mem=16,
                           top_k=3, trainable_table=False)
    x = torch.randn(4, 32, requires_grad=True)
    y, _ = pkm(x)
    y.sum().backward()
    assert pkm.proj1.weight.grad is not None
    assert pkm.proj1.weight.grad.abs().max() > 0


def test_compositional_heads_crush_collisions():
    torch.manual_seed(0)
    queries = torch.randn(2048, 64)
    single = hash_collisions(queries, n_heads=1, rows_per_head=4096)
    multi = hash_collisions(queries, n_heads=4, rows_per_head=8)
    assert multi["joint_all_heads"] <= single["joint_all_heads"]
