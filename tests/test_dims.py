import pytest

from kronecker.dims import PRESETS, factor_pair, kron_pair, profile


@pytest.mark.parametrize("d,expected", [
    (4096, (64, 64)),
    (14336, (112, 128)),   # the notes' d_ff factorization
    (128, (8, 16)),
    (7, (1, 7)),           # prime fallback
    (1, (1, 1)),
])
def test_factor_pair(d, expected):
    assert factor_pair(d) == expected


def test_kron_pair_products():
    (m1, n1), (m2, n2) = kron_pair(14336, 4096)
    assert m1 * m2 == 14336 and n1 * n2 == 4096
    assert (m1, m2) == (112, 128) and (n1, n2) == (64, 64)


def test_profile_llama_like_matches_notes():
    """The design notes' headline: 4096x4096 dense expert == 16.7M params;
    one r=1 rank pair == 8,192 params -> 2048x per-matrix compression."""
    (m1, n1), (m2, n2) = kron_pair(4096, 4096)
    per_rank = m1 * n1 + m2 * n2
    assert per_rank == 8192
    assert (4096 * 4096) // per_rank == 2048


def test_profile_consistency():
    for name, c in PRESETS.items():
        p = profile(c["d_model"], c["d_ff"], c["n_experts"], c["rank"],
                    c["r_shared"], c["top_k"])
        assert p["bank_params"] == p["kronecker_ffn_params"] - p["shared_params"] - p["router_params"]
        assert p["compression_vs_dense_moe"] > 10  # all presets compress hard
        assert p["active_kronecker_params_per_token"] < p["dense_moe_ffn_params"]
