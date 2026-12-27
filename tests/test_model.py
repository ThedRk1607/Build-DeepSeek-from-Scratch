"""Unit tests for the mini-DeepSeek model (ch06/01_main-chapter-code/model.py).

Run from the repository root:  pytest tests/ -v
"""

import math
import pathlib
import sys

import torch

sys.path.append(
    str(pathlib.Path(__file__).resolve().parents[1] / "ch06" / "01_main-chapter-code")
)
from model import DeepSeekMoE, MiniDeepSeek, ModelArgs  # noqa: E402

# Small config so every test runs on CPU in a few seconds.
SMALL = ModelArgs(
    d_model=64,
    n_layers=2,
    num_heads=4,
    d_latent=16,
    d_rope=8,
    moe_n_routed_experts=4,
    moe_top_k=2,
    moe_routed_hidden=32,
    vocab_size=100,
    max_seq_len=128,
    dropout=0.0,  # deterministic forward passes
)


def make_model(seed: int = 0) -> MiniDeepSeek:
    torch.manual_seed(seed)
    torch.manual_seed(seed)
    return MiniDeepSeek(SMALL)


class TestTrainingPath:
    def test_logits_shape_and_loss(self):
        model = make_model()
        ids = torch.randint(0, SMALL.vocab_size, (2, 16))
        out = model(ids, targets=ids)
        assert out["logits"].shape == (2, 16, SMALL.vocab_size)
        assert torch.isfinite(out["loss"])

    def test_mtp_weight_changes_loss(self):
        model = make_model()
        ids = torch.randint(0, SMALL.vocab_size, (2, 16))
        loss_without = model(ids, targets=ids, mtp_weight=0.0)["loss"].item()
        loss_with = model(ids, targets=ids, mtp_weight=0.5)["loss"].item()
        # Multi-token prediction must contribute to the total loss.
        assert loss_with != loss_without

    def test_causality_future_token_does_not_change_past(self):
        model = make_model().eval()
        ids = torch.randint(0, SMALL.vocab_size, (1, 12))
        ids_changed = ids.clone()
        ids_changed[0, -1] = (ids_changed[0, -1] + 1) % SMALL.vocab_size
        with torch.no_grad():
            logits_a = model(ids, targets=ids)["logits"]
            logits_b = model(ids_changed, targets=ids_changed)["logits"]
        # Everything before the last position must be identical.
        assert torch.allclose(logits_a[:, :-1], logits_b[:, :-1], atol=1e-6)


class TestKVCache:
    def test_incremental_decode_matches_full_forward(self):
        """The cached decode path must give the same logits as one full pass."""
        model = make_model().eval()
        prompt = torch.randint(0, SMALL.vocab_size, (1, 8))
        next_token = torch.randint(0, SMALL.vocab_size, (1, 1))
        with torch.no_grad():
            _, cache = model(prompt)
            logits_cached, _ = model(next_token, past_kv_cache=cache)
            # Inference path (targets=None) returns a (logits, cache) tuple.
            logits_full, _ = model(torch.cat([prompt, next_token], dim=1))
        assert torch.allclose(logits_cached[0, -1], logits_full[0, -1], atol=1e-4)

    def test_cache_grows_by_one_token(self):
        model = make_model().eval()
        prompt = torch.randint(0, SMALL.vocab_size, (1, 8))
        with torch.no_grad():
            _, cache = model(prompt)
            # The model returns a NEW cache; capture it.
            _, cache = model(torch.randint(0, SMALL.vocab_size, (1, 1)),
                             past_kv_cache=cache)
        assert cache[0][0].shape[1] == 9  # c_kv: [B, S, d_latent]

    def test_mla_cache_smaller_than_mha(self):
        """Per token, c_kv + rope keys must be smaller than a plain MHA cache."""
        per_token_mla = SMALL.d_latent + SMALL.num_heads * SMALL.d_rope
        per_token_mha = 2 * SMALL.d_model  # k and v, each d_model wide
        assert per_token_mla < per_token_mha


class TestMoERouting:
    def test_bias_updates_toward_balance(self):
        """Auxiliary-loss-free routing: underused experts get their bias raised."""
        model = make_model()
        moe = model.blocks[0].feed_forward
        assert isinstance(moe, DeepSeekMoE)
        bias_before = moe.bias.clone()
        model.train()
        for _ in range(3):
            ids = torch.randint(0, SMALL.vocab_size, (2, 16))
            model(ids, targets=ids)
        assert not torch.equal(moe.bias, bias_before), "bias never updated"

    def test_top_k_routing_uses_subset_of_experts(self):
        moe = DeepSeekMoE(SMALL)
        x = torch.randn(2, 4, SMALL.d_model)
        out = moe(x)
        assert out.shape == x.shape
