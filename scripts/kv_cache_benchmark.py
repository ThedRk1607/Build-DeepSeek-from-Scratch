"""KV-cache memory benchmark: MHA vs MLA, per token.

Two parts:

1. Empirical — build the repo's MLA attention (ch06) and a plain-MHA reference
   at the same config, run a forward pass, and measure the actual cached bytes.
2. Analytic — per-token cache formulas for DeepSeek-V3's published dimensions
   (n_heads=128, d_head=128, d_latent=512, d_rope=64), including the
   "weight-absorbed" inference mode where only the latent vector and the shared
   RoPE key are cached.

Run:  python scripts/kv_cache_benchmark.py
"""

import math
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "ch06" / "01_main-chapter-code"))
from model import DeepSeekAttention, ModelArgs  # noqa: E402

BYTES = 2  # fp16


def empirical_mla_vs_mha() -> None:
    print("=" * 62)
    print("1. Empirical measurement (repo config, actual forward pass)")
    print("=" * 62)
    args = ModelArgs(d_model=256, n_layers=1, num_heads=8, d_latent=64,
                     d_rope=16, vocab_size=100, max_seq_len=64)
    seq = 32
    torch.manual_seed(0)

    attn = DeepSeekAttention(args).eval()
    x = torch.randn(1, seq, args.d_model)
    mask = torch.zeros(seq, seq).masked_fill(
        torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1), float("-inf"))
    with torch.no_grad():
        _, (c_kv, k_r) = attn(x, mask.unsqueeze(0).unsqueeze(0))
    mla_bytes = (c_kv.numel() + k_r.numel()) * BYTES

    # Plain MHA reference at the same d_model: cache is K and V, each [1, H, S, d_head].
    d_head = args.d_model // args.num_heads
    mha_bytes = 2 * args.num_heads * seq * d_head * BYTES

    print(f"  config: d_model={args.d_model}, heads={args.num_heads}, "
          f"d_head={d_head}, d_latent={args.d_latent}, d_rope={args.d_rope}")
    print(f"  MHA cache : {mha_bytes / 1024:8.1f} KB  "
          f"({2 * args.d_model * BYTES} B per token per layer)")
    print(f"  MLA cache : {mla_bytes / 1024:8.1f} KB  "
          f"({mla_bytes // seq // BYTES * BYTES} B per token per layer)")
    print(f"  -> MLA cache is {mha_bytes / mla_bytes:.2f}x smaller at this config")
    print()


def analytic_deepseek_v3() -> None:
    print("=" * 62)
    print("2. Analytic per-token cost at DeepSeek-V3 published dims")
    print("=" * 62)
    H, d_head, d_latent, d_rope = 128, 128, 512, 64
    mha = 2 * H * d_head                       # K and V for every head
    mla_unabsorbed = d_latent + H * d_rope     # what this repo's code caches
    mla_absorbed = d_latent + d_rope           # weight absorption: RoPE key shared across heads

    rows = [
        ("MHA", mha),
        ("MLA, unabsorbed (repo implementation)", mla_unabsorbed),
        ("MLA, weight-absorbed (published mode)", mla_absorbed),
    ]
    print(f"  {'variant':<40}{'B/token/layer':>14}{'vs MHA':>10}")
    for name, elems in rows:
        print(f"  {name:<40}{elems * BYTES:>12}{mha / elems:>9.1f}x")
    print()
    print("  Weight absorption is the point of MLA: instead of caching")
    print("  per-head K/V, you cache one latent vector plus one shared")
    print("  RoPE key, and fold W_UK/W_UV into the projections at decode.")
    print()


if __name__ == "__main__":
    empirical_mla_vs_mha()
    analytic_deepseek_v3()
