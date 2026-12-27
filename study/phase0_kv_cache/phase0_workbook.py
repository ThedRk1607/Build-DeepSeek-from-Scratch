# phase0_workbook.py
# Phase 0 workbook — run me:  python study/phase0_kv_cache/phase0_workbook.py
#
# Three experiments + self-graded predictions.
# RULE OF THE WORKBOOK: every place marked [PREDICT] — write your guess in
# the PREDICT dict at the top BEFORE looking at the output. Wrong guesses
# are where the learning is.

import math
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "ch06" / "01_main-chapter-code"))
from model import DeepSeekAttention, ModelArgs  # noqa: E402

BYTES = 2  # fp16
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ┌─────────────────────────────────────────────────────────────┐
# │ [PREDICT] Fill these in BEFORE running. Numbers or "bigger"/ │
# │ "smaller"/"same" are fine. Answers are self-graded below.    │
# └─────────────────────────────────────────────────────────────┘
PREDICT = {
    # Q1: the repo config has d_model=256, heads=8, so d_head=32.
    # How many BYTES does ONE layer's cache use for ONE token (MHA, fp16)?
    "q1_mha_bytes_per_token_per_layer": None,
    # Q2: the MLA layer in model.py caches c_kv (d_latent) plus rope keys
    # (heads × d_rope). With d_latent=64, d_rope=16, heads=8:
    # how many bytes for one token, one layer?
    "q2_mla_bytes_per_token_per_layer": None,
    # Q3: if we generate 64 tokens with vs without cache, which is faster,
    # and roughly how many times (guess an order of magnitude)?
    "q3_cached_vs_recompute_speedup": None,
}


def banner(text: str):
    print("\n" + "=" * 64 + f"\n{text}\n" + "=" * 64)


# ─────────────────────────────────────────────────────────────────────
# Experiment 1 — look at real cache shapes (repo config, real module)
# ─────────────────────────────────────────────────────────────────────
def experiment_1():
    banner("EXPERIMENT 1 — what the cache actually looks like")
    args = ModelArgs(d_model=256, n_layers=1, num_heads=8, d_latent=64,
                     d_rope=16, vocab_size=100, max_seq_len=64, dropout=0.0)
    d_head = args.d_model // args.num_heads

    attn = DeepSeekAttention(args).eval()
    x = torch.randn(1, 8, args.d_model)  # 8-token prompt
    mask = torch.zeros(8, 8).masked_fill(
        torch.triu(torch.ones(8, 8, dtype=torch.bool), 1), float("-inf"))
    with torch.no_grad():
        _, (c_kv, k_r) = attn(x, mask.unsqueeze(0).unsqueeze(0))

    print(f"prompt length S=8, heads={args.num_heads}, d_head={d_head}")
    print(f"  MLA cache tensor 1  c_kv : {tuple(c_kv.shape)}  <- ONE latent per token")
    print(f"  MLA cache tensor 2  k_r  : {tuple(k_r.shape)}  <- rope keys per head")
    print()
    print(f"  an MHA layer would instead cache K and V:")
    print(f"     K: (1, {args.num_heads}, 8, {d_head})  V: (1, {args.num_heads}, 8, {d_head})")

    mha_bytes = 2 * args.num_heads * 8 * d_head * BYTES
    mla_bytes = (c_kv.numel() + k_r.numel()) * BYTES
    print(f"\n  bytes for the 8-token cache:  MHA={mha_bytes}  MLA={mla_bytes}")
    print(f"  -> per token per layer:  MHA={mha_bytes // 8} B   MLA={mla_bytes // 8} B")

    # Self-grade Q1/Q2
    expect_q1 = 2 * args.d_model * BYTES
    expect_q2 = (args.d_latent + args.num_heads * args.d_rope) * BYTES
    grade("Q1 (MHA bytes/token/layer)", PREDICT["q1_mha_bytes_per_token_per_layer"],
          expect_q1, tolerance_hint=f"answer is {expect_q1}")
    grade("Q2 (MLA bytes/token/layer)", PREDICT["q2_mla_bytes_per_token_per_layer"],
          expect_q2, tolerance_hint=f"answer is {expect_q2}")


# ─────────────────────────────────────────────────────────────────────
# Experiment 2 — cached decode vs recomputing the prefix every step
# ─────────────────────────────────────────────────────────────────────
def experiment_2():
    banner("EXPERIMENT 2 — why the cache makes decode fast (wall clock)")
    args = ModelArgs(d_model=384, n_layers=8, num_heads=8, d_latent=96,
                     d_rope=24, vocab_size=100, max_seq_len=256, dropout=0.0)
    from model import MiniDeepSeek
    torch.manual_seed(0)
    model = MiniDeepSeek(args).to(DEVICE).eval()

    prompt = torch.randint(0, 100, (1, 128), device=DEVICE)
    n_new = 48

    def sync():
        if DEVICE == "mps":
            torch.mps.synchronize()

    def path_cached():
        with torch.no_grad():
            _, cache = model(prompt)
            for _ in range(n_new):
                nxt = torch.randint(0, 100, (1, 1), device=DEVICE)
                _, cache = model(nxt, past_kv_cache=cache)

    def path_recompute():
        seq = prompt
        with torch.no_grad():
            for _ in range(n_new):
                model(seq)[:2]
                nxt = torch.randint(0, 100, (1, 1), device=DEVICE)
                seq = torch.cat([seq, nxt], dim=1)

    # warmup (compilation, memory allocation) — never time the first run
    path_cached(); path_recompute()

    t0 = time.perf_counter(); path_cached();    sync()
    t_cached = time.perf_counter() - t0
    t0 = time.perf_counter(); path_recompute(); sync()
    t_recompute = time.perf_counter() - t0

    speedup = t_recompute / t_cached
    print(f"generating {n_new} tokens after a {prompt.shape[1]}-token prompt")
    print(f"(model: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params on {DEVICE})")
    print(f"  with cache      : {t_cached * 1000:7.1f} ms")
    print(f"  recompute prefix: {t_recompute * 1000:7.1f} ms")
    print(f"  -> cached decode is ~{speedup:.1f}x faster")
    print("  (the recompute path also re-attends over the WHOLE growing prefix")
    print("   every step — its total work grows ~ n_new², the cached path ~ n_new)")

    grade("Q3 (cached vs recompute speedup)",
          PREDICT["q3_cached_vs_recompute_speedup"], speedup,
          tolerance_hint=f"measured ~{speedup:.0f}x; anything within ~3x counts")


def grade(name, guess, answer, tolerance_hint=""):
    if guess is None:
        print(f"  [ ] {name}: you didn't fill in a prediction! (hint: {tolerance_hint})")
        return
    if isinstance(answer, (int, float)) and isinstance(guess, (int, float)):
        ok = abs(guess - answer) <= max(0.25 * abs(answer), 2) or (
            isinstance(guess, str))
        mark = "x" if ok else " "
        print(f"  [{mark}] {name}: your guess={guess}, answer={answer}. {tolerance_hint if not ok else 'good!'}")
    else:
        print(f"  [ ] {name}: your guess={guess!r}, answer={answer!r}")


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    experiment_1()
    experiment_2()
    banner("WHAT TO DO NOW")
    print("""
1. Re-run with your PREDICT dict filled in. Get all 3 right? Phase 0 core is done.
2. TWEAK (edit the file, re-run, observe):
   a. Experiment 1: set d_latent=128 (double it). What happens to the MLA
      cache per token? To the MHA/MLA gap?
   b. Experiment 1: set num_heads=16 (keep d_model). What happens to MHA
      cache? To MLA? Why do they move differently?
   c. Experiment 2: raise n_new to 64. Does the speedup grow? Why?
3. Answer LESSON.md §4's three questions out loud — in your own words.
4. Come back and tell me your answers → we do the explain-back quiz → Phase 1.
""")
