# Phase 0 — Attention, the KV Cache, and Why Decode Is Slow

*Read this once, slowly. ~30 minutes. Everything here is the foundation for
Phase 1 (MLA absorption), so don't rush it.*

---

## 1. What attention actually does

A transformer generates text one token at a time. To predict the next token,
each new token must "look at" every previous token. Attention is that lookup:

1. Each token is turned into three vectors: **Q** (what am I looking for?),
   **K** (what do I contain?), **V** (what do I carry?).
2. The new token's **Q** is compared against **all previous K** → attention
   scores.
3. The scores weight the **V** vectors → a summary of everything so far.

For a sequence of `S` tokens with `H` heads of size `d_head`:

```
Q, K, V : [batch, heads, seq_len, head_dim]
scores  = Q @ Kᵀ / √d_head      → [batch, heads, S, S]
output  = softmax(scores) @ V   → [batch, heads, S, head_dim]
```

In our repo (`ch06/01_main-chapter-code/model.py`), `DeepSeekAttention` does
exactly this — it just splits K into two paths (content + RoPE position), a
trick we'll fully explain in Phase 1.

---

## 2. Why the KV cache exists

Generating 1,000 tokens means 1,000 forward passes. On pass *t*, the new token
only needs to attend to the past — it never needs attention *from* future
tokens (causality). So recomputing K and V for the whole prefix every step is
wasted work. Instead we **cache** them and append:

```
pass 1:  K,V for token 1        → cache = 1 token
pass 2:  K,V for token 2        → cache = 2 tokens
pass t:  new K,V appended       → cache = t tokens
```

This is what `past_kv` / `kv_cache` in `model.py` and the bonus notebooks do.

**Cache size per token, per layer (plain MHA):**

```
2 × num_heads × d_head × bytes   ← the 2 is: K and V are stored separately
```

Multiply by layers and sequence length for the whole model:

```
total = 2 × layers × heads × d_head × seq_len × bytes
```

For DeepSeek-V3's real dims (128 heads × 128 d_head, 61 layers, fp16):
**2 × 61 × 128 × 128 × 2 B ≈ 4 MB per token.** A 100k-token context would
need ~400 GB of cache *per user*. That's why cache design *is* inference
engineering.

---

## 3. Why decode is memory-bound (the interview answer)

During decode we produce **one token per pass**. The arithmetic is tiny
(one token through the network), but every pass must:

- read **all model weights** from memory (~GBs),
- read the **entire KV cache** so far (~MBs per token already generated).

The GPU spends its time *moving bytes*, not doing math. The metric is
**arithmetic intensity** (FLOPs per byte moved) — decode sits far below the
compute hardware's sweet spot, in the **memory-bound** regime.

**Consequence (memorize this):**

> Making the KV cache smaller doesn't just save memory — it makes decode
> *faster*, because there are fewer bytes to move per token.

That single sentence is why MLA, KV quantization, and cache sharing are the
hottest topics in inference engineering — and why our benchmark measures
*bytes per token*, not just quality.

---

## 4. The three questions you must answer before Phase 1

1. What are the shapes of K and V, and what does the cache store per token?
2. Why is decoding with a cache faster than recomputing the prefix?
3. Why does a *smaller* cache make decode faster (not just cheaper)?

If you can answer these in your own words, Phase 0 is done. The workbook
(`phase0_workbook.py`) checks #1 and #2 experimentally, and your predictions
are self-graded.

---

## 5. What comes in Phase 1 (preview)

MLA's idea: instead of caching full K and V per head, cache **one small
compressed latent vector** per token and *reconstruct* K/V from it on the
fly. DeepSeek-V4.1 caches `d_latent=512` + one shared RoPE key of 64 instead
of `2 × 128 heads × 128 d_head = 32,768` numbers — a **~57× reduction**.
Phase 1 makes you implement and *prove* that.
