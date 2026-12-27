# Build DeepSeek from Scratch

A hands-on guide to understanding and implementing the key architectural innovations behind DeepSeek — **Multi-Head Latent Attention (MLA)**, **Mixture-of-Experts (MoE)**, **Multi-Token Prediction**, and **RL-based training (GRPO)**.


### Repository Structure

The repository is organized by chapter. Each `chXX/` directory contains the `README.md` with a summary and links to relevant videos, and a subdirectory with the code listings (`.ipynb` notebooks) for that chapter.

- **/ch01/**: Introduction to the DeepSeek.
- **/ch02/**: The Road to MLA: Understanding the KV Cache Bottleneck.
- **/ch03/**: The DeepSeek Breakthrough: Multi-Head Latent Attention (MLA).
- **/ch04/**: Mixture-of-Experts (MoE) in DeepSeek.
- **/ch05/**: Multi-Token Prediction and FP8 Quantization.
- **/ch06/**: The DeepSeek Training Pipeline.
- **/ch07/**: Post Training: SFT and Reinforcement Learning. Includes the runnable [minimal GRPO + RLVR code](ch07/01_main-chapter-code/grpo_rlvr_minimal.py).
- **/ch08/**: Knowledge Distillation.

---

## What I verified and added (my contributions)

This repository follows a chapter-based curriculum for the DeepSeek
architecture. On top of the chapter material, I added:

- **A pytest suite** (`tests/test_model.py`, 8 tests) covering the `ch06`
  mini-DeepSeek model:
  - *KV-cache correctness*: token-by-token cached decoding produces the same
    logits as a single full forward pass, and the cache grows by exactly one
    token per step.
  - *Causality*: changing the last input token leaves all earlier logits
    unchanged.
  - *Auxiliary-loss-free MoE routing*: the per-expert bias buffer actually
    updates during training (underloaded experts get their bias raised).
  - *MTP*: the multi-token-prediction term changes the total loss.
- **A KV-cache benchmark** (`scripts/kv_cache_benchmark.py`) measuring the
  per-token cache of MHA vs MLA:
  - 2.67x smaller at this repository's mini config (empirical, actual forward
    pass);
  - ~57x smaller at DeepSeek-V3's published dimensions under weight-absorbed
    inference (analytic: 65,536 B vs 1,152 B per token per layer).
- **CI** (`.github/workflows/ci.yml`): CPU-only PyTorch, pytest, and the
  benchmark run on every push.
