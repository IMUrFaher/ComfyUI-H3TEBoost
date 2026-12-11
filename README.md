# ComfyUI-H3TEBoost

[English](README.md) | [简体中文](README_CN.md)

**MiniMax-H3 (Qwen3-VL-32B / MiniMax-H3-Image Qwen3-VL-4B) text encoder accelerator for ComfyUI — single-file pure Python custom node, zero ComfyUI core edits.**

Built alongside **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** and **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)** to eliminate the two major bottlenecks in MiniMax-H3's text/vision encoder on AMD Radeon AI PRO R9700 (`gfx1201`, Windows + ROCm) and 24–32 GB GPUs:

1. **ROCm MIOpen `Conv3d` slowdown (`>600 s → ~8–23 s`)**: Qwen3-VL's vision `patch_embed` uses a degenerate `Conv3d(kernel=stride=2×16×16)` that falls into an unoptimized MIOpen path on ROCm. Rewriting it as `F.linear` is **bit-exact (`max_abs_diff = 0.0`)** and cuts encoding time by an order of magnitude.
2. **Long-sequence `S×S` causal mask VRAM spike**: With multiple high-resolution reference images (~38k tokens), `Llama2_.forward` materializes a `2.9 GB` `S×S` dense causal mask that pushes 32 GB GPUs into system-memory paging. Replacing it with a **chunked causal mask (`chunk × S`, default `chunk=2048`)** keeps the exact same `attention_pytorch` kernel and mask values (**bit-exact**) while eliminating paging.

---

## Measured R9700 (`gfx1201`) Results

32 GB AMD Radeon AI PRO R9700 (Windows + ROCm), 3× high-res reference images (`38,310` tokens):

| Configuration | TE Encoding Time | Peak Dedicated / Shared VRAM | Fidelity |
|---|---|---|---|
| Stock (unpatched MIOpen `Conv3d`) | `> 600 s` (99.3% in Conv3d) | — | Baseline |
| Dense `S×S` causal mask (`F.linear` only) | Paging | `28.4 GB` ded + `1.97 GB` shared | Reference |
| **H3 TE Boost (`chunked` causal, `fp16`)** | **`69.7 s`** (`~8–23 s` on typical 1–9 ref runs) | **`24.7 GB` ded + `0.36 GB` shared** | **5/5 conditioning tensors `torch.equal=True`, 192/192 frames bit-exact** |

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IMUrFaher/ComfyUI-H3TEBoost.git
```

Restart ComfyUI. No extra Python packages or binaries required. Verified on **ComfyUI `v0.48.2`**.

---

## Usage

Chain **`H3 TE Boost`** directly after your `CLIPLoader`:

```text
CLIPLoader -> H3 TE Boost -> MiniMaxH3ReferenceToVideo / your H3 workflow
```

Only the `CLIP` instance connected to the node is patched; all other models in the same ComfyUI process remain untouched.

| Input | Default | Purpose | Precision Impact |
|---|---|---|---|
| `patch_embed_linear` | `True` | Rewrites vision `patch_embed` `Conv3d(2×16×16)` as `F.linear` (dynamic VBAR-aware via `CastBiasWeightContext`) | **Bit-exact** (`max_abs = 0.0`) |
| `vision_bf16` | `True` | Runs vision tower in `bf16` instead of `fp32` | Minor bf16 rounding |
| `lm_dtype` | `fp16` | 50-layer LM activation dtype (`fp16` / `bf16` / `fp32`) | `fp16` vs `fp32`: `1.6%` rel L2; `bf16`: `10.7%` |
| `lm_bf16` | `True` | Legacy toggle; setting `False` restores `fp32` | — |
| `is_causal` | `True` | Replaces `S×S` dense causal mask with chunked causal mask (`chunk × S`) in `Llama2_.forward` | **Bit-exact** |

- **Fail-safe upstream compatibility**: If a future ComfyUI release refactors `Llama2_.forward` such that the patch anchors no longer match, `H3TEBoost` logs a `WARNING` and automatically falls back to ComfyUI's native dense causal mask rather than crashing your workflow.
- **Environment variables (optional)**:
  - `COMFY_H3TE_LOG=1`: enable `[h3te]` diagnostic logging.
  - `H3TE_CAUSAL_CHUNK=2048`: query chunk size for chunked causal attention.
  - `H3TE_CAUSAL_MODE=chunked|sdpa`: `chunked` (default, bit-exact) or `sdpa` (faster, non-bit-exact).

---

## Companion R9700 / MiniMax-H3 Nodes

- **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)**: 1.5–2.0 GB slot-ring DiT weight streaming, activation peak reduction, and automatic `gfx1201` INT8 workaround.
- **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)**: AMD ROCm / HIP port of Spark-H3 sparse attention with fused chunked-producer kernels.

---

## License

Licensed under **Apache License 2.0** (see [LICENSE](LICENSE)).
