# ComfyUI-H3TEBoost

[English](README.md) | [简体中文](README_CN.md)

MiniMax-H3（Qwen3-VL-32B / MiniMax-H3-Image Qwen3-VL-4B）文本编码器加速节点——单文件纯 Python 实现，零 ComfyUI 核心源码修改，零额外依赖。

与 **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)**、**[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)** 配套，专门解决 MiniMax-H3 文本/视觉编码器在 AMD Radeon AI PRO R9700（`gfx1201`，Windows + ROCm）及 24–32 GB 显卡上的两大瓶颈：

1. **ROCm MIOpen `Conv3d` 慢路（`>600 s → ~8–23 s`）**：Qwen3-VL 视觉塔的 `patch_embed` 是 `kernel == stride == 2×16×16` 的退化 `Conv3d`，在 ROCm 下会落进极慢的 MIOpen 实现；改写为数学等价的 `F.linear` 后**逐位一致（`max_abs = 0.0`）**，耗时降低一个数量级以上。
2. **长序列 `S×S` causal mask 显存墙**：多张高分辨率参考图（如 38k tokens）时，`Llama2_.forward` 原生会建一块 2.9 GB 的 `S×S` 稠密 causal mask，把 32 GB 显卡推到系统内存换页；改用 **分块 causal mask（`chunk × S`，默认 `chunk=2048`）**，仍走同一 `attention_pytorch` 内核与同一组 mask 数值，**逐位一致**且消除换页。

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IMUrFaher/ComfyUI-H3TEBoost.git
```

重启 ComfyUI 即可，无需编译或安装额外依赖。已在 **ComfyUI `v0.48.2`** 验证通过。

---

## 用法

串联在 `CLIPLoader` 节点之后：

```text
CLIPLoader -> H3 TE Boost -> MiniMaxH3ReferenceToVideo / 你的 H3 工作流
```

只修改连入该节点的 CLIP 实例，同进程内的其他模型不受影响。

| 开关 | 默认 | 作用 | 数值影响 |
|---|---|---|---|
| `patch_embed_linear` | 开 | 视觉塔 `patch_embed` 的 `Conv3d(2×16×16)` 改写为 `F.linear`（兼容动态 VBAR `CastBiasWeightContext`） | **逐位一致**（实测 `max_abs = 0.0`） |
| `vision_bf16` | 开 | 视觉塔用 `bf16` 计算（原生强制 `fp32`） | 轻微 bf16 舍入 |
| `lm_dtype` | `fp16` | 50 层 LM 激活精度：`fp16` / `bf16` / `fp32` | `fp16` 对 `fp32` 的 TE rel L2 `1.6%`，`bf16` `10.7%` |
| `lm_bf16` | 开 | 旧接口兼容位；关掉等价于恢复 `fp32` | — |
| `is_causal` | 开 | 用**分块 causal mask** 代替 `S×S` 稠密 causal mask | **逐位一致**（38,310 token 实测） |

- **升级安全回退（fail-safe）**：如果未来 ComfyUI 上游重构 `Llama2_.forward` 导致源码锚点不匹配，本节点会打印 `WARNING` 并自动回退到原生稠密 mask，不会中断工作流。

---

## 实测（R9700 32GB，3×16.8MP，38,310 tokens）

| 配置 | TE 编码耗时 | 峰值专用 / 共享显存 | 数值一致性 |
|---|---|---|---|
| 原生基线（未修 MIOpen `Conv3d`） | `> 600 s`（99.3% 卡在 Conv3d） | — | 基线 |
| 仅修 Conv3d + 原生稠密 `S×S` mask | 换页 | `28.4 GB` + `1.97 GB` shared | 参考 |
| **H3 TE Boost（`chunked` causal, `fp16`）** | **`69.7 s`**（常规 1–9 张参考图 `~8–23 s`） | **`24.7 GB` + `0.36 GB` shared** | **5/5 conditioning 张量 `torch.equal=True`，192/192 帧逐位相同** |

---

## 可选环境变量

- `COMFY_H3TE_LOG=1`：打开 `[h3te]` 诊断日志。
- `H3TE_CAUSAL_CHUNK=2048`：分块 causal 注意力的 query 块大小。
- `H3TE_CAUSAL_MODE=chunked|sdpa`：默认 `chunked`（逐位一致）；`sdpa` 为实验后备路径（更快但不逐位一致）。

---

## 配套 R9700 / MiniMax-H3 节点

- **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)**：1.5–2.0 GB 槽环流式权重管理、激活峰值削减、自动 `gfx1201` INT8 绕过。
- **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)**：Spark-H3 稀疏注意力的 AMD ROCm / HIP 移植与融合分块产流优化版。

---

## 开源许可

本项目采用 **Apache License 2.0**（见 [LICENSE](LICENSE)）。
