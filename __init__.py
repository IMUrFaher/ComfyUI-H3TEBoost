"""H3TEBoost - MiniMax H3 text-encoder accelerator, delivered as a CLIP filter node.

Chain it after the CLIP loader:

    CLIPLoader -> H3TEBoost -> (your H3 workflow)

It patches only the CLIP instance it receives plus one class method in this
process; no files outside this node are touched.

1. patch_embed_linear: the vision tower's patch embedding is a Conv3d whose
   kernel equals its stride (2x16x16). That is exactly a per-patch linear
   projection; MIOpen's Conv3d is orders of magnitude slower for this shape.
   Rewritten as F.linear.
2. vision_bf16: run the vision tower in bf16 instead of the float32 that
   preprocess_embed requests.
3. lm_dtype: fp16 (default), bf16, or fp32 for the 50-layer LM activations.
4. is_causal: replace the S x S dense causal mask with a chunked causal mask
   (chunk x S). It uses the same attention_pytorch kernel and the same mask
   values as the dense path; peak mask memory is chunk x S instead of S x S.
   The mask is built inside Llama2_.forward and `mask is not None` also routes
   attention to the masked backend, so the override has to touch that one
   method. It is applied at runtime with source surgery on the live class:
   the only changes are (a) skip building the dense mask, (b) hand the chunked
   causal callable to every layer. `te_causal` is stored on the transformer
   instance, so other Llama models in the same process are unaffected.
"""
import inspect
import logging
import os
import textwrap
import types

import torch
import torch.nn.functional as F

import comfy.ops


def _log(msg):
    if os.environ.get("COMFY_H3TE_LOG") == "1":
        logging.info("[h3te] %s", msg)


def _warn(msg, *args):
    if os.environ.get("COMFY_H3TE_LOG") == "1":
        logging.warning("[h3te] " + msg, *args)


def _inner_clip(clip):
    csm = getattr(clip, "cond_stage_model", None)
    if csm is None:
        return None
    name = getattr(csm, "clip", None)
    if not isinstance(name, str):
        return None
    return getattr(csm, name, None)


def _patch_patch_embed(visual, enable=True):
    pe = getattr(visual, "patch_embed", None)
    if pe is None or getattr(pe, "proj", None) is None:
        return False
    if not enable:
        orig = getattr(pe, "_h3te_orig_forward", None)
        if orig is not None:
            pe.forward = orig
            pe._h3te_orig_forward = None
            pe._h3te_linear = False
        return False
    if getattr(pe, "_h3te_linear", False):
        return True
    orig = pe.forward
    pe._h3te_orig_forward = orig

    def forward(self, x):
        proj = self.proj
        w = getattr(proj, "weight", None)
        if not (torch.is_tensor(w) and not hasattr(w, "_qdata")
                and w.dtype in (torch.float16, torch.bfloat16, torch.float32)):
            return orig(x)
        if hasattr(proj, "_v") or w.is_meta:
            if hasattr(comfy.ops, "CastBiasWeightContext"):
                with comfy.ops.CastBiasWeightContext(proj, x) as (ww, bb):
                    return F.linear(x.reshape(-1, x.shape[-1]), ww.reshape(ww.shape[0], -1), bb)
            ww, bb = comfy.ops.cast_bias_weight(proj, x)
            return F.linear(x.reshape(-1, x.shape[-1]), ww.reshape(ww.shape[0], -1), bb)
        ww = comfy.ops.cast_to_input(w, x)
        bb = comfy.ops.cast_to_input(proj.bias, x) if proj.bias is not None else None
        return F.linear(x.reshape(-1, x.shape[-1]), ww.reshape(ww.shape[0], -1), bb)

    pe.forward = types.MethodType(forward, pe)
    pe._h3te_linear = True
    return True


def _patch_visual_bf16(visual, enable=True):
    if not enable:
        orig = getattr(visual, "_h3te_orig_forward", None)
        if orig is not None:
            visual.forward = orig
            visual._h3te_orig_forward = None
            visual._h3te_bf16 = False
        return
    if getattr(visual, "_h3te_bf16", False):
        return
    orig = visual.forward
    visual._h3te_orig_forward = orig

    def forward(self, x, *a, **kw):
        if torch.is_tensor(x) and x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        return orig(x, *a, **kw)

    visual.forward = types.MethodType(forward, visual)
    visual._h3te_bf16 = True


def _lm_cast_dtype(name=None):
    if name is None:
        name = os.environ.get("H3TE_LM_DTYPE", "fp16")
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}.get(
        str(name).lower(), torch.float16)


def _patch_lm_bf16(tr, dtype_name=None):
    target = _lm_cast_dtype(dtype_name)
    if target is None:
        if getattr(tr, "_h3te_orig_forward", None) is not None:
            tr.forward = tr._h3te_orig_forward
            tr._h3te_orig_forward = None
            tr._h3te_lowp = None
        return
    if getattr(tr, "_h3te_lowp", None) == target:
        return
    orig = getattr(tr, "_h3te_orig_forward", None)
    if orig is None:
        orig = tr.forward
        tr._h3te_orig_forward = orig

    def forward(self, input_ids=None, attention_mask=None, embeds=None, *a, **kw):
        if embeds is not None and torch.is_tensor(embeds) and embeds.dtype != target:
            embeds = embeds.to(target)
        return orig(input_ids, attention_mask, embeds=embeds, *a, **kw)

    tr.forward = types.MethodType(forward, tr)
    tr._h3te_lowp = target


def _h3te_chunked_causal(q, k, v, heads, mask=None, attn_precision=None,
                         skip_reshape=False, skip_output_reshape=False, **kwargs):
    """Mask-based causal attention, one query chunk at a time.

    The dense path calls attention_pytorch with an additive causal mask of
    shape S x S, whose size grows quadratically with the sequence length.
    Here the same kernel gets the same mask values, but only chunk x S at a
    time; peak mask memory is proportional to chunk x S. No is_causal hint, so
    the kernel path stays the one the dense mask uses.
    """
    import comfy.ldm.modules.attention as A

    if skip_reshape:
        b, _, s, dim_head = q.shape
    else:
        b, s, hidden = q.shape
        dim_head = hidden // heads
        q = q.view(b, s, heads, dim_head).transpose(1, 2)
        k = k.view(b, s, -1, dim_head).transpose(1, 2)
        v = v.view(b, s, -1, dim_head).transpose(1, 2)
    if k.shape[1] != q.shape[1]:
        k, v = comfy.ops.repeat_kv_for_gqa(k, v, q.shape[1], -3)
    chunk = max(1, int(os.environ.get("H3TE_CAUSAL_CHUNK", "2048")))
    chunk = min(chunk, s)
    outs = []
    for start in range(0, s, chunk):
        end = min(start + chunk, s)
        rows = torch.arange(start, end, device=q.device)
        cols = torch.arange(s, device=q.device)
        m = torch.zeros((end - start, s), dtype=q.dtype, device=q.device)
        m.masked_fill_(cols.unsqueeze(0) > rows.unsqueeze(1),
                       torch.finfo(q.dtype).min / 4)
        outs.append(A.attention_pytorch(
            q[:, :, start:end], k, v, heads, mask=m,
            attn_precision=attn_precision, skip_reshape=True,
            skip_output_reshape=skip_output_reshape, enable_gqa=False))
    return torch.cat(outs, dim=2 if skip_output_reshape else 1)


def _h3te_sdpa_causal(q, k, v, heads, mask=None, attn_precision=None,
                      skip_reshape=False, skip_output_reshape=False, **kwargs):
    """SDPA is_causal variant selected by H3TE_CAUSAL_MODE=sdpa."""
    enable_gqa = kwargs.get("enable_gqa", False)
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = map(lambda t: t.view(b, -1, heads, dim_head).transpose(1, 2), (q, k, v))
    backend = os.environ.get("H3TE_CAUSAL_BACKEND", "").lower()
    if backend in ("flash", "efficient", "math"):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        if k.shape[1] != q.shape[1]:
            k, v = comfy.ops.repeat_kv_for_gqa(k, v, q.shape[1], -3)
            enable_gqa = False
        sel = {"flash": SDPBackend.FLASH_ATTENTION,
               "efficient": SDPBackend.EFFICIENT_ATTENTION,
               "math": SDPBackend.MATH}[backend]
        with sdpa_kernel([sel], set_priority=True):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True,
                enable_gqa=enable_gqa)
    else:
        if q.dtype == torch.float32 and k.shape[1] != q.shape[1]:
            k, v = comfy.ops.repeat_kv_for_gqa(k, v, q.shape[1], -3)
            enable_gqa = False
        out = comfy.ops.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=enable_gqa)
    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    return out


def _h3te_causal_attention(q, k, v, heads, mask=None, attn_precision=None,
                           skip_reshape=False, skip_output_reshape=False, **kwargs):
    mode = os.environ.get("H3TE_CAUSAL_MODE", "chunked").lower()
    fn = _h3te_sdpa_causal if mode == "sdpa" else _h3te_chunked_causal
    return fn(q, k, v, heads, mask=mask, attn_precision=attn_precision,
              skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
              **kwargs)


def _patch_llama_causal():
    """Rewrite Llama2_.forward in place, once per process.

    The function is exec'd into the live llama module dict, so its __globals__
    are the module's real namespace (same technique the SlotRing overlay uses).
    Only the top-level statements that differ are changed; everything else is
    compiled byte-for-byte from inspect.getsource.
    """
    import comfy.text_encoders.llama as llama

    cls = llama.Llama2_
    if getattr(cls.forward, "_h3te_causal_patch", False):
        return True

    try:
        src = textwrap.dedent(inspect.getsource(cls.forward))
        if src.startswith("def forward("):
            src = src.replace("def forward(", "def _h3te_forward(", 1)
        else:
            raise RuntimeError("unexpected Llama2_.forward source")

        def sub(old, new, count=1):
            if src.count(old) != count:
                raise RuntimeError(
                    "Llama2_.forward anchor changed (%d != %d): %r"
                    % (src.count(old), count, old))
            return src.replace(old, new, count)

        src = sub(
            "    seq_len = x.shape[1]\n",
            "    seq_len = x.shape[1]\n"
            "    te_causal = bool(getattr(self, '_h3te_causal', False)"
            " and not past_key_values and seq_len > 1)\n")
        src = sub(
            "    if attention_mask is not None:\n",
            "    if attention_mask is not None and not te_causal:\n")
        src = sub(
            "    if seq_len > 1 and not spec_decode:",
            "    if seq_len > 1 and not spec_decode and not te_causal:")
        src = sub(
            "    optimized_attention = optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)\n",
            "    optimized_attention = _h3te_causal_attention if te_causal else "
            "optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)\n")

        g = vars(llama)
        g["_h3te_causal_attention"] = _h3te_causal_attention
        exec(compile(src, "<h3te:Llama2_.forward>", "exec"), g)
        fn = g.get("_h3te_forward")
        if fn is None or "te_causal" not in fn.__code__.co_varnames:
            raise RuntimeError("patched Llama2_.forward missing te_causal local")
        fn._h3te_causal_patch = True
        cls.forward = fn
        return True
    except Exception as e:
        logging.warning(
            "[h3te] failed to patch Llama2_.forward (%s); falling back to upstream dense causal mask",
            e,
        )
        return False


class H3TEBoost:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"clip": ("CLIP",)},
            "optional": {
                "patch_embed_linear": ("BOOLEAN", {"default": True}),
                "vision_bf16": ("BOOLEAN", {"default": True}),
                "lm_dtype": (["fp16", "bf16", "fp32"], {"default": "fp16"}),
                "lm_bf16": ("BOOLEAN", {"default": True}),
                "is_causal": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "apply"
    CATEGORY = "slotring"

    def apply(self, clip, patch_embed_linear=True, vision_bf16=True,
              lm_dtype="fp16", lm_bf16=True, is_causal=True):
        inner = _inner_clip(clip)
        tr = getattr(inner, "transformer", None) if inner is not None else None
        is_h3_qwen = False
        if tr is not None:
            try:
                from comfy.text_encoders.minimax import MiniMaxQwen3VL
                is_h3_qwen = isinstance(tr, MiniMaxQwen3VL)
            except Exception:
                is_h3_qwen = "MiniMaxQwen3VL" in type(tr).__name__ or "PH3ImageQwen3VL" in type(tr).__name__
        if not is_h3_qwen:
            _warn("not an H3 Qwen3-VL text encoder (%r); passing through",
                  type(tr).__name__ if tr is not None else None)
            return (clip,)
        visual = getattr(tr, "visual", None)
        if visual is None:
            _warn("text encoder has no visual tower; passing through")
            return (clip,)

        _patch_patch_embed(visual, enable=bool(patch_embed_linear))
        _log("patch_embed -> %s" % ("F.linear" if patch_embed_linear else "orig"))
        _patch_visual_bf16(visual, enable=bool(vision_bf16))
        _log("vision -> %s" % ("bf16" if vision_bf16 else "orig"))
        if lm_bf16:
            _patch_lm_bf16(tr, lm_dtype)
            _log("lm -> %s" % getattr(tr, "_h3te_lowp", "?"))
        elif getattr(tr, "_h3te_orig_forward", None) is not None:
            tr.forward = tr._h3te_orig_forward
            tr._h3te_orig_forward = None
            tr._h3te_lowp = None
            _log("lm -> fp32 (restored)")

        lm = getattr(tr, "model", None)
        if is_causal and lm is not None:
            patched = _patch_llama_causal()
            lm._h3te_causal = bool(patched)
            _log("is_causal -> %s" % ("on (Llama2_.forward patched)" if patched else "fallback (dense)"))
        elif lm is not None:
            lm._h3te_causal = False
            _log("is_causal -> off")
        elif is_causal:
            logging.warning("[h3te] text encoder has no Llama2_ model; skipping is_causal")
        return (clip,)


NODE_CLASS_MAPPINGS = {"H3TEBoost": H3TEBoost}
NODE_DISPLAY_NAME_MAPPINGS = {"H3TEBoost": "H3 TE Boost"}
