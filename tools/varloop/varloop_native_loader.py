#!/usr/bin/env python3
"""Standalone NativeQuant (NVFP4/MXFP8) loader for thinkingmachines/TML-d24-varloop-research.

Loads the 26.4B MoE text model in ~18.97 GB VRAM on a single 48 GB GPU (L40S / A6000)
by keeping frozen routed experts in native NVFP4/MXFP8 buffers and fusing dequant +
`torch._grouped_mm` for both forward and backward passes.
"""
from __future__ import annotations

import glob
import torch
import torch.nn as nn

N_PHYS = 24
E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class GroupedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor):
        ctx.save_for_backward(w, offs)
        return torch._grouped_mm(x, w.transpose(-1, -2), offs=offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w, offs = ctx.saved_tensors
        gx = torch._grouped_mm(grad_out.contiguous(), w, offs=offs)
        return gx, None, None


@torch.compile
def _dequant_nvfp4_all(q: torch.Tensor, s: torch.Tensor, ef: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    e, r, c2 = q.shape
    vals = lut[q.to(torch.int32)].view(e, r, s.shape[2], 16)
    sc = (s.float() * ef[:, None, None]).to(torch.bfloat16).unsqueeze(-1)
    return (vals * sc).reshape(e, r, c2 * 2)


@torch.compile
def _dequant_mxfp8_all(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    e, r, c = q.shape
    vals = q.float().view(e, r, s.shape[2], 32)
    sc = torch.exp2(s.float() - 127.0).unsqueeze(-1)
    return (vals * sc).to(torch.bfloat16).reshape(e, r, c)


class NativeQuantInkling2LoopExperts(nn.Module):
    """Frozen NVFP4 / MXFP8 MoE experts kept natively quantized on GPU (~16.2 GB total)."""

    def __init__(self, config, is_nvfp4: bool, tensors: dict[str, torch.Tensor], act_fn: nn.Module):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.is_nvfp4 = is_nvfp4
        self.act_fn = act_fn
        self.register_buffer("w13_q", tensors["w13_weight"], persistent=False)
        self.register_buffer("w13_s", tensors["w13_weight_scale"], persistent=False)
        self.register_buffer("w2_q", tensors["w2_weight"], persistent=False)
        self.register_buffer("w2_s", tensors["w2_weight_scale"], persistent=False)
        if is_nvfp4:
            self.register_buffer(
                "w13_ef",
                (tensors["w13_weight_amax"].float() / tensors["w13_weight_outer_scale_denominator"].float()),
                persistent=False,
            )
            self.register_buffer(
                "w2_ef",
                (tensors["w2_weight_amax"].float() / tensors["w2_weight_outer_scale_denominator"].float()),
                persistent=False,
            )
            e2m1 = torch.tensor(E2M1_TABLE, dtype=torch.bfloat16)
            b = torch.arange(256, dtype=torch.long)
            self.register_buffer("byte_lut", torch.stack((e2m1[b & 0xF], e2m1[b >> 4]), dim=-1), persistent=False)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        n_tok, top_k = top_k_index.shape
        flat_exp = top_k_index.reshape(-1)
        order = torch.argsort(flat_exp, stable=True)
        tok_ids = order // top_k
        counts = torch.bincount(flat_exp, minlength=self.num_experts).to(torch.int32)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

        x_sorted = hidden_states.index_select(0, tok_ids).to(torch.bfloat16)
        with torch.no_grad():
            if self.is_nvfp4:
                w13 = _dequant_nvfp4_all(self.w13_q, self.w13_s, self.w13_ef, self.byte_lut)
            else:
                w13 = _dequant_mxfp8_all(self.w13_q, self.w13_s)

        gate_up = GroupedLinearFn.apply(x_sorted, w13, offs)
        del w13
        mid = self.act_fn(gate_up[..., 0::2], gate_up[..., 1::2]).contiguous()
        del gate_up

        with torch.no_grad():
            if self.is_nvfp4:
                w2 = _dequant_nvfp4_all(self.w2_q, self.w2_s, self.w2_ef, self.byte_lut)
            else:
                w2 = _dequant_mxfp8_all(self.w2_q, self.w2_s)

        out_sorted = GroupedLinearFn.apply(mid, w2, offs)
        del w2, mid

        w_sorted = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
        out_weighted = out_sorted.float() * w_sorted.float()
        final_hidden_states = torch.zeros((n_tok, hidden_states.shape[-1]), device=hidden_states.device, dtype=torch.float32)
        final_hidden_states.index_add_(0, tok_ids, out_weighted)
        return final_hidden_states.to(hidden_states.dtype)


def load_varloop_native_quant(model_id: str, device: str = "cuda:0"):
    """Load Inkling2LoopForCausalLM (text-only) in ~19 GB VRAM using native NVFP4/MXFP8 experts."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer, conversion_mapping
    from transformers.models.inkling2_loop import modeling_inkling2_loop as mil
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    snap_dir = snapshot_download(model_id)
    st_path = sorted(glob.glob(f"{snap_dir}/*.safetensors"))[0]
    tok = AutoTokenizer.from_pretrained(snap_dir)
    full_cfg = AutoConfig.from_pretrained(snap_dir)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)

    orig_map = list(conversion_mapping.get_checkpoint_conversion_mapping("inkling2_loop_text") or [])
    filtered_map = [
        t for t in orig_map
        if not (hasattr(t, "target_patterns") and "mlp.experts." in str(t.target_patterns))
    ]
    orig_exp_init = mil.Inkling2LoopExperts.__init__

    def tiny_exp_init(self, config):
        nn.Module.__init__(self)
        self.num_experts = config.n_routed_experts
        self.act_fn = mil.Inkling2LoopSoftcappedSwiGLU(config)
        self.gate_up_proj = nn.Parameter(torch.empty(1), requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty(1), requires_grad=False)

    conversion_mapping._checkpoint_conversion_mapping_cache["inkling2_loop_text"] = filtered_map
    mil.Inkling2LoopExperts.__init__ = tiny_exp_init
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            snap_dir,
            config=text_cfg,
            dtype=torch.bfloat16,
            device_map=device,
            low_cpu_mem_usage=True,
        )
    finally:
        mil.Inkling2LoopExperts.__init__ = orig_exp_init
        conversion_mapping._checkpoint_conversion_mapping_cache["inkling2_loop_text"] = orig_map

    with safe_open(st_path, framework="pt", device=device) as f:
        keys = set(f.keys())
        for i in range(N_PHYS):
            pfx = f"model.llm.layers.{i}.mlp.experts"
            is_nvfp4 = f"{pfx}.w13_weight_amax" in keys
            tdict = {
                "w13_weight": f.get_tensor(f"{pfx}.w13_weight"),
                "w13_weight_scale": f.get_tensor(f"{pfx}.w13_weight_scale"),
                "w2_weight": f.get_tensor(f"{pfx}.w2_weight"),
                "w2_weight_scale": f.get_tensor(f"{pfx}.w2_weight_scale"),
            }
            if is_nvfp4:
                tdict["w13_weight_amax"] = f.get_tensor(f"{pfx}.w13_weight_amax")
                tdict["w13_weight_outer_scale_denominator"] = f.get_tensor(f"{pfx}.w13_weight_outer_scale_denominator")
                tdict["w2_weight_amax"] = f.get_tensor(f"{pfx}.w2_weight_amax")
                tdict["w2_weight_outer_scale_denominator"] = f.get_tensor(f"{pfx}.w2_weight_outer_scale_denominator")
            act_fn = model.model.layers[i].mlp.experts.act_fn
            model.model.layers[i].mlp.experts = NativeQuantInkling2LoopExperts(text_cfg, is_nvfp4, tdict, act_fn).to(device)

    return model, tok
