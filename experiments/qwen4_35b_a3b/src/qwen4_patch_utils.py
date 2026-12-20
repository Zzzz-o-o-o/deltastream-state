"""Model Loading (PLE CPU Offload) and In-Place Base <-> Abliterated Weight Patching for Qwen4-35B-A3B.

Avoids downloading or loading two 114 GB full checkpoints:
  - Loads Qwen/Qwen4-35B-A3B ONCE with the ~41 GB Per-Layer N-gram Embedding (PLE) table
    and Vision tower placed on CPU, keeping all 40 text decoder layers (~71 GB BF16) on GPU.
  - Uses huihui-ai/Huihui-Qwen4-35B-A3B-abliterated's official `abliterated-patch-all`
    (layers 3..31: self_attn.o_proj, linear_attn.out_proj, mlp.shared_expert.down_proj,
    mlp.experts.down_proj) to analyze static weight differences and instantaneously toggle
    the live GPU model between Base and Abliterated states!
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file

from .compression_ops import compute_effective_rank

TARGET_PATTERN = r"self_attn\.o_proj|linear_attn\.out_proj|mlp\.(shared_expert|experts)\.down_proj"


def xor_tensor(tensor_data: torch.Tensor, key: bytes) -> torch.Tensor:
    """Official XOR decryption from huihui-ai/Huihui-Qwen4-35B-A3B-abliterated patch script."""
    if not key:
        return tensor_data
    t = tensor_data.detach().contiguous().clone()
    u8 = t.view(torch.uint8)
    key_u8 = torch.tensor(list(key), dtype=torch.uint8)
    n, k = u8.numel(), key_u8.numel()
    m, r = divmod(n, k)
    if m > 0:
        u8[: m * k].reshape(m, k).bitwise_xor_(key_u8)
    if r > 0:
        u8[m * k :].bitwise_xor_(key_u8[:r])
    return t


def parse_layer_idx(param_name: str) -> int:
    m = re.search(r"layers\.(\d+)\.", param_name)
    return int(m.group(1)) if m else -1


def classify_target_module(param_name: str) -> str:
    if "linear_attn.out_proj" in param_name:
        return "linear_attn.out_proj"
    if "self_attn.o_proj" in param_name:
        return "self_attn.o_proj"
    if "shared_expert.down_proj" in param_name:
        return "mlp.shared_expert.down_proj"
    if "experts.down_proj" in param_name:
        return "mlp.experts.down_proj"
    return "other"


def build_ple_offload_device_map(num_layers: int = 40, ple_layer_ids: Tuple[int, ...] = (2,)) -> Dict[str, object]:
    """Explicit device_map putting all 40 text layers on cuda:0 while offloading ~41GB PLE embedding & vision to CPU.

    Note: In modeling_qwen4_moe.py, `ple_layer_ids=[2]` attaches `ple` to `layers[1]` (layer_idx + 1 == 2),
    and Qwen4MoeTextNGramEmbedding.forward() explicitly routes lookups to `self.ngram_embedding.weight.device`.
    """
    dmap: Dict[str, object] = {
        "model.visual": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.hyper_connection_mixer": 0,
        "lm_head": 0,
    }
    ple_zero_indices = {lid - 1 for lid in ple_layer_ids}
    for i in range(num_layers):
        prefix = f"model.language_model.layers.{i}"
        if i in ple_zero_indices:
            # Put everything in this layer on GPU EXCEPT the massive 41 GB ngram_embedding lookup table!
            dmap[f"{prefix}.linear_attn"] = 0
            dmap[f"{prefix}.self_attn"] = 0
            dmap[f"{prefix}.mlp"] = 0
            dmap[f"{prefix}.attn_hyper_connection"] = 0
            dmap[f"{prefix}.mlp_hyper_connection"] = 0
            dmap[f"{prefix}.ple.key_proj"] = 0
            dmap[f"{prefix}.ple.value_proj"] = 0
            dmap[f"{prefix}.ple.norm_key"] = 0
            dmap[f"{prefix}.ple.norm_query"] = 0
            dmap[f"{prefix}.ple.norm_conv"] = 0
            dmap[f"{prefix}.ple.conv1d"] = 0
            dmap[f"{prefix}.ple.ple_embedding"] = "cpu"
        else:
            dmap[prefix] = 0
    return dmap


def load_qwen4_base_model(
    model_dir: str,
    dtype: torch.dtype = torch.bfloat16,
    use_kernels: bool = False,
):
    """Load Qwen4-35B-A3B model with PLE n-gram table (~41 GB) and vision tower offloaded to CPU."""
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    # PyTorch 2.8 compatibility shim for transformers >= 5.26 MoE auto_experts_forward
    try:
        from transformers.integrations import moe as hf_moe

        if "cuda" in getattr(hf_moe, "_DEVICE_STRATEGIES", {}):
            def _safe_cuda_strategy(device):
                props = torch.cuda.get_device_properties(device)
                mem_clk = getattr(props, "memory_clock_rate", 14_000_000)
                bus_w = getattr(props, "memory_bus_width", 512)
                bandwidth = 2 * mem_clk * 1e3 * bus_w / 8
                native_grouped_mm = hasattr(torch.nn.functional, "grouped_mm") and props.major >= 9
                return bandwidth, native_grouped_mm

            hf_moe._DEVICE_STRATEGIES["cuda"] = _safe_cuda_strategy
    except Exception:
        pass

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    dmap = build_ple_offload_device_map(num_layers=40, ple_layer_ids=(2,))

    load_kwargs = dict(
        dtype=dtype,
        device_map=dmap,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    try:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(model_dir, use_kernels=use_kernels, **load_kwargs)
    except TypeError:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(model_dir, **load_kwargs)

    # Pin the ~38 GB PLE ngram_embedding strictly on CPU (remove Accelerate's GPU-onload hook!)
    # Qwen4MoeTextNGramEmbedding.forward() natively routes lookups to ngram_embedding.weight.device!
    try:
        from accelerate.hooks import remove_hook_from_module

        _, layers = get_language_model_and_layers(model)
        for lidx, layer in enumerate(layers):
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            ple_emb = ple.ple_embedding
            ngram_mod = ple_emb.ngram_embedding
            cpu_weight = None
            hook = getattr(ngram_mod, "_hf_hook", None)
            if hook is not None and getattr(hook, "weights_map", None) is not None and "weight" in hook.weights_map:
                cpu_weight = hook.weights_map["weight"]
            elif ngram_mod.weight.device.type != "meta":
                cpu_weight = ngram_mod.weight.detach().cpu()

            remove_hook_from_module(ple_emb, recurse=True)
            if cpu_weight is not None:
                ngram_mod.weight = torch.nn.Parameter(cpu_weight.to("cpu"), requires_grad=False)
            # Keep tiny hash buffers on cuda:0 so n-gram ID hashing runs on GPU and only lookup hits CPU
            target_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            for bname, buf in list(ple_emb.named_buffers(recurse=False)):
                setattr(ple_emb, bname, buf.to(target_dev))
            print(
                f"[PLE] Pinned layer {lidx} ngram_embedding strictly on CPU "
                f"(shape={tuple(ngram_mod.weight.shape)}, device={ngram_mod.weight.device})",
                flush=True,
            )
    except Exception as e:
        print(f"[PLE WARN] Failed to pin PLE embedding on CPU: {e}", flush=True)

    model.eval()
    return model, tokenizer


def get_language_model_and_layers(model):
    """Resolve `language_model` and `layers` regardless of wrapper class (ConditionalGeneration vs CausalLM)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        return lm, lm.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        lm = model.model
        return lm, lm.layers
    raise AttributeError(f"Cannot locate Qwen4 language_model layers on {type(model)}")


class AbliterationPatchSwitcher:
    """In-place GPU weight switcher between Base Qwen4-35B-A3B and Huihui-Abliterated (layers 3..31).

    Also computes comprehensive Phase-0 static weight diff anatomy (per-layer, per-module
    Frobenius norm, relative diff, rank-1 concentration, and effective rank of DeltaW).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        patch_dir: str,
        start_layer: int = 3,
        end_layer: int = 31,
    ):
        self.model = model
        self.patch_dir = Path(patch_dir)
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.current_mode = "base"

        key_path = self.patch_dir / "abliterated-patch.key"
        if not key_path.is_file():
            key_path = self.patch_dir / "xor.key"
        key_bytes = key_path.read_text(encoding="utf-8").strip().encode("utf-8")

        # Map parameter names in live model (handle optional prefix differences)
        self._param_map: Dict[str, torch.nn.Parameter] = dict(model.named_parameters())
        self._base_cpu: Dict[str, torch.Tensor] = {}
        self._abl_cpu: Dict[str, torch.Tensor] = {}

        patch_files = sorted(glob.glob(str(self.patch_dir / "abliterated-patch*.safetensors")))
        if not patch_files:
            raise FileNotFoundError(f"No abliterated-patch*.safetensors in {patch_dir}")

        matched = 0
        for pf in patch_files:
            sd = load_file(pf, device="cpu")
            for raw_name, enc_tensor in sd.items():
                layer_idx = parse_layer_idx(raw_name)
                if not (start_layer <= layer_idx <= end_layer):
                    continue
                if not re.search(TARGET_PATTERN, raw_name):
                    continue
                live_name = self._resolve_live_param_name(raw_name)
                if live_name is None:
                    continue
                dec = xor_tensor(enc_tensor, key_bytes)
                param = self._param_map[live_name]
                if tuple(dec.shape) != tuple(param.shape):
                    raise ValueError(f"Shape mismatch for {live_name}: patch {dec.shape} vs live {param.shape}")
                self._base_cpu[live_name] = param.detach().cpu().clone()
                self._abl_cpu[live_name] = dec.to(dtype=param.dtype).contiguous()
                matched += 1

        if matched == 0:
            raise RuntimeError("Matched 0 patch parameters! Check parameter naming prefixes.")
        print(f"[PatchSwitcher] Loaded {matched} abliterated weight tensors (layers {start_layer}..{end_layer})", flush=True)

    def _resolve_live_param_name(self, raw_name: str) -> Optional[str]:
        if raw_name in self._param_map:
            return raw_name
        # Handle prefix variations (e.g., model.language_model.layers... vs model.layers...)
        idx = raw_name.find("layers.")
        if idx >= 0:
            suffix = raw_name[idx:]
            for k in self._param_map:
                if k.endswith(suffix) and "mtp." not in k:
                    return k
        return None

    @torch.no_grad()
    def switch_to(self, mode: str) -> None:
        """Switch live model weights in-place to 'base' or 'abliterated'."""
        if mode not in ("base", "abliterated"):
            raise ValueError(mode)
        if mode == self.current_mode:
            return
        src_dict = self._base_cpu if mode == "base" else self._abl_cpu
        for name, cpu_t in src_dict.items():
            param = self._param_map[name]
            param.data.copy_(cpu_t.to(device=param.device, dtype=param.dtype, non_blocking=False))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.current_mode = mode
        print(f"[PatchSwitcher] Switched live model weights -> {mode}", flush=True)

    @torch.no_grad()
    def compute_weight_diff_anatomy(self) -> Dict[str, object]:
        """Analyze static weight differences DeltaW = W_abl - W_base across all patched layers & modules."""
        per_layer: Dict[int, Dict[str, object]] = {}
        module_summary: Dict[str, List[float]] = {}
        all_rows: List[Dict[str, object]] = []

        for name in sorted(self._base_cpu.keys()):
            layer_idx = parse_layer_idx(name)
            mod_kind = classify_target_module(name)
            Wb = self._base_cpu[name].float()
            Wa = self._abl_cpu[name].float()
            dW = Wa - Wb

            wb_norm = float(Wb.norm().item())
            dw_norm = float(dW.norm().item())
            rel_norm = dw_norm / max(wb_norm, 1e-12)

            # Spectral concentration of DeltaW (abliteration is theoretically rank-1 projection!)
            if dW.ndim == 2:
                s = torch.linalg.svdvals(dW)
                s2 = s.pow(2)
                tot = float(s2.sum().item())
                top1 = float(s2[0].item() / max(tot, 1e-12))
                top4 = float(s2[:4].sum().item() / max(tot, 1e-12))
                eff_r = float(compute_effective_rank(s).item())
                expert_stats = None
            elif dW.ndim == 3:
                # MoE experts.down_proj: shape [num_experts=256, out_dim=2048, in_dim=512] or [256, 512, 2048]
                # Measure per-expert rel diff and sample SVD on top-8 most-changed experts
                exp_wb = Wb.flatten(1).norm(dim=1).clamp(min=1e-12)
                exp_dw = dW.flatten(1).norm(dim=1)
                exp_rel = exp_dw / exp_wb
                top_e = torch.topk(exp_dw, k=min(8, dW.shape[0])).indices
                s_sub = torch.linalg.svdvals(dW[top_e])
                s2 = s_sub.pow(2)
                tot = s2.sum(dim=-1).clamp(min=1e-12)
                top1 = float((s2[:, 0] / tot).mean().item())
                top4 = float((s2[:, :4].sum(dim=-1) / tot).mean().item())
                eff_r = float(compute_effective_rank(s_sub).mean().item())
                expert_stats = {
                    "num_experts": int(dW.shape[0]),
                    "rel_diff_mean": float(exp_rel.mean().item()),
                    "rel_diff_std": float(exp_rel.std().item()),
                    "rel_diff_min": float(exp_rel.min().item()),
                    "rel_diff_max": float(exp_rel.max().item()),
                    "nonzero_experts": int((exp_dw > 1e-6).sum().item()),
                }
            else:
                top1, top4, eff_r, expert_stats = 0.0, 0.0, 0.0, None

            row = {
                "layer": layer_idx,
                "module": mod_kind,
                "param_name": name,
                "shape": list(Wb.shape),
                "base_fro": round(wb_norm, 4),
                "diff_fro": round(dw_norm, 6),
                "rel_diff": round(rel_norm, 6),
                "diff_top1_energy": round(top1, 6),
                "diff_top4_energy": round(top4, 6),
                "diff_eff_rank": round(eff_r, 4),
                "expert_stats": expert_stats,
            }
            all_rows.append(row)
            per_layer.setdefault(layer_idx, {})[mod_kind] = row
            module_summary.setdefault(mod_kind, []).append(rel_norm)

        summary_by_mod = {
            m: {
                "count": len(vals),
                "mean_rel_diff": round(sum(vals) / max(len(vals), 1), 6),
                "max_rel_diff": round(max(vals), 6),
                "min_rel_diff": round(min(vals), 6),
            }
            for m, vals in module_summary.items()
        }
        return {
            "patched_layer_range": [self.start_layer, self.end_layer],
            "num_patched_tensors": len(all_rows),
            "summary_by_module": summary_by_mod,
            "per_layer": {str(k): v for k, v in sorted(per_layer.items())},
        }
