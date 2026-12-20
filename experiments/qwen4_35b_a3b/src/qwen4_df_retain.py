"""DF-Retain (Phase 4) and DF-Retrain (Phase 5) Integration for Qwen4-35B-A3B Gated DeltaNet Layers.

Wraps all 30 `Qwen4MoeTextGatedDeltaNet` layers of Qwen4-35B-A3B without mutating frozen base weights:
  1. Phase 0 / Baseline (`mode='baseline'`): exact parity with HuggingFace `Qwen4MoeTextGatedDeltaNet`,
     with optional recording of recurrent state S_T, input/output norms, and gate/decay statistics.
  2. Phase 4 State Compression & Hierarchical RAM Archive (`mode='compress'`, `'e5_df_retain'`, `'e8_df_retain'`):
     - Applies real packed state quantization / SVD compression (`int8`, `int4`, `svd_r{k}`) at chunk
       boundaries or 1-token decode steps so compression error genuinely propagates across time & layers.
     - Archives INT8 L2-normalized keys (k_tilde) and FP16 scaled values (beta * v) into CPU System RAM
       (strict O(1) GPU VRAM!) and performs causal Top-k retrieval with confidence-gated blending.
     - Records per-layer retrieval top-k indices & similarities for Base-vs-Abliterated divergence analysis.
  3. Phase 5 DF-Retrain (`mode='df_retrain'`):
     - Injects lightweight trainable `DFRetrainAdapter` (Decoupled-QK causal 4-gram Conv1D + INT8 STE QAT
       + scale-matched RMSNorm + learnable archive retrieval gate) into all 30 Gated DeltaNet layers.
     - Supports both fast parallel QAT training and strict O(1) GPU + CPU System RAM Tier-3 inference
       with exact numerical parity.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compression_ops import compress_and_reconstruct_state, ste_int8_per_token, tensor_nbytes


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# Phase 5: Lightweight Trainable DF-Retrain Adapter (Decoupled-QK + Gate)
# ---------------------------------------------------------------------------


class DFRetrainAdapter(nn.Module):
    """Decoupled-QK + Scale-Matched Archive Retrieval Gate Adapter for one Gated DeltaNet layer.

    Faithfully adapts Section 7 (`DS_DecoupledCoTrain`) of the DeltaStream paper to pretrained
    Qwen4-35B-A3B Gated DeltaNet layers with zero-degradation initialization (`g_arch ≈ 0.018` at step 0).
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_k_heads: int = 16,
        num_v_heads: int = 32,
        head_v_dim: int = 128,
        arch_k_dim: int = 32,
        conv_kernel: int = 4,
        topk: int = 8,
        min_lag: int = 4,
        temp: float = 0.10,
        init_gate_bias: float = -4.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.v_per_k = num_v_heads // num_k_heads
        self.head_v_dim = head_v_dim
        self.arch_k_dim = arch_k_dim
        self.arch_dim = num_k_heads * arch_k_dim
        self.conv_kernel = conv_kernel
        self.topk = topk
        self.min_lag = min_lag
        self.temp = temp

        # Decoupled Archive Query & Key projections + causal depthwise 4-gram Conv1D
        self.arch_q_proj = nn.Linear(hidden_size, self.arch_dim, bias=False)
        self.arch_k_proj = nn.Linear(hidden_size, self.arch_dim, bias=False)
        self.arch_q_conv = nn.Conv1d(
            self.arch_dim, self.arch_dim, kernel_size=conv_kernel, groups=self.arch_dim, bias=False
        )
        self.arch_k_conv = nn.Conv1d(
            self.arch_dim, self.arch_dim, kernel_size=conv_kernel, groups=self.arch_dim, bias=False
        )

        # Scale-matched RMSNorm weight for retrieved archive values
        self.norm_arch_weight = nn.Parameter(torch.ones(head_v_dim))

        # Context + max-similarity dependent retrieval gate:
        # g_arch = sigmoid(W_ag x_t + a_h * max_sim + b_h)
        self.gate_proj = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.gate_sim_scale = nn.Parameter(torch.full((num_v_heads,), 1.0))
        self.gate_bias = nn.Parameter(torch.full((num_v_heads,), init_gate_bias))

        self.reset_parameters()

        # Diagnostic telemetry (populated during eval/forward)
        self.last_gate_stats: Optional[Dict[str, float]] = None

    def reset_parameters(self) -> None:
        nn.init.normal_(self.arch_q_proj.weight, std=0.02)
        nn.init.normal_(self.arch_k_proj.weight, std=0.02)
        nn.init.normal_(self.arch_q_conv.weight, std=0.1)
        nn.init.normal_(self.arch_k_conv.weight, std=0.1)
        nn.init.ones_(self.norm_arch_weight)
        nn.init.zeros_(self.gate_proj.weight)

    def _causal_conv1d(
        self,
        x_btd: torch.Tensor,
        conv: nn.Conv1d,
        conv_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Strict causal depthwise conv1d supporting both parallel prefill and 1-token decode."""
        # x_btd: (B, T, D)
        x_bdt = x_btd.transpose(1, 2)  # (B, D, T)
        pad_len = self.conv_kernel - 1
        if conv_state is None:
            x_cat = F.pad(x_bdt, (pad_len, 0))
        else:
            x_cat = torch.cat([conv_state.to(device=x_bdt.device, dtype=x_bdt.dtype), x_bdt], dim=-1)
        new_state = x_cat[:, :, -pad_len:].detach()
        y = conv(x_cat)  # (B, D, T)
        return F.silu(y.transpose(1, 2)), new_state

    def compute_qk(
        self,
        hidden_states: torch.Tensor,
        q_conv_state: Optional[torch.Tensor] = None,
        k_conv_state: Optional[torch.Tensor] = None,
        quantize_k_ste: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (q_arch [B, Hk, T, dk], k_arch [B, Hk, T, dk], new_q_conv, new_k_conv) in FP32."""
        B, T, _ = hidden_states.shape
        x = hidden_states.to(dtype=self.arch_q_proj.weight.dtype)
        q_raw, new_qs = self._causal_conv1d(self.arch_q_proj(x), self.arch_q_conv, q_conv_state)
        k_raw, new_ks = self._causal_conv1d(self.arch_k_proj(x), self.arch_k_conv, k_conv_state)

        q_arch = _l2norm(q_raw.float().view(B, T, self.num_k_heads, self.arch_k_dim).transpose(1, 2), dim=-1)
        k_arch = _l2norm(k_raw.float().view(B, T, self.num_k_heads, self.arch_k_dim).transpose(1, 2), dim=-1)
        if quantize_k_ste:
            k_arch = ste_int8_per_token(k_arch)
        return q_arch, k_arch, new_qs, new_ks

    def blend_output(
        self,
        hidden_states: torch.Tensor,
        o_df: torch.Tensor,        # (B, T, Hv, dv)
        o_arch: torch.Tensor,      # (B, T, Hv, dv) fp32
        max_sim_v: torch.Tensor,   # (B, T, Hv) fp32
        valid_mask: torch.Tensor,  # (1, T, 1) or (B, T, 1) fp32
        record_stats: bool = False,
    ) -> torch.Tensor:
        """Scale-matched RMSNorm + learnable retrieval gate blending o_df and o_arch."""
        o_df_f = o_df.float()
        # Normalize o_arch to unit RMS, then scale to match o_df's natural per-head RMS
        arch_rms = o_arch.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        o_arch_u = (o_arch / arch_rms) * self.norm_arch_weight.float().view(1, 1, 1, -1)
        df_rms = o_df_f.detach().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        o_arch_scaled = o_arch_u * df_rms

        x_g = hidden_states.to(dtype=self.gate_proj.weight.dtype)
        gate_logits = (
            self.gate_proj(x_g).float()
            + self.gate_sim_scale.float().view(1, 1, -1) * max_sim_v
            + self.gate_bias.float().view(1, 1, -1)
        )
        g_arch = torch.sigmoid(gate_logits) * valid_mask  # (B, T, Hv)
        g_exp = g_arch.unsqueeze(-1)
        o_comb = (1.0 - g_exp) * o_df_f + g_exp * o_arch_scaled

        if record_stats:
            with torch.no_grad():
                v_bool = valid_mask.squeeze(-1).bool()
                if v_bool.any():
                    g_val = g_arch[:, v_bool[0] if v_bool.shape[0] == 1 else v_bool]
                    ms_val = max_sim_v[:, v_bool[0] if v_bool.shape[0] == 1 else v_bool]
                    self.last_gate_stats = {
                        "mean_gate": float(g_val.mean().item()),
                        "max_gate": float(g_val.max().item()),
                        "frac_gt_0p1": float((g_val > 0.1).float().mean().item()),
                        "frac_gt_0p2": float((g_val > 0.2).float().mean().item()),
                        "mean_max_sim": float(ms_val.mean().item()),
                        "per_head_mean_gate": [round(float(z), 5) for z in g_val.mean(dim=(0, 1)).tolist()],
                    }

        return o_comb.to(dtype=o_df.dtype)

    def forward_parallel_qat(
        self,
        hidden_states: torch.Tensor,  # (B, T, hidden_size)
        value_bthv: torch.Tensor,     # (B, T, Hv, dv)
        o_df: torch.Tensor,           # (B, T, Hv, dv)
        record_stats: bool = False,
    ) -> torch.Tensor:
        """Parallel QAT forward for fast training & evaluation (exact parity with CPU-RAM decode)."""
        B, T, Hv, dv = value_bthv.shape
        q_arch, k_arch, _, _ = self.compute_qk(hidden_states, quantize_k_ste=True)  # (B, Hk, T, d_arch)

        if T <= self.min_lag:
            return o_df

        # Causal similarity matrix with local-window exclusion j <= t - min_lag
        sim = torch.matmul(q_arch, k_arch.transpose(-1, -2))  # (B, Hk, T, T)
        pos = torch.arange(T, device=hidden_states.device)
        mask = pos.unsqueeze(0) <= (pos - self.min_lag).unsqueeze(1)  # (T, T)
        sim = sim.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e4)
        valid_t = (pos >= self.min_lag)  # (T,)
        if (~valid_t).any():
            sim[:, :, ~valid_t, 0] = 0.0

        k_eff = min(self.topk, T)
        top_s, top_i = torch.topk(sim, k=k_eff, dim=-1)  # (B, Hk, T, k_eff)
        w_top = F.softmax(top_s / self.temp, dim=-1)     # (B, Hk, T, k_eff)

        # Broadcast key heads -> value heads (v_per_k = 2)
        if self.v_per_k > 1:
            w_top_v = w_top.repeat_interleave(self.v_per_k, dim=1)     # (B, Hv, T, k_eff)
            top_i_v = top_i.repeat_interleave(self.v_per_k, dim=1)     # (B, Hv, T, k_eff)
            max_sim_v = top_s[..., 0].repeat_interleave(self.v_per_k, dim=1)  # (B, Hv, T)
        else:
            w_top_v, top_i_v, max_sim_v = w_top, top_i, top_s[..., 0]

        # Simulate FP16 storage of archived values (matches CPU RAM Tier-3 FP16 exact dtype)
        v_fp16 = value_bthv.detach().half().float().transpose(1, 2)  # (B, Hv, T, dv)
        flat_idx = top_i_v.reshape(B, Hv, T * k_eff).unsqueeze(-1).expand(-1, -1, -1, dv)
        v_gathered = torch.gather(v_fp16, dim=2, index=flat_idx).reshape(B, Hv, T, k_eff, dv)
        o_arch = torch.einsum("bhtk,bhtkd->bhtd", w_top_v, v_gathered).transpose(1, 2)  # (B, T, Hv, dv)

        max_sim_bth = max_sim_v.transpose(1, 2)  # (B, T, Hv)
        valid_mask = valid_t.float().view(1, T, 1)
        return self.blend_output(hidden_states, o_df, o_arch, max_sim_bth, valid_mask, record_stats=record_stats)


# ---------------------------------------------------------------------------
# CPU System RAM Tier-3 Archive Manager (Strict O(1) GPU VRAM!)
# ---------------------------------------------------------------------------


@dataclass
class ArchiveTelemetry:
    persistent_gpu_state_bytes: int = 0
    system_ram_archive_bytes: int = 0
    pcie_d2h_bytes: int = 0
    pcie_h2d_bytes: int = 0
    archive_search_time_s: float = 0.0
    state_compress_time_s: float = 0.0
    archive_stores: int = 0
    archive_hits: int = 0


class Qwen4SystemRAMArchiveManager:
    """Manages strict O(1) GPU compressed states + CPU System RAM Tier-3 archive across all 30 DeltaNet layers.

    Used by BOTH:
      - Phase 4 (`e5_df_retain` / `e8_df_retain`): zero-retrain QAKS/L2-norm key archive + confidence gate
      - Phase 5 (`df_retrain` with `use_ram_archive=True`): co-trained Decoupled-QK archive inference
    """

    def __init__(
        self,
        tier1_mode: str = "int8",     # 'fp32', 'bf16', 'int8', 'int4', 'svd_r16', 'svd_r32', 'svd_r64'
        svd_rank: int = 32,
        top_k: int = 4,
        temp: float = 0.06,
        sim_threshold: float = 0.65,
        sim_sharpness: float = 12.0,
        blend: float = 0.50,
        min_lag: int = 4,
        max_archive_entries: int = 8192,
        record_retrieval_trace: bool = False,
    ):
        self.tier1_mode = tier1_mode
        self.svd_rank = svd_rank
        self.top_k = top_k
        self.temp = temp
        self.sim_threshold = sim_threshold
        self.sim_sharpness = sim_sharpness
        self.blend = blend
        self.min_lag = min_lag
        self.max_archive_entries = max_archive_entries
        self.record_retrieval_trace = record_retrieval_trace

        self.telemetry = ArchiveTelemetry()
        self._arch: Dict[int, Dict[str, Any]] = {}
        self._layer_gpu_bytes: Dict[int, int] = {}
        self._layer_ram_bytes: Dict[int, int] = {}
        self.retrieval_traces: Dict[int, Dict[str, Any]] = {}
        self.conv_states: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}

    def reset(self) -> None:
        self.telemetry = ArchiveTelemetry()
        self._arch.clear()
        self._layer_gpu_bytes.clear()
        self._layer_ram_bytes.clear()
        self.retrieval_traces.clear()
        self.conv_states.clear()

    def _update_mem(self, layer_idx: int, gpu_b: Optional[int] = None, ram_b: Optional[int] = None) -> None:
        if gpu_b is not None:
            self._layer_gpu_bytes[layer_idx] = gpu_b
            self.telemetry.persistent_gpu_state_bytes = sum(self._layer_gpu_bytes.values())
        if ram_b is not None:
            self._layer_ram_bytes[layer_idx] = ram_b
            self.telemetry.system_ram_archive_bytes = sum(self._layer_ram_bytes.values())

    def compress_state(self, layer_idx: int, state: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        rec, c_bytes = compress_and_reconstruct_state(
            state, mode=self.tier1_mode, svd_rank=self.svd_rank
        )
        self.telemetry.state_compress_time_s += time.perf_counter() - t0
        self._update_mem(layer_idx, gpu_b=c_bytes)
        return rec

    def store_and_retrieve(
        self,
        layer_idx: int,
        q_bhtd: torch.Tensor,   # (B, Hk, T, dk) fp32 GPU
        k_bhtd: torch.Tensor,   # (B, Hk, T, dk) fp32 GPU
        v_bhtd: torch.Tensor,   # (B, Hv, T, dv) fp32 GPU
        topk: Optional[int] = None,
        min_lag: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Store INT8 keys & FP16 values in CPU System RAM, search causally in CPU RAM, transfer top-k values."""
        t0 = time.perf_counter()
        B, Hk, T, dk = q_bhtd.shape
        Hv, dv = v_bhtd.shape[1], v_bhtd.shape[-1]
        v_per_k = Hv // Hk
        device = q_bhtd.device
        k_req = self.top_k if topk is None else topk
        lag = self.min_lag if min_lag is None else min_lag

        # 1. Quantize k -> INT8, v -> FP16, offload to CPU RAM
        amax = k_bhtd.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        k_sc = (amax / 127.0).half()
        k_q = torch.round(k_bhtd.detach() / k_sc.float()).clamp(-127, 127).to(torch.int8)
        v_h = v_bhtd.detach().half()

        k_q_cpu = k_q.cpu()
        k_sc_cpu = k_sc.cpu()
        v_cpu = v_h.cpu()
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(k_q_cpu) + tensor_nbytes(k_sc_cpu) + tensor_nbytes(v_cpu)

        if layer_idx not in self._arch:
            cap = max(512, min(self.max_archive_entries, T * 2))
            self._arch[layer_idx] = {
                "K_q": torch.empty(B, Hk, cap, dk, dtype=torch.int8, device="cpu"),
                "K_s": torch.empty(B, Hk, cap, 1, dtype=torch.float16, device="cpu"),
                "V": torch.empty(B, Hv, cap, dv, dtype=torch.float16, device="cpu"),
                "len": 0,
                "cap": cap,
            }

        arch = self._arch[layer_idx]
        cur_len = arch["len"]
        add_n = min(T, self.max_archive_entries - cur_len)
        if add_n > 0:
            if cur_len + add_n > arch["cap"]:
                new_cap = min(self.max_archive_entries, max(arch["cap"] * 2, cur_len + add_n))
                nKq = torch.empty(B, Hk, new_cap, dk, dtype=torch.int8, device="cpu")
                nKs = torch.empty(B, Hk, new_cap, 1, dtype=torch.float16, device="cpu")
                nV = torch.empty(B, Hv, new_cap, dv, dtype=torch.float16, device="cpu")
                nKq[:, :, :cur_len] = arch["K_q"][:, :, :cur_len]
                nKs[:, :, :cur_len] = arch["K_s"][:, :, :cur_len]
                nV[:, :, :cur_len] = arch["V"][:, :, :cur_len]
                arch["K_q"], arch["K_s"], arch["V"], arch["cap"] = nKq, nKs, nV, new_cap
            arch["K_q"][:, :, cur_len : cur_len + add_n] = k_q_cpu[:, :, :add_n]
            arch["K_s"][:, :, cur_len : cur_len + add_n] = k_sc_cpu[:, :, :add_n]
            arch["V"][:, :, cur_len : cur_len + add_n] = v_cpu[:, :, :add_n]
            arch["len"] = cur_len + add_n
            self.telemetry.archive_stores += add_n

        M = arch["len"]
        ram_b = (
            tensor_nbytes(arch["K_q"][:, :, :M])
            + tensor_nbytes(arch["K_s"][:, :, :M])
            + tensor_nbytes(arch["V"][:, :, :M])
        )
        self._update_mem(layer_idx, ram_b=ram_b)

        global_pos = torch.arange(T, device="cpu") + cur_len
        valid_cpu = (global_pos >= lag).float()
        if float(valid_cpu.sum().item()) == 0.0:
            dummy_s = torch.zeros(B, Hk, T, 1, device=device, dtype=torch.float32)
            dummy_v = torch.zeros(B, Hv, T, 1, dv, device=device, dtype=torch.float32)
            valid_g = torch.zeros(1, T, 1, device=device, dtype=torch.float32)
            self.telemetry.archive_search_time_s += time.perf_counter() - t0
            return dummy_s, dummy_v, valid_g

        # 2. Strict-causal INT8 key search in CPU RAM
        q_cpu = q_bhtd.detach().cpu()
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(q_cpu)

        if T == 1:
            m_valid = min(M, int(cur_len - lag + 1))
            K_val = arch["K_q"][:, :, :m_valid].float() * arch["K_s"][:, :, :m_valid].float()
            sim = torch.matmul(q_cpu, K_val.transpose(-1, -2))  # (B, Hk, 1, m_valid)
            k_take = min(k_req, m_valid)
            top_s_cpu, top_i_cpu = torch.topk(sim, k=k_take, dim=-1)  # (B, Hk, 1, k_take)
            top_i_v = top_i_cpu.repeat_interleave(v_per_k, dim=1) if v_per_k > 1 else top_i_cpu
            V_val = arch["V"][:, :, :m_valid]
            idx_e = top_i_v.reshape(B, Hv, k_take).unsqueeze(-1).expand(-1, -1, -1, dv)
            V_ret_cpu = torch.gather(V_val, dim=2, index=idx_e).reshape(B, Hv, 1, k_take, dv)

            k_target = min(k_req, M)
            if k_take < k_target:
                pad_k = k_target - k_take
                top_s_cpu = F.pad(top_s_cpu, (0, pad_k), value=-1e4)
                V_ret_cpu = F.pad(V_ret_cpu, (0, 0, 0, pad_k), value=0.0)
        else:
            K_all = arch["K_q"][:, :, :M].float() * arch["K_s"][:, :, :M].float()
            sim = torch.matmul(q_cpu, K_all.transpose(-1, -2))  # (B, Hk, T, M)
            j_idx = torch.arange(M).unsqueeze(0)
            t_lim = (global_pos - lag).unsqueeze(1)
            mask = j_idx <= t_lim
            sim = sim.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e4)
            invalid_rows = global_pos < lag
            if invalid_rows.any():
                sim[:, :, invalid_rows, 0] = 0.0
            k_eff = min(k_req, M)
            top_s_cpu, top_i_cpu = torch.topk(sim, k=k_eff, dim=-1)  # (B, Hk, T, k_eff)
            top_i_v = top_i_cpu.repeat_interleave(v_per_k, dim=1) if v_per_k > 1 else top_i_cpu
            V_all = arch["V"][:, :, :M]
            flat_idx = top_i_v.reshape(B, Hv, T * k_eff).unsqueeze(-1).expand(-1, -1, -1, dv)
            V_ret_cpu = torch.gather(V_all, dim=2, index=flat_idx).reshape(B, Hv, T, k_eff, dv)

        if self.record_retrieval_trace:
            tr = self.retrieval_traces.setdefault(layer_idx, {"top_indices": [], "top_scores": []})
            tr["top_indices"].append(top_i_cpu[0].clone())  # (Hk, T, k)
            tr["top_scores"].append(top_s_cpu[0].clone())   # (Hk, T, k)

        # 3. Transfer ONLY top-k values & scores over PCIe to GPU
        top_s_gpu = top_s_cpu.to(device, non_blocking=False)
        V_ret_gpu = V_ret_cpu.to(device, non_blocking=False).float()
        valid_gpu = valid_cpu.to(device, non_blocking=False).view(1, T, 1)
        self.telemetry.pcie_h2d_bytes += tensor_nbytes(V_ret_cpu) + tensor_nbytes(top_s_cpu)
        self.telemetry.archive_hits += int(valid_cpu.sum().item())
        self.telemetry.archive_search_time_s += time.perf_counter() - t0
        return top_s_gpu, V_ret_gpu, valid_gpu


# ---------------------------------------------------------------------------
# Wrapper around HuggingFace `Qwen4MoeTextGatedDeltaNet`
# ---------------------------------------------------------------------------


class DFRetainDeltaNetWrapper(nn.Module):
    """Non-destructive wrapper around `Qwen4MoeTextGatedDeltaNet` supporting all DF-Retain & DF-Retrain modes."""

    def __init__(
        self,
        base_module: nn.Module,
        layer_idx: int,
        attach_adapter: bool = False,
        arch_k_dim: int = 32,
        topk: int = 8,
        min_lag: int = 4,
    ):
        super().__init__()
        self.base = base_module
        self.layer_idx = layer_idx
        self.num_k_heads = base_module.num_k_heads
        self.num_v_heads = base_module.num_v_heads
        self.head_k_dim = base_module.head_k_dim
        self.head_v_dim = base_module.head_v_dim
        self.key_dim = base_module.key_dim
        self.value_dim = base_module.value_dim
        self.v_per_k = self.num_v_heads // self.num_k_heads

        # Execution mode controls
        # 'baseline', 'compress', 'e5_df_retain', 'e8_df_retain', 'df_retrain_qat', 'df_retrain_ram'
        self.mode: str = "baseline"
        self.state_compress_mode: str = "fp32"
        self.state_compress_chunk: int = 64
        self.svd_rank: int = 32
        self.ram_manager: Optional[Qwen4SystemRAMArchiveManager] = None

        # Diagnostics / instrumentation hooks
        self.capture_state: bool = False
        self.captured_state: Optional[torch.Tensor] = None
        self.captured_io: Optional[Dict[str, float]] = None
        self.record_gate_stats: bool = False

        # Optional Phase 5 trainable adapter
        self.adapter: Optional[DFRetrainAdapter] = None
        if attach_adapter:
            dev = base_module.out_proj.weight.device
            dt = base_module.out_proj.weight.dtype
            self.adapter = DFRetrainAdapter(
                hidden_size=base_module.hidden_size,
                num_k_heads=self.num_k_heads,
                num_v_heads=self.num_v_heads,
                head_v_dim=self.head_v_dim,
                arch_k_dim=arch_k_dim,
                topk=topk,
                min_lag=min_lag,
            ).to(device=dev, dtype=dt)

    def _run_chunked_with_state_compression(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        output_final_state: bool,
        chunk_fn,
        recurr_fn,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run Gated DeltaNet with genuine state compression applied at every chunk boundary."""
        T = query.shape[1]
        if T == 1 and initial_state is not None:
            out, st = recurr_fn(
                query, key, value, g=g, beta=beta,
                initial_state=initial_state, output_final_state=True,
                use_qk_l2norm_in_kernel=True, **kwargs,
            )
            if self.ram_manager is not None:
                st = self.ram_manager.compress_state(self.layer_idx, st)
            elif self.state_compress_mode != "fp32":
                st, _ = compress_and_reconstruct_state(st, mode=self.state_compress_mode, svd_rank=self.svd_rank)
            return out, (st if output_final_state else None)

        cs = max(1, self.state_compress_chunk)
        outs = []
        st = initial_state
        for start in range(0, T, cs):
            end = min(start + cs, T)
            o_c, st = chunk_fn(
                query[:, start:end],
                key[:, start:end],
                value[:, start:end],
                g=g[:, start:end],
                beta=beta[:, start:end],
                initial_state=st,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )
            outs.append(o_c)
            if self.ram_manager is not None:
                st = self.ram_manager.compress_state(self.layer_idx, st)
            elif self.state_compress_mode != "fp32":
                st, _ = compress_and_reconstruct_state(st, mode=self.state_compress_mode, svd_rank=self.svd_rank)
        return torch.cat(outs, dim=1), (st if output_final_state else None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_mask_to_padding_states,
            causal_conv1d_forward,
            torch_chunk_gated_delta_rule,
            torch_recurrent_gated_delta_rule,
        )

        # Fast-path exact baseline when no instrumentation or modification is requested
        if self.mode == "baseline" and not self.capture_state:
            return self.base(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        b_mod = self.base
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0) if cache is not None else None

        mixed_qkv = b_mod.in_proj_qkv(hidden_states).transpose(1, 2)
        z = b_mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b_in = b_mod.in_proj_b(hidden_states)
        a_in = b_mod.in_proj_a(hidden_states)

        mixed_qkv = causal_conv1d_forward(
            b_mod.conv1d,
            mixed_qkv,
            cache,
            self.layer_idx,
            activation=b_mod.activation,
            **kwargs,
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b_in.sigmoid()
        g = -b_mod.A_log.float().exp() * F.softplus(a_in.float() + b_mod.dt_bias)

        # Pop cu_seqlens if present
        cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
        need_state = (cache is not None) or self.capture_state

        use_compressed_path = self.mode in ("compress", "e5_df_retain", "e8_df_retain", "df_retrain_ram")
        if use_compressed_path:
            core_attn_out, last_recurrent_state = self._run_chunked_with_state_compression(
                query, key, value, g, beta,
                initial_state=recurrent_state,
                output_final_state=need_state,
                chunk_fn=torch_chunk_gated_delta_rule,
                recurr_fn=torch_recurrent_gated_delta_rule,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )
        elif recurrent_state is not None and seq_len == 1:
            core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state,
                output_final_state=need_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )
        else:
            core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state,
                output_final_state=need_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )

        if cache is not None and last_recurrent_state is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

        if self.capture_state and last_recurrent_state is not None:
            self.captured_state = last_recurrent_state.detach().float().cpu()
            self.captured_io = {
                "in_norm": float(hidden_states.detach().float().norm().item()),
                "beta_mean": float(beta.detach().float().mean().item()),
                "decay_mean": float(g.detach().float().exp().mean().item()),
                "core_out_norm": float(core_attn_out.detach().float().norm().item()),
            }

        # --- Phase 4: Zero-Retrain Hierarchical RAM Archive (E5 / E8 DF-Retain) ---
        if self.mode in ("e5_df_retain", "e8_df_retain") and self.ram_manager is not None:
            q_hat = _l2norm(query.detach().float(), dim=-1).transpose(1, 2)  # (B, Hk, T, dk)
            k_tilde = _l2norm(key.detach().float(), dim=-1).transpose(1, 2)  # (B, Hk, T, dk)
            v_scaled = (value.detach().float() * beta.detach().float().unsqueeze(-1)).transpose(1, 2)  # (B, Hv, T, dv)
            top_s_gpu, V_ret_gpu, valid_gpu = self.ram_manager.store_and_retrieve(
                self.layer_idx, q_hat, k_tilde, v_scaled
            )
            # Confidence-gated blend into core_attn_out (scale-matched for stability on 35B!)
            w_top = F.softmax(top_s_gpu / self.ram_manager.temp, dim=-1)  # (B, Hk, T, k)
            if self.v_per_k > 1:
                w_top_v = w_top.repeat_interleave(self.v_per_k, dim=1)
                max_s_v = top_s_gpu[..., 0].repeat_interleave(self.v_per_k, dim=1)  # (B, Hv, T)
            else:
                w_top_v, max_s_v = w_top, top_s_gpu[..., 0]
            o_arch = torch.einsum("bhtk,bhtkd->bhtd", w_top_v, V_ret_gpu).transpose(1, 2)  # (B, T, Hv, dv)
            # Normalize o_arch to match core_attn_out's natural per-head RMS
            df_rms = core_attn_out.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            ar_rms = o_arch.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            o_arch_scaled = (o_arch / ar_rms) * df_rms
            sim_conf = (
                torch.sigmoid((max_s_v.transpose(1, 2) - self.ram_manager.sim_threshold) * self.ram_manager.sim_sharpness)
                * self.ram_manager.blend
                * valid_gpu
            ).unsqueeze(-1)
            core_attn_out = ((1.0 - sim_conf) * core_attn_out.float() + sim_conf * o_arch_scaled).to(core_attn_out.dtype)

        # --- Phase 5: DF-Retrain Co-Trained Adapter (Parallel QAT or CPU System RAM Tier-3) ---
        elif self.mode == "df_retrain_qat" and self.adapter is not None:
            core_attn_out = self.adapter.forward_parallel_qat(
                hidden_states, value, core_attn_out, record_stats=self.record_gate_stats
            )
        elif self.mode == "df_retrain_ram" and self.adapter is not None and self.ram_manager is not None:
            q_cs, k_cs = self.ram_manager.conv_states.get(self.layer_idx, (None, None))
            q_arch, k_arch, new_qs, new_ks = self.adapter.compute_qk(
                hidden_states, q_conv_state=q_cs, k_conv_state=k_cs, quantize_k_ste=False
            )
            self.ram_manager.conv_states[self.layer_idx] = (new_qs, new_ks)
            top_s_gpu, V_ret_gpu, valid_gpu = self.ram_manager.store_and_retrieve(
                self.layer_idx,
                q_arch,
                k_arch,
                value.detach().float().transpose(1, 2),
                topk=self.adapter.topk,
                min_lag=self.adapter.min_lag,
            )
            w_top = F.softmax(top_s_gpu / self.adapter.temp, dim=-1)
            if self.v_per_k > 1:
                w_top_v = w_top.repeat_interleave(self.v_per_k, dim=1)
                max_s_v = top_s_gpu[..., 0].repeat_interleave(self.v_per_k, dim=1)
            else:
                w_top_v, max_s_v = w_top, top_s_gpu[..., 0]
            o_arch = torch.einsum("bhtk,bhtkd->bhtd", w_top_v, V_ret_gpu).transpose(1, 2)
            core_attn_out = self.adapter.blend_output(
                hidden_states, core_attn_out, o_arch, max_s_v.transpose(1, 2), valid_gpu,
                record_stats=self.record_gate_stats,
            )

        # Original Gated RMSNorm + Output Projection (where abliteration diff resides!)
        core_flat = core_attn_out.reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, self.head_v_dim)
        core_normed = b_mod.norm(core_flat, z_flat).reshape(batch_size, seq_len, -1)
        output = b_mod.out_proj(core_normed)

        if self.captured_io is not None:
            self.captured_io["out_norm"] = float(output.detach().float().norm().item())
        return output


# ---------------------------------------------------------------------------
# Model-Wide Installer, Controller, and Adapter Serialization Helpers
# ---------------------------------------------------------------------------


def install_df_retain_wrappers(
    model: nn.Module,
    attach_adapter: bool = True,
    arch_k_dim: int = 32,
    topk: int = 8,
    min_lag: int = 4,
) -> Dict[int, DFRetainDeltaNetWrapper]:
    """Wrap all 30 Gated DeltaNet layers of Qwen4-35B-A3B in place and return `{layer_idx: wrapper}`."""
    from .qwen4_patch_utils import get_language_model_and_layers

    _, layers = get_language_model_and_layers(model)
    wrappers: Dict[int, DFRetainDeltaNetWrapper] = {}
    for idx, layer in enumerate(layers):
        if getattr(layer, "layer_type", None) == "linear_attention" and hasattr(layer, "linear_attn"):
            if isinstance(layer.linear_attn, DFRetainDeltaNetWrapper):
                wrappers[idx] = layer.linear_attn
            else:
                w = DFRetainDeltaNetWrapper(
                    layer.linear_attn,
                    layer_idx=idx,
                    attach_adapter=attach_adapter,
                    arch_k_dim=arch_k_dim,
                    topk=topk,
                    min_lag=min_lag,
                )
                layer.linear_attn = w
                wrappers[idx] = w
    return wrappers


def configure_wrappers(
    wrappers: Dict[int, DFRetainDeltaNetWrapper],
    mode: str = "baseline",
    state_compress_mode: str = "fp32",
    state_compress_chunk: int = 64,
    svd_rank: int = 32,
    ram_manager: Optional[Qwen4SystemRAMArchiveManager] = None,
    capture_state: bool = False,
    record_gate_stats: bool = False,
) -> None:
    for w in wrappers.values():
        w.mode = mode
        w.state_compress_mode = state_compress_mode
        w.state_compress_chunk = state_compress_chunk
        w.svd_rank = svd_rank
        w.ram_manager = ram_manager
        w.capture_state = capture_state
        w.captured_state = None
        w.captured_io = None
        w.record_gate_stats = record_gate_stats


def freeze_base_enable_adapters(model: nn.Module, wrappers: Dict[int, DFRetainDeltaNetWrapper]) -> List[nn.Parameter]:
    """Freeze all base Qwen4 weights and enable gradients ONLY on the 30 DF-Retrain adapters."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: List[nn.Parameter] = []
    for w in wrappers.values():
        if w.adapter is not None:
            for p in w.adapter.parameters():
                p.requires_grad_(True)
                trainable.append(p)
    return trainable


def get_adapter_state_dict(wrappers: Dict[int, DFRetainDeltaNetWrapper]) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    for lidx, w in sorted(wrappers.items()):
        if w.adapter is not None:
            for k, v in w.adapter.state_dict().items():
                sd[f"layers.{lidx}.adapter.{k}"] = v.detach().cpu().contiguous()
    return sd


def load_adapter_state_dict(wrappers: Dict[int, DFRetainDeltaNetWrapper], sd: Dict[str, torch.Tensor]) -> None:
    for lidx, w in sorted(wrappers.items()):
        if w.adapter is None:
            continue
        prefix = f"layers.{lidx}.adapter."
        sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        w.adapter.load_state_dict(sub, strict=True)


def reset_all_adapters(wrappers: Dict[int, DFRetainDeltaNetWrapper], seed: int = 42) -> None:
    """Deterministically re-initialize all 30 adapters identically for controlled Base vs Abliterated comparison."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for lidx in sorted(wrappers.keys()):
        w = wrappers[lidx]
        if w.adapter is not None:
            w.adapter.reset_parameters()
            # Explicitly reset bias & sim_scale to initial values
            with torch.no_grad():
                w.adapter.gate_sim_scale.fill_(1.0)
                w.adapter.gate_bias.fill_(-4.0)
