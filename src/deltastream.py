"""DeltaStream: Three-Tier Complementary O(1)-State Sequence Architecture.

Faithful PyTorch implementation matching the DeltaStream preprint & Lean 4 proofs:
  1. DeltaFlow (QAKS-GDN): Chunkwise-WY Gated DeltaNet (beta in (0, 2*alpha]),
     cross-layer strictly causal StateFlow, Query-Aligned Key Shift (QAKS) with
     post-rotation L2 re-normalization, and Causal Depthwise Conv1D (k=4).
  2. SynapseCore (1-Step NS Elastic TTT): Strictly causal intra-chunk dual readout
     with SiLU / RMSNorm, Frobenius-normalized 1-step Newton-Schulz orthogonalized
     fast-weight updates NS_1(G_hat) = 1.5*G_hat - 0.5*G_hat*G_hat^T*G_hat, and
     elastic anchor W_0.
  3. AnchorVault (Gate-Modulated Zero-Decay Slot Memory): No unconditional decay,
     surprise-gated writes g_t = sigmoid(w_s ||v_t - v_hat_t||_2 + b_s), normalized-
     occupancy routing p_t = softmax(k_t^T K_s / tau - lambda_occ * occ_bar_s).

Supports explicit LayerState containers and pluggable StateManager hooks for
Phase 0-4 Delta-State Compression & Hierarchical Context-Retention experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ModelConfig, RMSNorm, SwiGLU, tensor_nbytes


# ---------------------------------------------------------------------------
# Explicit O(1) State Containers
# ---------------------------------------------------------------------------


@dataclass
class DeltaFlowState:
    S: torch.Tensor  # (B, H, d_v, d_k)
    conv_buf: torch.Tensor  # (B, C_qkv, k-1)
    q_prev: torch.Tensor  # (B, H, d_k)
    arch_conv_buf: Optional[torch.Tensor] = None  # Optional (B, 2*H*d_k, k-1) for decoupled archive QK

    def clone(self) -> "DeltaFlowState":
        return DeltaFlowState(
            S=self.S.clone(),
            conv_buf=self.conv_buf.clone(),
            q_prev=self.q_prev.clone(),
            arch_conv_buf=self.arch_conv_buf.clone() if self.arch_conv_buf is not None else None,
        )

    def nbytes_breakdown(self) -> Dict[str, int]:
        acb = tensor_nbytes(self.arch_conv_buf)
        return {
            "S": tensor_nbytes(self.S),
            "conv_buf": tensor_nbytes(self.conv_buf) + acb,
            "q_prev": tensor_nbytes(self.q_prev),
            "total": tensor_nbytes(self.S) + tensor_nbytes(self.conv_buf) + tensor_nbytes(self.q_prev) + acb,
        }


@dataclass
class SynapseCoreState:
    W: torch.Tensor  # (B, H, d_v, d_k)
    k_buf: torch.Tensor  # (B, H, C_ttt, d_k)
    e_buf: torch.Tensor  # (B, H, C_ttt, d_v)
    chunk_pos: int = 0

    def clone(self) -> "SynapseCoreState":
        return SynapseCoreState(
            W=self.W.clone(),
            k_buf=self.k_buf.clone(),
            e_buf=self.e_buf.clone(),
            chunk_pos=self.chunk_pos,
        )

    def nbytes_breakdown(self) -> Dict[str, int]:
        return {
            "W": tensor_nbytes(self.W),
            "k_buf": tensor_nbytes(self.k_buf),
            "e_buf": tensor_nbytes(self.e_buf),
            "total": tensor_nbytes(self.W) + tensor_nbytes(self.k_buf) + tensor_nbytes(self.e_buf),
        }


@dataclass
class AnchorVaultState:
    K_s: torch.Tensor  # (B, H, N_s, d_k)
    V_s: torch.Tensor  # (B, H, N_s, d_v)
    occ_s: torch.Tensor  # (B, H, N_s)
    k_buf: torch.Tensor  # (B, H, C_av, d_k)
    v_buf: torch.Tensor  # (B, H, C_av, d_v)
    g_buf: torch.Tensor  # (B, H, C_av, 1)
    chunk_pos: int = 0

    def clone(self) -> "AnchorVaultState":
        return AnchorVaultState(
            K_s=self.K_s.clone(),
            V_s=self.V_s.clone(),
            occ_s=self.occ_s.clone(),
            k_buf=self.k_buf.clone(),
            v_buf=self.v_buf.clone(),
            g_buf=self.g_buf.clone(),
            chunk_pos=self.chunk_pos,
        )

    def nbytes_breakdown(self) -> Dict[str, int]:
        primary = tensor_nbytes(self.K_s) + tensor_nbytes(self.V_s) + tensor_nbytes(self.occ_s)
        buf = tensor_nbytes(self.k_buf) + tensor_nbytes(self.v_buf) + tensor_nbytes(self.g_buf)
        return {
            "K_s": tensor_nbytes(self.K_s),
            "V_s": tensor_nbytes(self.V_s),
            "occ_s": tensor_nbytes(self.occ_s),
            "buf": buf,
            "total": primary + buf,
        }


LayerState = Union[DeltaFlowState, SynapseCoreState, AnchorVaultState]


@dataclass
class DeltaStreamState:
    layers: List[LayerState]
    layer_types: List[str]
    step_count: int = 0

    def clone(self) -> "DeltaStreamState":
        return DeltaStreamState(
            layers=[st.clone() for st in self.layers],
            layer_types=list(self.layer_types),
            step_count=self.step_count,
        )

    def nbytes(self) -> int:
        return sum(st.nbytes_breakdown()["total"] for st in self.layers)

    def nbytes_by_tier(self) -> Dict[str, int]:
        out = {"DF": 0, "SC": 0, "AV": 0, "total": 0}
        for ltype, st in zip(self.layer_types, self.layers):
            nb = st.nbytes_breakdown()["total"]
            out[ltype] = out.get(ltype, 0) + nb
            out["total"] += nb
        return out

    def primary_state_nbytes_by_tier(self) -> Dict[str, int]:
        """Primary recurrent state tensors only (DF.S, SC.W, AV.(K_s,V_s,occ_s))."""
        out = {"DF": 0, "SC": 0, "AV": 0, "total": 0}
        for ltype, st in zip(self.layer_types, self.layers):
            bd = st.nbytes_breakdown()
            if ltype == "DF":
                nb = bd["S"]
            elif ltype == "SC":
                nb = bd["W"]
            else:
                nb = bd["K_s"] + bd["V_s"] + bd["occ_s"]
            out[ltype] += nb
            out["total"] += nb
        return out


# ---------------------------------------------------------------------------
# Tier 1: DeltaFlow (QAKS-GDN)
# ---------------------------------------------------------------------------


class DeltaFlowMixer(nn.Module):
    """QAKS-GDN: Chunkwise-WY Gated DeltaNet + StateFlow + QAKS + ShortConv (k=4)."""

    def __init__(self, cfg: ModelConfig, has_stateflow_in: bool = False):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.conv_kernel = cfg.conv_kernel
        self.wy_chunk_size = cfg.wy_chunk_size
        self.use_qaks = cfg.use_qaks
        self.has_stateflow_in = has_stateflow_in and cfg.use_stateflow

        self.q_dim = self.n_heads * self.d_k
        self.k_dim = self.n_heads * self.d_k
        self.v_dim = self.n_heads * self.d_v
        self.qkv_dim = self.q_dim + self.k_dim + self.v_dim

        self.qkv_proj = nn.Linear(cfg.d_model, self.qkv_dim, bias=False)
        self.conv_w = nn.Parameter(torch.empty(self.qkv_dim, 1, self.conv_kernel))
        self.conv_b = nn.Parameter(torch.zeros(self.qkv_dim))
        nn.init.uniform_(self.conv_w, -1.0 / math.sqrt(self.conv_kernel), 1.0 / math.sqrt(self.conv_kernel))

        # Per-head gates alpha in (0, 1], beta in (0, 2*alpha]
        self.alpha_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        self.beta_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 3.0)  # sigmoid(3.0) ~= 0.953 retention
        nn.init.constant_(self.beta_proj.bias, 0.0)   # 2*alpha*0.5 ~= alpha (standard delta rule)

        # QAKS per-head scalar rotation angle theta (+H params per layer)
        if self.use_qaks:
            self.qaks_theta = nn.Parameter(torch.full((self.n_heads,), 0.15))
        else:
            self.register_parameter("qaks_theta", None)

        # Strictly causal cross-layer StateFlow per-head scalar gamma_l
        if self.has_stateflow_in:
            self.stateflow_gamma = nn.Parameter(torch.zeros(self.n_heads))
        else:
            self.register_parameter("stateflow_gamma", None)

        self.o_norm = RMSNorm(self.d_v)
        self.g_proj = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.v_dim, cfg.d_model, bias=False)

        # Optional Co-Trained Learnable Archive Retrieval Gate (INT8-Key / FP16-Val QAT)
        self.use_co_archive = cfg.use_co_archive
        self.co_archive_decoupled_qk = cfg.co_archive_decoupled_qk
        self.co_archive_topk = cfg.co_archive_topk
        self.co_archive_min_lag = cfg.co_archive_min_lag
        if self.use_co_archive:
            self.arch_gate_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
            self.arch_sim_weight = nn.Parameter(torch.full((self.n_heads,), 5.0))
            # softplus(-2.95) + 0.03 ~= 0.081 initial softmax temperature
            self.arch_tau_raw = nn.Parameter(torch.full((self.n_heads,), -2.95))
            self.arch_o_norm = RMSNorm(self.d_v)
            if self.co_archive_decoupled_qk:
                # Dedicated high-rank 4-gram lexical Q/K head for Tier-3 Archive (decoupled from low-rank S_t!)
                self.arch_qk_dim = 2 * self.q_dim
                self.arch_qk_proj = nn.Linear(cfg.d_model, self.arch_qk_dim, bias=False)
                self.arch_conv_w = nn.Parameter(torch.empty(self.arch_qk_dim, 1, self.conv_kernel))
                self.arch_conv_b = nn.Parameter(torch.zeros(self.arch_qk_dim))
                nn.init.uniform_(
                    self.arch_conv_w,
                    -1.0 / math.sqrt(self.conv_kernel),
                    1.0 / math.sqrt(self.conv_kernel),
                )
                self.arch_maturity_weight = nn.Parameter(torch.full((self.n_heads,), 1.0))
            else:
                self.arch_qk_proj = None
                self.register_parameter("arch_conv_w", None)
                self.register_parameter("arch_conv_b", None)
                self.register_parameter("arch_maturity_weight", None)
        else:
            self.register_parameter("arch_sim_weight", None)
            self.register_parameter("arch_tau_raw", None)
            self.register_parameter("arch_conv_w", None)
            self.register_parameter("arch_conv_b", None)
            self.register_parameter("arch_maturity_weight", None)
            self.arch_gate_proj = None
            self.arch_o_norm = None
            self.arch_qk_proj = None
        self.last_gate_stats: Optional[Dict[str, Any]] = None

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> DeltaFlowState:
        acb = (
            torch.zeros(batch_size, 2 * self.q_dim, self.conv_kernel - 1, device=device, dtype=dtype)
            if (self.use_co_archive and self.co_archive_decoupled_qk)
            else None
        )
        return DeltaFlowState(
            S=torch.zeros(batch_size, self.n_heads, self.d_v, self.d_k, device=device, dtype=dtype),
            conv_buf=torch.zeros(batch_size, self.qkv_dim, self.conv_kernel - 1, device=device, dtype=dtype),
            q_prev=torch.zeros(batch_size, self.n_heads, self.d_k, device=device, dtype=dtype),
            arch_conv_buf=acb,
        )

    def _apply_short_conv(
        self, qkv: torch.Tensor, conv_buf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal depthwise Conv1D (k=4) + SiLU.
        qkv: (B, T, C_qkv), conv_buf: (B, C_qkv, k-1).
        """
        B, T, C = qkv.shape
        x_c = qkv.transpose(1, 2)  # (B, C, T)
        x_cat = torch.cat([conv_buf.to(x_c.dtype), x_c], dim=2)  # (B, C, T + k - 1)
        new_buf = x_cat[:, :, -(self.conv_kernel - 1):].contiguous()
        y = F.conv1d(
            x_cat,
            self.conv_w.to(x_c.dtype),
            self.conv_b.to(x_c.dtype),
            groups=C,
        )
        y = F.silu(y).transpose(1, 2)  # (B, T, C)
        return y, new_buf

    def _apply_qaks(
        self, q_hat: torch.Tensor, k_hat: torch.Tensor, q_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Query-Aligned Key Shift with exact post-rotation L2 re-normalization.
        q_hat, k_hat: (B, H, T, d_k), q_prev: (B, H, d_k).
        """
        new_q_prev = q_hat[:, :, -1, :].contiguous()
        if not self.use_qaks:
            return k_hat, new_q_prev

        B, H, T, D = q_hat.shape
        if T == 1:
            q_shifted = q_prev.unsqueeze(2)
        else:
            q_shifted = torch.cat([q_prev.unsqueeze(2), q_hat[:, :, :-1, :]], dim=2)

        theta = self.qaks_theta.float().view(1, H, 1, 1)
        k_rot = torch.cos(theta) * k_hat.float() + torch.sin(theta) * q_shifted.float()
        k_tilde = F.normalize(k_rot, p=2, dim=-1, eps=1e-6)
        return k_tilde, new_q_prev

    def _apply_cotrained_archive_gate(
        self,
        x: torch.Tensor,
        q_hat: torch.Tensor,        # (B, H, T, d_k) fp32
        k_tilde: torch.Tensor,      # (B, H, T, d_k) fp32
        v_f32: torch.Tensor,        # (B, H, T, d_v) fp32
        o_df_normed: torch.Tensor,  # (B, H, T, d_v)
        df_archive_hook: Optional[Any],
        layer_idx: int,
    ) -> torch.Tensor:
        """Quantization-Aware Learnable Archive Retrieval Gate.
        Supports parallel QAT (INT8 key / FP16 val STE) during training AND
        strictly O(1)-GPU-VRAM Tier-3 System RAM retrieval during inference.
        """
        B, H, T, dk = q_hat.shape
        device = q_hat.device
        min_lag = self.co_archive_min_lag
        topk = self.co_archive_topk

        if df_archive_hook is not None and getattr(df_archive_hook, "supports_co_archive", False):
            cur_offset = df_archive_hook.get_layer_archive_len(layer_idx)
            top_sim, v_ret, valid_mask = df_archive_hook.co_archive_retrieve_and_store(
                layer_idx=layer_idx,
                q_hat=q_hat,
                k_tilde=k_tilde,
                v_f32=v_f32,
                topk=topk,
                min_lag=min_lag,
            )
            global_pos = torch.arange(T, device=device, dtype=torch.float32) + float(cur_offset)
        else:
            global_pos = torch.arange(T, device=device, dtype=torch.float32)
            if T <= min_lag:
                if not self.training:
                    self.last_gate_stats = {"mean_gate": 0.0, "max_gate": 0.0, "frac_active_gt_0p2": 0.0}
                return o_df_normed

            # Straight-Through Estimator (STE) matching CPU-RAM INT8 keys + FP16 values
            amax_k = k_tilde.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale_k = (amax_k / 127.0).half().float()
            k_q_sim = torch.round(k_tilde.detach() / scale_k).clamp(-127, 127) * scale_k
            k_arch = k_tilde + (k_q_sim - k_tilde).detach()

            v_fp16 = v_f32.detach().half().float()
            v_arch = v_f32 + (v_fp16 - v_f32).detach()

            sim = torch.matmul(q_hat, k_arch.transpose(-1, -2))  # (B, H, T, T)
            t_idx = torch.arange(T, device=device).unsqueeze(1)
            j_idx = torch.arange(T, device=device).unsqueeze(0)
            arch_mask = j_idx <= (t_idx - min_lag)  # strictly j <= t - min_lag < t
            sim_masked = sim.masked_fill(~arch_mask.unsqueeze(0).unsqueeze(0), -1e4)
            # Prevent all-masked rows (t < min_lag) from causing NaN gradients in topk/softmax
            sim_masked = sim_masked.clone()
            sim_masked[:, :, :min_lag, 0] = 0.0

            k_eff = min(topk, T)
            top_sim, top_idx = torch.topk(sim_masked, k=k_eff, dim=-1)  # (B, H, T, k_eff)
            flat_idx = top_idx.reshape(B, H, T * k_eff).unsqueeze(-1).expand(-1, -1, -1, self.d_v)
            v_ret = torch.gather(v_arch, dim=2, index=flat_idx).reshape(B, H, T, k_eff, self.d_v)
            valid_mask = (torch.arange(T, device=device) >= min_lag).float().view(1, 1, T, 1)

        if valid_mask.sum() == 0:
            if not self.training:
                self.last_gate_stats = {"mean_gate": 0.0, "max_gate": 0.0, "frac_active_gt_0p2": 0.0}
            return o_df_normed

        tau = (F.softplus(self.arch_tau_raw.float()) + 0.03).view(1, H, 1, 1)
        attn_arch = F.softmax(top_sim / tau, dim=-1)  # (B, H, T, k_eff)
        o_arch = torch.einsum("bhtk,bhtkd->bhtd", attn_arch, v_ret)  # (B, H, T, d_v)
        o_arch_normed = self.arch_o_norm(o_arch).float()

        max_sim = top_sim[..., 0]  # (B, H, T)
        ctx_logit = self.arch_gate_proj(x).float().transpose(1, 2)  # (B, H, T)
        sim_w = self.arch_sim_weight.float().view(1, H, 1)
        gate_logit = ctx_logit + sim_w * max_sim
        if self.arch_maturity_weight is not None:
            n_valid_past = (global_pos - float(min_lag) + 1.0).clamp(min=0.0)
            maturity = (torch.log1p(n_valid_past).clamp(max=6.0) / 6.0 - 0.5).view(1, 1, T)
            gate_logit = gate_logit + self.arch_maturity_weight.float().view(1, H, 1) * maturity
        g_arch = torch.sigmoid(gate_logit).unsqueeze(-1) * valid_mask  # (B, H, T, 1)

        if not self.training:
            v_cnt = max(1.0, float(valid_mask.sum().item()) * B * H)
            # Measure effective rank of archive keys vs recurrent keys when T >= 32
            k_erank = 0.0
            if T >= 16:
                sv = torch.linalg.svdvals(k_tilde.detach().float())
                p_sv = (sv.pow(2) / sv.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-12)
                k_erank = float((-(p_sv * p_sv.log()).sum(dim=-1)).exp().mean().item())
            self.last_gate_stats = {
                "mean_gate": float((g_arch.sum() / v_cnt).item()),
                "max_gate": float(g_arch.max().item()),
                "frac_active_gt_0p2": float(((g_arch > 0.2).float().sum() / v_cnt).item()),
                "mean_max_sim": float(((max_sim.unsqueeze(-1) * valid_mask).sum() / v_cnt).item()),
                "archive_key_eff_rank": k_erank,
                "tau_per_head": [float(v) for v in tau.flatten().tolist()],
                "sim_w_per_head": [float(v) for v in self.arch_sim_weight.detach().cpu().tolist()],
            }

        o_mixed = (1.0 - g_arch) * o_df_normed.float() + g_arch * o_arch_normed
        return o_mixed.to(o_df_normed.dtype)

    def _chunkwise_wy_core(
        self,
        q_hat: torch.Tensor,      # (B, H, T, d_k) fp32
        k_tilde: torch.Tensor,    # (B, H, T, d_k) fp32
        v: torch.Tensor,          # (B, H, T, d_v) fp32
        alpha: torch.Tensor,      # (B, H, T) fp32
        beta: torch.Tensor,       # (B, H, T) fp32
        S_init: torch.Tensor,     # (B, H, d_v, d_k) fp32
        prev_layer_chunks: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Pure-PyTorch Chunkwise-WY recurrence with exact sequential parity (Lean Theorem 2)."""
        B, H, T, dk = q_hat.shape
        dv = v.shape[-1]
        C_max = self.wy_chunk_size
        device = q_hat.device

        S = S_init
        outputs = []
        chunk_records: List[Dict[str, torch.Tensor]] = []
        gamma = (
            (0.25 * torch.tanh(self.stateflow_gamma.float())).view(1, H, 1, 1)
            if (self.has_stateflow_in and prev_layer_chunks is not None)
            else None
        )

        chunk_idx = 0
        for start in range(0, T, C_max):
            end = min(start + C_max, T)
            C = end - start

            qc = q_hat[:, :, start:end, :]      # (B, H, C, dk)
            kc = k_tilde[:, :, start:end, :]    # (B, H, C, dk)
            vc = v[:, :, start:end, :]          # (B, H, C, dv)
            ac = alpha[:, :, start:end]         # (B, H, C)
            bc = beta[:, :, start:end]          # (B, H, C)

            log_a = torch.log(ac.clamp(min=1e-6))
            log_cum = torch.cat(
                [torch.zeros(B, H, 1, device=device, dtype=torch.float32), torch.cumsum(log_a, dim=-1)],
                dim=-1,
            )  # (B, H, C+1)

            P_t = torch.exp(log_cum[:, :, :-1])        # (B, H, C) = prod_{j=0}^{t-1} a_j
            P_t1 = torch.exp(log_cum[:, :, 1:])        # (B, H, C) = prod_{j=0}^{t} a_j
            P_C = torch.exp(log_cum[:, :, -1])         # (B, H)

            # Strictly lower decay matrix: diff[t, s] = log_cum[t] - log_cum[s+1] for t > s
            idx = torch.arange(C, device=device)
            strict_mask = (idx.unsqueeze(1) > idx.unsqueeze(0))  # (C, C)
            incl_mask = (idx.unsqueeze(1) >= idx.unsqueeze(0))   # (C, C)

            diff_strict = (log_cum[:, :, :-1].unsqueeze(-1) - log_cum[:, :, 1:].unsqueeze(-2))
            decay_strict = torch.exp(diff_strict.clamp(min=-50.0, max=0.0)) * strict_mask

            gram_kk = torch.matmul(kc, kc.transpose(-1, -2))  # (B, H, C, C)
            eye = torch.eye(C, device=device, dtype=torch.float32).view(1, 1, C, C)
            A = eye + bc.unsqueeze(-1) * decay_strict * gram_kk

            # S @ kc^T -> (B, H, dv, C) -> transpose -> (B, H, C, dv)
            S0_k = torch.matmul(kc, S.transpose(-1, -2))
            R = bc.unsqueeze(-1) * (vc - P_t.unsqueeze(-1) * S0_k)

            # Solve (I + L) U = R
            U = torch.linalg.solve_triangular(A, R, upper=False, unitriangular=True)

            # Inclusive decay for readout o_t = S_{t+1} q_t
            diff_incl = (log_cum[:, :, 1:].unsqueeze(-1) - log_cum[:, :, 1:].unsqueeze(-2))
            decay_incl = torch.exp(diff_incl.clamp(min=-50.0, max=0.0)) * incl_mask
            gram_qk = torch.matmul(qc, kc.transpose(-1, -2))  # (B, H, C, C)
            S0_q = torch.matmul(qc, S.transpose(-1, -2))
            o_chunk = P_t1.unsqueeze(-1) * S0_q + torch.matmul(decay_incl * gram_qk, U)

            # Optional strictly-causal cross-layer StateFlow: o += gamma * S_{t-1}^{(l-1)} q_t
            if gamma is not None:
                rec = prev_layer_chunks[chunk_idx]
                lc_p = rec["log_cum"]
                P_t_p = torch.exp(lc_p[:, :, :-1])
                diff_sp = lc_p[:, :, :-1].unsqueeze(-1) - lc_p[:, :, 1:].unsqueeze(-2)
                decay_sp = torch.exp(diff_sp.clamp(min=-50.0, max=0.0)) * strict_mask
                gram_qkp = torch.matmul(qc, rec["k_tilde"].transpose(-1, -2))
                S0p_q = torch.matmul(qc, rec["S_init"].transpose(-1, -2))
                o_sf = P_t_p.unsqueeze(-1) * S0p_q + torch.matmul(decay_sp * gram_qkp, rec["U"])
                o_chunk = o_chunk + gamma * o_sf

            outputs.append(o_chunk)

            # Save record for next layer's StateFlow
            chunk_records.append(
                {
                    "S_init": S,
                    "log_cum": log_cum,
                    "k_tilde": kc,
                    "U": U,
                }
            )

            # End-of-chunk state update: S_C = P_C * S + sum_s (prod_{j>s} a_j) u_s k_s^T
            w_end = torch.exp((log_cum[:, :, -1:] - log_cum[:, :, 1:]).clamp(min=-50.0, max=0.0))
            U_w = U * w_end.unsqueeze(-1)  # (B, H, C, dv)
            S = P_C.unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(U_w.transpose(-1, -2), kc)
            chunk_idx += 1

        return torch.cat(outputs, dim=2), S, chunk_records

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[DeltaFlowState] = None,
        prev_layer_chunks: Optional[List[Dict[str, torch.Tensor]]] = None,
        prev_layer_S_before: Optional[torch.Tensor] = None,
        use_sequential: bool = False,
        df_archive_hook: Optional[Any] = None,
        layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, DeltaFlowState, Optional[List[Dict[str, torch.Tensor]]]]:
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        if state is None:
            state = self.init_state(B, device, dtype)

        qkv_raw = self.qkv_proj(x)
        qkv, new_conv_buf = self._apply_short_conv(qkv_raw, state.conv_buf)

        q, k, v = torch.split(qkv, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T, d_k)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_v).transpose(1, 2)

        q_hat = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k_hat = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        k_tilde, new_q_prev = self._apply_qaks(q_hat, k_hat, state.q_prev)

        alpha = torch.sigmoid(self.alpha_proj(x).float()).transpose(1, 2)  # (B, H, T)
        beta = (2.0 * alpha) * torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)

        S_f32 = state.S.float()
        v_f32 = v.float()

        if T == 1 and not use_sequential:
            # Fast single-token decode path
            qt = q_hat[:, :, 0, :]       # (B, H, dk)
            kt = k_tilde[:, :, 0, :]     # (B, H, dk)
            vt = v_f32[:, :, 0, :]       # (B, H, dv)
            at = alpha[:, :, 0].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            bt = beta[:, :, 0].unsqueeze(-1)                 # (B, H, 1)

            Sk = torch.einsum("bhvk,bhk->bhv", S_f32, kt)
            ut = bt * (vt - Sk)
            S_new = at * S_f32 + torch.einsum("bhv,bhk->bhvk", ut, kt)
            o_t = torch.einsum("bhvk,bhk->bhv", S_new, qt)

            if self.has_stateflow_in and prev_layer_S_before is not None:
                gamma = (0.25 * torch.tanh(self.stateflow_gamma.float())).view(1, self.n_heads, 1)
                o_sf = torch.einsum("bhvk,bhk->bhv", prev_layer_S_before.float(), qt)
                o_t = o_t + gamma * o_sf

            o = o_t.unsqueeze(2)  # (B, H, 1, dv)
            chunk_records = None
        elif use_sequential:
            # Reference token-by-token sequential recurrence (for parity verification)
            S_cur = S_f32
            outs = []
            gamma = (
                (0.25 * torch.tanh(self.stateflow_gamma.float())).view(1, self.n_heads, 1)
                if (self.has_stateflow_in and prev_layer_chunks is not None)
                else None
            )
            # Reconstruct step-by-step S_prev_layer if passed in prev_layer_chunks as 'S_traj'
            S_prev_traj = prev_layer_chunks[0]["S_traj"] if (prev_layer_chunks is not None and "S_traj" in prev_layer_chunks[0]) else None
            S_traj = []
            for t in range(T):
                S_traj.append(S_cur)
                qt = q_hat[:, :, t, :]
                kt = k_tilde[:, :, t, :]
                vt = v_f32[:, :, t, :]
                at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
                bt = beta[:, :, t].unsqueeze(-1)
                Sk = torch.einsum("bhvk,bhk->bhv", S_cur, kt)
                ut = bt * (vt - Sk)
                S_cur = at * S_cur + torch.einsum("bhv,bhk->bhvk", ut, kt)
                ot = torch.einsum("bhvk,bhk->bhv", S_cur, qt)
                if gamma is not None and S_prev_traj is not None:
                    ot = ot + gamma * torch.einsum("bhvk,bhk->bhv", S_prev_traj[t], qt)
                outs.append(ot)
            o = torch.stack(outs, dim=2)
            S_new = S_cur
            chunk_records = [{"S_traj": S_traj}]
        else:
            o, S_new, chunk_records = self._chunkwise_wy_core(
                q_hat, k_tilde, v_f32, alpha, beta, S_f32, prev_layer_chunks=prev_layer_chunks
            )

        # Optional Tier-2/3 Hierarchical DeltaFlow Archive (Post-hoc Method 5 / E8)
        if (not self.use_co_archive) and df_archive_hook is not None and getattr(df_archive_hook, "supports_df_archive", False):
            o = df_archive_hook.hierarchical_df_step(
                layer_idx=layer_idx,
                q_hat=q_hat,
                k_tilde=k_tilde,
                v_f32=v_f32,
                beta=beta,
                o_df=o,
            )

        o_normed = self.o_norm(o)  # (B, H, T, d_v)

        # Co-Trained Learnable Archive Retrieval Gate (Stateless QAT training OR Strict-O(1)-GPU CPU-RAM inference!)
        new_arch_conv_buf = state.arch_conv_buf
        if self.use_co_archive:
            if self.co_archive_decoupled_qk and self.arch_qk_proj is not None:
                qk_raw = self.arch_qk_proj(x)  # (B, T, 2*q_dim)
                xc_a = qk_raw.transpose(1, 2)
                buf_a = (
                    state.arch_conv_buf.to(xc_a.dtype)
                    if state.arch_conv_buf is not None
                    else torch.zeros(B, 2 * self.q_dim, self.conv_kernel - 1, device=device, dtype=xc_a.dtype)
                )
                xcat_a = torch.cat([buf_a, xc_a], dim=2)
                new_arch_conv_buf = xcat_a[:, :, -(self.conv_kernel - 1):].contiguous()
                qka = F.silu(
                    F.conv1d(xcat_a, self.arch_conv_w.to(xc_a.dtype), self.arch_conv_b.to(xc_a.dtype), groups=2 * self.q_dim)
                ).transpose(1, 2)
                qa_s, ka_s = torch.split(qka, [self.q_dim, self.q_dim], dim=-1)
                q_arch_use = F.normalize(qa_s.view(B, T, self.n_heads, self.d_k).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
                k_arch_use = F.normalize(ka_s.view(B, T, self.n_heads, self.d_k).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
            else:
                q_arch_use = q_hat
                k_arch_use = k_tilde

            o_normed = self._apply_cotrained_archive_gate(
                x=x,
                q_hat=q_arch_use,
                k_tilde=k_arch_use,
                v_f32=v_f32,
                o_df_normed=o_normed,
                df_archive_hook=df_archive_hook,
                layer_idx=layer_idx,
            )

        o = o_normed.to(dtype)  # (B, H, T, d_v)
        o = o.transpose(1, 2).contiguous().view(B, T, self.v_dim)
        gate = F.silu(self.g_proj(x))
        out = self.o_proj(o * gate)

        new_state = DeltaFlowState(
            S=S_new.to(state.S.dtype),
            conv_buf=new_conv_buf.to(state.conv_buf.dtype),
            q_prev=new_q_prev.to(state.q_prev.dtype),
            arch_conv_buf=new_arch_conv_buf.to(state.S.dtype) if new_arch_conv_buf is not None else None,
        )
        return out, new_state, chunk_records


# ---------------------------------------------------------------------------
# Tier 2: SynapseCore (1-Step NS Elastic TTT)
# ---------------------------------------------------------------------------


def newton_schulz_1step(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1-Step Newton-Schulz on Frobenius-normalized gradient (Lean Theorem 3).
    G: (..., m, n).
    """
    G_f32 = G.float()
    frob = torch.linalg.matrix_norm(G_f32, ord="fro", keepdim=True)
    G_hat = G_f32 / (frob + eps)
    # NS_1(X) = 1.5 X - 0.5 X X^T X  (works for both square and rectangular matrices)
    if G_hat.shape[-2] <= G_hat.shape[-1]:
        return 1.5 * G_hat - 0.5 * torch.matmul(torch.matmul(G_hat, G_hat.transpose(-1, -2)), G_hat)
    else:
        return 1.5 * G_hat - 0.5 * torch.matmul(G_hat, torch.matmul(G_hat.transpose(-1, -2), G_hat))


class SynapseCoreMixer(nn.Module):
    """1-Step NS Elastic TTT with strictly causal intra-chunk dual readout + elastic anchor W_0."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.chunk_size = cfg.ttt_chunk_size

        self.q_dim = self.n_heads * self.d_k
        self.k_dim = self.n_heads * self.d_k
        self.v_dim = self.n_heads * self.d_v

        self.q_proj = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.k_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.v_dim, cfg.d_model, bias=False)

        # Learnable elastic anchor W_0: (H, d_v, d_k)
        self.W_0 = nn.Parameter(torch.empty(self.n_heads, self.d_v, self.d_k))
        nn.init.normal_(self.W_0, mean=0.0, std=1.0 / math.sqrt(self.d_k))

        # Per-head elastic pull alpha in (0, 1) and learning rate eta > 0
        self.alpha_logit = nn.Parameter(torch.full((self.n_heads,), 2.2))  # ~0.90
        self.eta_log = nn.Parameter(torch.full((self.n_heads,), math.log(0.15)))

        self.o_norm = RMSNorm(self.d_v)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> SynapseCoreState:
        W_init = self.W_0.unsqueeze(0).expand(batch_size, -1, -1, -1).clone().to(device=device, dtype=dtype)
        return SynapseCoreState(
            W=W_init,
            k_buf=torch.zeros(batch_size, self.n_heads, self.chunk_size, self.d_k, device=device, dtype=dtype),
            e_buf=torch.zeros(batch_size, self.n_heads, self.chunk_size, self.d_v, device=device, dtype=dtype),
            chunk_pos=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[SynapseCoreState] = None,
    ) -> Tuple[torch.Tensor, SynapseCoreState]:
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        if state is None:
            state = self.init_state(B, device, dtype)

        q = self.q_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)

        q_hat = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k_hat = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        v_f32 = v.float()

        alpha = torch.sigmoid(self.alpha_logit.float()).view(1, self.n_heads, 1, 1)
        eta = F.softplus(self.eta_log.float()).view(1, self.n_heads, 1, 1)
        W0 = self.W_0.float().unsqueeze(0)

        W = state.W.float()
        k_buf = state.k_buf.float().clone()
        e_buf = state.e_buf.float().clone()
        pos = state.chunk_pos
        C = self.chunk_size

        outs = []
        t_idx = 0
        while t_idx < T:
            space = C - pos
            take = min(space, T - t_idx)

            qc = q_hat[:, :, t_idx : t_idx + take, :]  # (B, H, take, dk)
            kc = k_hat[:, :, t_idx : t_idx + take, :]  # (B, H, take, dk)
            vc = v_f32[:, :, t_idx : t_idx + take, :]  # (B, H, take, dv)

            # Base readout W_{c-1} q_i and inner errors e_j = W_{c-1} k_j - v_j
            base_out = torch.matmul(qc, W.transpose(-1, -2))        # (B, H, take, dv)
            ec = torch.matmul(kc, W.transpose(-1, -2)) - vc         # (B, H, take, dv)

            # Strictly causal intra-chunk dual readout:
            # o_i = W_{c-1} q_i - eta * sum_{j < i} e_j (k_j^T q_i)
            dual_corr = torch.zeros_like(base_out)
            if pos > 0:
                # Contribution from earlier tokens already in buffer (indices 0..pos-1)
                k_prev = k_buf[:, :, :pos, :]
                e_prev = e_buf[:, :, :pos, :]
                gram_prev = torch.matmul(qc, k_prev.transpose(-1, -2))  # (B, H, take, pos)
                dual_corr = dual_corr + torch.matmul(gram_prev, e_prev)

            if take > 1:
                # Strictly lower contribution within current sub-chunk (j < i)
                gram_cur = torch.matmul(qc, kc.transpose(-1, -2))  # (B, H, take, take)
                strict_mask = torch.tril(
                    torch.ones(take, take, device=device, dtype=torch.bool), diagonal=-1
                )
                gram_cur = gram_cur * strict_mask
                dual_corr = dual_corr + torch.matmul(gram_cur, ec)

            o_sub = base_out - eta * dual_corr
            outs.append(o_sub)

            # Store into chunk buffer (avoid in-place mutation of tensors needed by autograd)
            if pos == 0 and take == C:
                k_chunk_full = kc
                e_chunk_full = ec
                pos = C
            else:
                k_buf = k_buf.clone()
                e_buf = e_buf.clone()
                k_buf[:, :, pos : pos + take, :] = kc
                e_buf[:, :, pos : pos + take, :] = ec
                pos += take
                k_chunk_full = k_buf
                e_chunk_full = e_buf

            # End of chunk -> 1-Step Newton-Schulz orthogonalized elastic update
            if pos == C:
                G_c = torch.matmul(e_chunk_full.transpose(-1, -2), k_chunk_full)  # (B, H, dv, dk)
                ns_g = newton_schulz_1step(G_c)
                W = alpha * W + (1.0 - alpha) * W0 - eta * ns_g
                k_buf = torch.zeros_like(k_buf)
                e_buf = torch.zeros_like(e_buf)
                pos = 0

            t_idx += take

        o = torch.cat(outs, dim=2)  # (B, H, T, dv)
        # Nonlinear SiLU / RMSNorm as specified in Section 2
        o = self.o_norm(o + F.silu(o)).to(dtype)
        o = o.transpose(1, 2).contiguous().view(B, T, self.v_dim)
        gate = F.silu(self.g_proj(x))
        out = self.o_proj(o * gate)

        new_state = SynapseCoreState(
            W=W.to(state.W.dtype),
            k_buf=k_buf.to(state.k_buf.dtype),
            e_buf=e_buf.to(state.e_buf.dtype),
            chunk_pos=pos,
        )
        return out, new_state


# ---------------------------------------------------------------------------
# Tier 3: AnchorVault (Gate-Modulated Zero-Decay Slot Memory)
# ---------------------------------------------------------------------------


class AnchorVaultMixer(nn.Module):
    """No-Unconditional-Decay Surprise-Gated Slot Memory (K_s, V_s, occ_s)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.n_slots = cfg.n_slots
        self.chunk_size = cfg.av_chunk_size
        self.tau = cfg.av_tau
        self.lambda_occ = cfg.av_lambda_occ

        self.q_dim = self.n_heads * self.d_k
        self.k_dim = self.n_heads * self.d_k
        self.v_dim = self.n_heads * self.d_v

        self.q_proj = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.k_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.v_dim, cfg.d_model, bias=False)

        # Small symmetry-breaking initial slot key prototypes (avoid uniform 1/N_s collapse)
        self.K_init = nn.Parameter(torch.empty(1, self.n_heads, self.n_slots, self.d_k))
        nn.init.normal_(self.K_init, mean=0.0, std=0.05)

        # Surprise gate parameters: g_t = sigmoid(w_s * ||v_t - v_hat_t||_2 + b_s)
        self.w_s = nn.Parameter(torch.full((self.n_heads,), 1.5))
        self.b_s = nn.Parameter(torch.full((self.n_heads,), -1.0))

        # Local value skip scalar (strictly causal, stabilizes step 0 when slots are empty)
        self.self_mix = nn.Parameter(torch.full((self.n_heads,), 0.25))

        self.o_norm = RMSNorm(self.d_v)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        n_slots_override: Optional[int] = None,
    ) -> AnchorVaultState:
        N_s = n_slots_override or self.n_slots
        if N_s == self.n_slots:
            K_s = self.K_init.expand(batch_size, -1, -1, -1).clone().to(device=device, dtype=dtype)
        else:
            gen = torch.Generator(device="cpu").manual_seed(1337)
            K_s = (
                torch.randn(1, self.n_heads, N_s, self.d_k, generator=gen, dtype=torch.float32) * 0.05
            ).expand(batch_size, -1, -1, -1).clone().to(device=device, dtype=dtype)
        return AnchorVaultState(
            K_s=K_s,
            V_s=torch.zeros(batch_size, self.n_heads, N_s, self.d_v, device=device, dtype=dtype),
            occ_s=torch.zeros(batch_size, self.n_heads, N_s, device=device, dtype=dtype),
            k_buf=torch.zeros(batch_size, self.n_heads, self.chunk_size, self.d_k, device=device, dtype=dtype),
            v_buf=torch.zeros(batch_size, self.n_heads, self.chunk_size, self.d_v, device=device, dtype=dtype),
            g_buf=torch.zeros(batch_size, self.n_heads, self.chunk_size, 1, device=device, dtype=dtype),
            chunk_pos=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[AnchorVaultState] = None,
        archive_hook: Optional[Any] = None,
        layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, AnchorVaultState]:
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        if state is None:
            state = self.init_state(B, device, dtype)

        q = self.q_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)

        q_f = q.float()
        k_f = k.float()
        v_f = v.float()

        K_s = state.K_s.float().clone()      # (B, H, N_s, d_k)
        V_s = state.V_s.float().clone()      # (B, H, N_s, d_v)
        occ_s = state.occ_s.float().clone()  # (B, H, N_s)
        k_buf = state.k_buf.float().clone()  # (B, H, C, d_k)
        v_buf = state.v_buf.float().clone()  # (B, H, C, d_v)
        g_buf = state.g_buf.float().clone()  # (B, H, C, 1)
        pos = state.chunk_pos
        C = self.chunk_size
        N_s = K_s.shape[2]

        scale = 1.0 / math.sqrt(self.d_k)
        w_s = F.softplus(self.w_s.float()).view(1, self.n_heads, 1, 1)
        b_s = self.b_s.float().view(1, self.n_heads, 1, 1)
        self_mix = self.self_mix.float().view(1, self.n_heads, 1, 1)

        outs = []
        t_idx = 0
        while t_idx < T:
            space = C - pos
            take = min(space, T - t_idx)

            qc = q_f[:, :, t_idx : t_idx + take, :]  # (B, H, take, d_k)
            kc = k_f[:, :, t_idx : t_idx + take, :]  # (B, H, take, d_k)
            vc = v_f[:, :, t_idx : t_idx + take, :]  # (B, H, take, d_v)

            # 1. Scores against Tier-1 GPU slots (K_s, V_s)
            occ_bias = torch.log(occ_s.clamp(min=1e-6, max=1.0)).unsqueeze(2)  # (B, H, 1, N_s)
            sc_slot = torch.matmul(qc, K_s.transpose(-1, -2)) * scale + occ_bias  # (B, H, take, N_s)

            score_parts = [sc_slot]
            val_parts = [V_s]

            # 2. Strictly causal intra-chunk tokens already buffered (0..pos-1)
            if pos > 0:
                k_prev = k_buf[:, :, :pos, :]
                v_prev = v_buf[:, :, :pos, :]
                sc_prev = torch.matmul(qc, k_prev.transpose(-1, -2)) * scale  # (B, H, take, pos)
                score_parts.append(sc_prev)
                val_parts.append(v_prev)

            # 3. Strictly causal intra-chunk tokens inside current sub-chunk (j < i)
            if take > 1:
                sc_cur = torch.matmul(qc, kc.transpose(-1, -2)) * scale  # (B, H, take, take)
                strict_mask = torch.tril(
                    torch.ones(take, take, device=device, dtype=torch.bool), diagonal=-1
                )
                sc_cur = sc_cur.masked_fill(~strict_mask, -1e9)
                score_parts.append(sc_cur)
                val_parts.append(vc)

            # 4. Joint readout (with optional Tier-2/3 Hierarchical Archive!)
            if archive_hook is not None and getattr(archive_hook, "supports_av_archive", False) and archive_hook.has_archived_slots(layer_idx):
                base_scores = torch.cat(score_parts, dim=-1)  # (B, H, take, N_base)
                base_V = torch.cat(val_parts, dim=2)          # (B, H, N_base, d_v)
                v_hat_list = []
                for step_j in range(take):
                    vh_j, _ = archive_hook.hierarchical_av_read(
                        layer_idx=layer_idx,
                        qt=qc[:, :, step_j, :],
                        K_s=K_s,
                        V_s=base_V,
                        occ_s=occ_s,
                        active_scores=base_scores[:, :, step_j, :],
                        scale=scale,
                    )
                    v_hat_list.append(vh_j)
                v_hat = torch.stack(v_hat_list, dim=2)
            else:
                all_scores = torch.cat(score_parts, dim=-1)
                attn = F.softmax(all_scores, dim=-1)  # (B, H, take, N_total)
                v_hat = torch.matmul(attn[..., :N_s], V_s)
                off = N_s
                if pos > 0:
                    v_hat = v_hat + torch.matmul(attn[..., off : off + pos], v_buf[:, :, :pos, :])
                    off += pos
                if take > 1:
                    v_hat = v_hat + torch.matmul(attn[..., off : off + take], vc)

            # Surprise gate: g_t = sigmoid(w_s * ||v_t - v_hat_t||_2 + b_s)
            err_norm = torch.linalg.vector_norm(vc - v_hat, dim=-1, keepdim=True)  # (B, H, take, 1)
            g_c = torch.sigmoid(w_s * err_norm + b_s)  # (B, H, take, 1)

            # Optional Tier-3 Archive write for high-surprise / saturated-slot tokens
            if archive_hook is not None and getattr(archive_hook, "supports_av_archive", False):
                occ_max_a = occ_s.amax(dim=-1, keepdim=True).clamp(min=1e-6)
                occ_bar_a = occ_s / occ_max_a
                kc_n_a = F.normalize(kc, p=2, dim=-1, eps=1e-6)
                Ks_n_a = F.normalize(K_s, p=2, dim=-1, eps=1e-6)
                p_c_a = F.softmax(
                    torch.matmul(kc_n_a, Ks_n_a.transpose(-1, -2)) / self.tau - self.lambda_occ * occ_bar_a.unsqueeze(2),
                    dim=-1,
                )
                for step_j in range(take):
                    archive_hook.maybe_archive_av_write(
                        layer_idx=layer_idx,
                        kt=kc[:, :, step_j, :],
                        vt=vc[:, :, step_j, :],
                        g_t=g_c[:, :, step_j, :],
                        p_t=p_c_a[:, :, step_j, :],
                        K_s=K_s,
                        V_s=V_s,
                        occ_s=occ_s,
                    )

            outs.append(v_hat + self_mix * vc)

            # Buffer tokens until chunk boundary (avoid in-place mutation for autograd)
            if pos == 0 and take == C:
                k_chunk_full = kc
                v_chunk_full = vc
                g_chunk_full = g_c
                pos = C
            else:
                k_buf = k_buf.clone()
                v_buf = v_buf.clone()
                g_buf = g_buf.clone()
                k_buf[:, :, pos : pos + take, :] = kc
                v_buf[:, :, pos : pos + take, :] = vc
                g_buf[:, :, pos : pos + take, :] = g_c
                pos += take
                k_chunk_full = k_buf
                v_chunk_full = v_buf
                g_chunk_full = g_buf

            # End-of-chunk zero-unconditional-decay slot update
            if pos == C:
                occ_max = occ_s.amax(dim=-1, keepdim=True).clamp(min=1e-6)
                occ_bar = occ_s / occ_max
                kb_n = F.normalize(k_chunk_full, p=2, dim=-1, eps=1e-6)
                Ks_n = F.normalize(K_s, p=2, dim=-1, eps=1e-6)
                route_logits = (
                    torch.matmul(kb_n, Ks_n.transpose(-1, -2)) / self.tau
                    - self.lambda_occ * occ_bar.unsqueeze(2)
                )
                p_chunk = F.softmax(route_logits, dim=-1)  # (B, H, C, N_s)
                wp = g_chunk_full * p_chunk                # (B, H, C, N_s)
                W_sum = wp.sum(dim=2)                      # (B, H, N_s)
                w_eff = (1.0 - torch.exp(-W_sum)).unsqueeze(-1)  # exact 0 when g==0!
                denom = W_sum.unsqueeze(-1) + 1e-6
                k_avg = torch.matmul(wp.transpose(-1, -2), k_chunk_full) / denom
                v_avg = torch.matmul(wp.transpose(-1, -2), v_chunk_full) / denom
                K_s = (1.0 - w_eff) * K_s + w_eff * k_avg
                V_s = (1.0 - w_eff) * V_s + w_eff * v_avg
                occ_s = occ_s + W_sum
                k_buf = torch.zeros_like(k_buf)
                v_buf = torch.zeros_like(v_buf)
                g_buf = torch.zeros_like(g_buf)
                pos = 0

            t_idx += take

        o = torch.cat(outs, dim=2)  # (B, H, T, d_v)
        o = self.o_norm(o).to(dtype)
        o = o.transpose(1, 2).contiguous().view(B, T, self.v_dim)
        gate = F.silu(self.g_proj(x))
        out = self.o_proj(o * gate)

        new_state = AnchorVaultState(
            K_s=K_s.to(state.K_s.dtype),
            V_s=V_s.to(state.V_s.dtype),
            occ_s=occ_s.to(state.occ_s.dtype),
            k_buf=k_buf.to(state.k_buf.dtype),
            v_buf=v_buf.to(state.v_buf.dtype),
            g_buf=g_buf.to(state.g_buf.dtype),
            chunk_pos=pos,
        )
        return out, new_state


# ---------------------------------------------------------------------------
# Full DeltaStream Model
# ---------------------------------------------------------------------------


class DeltaStreamBlock(nn.Module):
    """Sandwich RMSNorm + FP32 residual stream block wrapping DF / SC / AV mixer."""

    def __init__(self, cfg: ModelConfig, layer_type: str, has_stateflow_in: bool = False):
        super().__init__()
        self.layer_type = layer_type
        self.pre_mixer_norm = RMSNorm(cfg.d_model)
        if layer_type == "DF":
            self.mixer: nn.Module = DeltaFlowMixer(cfg, has_stateflow_in=has_stateflow_in)
        elif layer_type == "SC":
            self.mixer = SynapseCoreMixer(cfg)
        elif layer_type == "AV":
            self.mixer = AnchorVaultMixer(cfg)
        else:
            raise ValueError(f"Unknown DeltaStream layer_type: {layer_type}")
        self.post_mixer_norm = RMSNorm(cfg.d_model) if cfg.use_post_norm else nn.Identity()

        self.pre_ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        self.post_ffn_norm = RMSNorm(cfg.d_model) if cfg.use_post_norm else nn.Identity()

    def forward(
        self,
        x_f32: torch.Tensor,
        state: Optional[LayerState] = None,
        prev_layer_chunks: Optional[List[Dict[str, torch.Tensor]]] = None,
        prev_layer_S_before: Optional[torch.Tensor] = None,
        use_sequential: bool = False,
        archive_hook: Optional[Any] = None,
        layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, LayerState, Optional[List[Dict[str, torch.Tensor]]]]:
        w_dtype = self.ffn.w1.weight.dtype
        h = self.pre_mixer_norm(x_f32).to(w_dtype)

        chunk_records = None
        if self.layer_type == "DF":
            m_out, new_state, chunk_records = self.mixer(
                h,
                state=state,
                prev_layer_chunks=prev_layer_chunks,
                prev_layer_S_before=prev_layer_S_before,
                use_sequential=use_sequential,
                df_archive_hook=archive_hook,
                layer_idx=layer_idx,
            )
        elif self.layer_type == "SC":
            m_out, new_state = self.mixer(h, state=state)
        else:
            m_out, new_state = self.mixer(
                h, state=state, archive_hook=archive_hook, layer_idx=layer_idx
            )

        x_f32 = x_f32 + self.post_mixer_norm(m_out).float()

        h2 = self.pre_ffn_norm(x_f32).to(w_dtype)
        f_out = self.ffn(h2)
        x_f32 = x_f32 + self.post_ffn_norm(f_out).float()
        return x_f32, new_state, chunk_records


class DeltaStreamLM(nn.Module):
    """Full DeltaStream Three-Tier O(1)-State Language Model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.layer_types = list(cfg.layer_types)
        assert len(self.layer_types) == cfg.n_layers

        if cfg.d_emb is not None and cfg.d_emb != cfg.d_model:
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_emb)
            self.emb_up = nn.Linear(cfg.d_emb, cfg.d_model, bias=False)
            self.emb_down = nn.Linear(cfg.d_model, cfg.d_emb, bias=False)
            self.lm_head = nn.Linear(cfg.d_emb, cfg.vocab_size, bias=False)
            if cfg.tie_weights:
                self.lm_head.weight = self.tok_emb.weight
            self.factorized = True
        else:
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_weights:
                self.lm_head.weight = self.tok_emb.weight
            self.factorized = False

        blocks = []
        for idx, ltype in enumerate(self.layer_types):
            has_sf_in = (ltype == "DF") and (idx > 0) and (self.layer_types[idx - 1] == "DF")
            blocks.append(DeltaStreamBlock(cfg, ltype, has_stateflow_in=has_sf_in))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(cfg.d_model)
        self.apply(self._init_weights)
        # Re-apply special retention gate bias after generic linear init
        for blk in self.blocks:
            if blk.layer_type == "DF":
                nn.init.constant_(blk.mixer.alpha_proj.bias, 3.0)
                nn.init.constant_(blk.mixer.beta_proj.bias, 0.0)
                if blk.mixer.use_co_archive and blk.mixer.arch_gate_proj is not None:
                    # With sim_w=5.0 and bias=-3.0: sim=0.4 -> sig(-1.0)=0.27; sim=0.8 -> sig(+1.0)=0.73
                    nn.init.constant_(blk.mixer.arch_gate_proj.bias, -3.0)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        av_slots_override: Optional[int] = None,
    ) -> DeltaStreamState:
        if device is None:
            device = self.tok_emb.weight.device
        if dtype is None:
            dtype = self.tok_emb.weight.dtype
        layers: List[LayerState] = []
        for blk in self.blocks:
            if blk.layer_type == "AV" and av_slots_override is not None:
                layers.append(blk.mixer.init_state(batch_size, device, dtype, n_slots_override=av_slots_override))
            else:
                layers.append(blk.mixer.init_state(batch_size, device, dtype))
        return DeltaStreamState(layers=layers, layer_types=list(self.layer_types), step_count=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        state: Optional[DeltaStreamState] = None,
        return_state: bool = False,
        use_sequential: bool = False,
        state_manager: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Optional[DeltaStreamState]]:
        B, T = input_ids.shape
        device = input_ids.device
        w_dtype = self.tok_emb.weight.dtype
        if state is None:
            state = self.init_state(B, device, w_dtype)

        x = self.tok_emb(input_ids)
        if self.factorized:
            x = self.emb_up(x)
        x_f32 = x.float()

        new_layers: List[LayerState] = []
        prev_df_chunks: Optional[List[Dict[str, torch.Tensor]]] = None
        prev_df_S_before: Optional[torch.Tensor] = None

        for idx, blk in enumerate(self.blocks):
            layer_state_in = state.layers[idx]

            # State compression / archive reconstruction hook (before layer runs)
            if state_manager is not None:
                layer_state_in = state_manager.prepare_layer_state(
                    idx, blk.layer_type, layer_state_in, step_idx=state.step_count
                )

            # Capture pre-update S for strictly-causal StateFlow to next adjacent DF layer
            cur_S_before = layer_state_in.S if blk.layer_type == "DF" else None

            x_f32, layer_state_out, chunk_records = blk(
                x_f32,
                state=layer_state_in,
                prev_layer_chunks=prev_df_chunks if blk.layer_type == "DF" else None,
                prev_layer_S_before=prev_df_S_before if blk.layer_type == "DF" else None,
                use_sequential=use_sequential,
                archive_hook=state_manager if (
                    state_manager is not None
                    and (
                        getattr(state_manager, "supports_av_archive", False)
                        or getattr(state_manager, "supports_df_archive", False)
                        or getattr(state_manager, "supports_co_archive", False)
                    )
                ) else None,
                layer_idx=idx,
            )

            # State compression / archive store hook (after layer runs)
            if state_manager is not None:
                layer_state_out = state_manager.compress_layer_state(
                    idx,
                    blk.layer_type,
                    prev_state=layer_state_in,
                    new_state=layer_state_out,
                    step_idx=state.step_count + T,
                )

            if blk.layer_type == "DF":
                prev_df_chunks = chunk_records
                prev_df_S_before = cur_S_before
            else:
                prev_df_chunks = None
                prev_df_S_before = None

            new_layers.append(layer_state_out)

        h = self.final_norm(x_f32).to(w_dtype)
        if self.factorized:
            h = self.emb_down(h)
        logits = self.lm_head(h)

        if return_state:
            return logits, DeltaStreamState(
                layers=new_layers,
                layer_types=list(self.layer_types),
                step_count=state.step_count + T,
            )
        return logits, None
