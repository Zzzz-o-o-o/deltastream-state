"""Matched RoPE Transformer baseline (MHA / GQA) with explicit KV-cache for controlled experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    ModelConfig,
    RMSNorm,
    SwiGLU,
    apply_rope,
    build_rope_cache,
    tensor_nbytes,
)


@dataclass
class KVCacheLayer:
    k: torch.Tensor  # (B, H_kv, T_cur, D_h)
    v: torch.Tensor  # (B, H_kv, T_cur, D_h)

    def nbytes(self) -> int:
        return tensor_nbytes(self.k) + tensor_nbytes(self.v)


@dataclass
class TransformerKVCache:
    layers: List[Optional[KVCacheLayer]]
    seq_len: int = 0

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers if layer is not None)


class RoPEAttention(nn.Module):
    """Multi-Head / Grouped-Query Self-Attention with RoPE and explicit KV-cache."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads or cfg.n_heads
        assert self.n_heads % self.n_kv_heads == 0
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=cfg.attn_qk_bias)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.attn_qk_bias)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCacheLayer] = None,
    ) -> Tuple[torch.Tensor, KVCacheLayer]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache.k, k], dim=2)
            v = torch.cat([kv_cache.v, v], dim=2)
        new_cache = KVCacheLayer(k=k, v=v)

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = (kv_cache is None) and (T > 1)
        if kv_cache is not None and T > 1:
            # Prefill continuation with explicit causal mask
            T_total = k_attn.shape[2]
            T_past = T_total - T
            mask = torch.ones((T, T_total), device=x.device, dtype=torch.bool)
            mask = torch.tril(mask, diagonal=T_past)
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.o_proj(out), new_cache


class TransformerBlock(nn.Module):
    """Sandwich RMSNorm + FP32 residual stream Transformer block matching DeltaStream."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.pre_mixer_norm = RMSNorm(cfg.d_model)
        self.attn = RoPEAttention(cfg)
        self.post_mixer_norm = RMSNorm(cfg.d_model) if cfg.use_post_norm else nn.Identity()

        self.pre_ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        self.post_ffn_norm = RMSNorm(cfg.d_model) if cfg.use_post_norm else nn.Identity()

    def forward(
        self,
        x_f32: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCacheLayer] = None,
    ) -> Tuple[torch.Tensor, KVCacheLayer]:
        h = self.pre_mixer_norm(x_f32).to(self.attn.q_proj.weight.dtype)
        m_out, new_cache = self.attn(h, cos, sin, kv_cache=kv_cache)
        x_f32 = x_f32 + self.post_mixer_norm(m_out).float()

        h2 = self.pre_ffn_norm(x_f32).to(self.ffn.w1.weight.dtype)
        f_out = self.ffn(h2)
        x_f32 = x_f32 + self.post_ffn_norm(f_out).float()
        return x_f32, new_cache


class RoPETransformerLM(nn.Module):
    """Matched RoPE Transformer Language Model with Sandwich RMSNorm and FP32 residual stream."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads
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

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        self._rope_cos: Optional[torch.Tensor] = None
        self._rope_sin: Optional[torch.Tensor] = None
        self._rope_len: int = 0
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _get_rope(
        self, start: int, length: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = start + length
        if (
            self._rope_cos is None
            or self._rope_len < needed
            or self._rope_cos.device != device
            or self._rope_cos.dtype != dtype
        ):
            alloc = max(needed, 2048)
            self._rope_cos, self._rope_sin = build_rope_cache(
                alloc, self.head_dim, base=self.cfg.rope_base, device=device, dtype=dtype
            )
            self._rope_len = alloc
        return self._rope_cos[start:needed], self._rope_sin[start:needed]

    def init_cache(self) -> TransformerKVCache:
        return TransformerKVCache(layers=[None] * self.cfg.n_layers, seq_len=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Optional[TransformerKVCache] = None,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[TransformerKVCache]]:
        B, T = input_ids.shape
        start_pos = 0 if cache is None else cache.seq_len
        w_dtype = self.tok_emb.weight.dtype
        cos, sin = self._get_rope(start_pos, T, input_ids.device, w_dtype)

        x = self.tok_emb(input_ids)
        if self.factorized:
            x = self.emb_up(x)
        x_f32 = x.float()

        new_layers: List[Optional[KVCacheLayer]] = []
        for idx, blk in enumerate(self.blocks):
            layer_cache = None if cache is None else cache.layers[idx]
            x_f32, new_layer_cache = blk(x_f32, cos, sin, kv_cache=layer_cache)
            if return_cache:
                new_layers.append(new_layer_cache)

        h = self.final_norm(x_f32).to(w_dtype)
        if self.factorized:
            h = self.emb_down(h)
        logits = self.lm_head(h)

        if return_cache:
            return logits, TransformerKVCache(layers=new_layers, seq_len=start_pos + T)
        return logits, None
