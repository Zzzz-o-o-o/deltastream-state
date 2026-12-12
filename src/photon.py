"""Fujitsu PHOTON (arXiv:2512.20687): Parallel Hierarchical Operation for TOp-down Networks.

Implements the two-level (L=2) hierarchical autoregressive architecture from:
  Ichikawa et al. (Fujitsu Limited / RIKEN / Institute of Science Tokyo, Jan 2026),
  "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation".

Components (matching Section 2 & Appendix A, C.2 Table 10):
  - Bottom-Up Hierarchical Encoder:
      * Base token embedder E_enc : V -> R^{D_0} (default D_0 = D / C_1)
      * Level-1 Chunker C^(1) (concatenation of C_1 embeddings -> R^D) + causal Transformer F^(1)
      * Level-2 Chunker C^(2) (concatenation of C_2 states + Linear(C_2*D, D)) + causal Transformer F^(2)
  - Top-Down Hierarchical Decoder:
      * Learned starting latent X_hat^(2)_0 in R^D (strictly causal meta-context shift g-1)
      * Level-2 Converter U^(2) : R^D -> R^{R_2 x D} + chunk-local autoregressive latent Decoder G^(2)
      * Level-1 Converter U^(1) : R^D -> R^{R_1 x D} + token embedder E_dec : V -> R^D
        + chunk-local causal token Decoder G^(1) (bounded attention span R_1 + C_1) + LM Head
  - Training Objective (Section 2.2, Eq. 1):
      * L_PHOTON = L_token + alpha * L_rec, where L_rec = mean(1 - CosineSimilarity(X_hat^(1), X^(1)))
  - Two Streaming Inference Modes (Section 2.3 & Appendix A.2):
      * HierGen (Definition A.2): retains KV^(1) + KV^(2); re-encodes generated meta-contexts bottom-up
      * RecGen  (Definition A.3): discards KV^(1) (and optionally offloads bottom-up encoder weights);
        retains ONLY top-level KV^(2) and updates F^(2) directly via C^(2)(X_hat^(1)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    ModelConfig,
    RMSNorm,
    build_rope_cache,
    tensor_nbytes,
)
from .transformer import KVCacheLayer, TransformerBlock, TransformerKVCache


@dataclass
class PhotonConfig:
    """Configuration for L=2 PHOTON hierarchical autoregressive language model."""

    vocab_size: int = 256
    d_model: int = 256
    d_0: Optional[int] = None  # Defaults to d_model // c1 (Table 10: 1664 // 4 = 416)
    c1: int = 4
    c2: int = 4
    r1: int = 2  # Converter prefix length at l=1 (Table 10: 5,541,120 params => R_1 = 2)
    r2: int = 2  # Converter prefix length at l=2 (Table 10: 5,541,120 params => R_2 = 2)
    n_layers_enc1: int = 1
    n_layers_enc2: int = 1
    n_layers_dec2: int = 1
    n_layers_dec1: int = 1
    n_heads: int = 4
    n_kv_heads: Optional[int] = None
    d_ff: Optional[int] = None
    rope_base: float = 10000.0
    tie_dec_weights: bool = False
    use_post_norm: bool = False
    attn_qk_bias: bool = False
    rec_loss_alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.d_0 is None:
            assert self.d_model % self.c1 == 0, "d_model must be divisible by c1 when d_0 is None"
            self.d_0 = self.d_model // self.c1
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.d_ff is None:
            self.d_ff = int(math.ceil((8.0 / 3.0) * self.d_model / 64.0) * 64)

    @property
    def meta_chunk_size(self) -> int:
        return self.c1 * self.c2


class PhotonCausalStack(nn.Module):
    """LLaMA-style causal Transformer stack with per-stack final RMSNorm (matching Table 10)."""

    def __init__(self, cfg: PhotonConfig, n_layers: int):
        super().__init__()
        self.n_layers = n_layers
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.rope_base = cfg.rope_base

        blk_cfg = ModelConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            d_ff=cfg.d_ff,
            rope_base=cfg.rope_base,
            use_post_norm=cfg.use_post_norm,
            attn_qk_bias=cfg.attn_qk_bias,
        )
        self.blocks = nn.ModuleList([TransformerBlock(blk_cfg) for _ in range(n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        self._rope_cos: Optional[torch.Tensor] = None
        self._rope_sin: Optional[torch.Tensor] = None
        self._rope_len: int = 0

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
            alloc = max(needed, 512)
            self._rope_cos, self._rope_sin = build_rope_cache(
                alloc, self.head_dim, base=self.rope_base, device=device, dtype=dtype
            )
            self._rope_len = alloc
        return self._rope_cos[start:needed], self._rope_sin[start:needed]

    def init_cache(self) -> TransformerKVCache:
        return TransformerKVCache(layers=[None] * self.n_layers, seq_len=0)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[TransformerKVCache] = None,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[TransformerKVCache]]:
        _, T, _ = x.shape
        start_pos = 0 if cache is None else cache.seq_len
        w_dtype = self.blocks[0].attn.q_proj.weight.dtype if self.n_layers > 0 else x.dtype
        cos, sin = self._get_rope(start_pos, T, x.device, w_dtype)

        x_f32 = x.float()
        new_layers: List[Optional[KVCacheLayer]] = []
        for idx, blk in enumerate(self.blocks):
            layer_cache = None if cache is None else cache.layers[idx]
            x_f32, new_layer_cache = blk(x_f32, cos, sin, kv_cache=layer_cache)
            if return_cache:
                new_layers.append(new_layer_cache)

        out = self.final_norm(x_f32).to(w_dtype)
        if return_cache:
            return out, TransformerKVCache(layers=new_layers, seq_len=start_pos + T)
        return out, None


@dataclass
class PhotonHierCache:
    """Persistent global cache for Hierarchical Generation (HierGen, Definition A.2)."""

    kv_enc1: TransformerKVCache
    kv_enc2: TransformerKVCache
    last_x2: torch.Tensor  # (B, D)
    meta_steps: int = 0
    local_window_peak_bytes: int = 0

    def global_kv_nbytes(self) -> int:
        return self.kv_enc1.nbytes() + self.kv_enc2.nbytes()

    def nbytes(self) -> int:
        return self.global_kv_nbytes() + tensor_nbytes(self.last_x2) + self.local_window_peak_bytes


@dataclass
class PhotonRecCache:
    """Persistent global cache for Recursive Generation (RecGen, Definition A.3).

    Retains ONLY top-level KV^(2) and current top-level latent X^(2)_g; KV^(1) is discarded.
    """

    kv_enc2: TransformerKVCache
    last_x2: torch.Tensor  # (B, D)
    meta_steps: int = 0
    local_window_peak_bytes: int = 0

    def global_kv_nbytes(self) -> int:
        return self.kv_enc2.nbytes()

    def nbytes(self) -> int:
        return self.global_kv_nbytes() + tensor_nbytes(self.last_x2) + self.local_window_peak_bytes


class PhotonLM(nn.Module):
    """Fujitsu PHOTON Hierarchical Autoregressive Language Model (L=2)."""

    def __init__(self, cfg: PhotonConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        D0 = cfg.d_0 or (D // cfg.c1)

        # --- Bottom-Up Hierarchical Encoder ---
        self.enc_tok_emb = nn.Embedding(cfg.vocab_size, D0)
        if cfg.c1 * D0 == D:
            self.chunker1_proj: Optional[nn.Linear] = None
        else:
            self.chunker1_proj = nn.Linear(cfg.c1 * D0, D, bias=True)
        self.enc1 = PhotonCausalStack(cfg, cfg.n_layers_enc1)

        self.chunker2_norm = RMSNorm(cfg.c2 * D)
        self.chunker2_proj = nn.Linear(cfg.c2 * D, D, bias=True)
        self.enc2 = PhotonCausalStack(cfg, cfg.n_layers_enc2)

        # --- Top-Down Hierarchical Decoder ---
        self.start_latent_l2 = nn.Parameter(torch.zeros(1, 1, D))
        self.converter2 = nn.Linear(D, cfg.r2 * D, bias=True)
        self.dec2 = PhotonCausalStack(cfg, cfg.n_layers_dec2)

        self.converter1 = nn.Linear(D, cfg.r1 * D, bias=True)
        self.dec_tok_emb = nn.Embedding(cfg.vocab_size, D)
        self.dec1 = PhotonCausalStack(cfg, cfg.n_layers_dec1)
        self.lm_head = nn.Linear(D, cfg.vocab_size, bias=False)
        if cfg.tie_dec_weights:
            self.lm_head.weight = self.dec_tok_emb.weight

        self.last_aux: Dict[str, float] = {}
        self.apply(self._init_weights)
        nn.init.normal_(self.start_latent_l2, mean=0.0, std=0.02)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _chunk1(self, x0: torch.Tensor) -> torch.Tensor:
        """Group (B, M_1 * C_1, D_0) -> (B, M_1, D)."""
        B, T_enc, D0 = x0.shape
        c1 = self.cfg.c1
        a1 = x0.reshape(B, T_enc // c1, c1 * D0)
        if self.chunker1_proj is not None:
            a1 = self.chunker1_proj(a1)
        return a1

    def _chunk2(self, x1: torch.Tensor) -> torch.Tensor:
        """Group (B, M_2 * C_2, D) -> (B, M_2, D) with pre-RMSNorm matching Table 10-12."""
        B, M1, D = x1.shape
        c2 = self.cfg.c2
        w_dtype = self.chunker2_proj.weight.dtype
        cat = self.chunker2_norm(x1.reshape(B, M1 // c2, c2 * D)).to(w_dtype)
        return self.chunker2_proj(cat)

    def _decode_level2(self, x2_cond: torch.Tensor, max_steps: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """Run top-down Decoder l=2 autoregressively over C_2 chunk latents per meta-context.

        Args:
            x2_cond: (N_meta, D) conditioning top-level latents X^(2)_{g-1}
            max_steps: optional <= C_2 steps needed
        Returns:
            x1_hat: (N_meta, steps, D)
            local_kv_bytes: peak bytes of bounded local KV cache in Dec2
        """
        N_meta, D = x2_cond.shape
        steps = self.cfg.c2 if max_steps is None else min(max_steps, self.cfg.c2)
        w_dtype = self.converter2.weight.dtype
        u2 = self.converter2(x2_cond.to(w_dtype)).reshape(N_meta, self.cfg.r2, D)

        h, dec2_kv = self.dec2(u2, cache=None, return_cache=(steps > 1))
        cur = h[:, -1, :]
        outputs = [cur]
        peak_kv = 0 if dec2_kv is None else dec2_kv.nbytes()

        for _ in range(1, steps):
            h, dec2_kv = self.dec2(cur.unsqueeze(1), cache=dec2_kv, return_cache=True)
            cur = h[:, 0, :]
            outputs.append(cur)
            if dec2_kv is not None:
                peak_kv = max(peak_kv, dec2_kv.nbytes())

        return torch.stack(outputs, dim=1), peak_kv

    def forward(
        self,
        input_ids: torch.Tensor,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Parallel strictly-causal teacher-forced forward pass for arbitrary sequence length T >= 1.

        Output logits[:, i, :] predicts target y[:, i] (= token at index i+1) using ONLY input_ids[:, :i+1].
        """
        B, T = input_ids.shape
        c1, c2 = self.cfg.c1, self.cfg.c2
        b_meta = c1 * c2
        D = self.cfg.d_model
        w_dtype = self.dec_tok_emb.weight.dtype

        # 1. Bottom-Up Hierarchical Encoder on all complete meta-contexts (0 .. G_enc * B_meta - 1)
        g_enc = T // b_meta
        if g_enc > 0:
            x_enc_ids = input_ids[:, : g_enc * b_meta]
            x0 = self.enc_tok_emb(x_enc_ids)
            a1 = self._chunk1(x0)  # (B, g_enc * c2, D)
            x1, _ = self.enc1(a1, return_cache=False)  # (B, g_enc * c2, D)
            a2 = self._chunk2(x1)  # (B, g_enc, D)
            x2, _ = self.enc2(a2, return_cache=False)  # (B, g_enc, D)
        else:
            x1 = None
            x2 = None

        # 2. Top-Down Decoder l=2 conditioned on shifted [X_hat^(2)_0, X^(2)_1, ..., X^(2)_{g_enc}]
        start_l2 = self.start_latent_l2.to(w_dtype).expand(B, 1, D)
        if x2 is not None:
            x2_cond = torch.cat([start_l2, x2], dim=1)  # (B, g_enc + 1, D)
        else:
            x2_cond = start_l2  # (B, 1, D)

        g_dec = x2_cond.shape[1]
        x1_hat_flat, _ = self._decode_level2(x2_cond.reshape(B * g_dec, D))  # (B * g_dec, c2, D)
        x1_hat = x1_hat_flat.reshape(B, g_dec * c2, D)

        # Auxiliary Recursive Consistency Loss (Eq. 1): 1 - CosineSim(X_hat^(1), stop_grad(X^(1)))
        # Stop-gradient on bottom-up encoder target X^(1) prevents trivial constant-vector collapse!
        if x1 is not None:
            m1_enc = g_enc * c2
            cos_sim = F.cosine_similarity(
                x1_hat[:, :m1_enc, :].float(),
                x1.detach().float(),
                dim=-1,
                eps=1e-8,
            )
            rec_loss = (1.0 - cos_sim).mean()
            mean_cos = float(cos_sim.detach().mean().item())
        else:
            rec_loss = x1_hat.sum() * 0.0
            mean_cos = 1.0

        self.last_aux = {
            "rec_loss": float(rec_loss.detach().item()),
            "bottleneck_cosine_sim": mean_cos,
        }

        # 3. Top-Down Decoder l=1 (chunk-parallel bounded causal window R_1 + C_1 - 1)
        # Target next-token positions are k = 1 .. T; chunk index c = k // c1 ranges 0 .. T // c1.
        n_chunks = (T // c1) + 1
        x1_hat_needed = x1_hat[:, :n_chunks, :]  # (B, n_chunks, D)
        u1 = self.converter1(x1_hat_needed.to(w_dtype)).reshape(B * n_chunks, self.cfg.r1, D)

        if c1 > 1:
            need_tok_len = n_chunks * c1
            if need_tok_len > T:
                pad_ids = torch.zeros((B, need_tok_len - T), dtype=input_ids.dtype, device=input_ids.device)
                padded_ids = torch.cat([input_ids, pad_ids], dim=1)
            else:
                padded_ids = input_ids[:, :need_tok_len]
            chunk_ids = padded_ids.reshape(B * n_chunks, c1)[:, : c1 - 1]  # (B * n_chunks, c1 - 1)
            tok_embs = self.dec_tok_emb(chunk_ids)
            dec1_in = torch.cat([u1, tok_embs], dim=1)  # (B * n_chunks, r1 + c1 - 1, D)
        else:
            dec1_in = u1

        dec1_out, _ = self.dec1(dec1_in, return_cache=False)
        pred_h = dec1_out[:, self.cfg.r1 - 1 : self.cfg.r1 + c1 - 1, :].reshape(B, n_chunks * c1, D)
        # k = 0 predicts x[:, 0]; k = 1 .. T predict y[:, 0 .. T-1]!
        logits = self.lm_head(pred_h[:, 1 : T + 1, :])

        if return_aux:
            return logits, {"rec_loss": rec_loss, "bottleneck_cosine_sim": torch.tensor(mean_cos, device=logits.device)}
        return logits, None

    # -----------------------------------------------------------------------
    # Streaming Prefill & Incremental Generation: HierGen vs RecGen
    # -----------------------------------------------------------------------

    def prefill_hiergen(self, prompt_ids: torch.Tensor) -> PhotonHierCache:
        """One-time hierarchical prefill initializing KV^(1) and KV^(2) for HierGen."""
        B, T = prompt_ids.shape
        b_meta = self.cfg.meta_chunk_size
        assert T % b_meta == 0 and T > 0, f"Prompt length {T} must be a positive multiple of C1*C2={b_meta}"
        w_dtype = self.dec_tok_emb.weight.dtype

        x0 = self.enc_tok_emb(prompt_ids)
        a1 = self._chunk1(x0)
        x1, kv_enc1 = self.enc1(a1, cache=None, return_cache=True)
        a2 = self._chunk2(x1)
        x2, kv_enc2 = self.enc2(a2, cache=None, return_cache=True)
        assert kv_enc1 is not None and kv_enc2 is not None
        return PhotonHierCache(
            kv_enc1=kv_enc1,
            kv_enc2=kv_enc2,
            last_x2=x2[:, -1, :].to(w_dtype),
            meta_steps=T // b_meta,
        )

    def prefill_recgen(self, prompt_ids: torch.Tensor) -> PhotonRecCache:
        """One-time hierarchical prefill retaining ONLY top-level KV^(2) for RecGen."""
        B, T = prompt_ids.shape
        b_meta = self.cfg.meta_chunk_size
        assert T % b_meta == 0 and T > 0, f"Prompt length {T} must be a positive multiple of C1*C2={b_meta}"
        w_dtype = self.dec_tok_emb.weight.dtype

        x0 = self.enc_tok_emb(prompt_ids)
        a1 = self._chunk1(x0)
        x1, _ = self.enc1(a1, cache=None, return_cache=False)  # KV^(1) immediately discarded!
        a2 = self._chunk2(x1)
        x2, kv_enc2 = self.enc2(a2, cache=None, return_cache=True)
        assert kv_enc2 is not None
        return PhotonRecCache(
            kv_enc2=kv_enc2,
            last_x2=x2[:, -1, :].to(w_dtype),
            meta_steps=T // b_meta,
        )

    def _decode_meta_topdown(
        self,
        last_x2: torch.Tensor,
        teacher_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Shared top-down step conditioned on X^(2)_g producing C_1*C_2 tokens & X_hat^(1)_{I_{g+1}}.

        All C_2 chunks within the meta-context are decoded IN PARALLEL across batch dim B * C_2!
        If teacher_tokens of shape (B, C_1 * C_2) is supplied, performs step-by-step incremental
        decoding using teacher_tokens (for exact streaming parity & BPC evaluation); otherwise
        autoregressively samples greedy argmax tokens.
        """
        B, D = last_x2.shape
        c1, c2 = self.cfg.c1, self.cfg.c2
        w_dtype = self.dec_tok_emb.weight.dtype

        # 1. Decoder l=2: (B, D) -> (B, C_2, D)
        x1_hat_block, kv2_local_bytes = self._decode_level2(last_x2)

        # 2. Decoder l=1: all C_2 chunks in parallel (batch = B * C_2)
        u1 = self.converter1(x1_hat_block.to(w_dtype).reshape(B * c2, D)).reshape(B * c2, self.cfg.r1, D)
        h, dec1_kv = self.dec1(u1, cache=None, return_cache=(c1 > 1))
        kv1_local_bytes = 0 if dec1_kv is None else dec1_kv.nbytes()

        logit_0 = self.lm_head(h[:, -1, :])  # (B * c2, V)
        if teacher_tokens is not None:
            t_chunks = teacher_tokens.reshape(B * c2, c1)
            tok_0 = t_chunks[:, 0]
        else:
            tok_0 = logit_0.argmax(dim=-1)

        step_logits = [logit_0]
        step_tokens = [tok_0]
        cur_tok = tok_0

        for j1 in range(1, c1):
            emb = self.dec_tok_emb(cur_tok).unsqueeze(1)  # (B * c2, 1, D)
            h, dec1_kv = self.dec1(emb, cache=dec1_kv, return_cache=(j1 < c1 - 1))
            if dec1_kv is not None:
                kv1_local_bytes = max(kv1_local_bytes, dec1_kv.nbytes())
            logit_j = self.lm_head(h[:, 0, :])
            if teacher_tokens is not None:
                cur_tok = t_chunks[:, j1]
            else:
                cur_tok = logit_j.argmax(dim=-1)
            step_logits.append(logit_j)
            step_tokens.append(cur_tok)

        meta_logits = torch.stack(step_logits, dim=1).reshape(B, c2 * c1, self.cfg.vocab_size)
        meta_tokens = torch.stack(step_tokens, dim=1).reshape(B, c2 * c1)
        return meta_tokens, meta_logits, x1_hat_block, (kv2_local_bytes + kv1_local_bytes)

    def step_meta_hiergen(
        self,
        cache: PhotonHierCache,
        teacher_tokens: Optional[torch.Tensor] = None,
        advance_global: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, PhotonHierCache]:
        """Generate one meta-context (C_1 * C_2 tokens) and re-encode bottom-up (HierGen)."""
        meta_tokens, meta_logits, _, local_bytes = self._decode_meta_topdown(
            cache.last_x2, teacher_tokens=teacher_tokens
        )
        cache.local_window_peak_bytes = max(cache.local_window_peak_bytes, local_bytes)

        if advance_global:
            x0_new = self.enc_tok_emb(meta_tokens)
            a1_new = self._chunk1(x0_new)  # (B, C_2, D)
            x1_new, kv_enc1 = self.enc1(a1_new, cache=cache.kv_enc1, return_cache=True)
            a2_new = self._chunk2(x1_new)  # (B, 1, D)
            x2_new, kv_enc2 = self.enc2(a2_new, cache=cache.kv_enc2, return_cache=True)
            assert kv_enc1 is not None and kv_enc2 is not None
            cache = PhotonHierCache(
                kv_enc1=kv_enc1,
                kv_enc2=kv_enc2,
                last_x2=x2_new[:, -1, :],
                meta_steps=cache.meta_steps + 1,
                local_window_peak_bytes=cache.local_window_peak_bytes,
            )
        return meta_tokens, meta_logits, cache

    def step_meta_recgen(
        self,
        cache: PhotonRecCache,
        teacher_tokens: Optional[torch.Tensor] = None,
        advance_global: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, PhotonRecCache]:
        """Generate one meta-context (C_1 * C_2 tokens) and update ONLY KV^(2) recursively (RecGen)."""
        meta_tokens, meta_logits, x1_hat_block, local_bytes = self._decode_meta_topdown(
            cache.last_x2, teacher_tokens=teacher_tokens
        )
        cache.local_window_peak_bytes = max(cache.local_window_peak_bytes, local_bytes)

        if advance_global:
            a2_hat = self._chunk2(x1_hat_block)  # (B, 1, D) directly from decoder reconstruction!
            x2_new, kv_enc2 = self.enc2(a2_hat, cache=cache.kv_enc2, return_cache=True)
            assert kv_enc2 is not None
            cache = PhotonRecCache(
                kv_enc2=kv_enc2,
                last_x2=x2_new[:, -1, :],
                meta_steps=cache.meta_steps + 1,
                local_window_peak_bytes=cache.local_window_peak_bytes,
            )
        return meta_tokens, meta_logits, cache

    def generate_hiergen(self, prompt_ids: torch.Tensor, gen_len: int) -> Tuple[torch.Tensor, PhotonHierCache]:
        """Prefill prompt_ids and generate gen_len tokens using HierGen."""
        b_meta = self.cfg.meta_chunk_size
        n_steps = math.ceil(gen_len / b_meta)
        cache = self.prefill_hiergen(prompt_ids)
        chunks = []
        for s in range(n_steps):
            toks, _, cache = self.step_meta_hiergen(cache, advance_global=(s < n_steps - 1))
            chunks.append(toks)
        out = torch.cat(chunks, dim=1)[:, :gen_len]
        return out, cache

    def generate_recgen(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        offload_enc1_to_cpu: bool = False,
    ) -> Tuple[torch.Tensor, PhotonRecCache]:
        """Prefill prompt_ids and generate gen_len tokens using RecGen (retaining only KV^(2))."""
        b_meta = self.cfg.meta_chunk_size
        n_steps = math.ceil(gen_len / b_meta)
        orig_device = prompt_ids.device
        cache = self.prefill_recgen(prompt_ids)

        if offload_enc1_to_cpu and orig_device.type == "cuda":
            self.enc_tok_emb.to("cpu")
            if self.chunker1_proj is not None:
                self.chunker1_proj.to("cpu")
            self.enc1.to("cpu")
            torch.cuda.empty_cache()

        try:
            chunks = []
            for s in range(n_steps):
                toks, _, cache = self.step_meta_recgen(cache, advance_global=(s < n_steps - 1))
                chunks.append(toks)
            out = torch.cat(chunks, dim=1)[:, :gen_len]
        finally:
            if offload_enc1_to_cpu and orig_device.type == "cuda":
                self.enc_tok_emb.to(orig_device)
                if self.chunker1_proj is not None:
                    self.chunker1_proj.to(orig_device)
                self.enc1.to(orig_device)

        return out, cache

    def active_recgen_decode_weight_bytes(self) -> int:
        """Bytes of modules needed on GPU during RecGen decode (excluding enc_tok_emb, chunker1, enc1)."""
        rec_modules: List[nn.Module] = [
            self.chunker2_norm,
            self.chunker2_proj,
            self.enc2,
            self.converter2,
            self.dec2,
            self.converter1,
            self.dec_tok_emb,
            self.dec1,
        ]
        if not self.cfg.tie_dec_weights:
            rec_modules.append(self.lm_head)
        total = tensor_nbytes(self.start_latent_l2)
        seen = set()
        for m in rec_modules:
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += tensor_nbytes(p)
            for b in m.buffers():
                if id(b) not in seen:
                    seen.add(id(b))
                    total += tensor_nbytes(b)
        return total
