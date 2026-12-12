"""Delta-State Compression & Hierarchical Context-Retention Methods (B0, E1-E8).

Implements all 5 state compression & hierarchical context-retention families (B0, E1-E8):
  - B0: Original uncompressed DeltaStream
  - E1: Temporal Delta Compression (Lossless / FP16 / INT8 / INT4 / Sparse / BlockMixed)
  - E2: Basis Projection / Spectral Compression (DCT / FFT / Hadamard / PCA / RandomProj)
  - E3: Predictive Delta Coding (1st-order / 2nd-order / EMA + Error Feedback)
  - E4: Low-Rank Delta + Sparse Residual (Truncated SVD / Randomized SVD + Top-K Sparse)
  - E5: Hierarchical State + Residual Archive (Tier 1 GPU / Tier 2 Compressed / Tier 3 CPU RAM)
  - E6: E1 + E2 (Temporal Delta in Basis/Spectral Domain)
  - E7: E3 + E4 (Predictive Delta + Low-Rank & Sparse Residual + Error Feedback)
  - E8: E3 + E4 + E5 (Full Combined: Predictive Low-Rank+Sparse + Hierarchical RAM Archive)

Strictly separates persistent GPU VRAM, temporary reconstruction workspace VRAM,
System RAM archive usage, PCIe transfer bytes, compression latency, and reconstruction latency.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .common import cuda_sync, tensor_nbytes
from .deltastream import (
    AnchorVaultState,
    DeltaFlowState,
    LayerState,
    SynapseCoreState,
)


# ---------------------------------------------------------------------------
# Quantization & Packing Primitives (True Memory Footprint)
# ---------------------------------------------------------------------------


@dataclass
class QuantizedTensor:
    """Compact quantized tensor storing actual packed bytes in GPU/CPU memory."""

    mode: str  # 'fp32', 'bf16', 'fp16', 'int8', 'int4', 'block_mixed', 'sparse'
    shape: Tuple[int, ...]
    orig_dtype: torch.dtype
    data: torch.Tensor
    scales: Optional[torch.Tensor] = None
    extra: Optional[Dict[str, torch.Tensor]] = None
    group_size: int = 32

    def nbytes(self) -> int:
        total = tensor_nbytes(self.data) + tensor_nbytes(self.scales)
        if self.extra:
            for v in self.extra.values():
                if isinstance(v, torch.Tensor):
                    total += tensor_nbytes(v)
        return total


def quantize_tensor(
    x: torch.Tensor,
    mode: str = "int8",
    group_size: int = 32,
    sparse_ratio: float = 0.2,
) -> QuantizedTensor:
    """Quantize tensor `x` into true compact storage."""
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype

    if mode == "fp32":
        return QuantizedTensor("fp32", orig_shape, orig_dtype, x.float().contiguous())
    if mode == "bf16":
        return QuantizedTensor("bf16", orig_shape, orig_dtype, x.bfloat16().contiguous())
    if mode == "fp16":
        return QuantizedTensor("fp16", orig_shape, orig_dtype, x.half().contiguous())

    flat = x.float().reshape(-1)
    n = flat.numel()

    if mode == "int8":
        pad = (group_size - (n % group_size)) % group_size
        if pad > 0:
            flat_p = F.pad(flat, (0, pad))
        else:
            flat_p = flat
        blocks = flat_p.view(-1, group_size)
        amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scales = (amax / 127.0).half()
        q = torch.round(blocks / scales.float()).clamp(-127, 127).to(torch.int8)
        return QuantizedTensor("int8", orig_shape, orig_dtype, q, scales.squeeze(-1), group_size=group_size)

    if mode == "int4":
        # True 4-bit packing: 2 signed nibbles (offset +8 -> [1..15]) per uint8 byte
        gs = group_size if group_size % 2 == 0 else group_size + 1
        pad = (gs - (n % gs)) % gs
        flat_p = F.pad(flat, (0, pad)) if pad > 0 else flat
        blocks = flat_p.view(-1, gs)
        amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scales = (amax / 7.0).half()
        q = torch.round(blocks / scales.float()).clamp(-7, 7).to(torch.int16) + 8  # [1..15]
        q_u8 = q.to(torch.uint8)
        packed = (q_u8[:, 0::2] << 4) | (q_u8[:, 1::2] & 0x0F)
        return QuantizedTensor("int4", orig_shape, orig_dtype, packed.contiguous(), scales.squeeze(-1), group_size=gs)

    if mode == "block_mixed":
        # Adaptive block mixed precision: top 25% highest-energy blocks -> INT8, rest -> INT4
        gs = group_size if group_size % 2 == 0 else group_size + 1
        pad = (gs - (n % gs)) % gs
        flat_p = F.pad(flat, (0, pad)) if pad > 0 else flat
        blocks = flat_p.view(-1, gs)
        n_blocks = blocks.shape[0]
        energy = blocks.pow(2).mean(dim=-1)
        k_hi = max(1, int(math.ceil(0.25 * n_blocks)))
        hi_idx = torch.topk(energy, k_hi, largest=True).indices
        hi_mask = torch.zeros(n_blocks, dtype=torch.bool, device=x.device)
        hi_mask[hi_idx] = True
        lo_idx = torch.nonzero(~hi_mask, as_tuple=False).squeeze(-1)

        hi_blocks = blocks[hi_idx]
        hi_amax = hi_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        hi_scales = (hi_amax / 127.0).half()
        hi_q = torch.round(hi_blocks / hi_scales.float()).clamp(-127, 127).to(torch.int8)

        extra: Dict[str, torch.Tensor] = {
            "hi_idx": hi_idx.to(torch.int16) if n_blocks < 32767 else hi_idx.to(torch.int32),
            "hi_scales": hi_scales.squeeze(-1),
            "n_blocks": torch.tensor(n_blocks, dtype=torch.int32, device=x.device),
        }
        if lo_idx.numel() > 0:
            lo_blocks = blocks[lo_idx]
            lo_amax = lo_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            lo_scales = (lo_amax / 7.0).half()
            lo_q = (torch.round(lo_blocks / lo_scales.float()).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8)
            lo_packed = (lo_q[:, 0::2] << 4) | (lo_q[:, 1::2] & 0x0F)
            extra["lo_idx"] = lo_idx.to(torch.int16) if n_blocks < 32767 else lo_idx.to(torch.int32)
            extra["lo_packed"] = lo_packed.contiguous()
            extra["lo_scales"] = lo_scales.squeeze(-1)

        return QuantizedTensor("block_mixed", orig_shape, orig_dtype, hi_q.contiguous(), None, extra=extra, group_size=gs)

    if mode == "sparse":
        k = max(1, int(round(n * sparse_ratio)))
        if k >= n:
            return quantize_tensor(x, mode="int8", group_size=group_size)
        vals_abs = flat.abs()
        top_idx = torch.topk(vals_abs, k, largest=True, sorted=False).indices
        top_vals = flat[top_idx]
        amax = top_vals.abs().max().clamp(min=1e-8)
        scale = (amax / 127.0).half()
        q_vals = torch.round(top_vals / scale.float()).clamp(-127, 127).to(torch.int8)
        idx_dtype = torch.int16 if n < 32767 else torch.int32
        return QuantizedTensor(
            "sparse",
            orig_shape,
            orig_dtype,
            q_vals,
            scale,
            extra={"indices": top_idx.to(idx_dtype)},
            group_size=group_size,
        )

    raise ValueError(f"Unknown quantization mode: {mode}")


def dequantize_tensor(qt: QuantizedTensor) -> torch.Tensor:
    """Reconstruct tensor from QuantizedTensor."""
    if qt.mode in ("fp32", "bf16", "fp16"):
        return qt.data.to(qt.orig_dtype).view(qt.shape)

    n = math.prod(qt.shape)

    if qt.mode == "int8":
        blocks = qt.data.float() * qt.scales.float().unsqueeze(-1)
        return blocks.reshape(-1)[:n].view(qt.shape).to(qt.orig_dtype)

    if qt.mode == "int4":
        hi = ((qt.data >> 4) & 0x0F).to(torch.int16) - 8
        lo = (qt.data & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack([hi, lo], dim=-1).reshape(qt.data.shape[0], -1)
        blocks = unpacked.float() * qt.scales.float().unsqueeze(-1)
        return blocks.reshape(-1)[:n].view(qt.shape).to(qt.orig_dtype)

    if qt.mode == "block_mixed":
        extra = qt.extra
        n_blocks = int(extra["n_blocks"].item())
        gs = qt.group_size
        out_blocks = torch.zeros(n_blocks, gs, device=qt.data.device, dtype=torch.float32)
        hi_idx = extra["hi_idx"].long()
        out_blocks[hi_idx] = qt.data.float() * extra["hi_scales"].float().unsqueeze(-1)
        if "lo_packed" in extra:
            lo_idx = extra["lo_idx"].long()
            lp = extra["lo_packed"]
            hi_n = ((lp >> 4) & 0x0F).to(torch.int16) - 8
            lo_n = (lp & 0x0F).to(torch.int16) - 8
            unp = torch.stack([hi_n, lo_n], dim=-1).reshape(lp.shape[0], -1)
            out_blocks[lo_idx] = unp.float() * extra["lo_scales"].float().unsqueeze(-1)
        return out_blocks.reshape(-1)[:n].view(qt.shape).to(qt.orig_dtype)

    if qt.mode == "sparse":
        out = torch.zeros(n, device=qt.data.device, dtype=torch.float32)
        idx = qt.extra["indices"].long()
        out[idx] = qt.data.float() * qt.scales.float()
        return out.view(qt.shape).to(qt.orig_dtype)

    raise ValueError(f"Unknown quantization mode: {qt.mode}")


# ---------------------------------------------------------------------------
# Orthogonal Basis Builders (Method 2: DCT / Hadamard / Random / PCA / FFT)
# ---------------------------------------------------------------------------


def build_dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal Type-II DCT matrix B of shape (n, n): C = X @ B^T, X = C @ B."""
    k = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0)
    B = torch.cos(math.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    B[0] *= 1.0 / math.sqrt(2.0)
    return B


def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Normalized Walsh-Hadamard matrix for power-of-2 size n."""
    p = 1
    while p < n:
        p *= 2
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < p:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(p))


def build_random_ortho_basis(n: int, device: torch.device, seed: int = 2026) -> torch.Tensor:
    """Deterministic orthogonal random projection matrix B of shape (n, n)."""
    gen = torch.Generator(device="cpu").manual_seed(seed + n)
    M = torch.randn(n, n, generator=gen, dtype=torch.float32)
    Q, _ = torch.linalg.qr(M)
    return Q.to(device)


# ---------------------------------------------------------------------------
# Compressed Layer State Proxy (Truly replaces full GPU state between steps)
# ---------------------------------------------------------------------------


@dataclass
class CompressedLayerProxy:
    """Holds ONLY the compressed persistent GPU state (+ metadata) between decode steps."""

    layer_type: str
    payload: Dict[str, Any]
    aux_tensors: Dict[str, Any]  # Small auxiliary buffers (conv_buf, q_prev, k_buf, e_buf, chunk_pos)
    persistent_gpu_bytes: int
    system_ram_bytes: int = 0

    def nbytes_breakdown(self) -> Dict[str, int]:
        aux_b = sum(tensor_nbytes(v) for v in self.aux_tensors.values() if isinstance(v, torch.Tensor))
        return {
            "primary_compressed": self.persistent_gpu_bytes,
            "aux": aux_b,
            "total": self.persistent_gpu_bytes + aux_b,
            "system_ram": self.system_ram_bytes,
        }

    def clone(self) -> "CompressedLayerProxy":
        return self


# ---------------------------------------------------------------------------
# Base State Manager & Telemetry
# ---------------------------------------------------------------------------


@dataclass
class CompressionTelemetry:
    compression_time_s: float = 0.0
    reconstruction_time_s: float = 0.0
    pcie_h2d_bytes: int = 0
    pcie_d2h_bytes: int = 0
    peak_temp_vram_bytes: int = 0
    persistent_primary_bytes: int = 0
    persistent_total_bytes: int = 0
    system_ram_bytes: int = 0
    predictor_overhead_bytes: int = 0
    num_compress_calls: int = 0
    num_reconstruct_calls: int = 0
    archive_hits: int = 0
    archive_stores: int = 0

    def reset_timers(self) -> None:
        self.compression_time_s = 0.0
        self.reconstruction_time_s = 0.0
        self.pcie_h2d_bytes = 0
        self.pcie_d2h_bytes = 0
        self.num_compress_calls = 0
        self.num_reconstruct_calls = 0
        self.archive_hits = 0
        self.archive_stores = 0


def _extract_primary_tensors(layer_type: str, state: LayerState) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if layer_type == "DF":
        aux = {"conv_buf": state.conv_buf, "q_prev": state.q_prev}
        if state.arch_conv_buf is not None:
            aux["arch_conv_buf"] = state.arch_conv_buf
        return {"S": state.S}, aux
    if layer_type == "SC":
        return {"W": state.W}, {"k_buf": state.k_buf, "e_buf": state.e_buf, "chunk_pos": state.chunk_pos}
    if layer_type == "AV":
        return (
            {"K_s": state.K_s, "V_s": state.V_s, "occ_s": state.occ_s},
            {"k_buf": state.k_buf, "v_buf": state.v_buf, "g_buf": state.g_buf, "chunk_pos": state.chunk_pos},
        )
    raise ValueError(layer_type)


def _rebuild_layer_state(
    layer_type: str, primary: Dict[str, torch.Tensor], aux: Dict[str, Any]
) -> LayerState:
    if layer_type == "DF":
        return DeltaFlowState(
            S=primary["S"],
            conv_buf=aux["conv_buf"],
            q_prev=aux["q_prev"],
            arch_conv_buf=aux.get("arch_conv_buf"),
        )
    if layer_type == "SC":
        return SynapseCoreState(
            W=primary["W"],
            k_buf=aux["k_buf"],
            e_buf=aux["e_buf"],
            chunk_pos=aux["chunk_pos"],
        )
    if layer_type == "AV":
        return AnchorVaultState(
            K_s=primary["K_s"],
            V_s=primary["V_s"],
            occ_s=primary["occ_s"],
            k_buf=aux["k_buf"],
            v_buf=aux["v_buf"],
            g_buf=aux["g_buf"],
            chunk_pos=aux["chunk_pos"],
        )
    raise ValueError(layer_type)


class BaseStateManager:
    """Base interface for all B0 / E1-E8 state compression and archive managers."""

    name: str = "B0"
    supports_av_archive: bool = False

    def __init__(self, target_tiers: Tuple[str, ...] = ("DF", "SC", "AV")):
        self.target_tiers = target_tiers
        self.telemetry = CompressionTelemetry()
        self._layer_persistent_primary: Dict[int, int] = {}
        self._layer_persistent_total: Dict[int, int] = {}
        self._layer_ram_bytes: Dict[int, int] = {}
        self._layer_pred_overhead: Dict[int, int] = {}

    def reset(self) -> None:
        self.telemetry = CompressionTelemetry()
        self._layer_persistent_primary.clear()
        self._layer_persistent_total.clear()
        self._layer_ram_bytes.clear()
        self._layer_pred_overhead.clear()

    def _update_byte_totals(
        self, layer_idx: int, primary_gpu: int, total_gpu: int, ram: int = 0, pred_overhead: int = 0
    ) -> None:
        self._layer_persistent_primary[layer_idx] = primary_gpu
        self._layer_persistent_total[layer_idx] = total_gpu
        self._layer_ram_bytes[layer_idx] = ram
        self._layer_pred_overhead[layer_idx] = pred_overhead
        self.telemetry.persistent_primary_bytes = sum(self._layer_persistent_primary.values())
        self.telemetry.persistent_total_bytes = sum(self._layer_persistent_total.values())
        self.telemetry.system_ram_bytes = sum(self._layer_ram_bytes.values())
        self.telemetry.predictor_overhead_bytes = sum(self._layer_pred_overhead.values())

    def prepare_layer_state(
        self, layer_idx: int, layer_type: str, state: Any, step_idx: int = 0
    ) -> LayerState:
        if not isinstance(state, CompressedLayerProxy):
            return state
        t0 = time.perf_counter()
        primary = self._reconstruct_primary(layer_idx, layer_type, state.payload)
        dt = time.perf_counter() - t0
        self.telemetry.reconstruction_time_s += dt
        self.telemetry.num_reconstruct_calls += 1
        temp_b = sum(tensor_nbytes(v) for v in primary.values())
        self.telemetry.peak_temp_vram_bytes = max(self.telemetry.peak_temp_vram_bytes, temp_b)
        return _rebuild_layer_state(layer_type, primary, state.aux_tensors)

    def compress_layer_state(
        self,
        layer_idx: int,
        layer_type: str,
        prev_state: LayerState,
        new_state: LayerState,
        step_idx: int = 0,
    ) -> Any:
        primary_new, aux_new = _extract_primary_tensors(layer_type, new_state)
        aux_b = sum(tensor_nbytes(v) for v in aux_new.values() if isinstance(v, torch.Tensor))
        if layer_type not in self.target_tiers:
            prim_b = sum(tensor_nbytes(v) for v in primary_new.values())
            self._update_byte_totals(layer_idx, prim_b, prim_b + aux_b, 0, 0)
            return new_state

        primary_prev, _ = _extract_primary_tensors(layer_type, prev_state)
        t0 = time.perf_counter()
        payload, prim_gpu_b, ram_b, pred_b = self._compress_primary(
            layer_idx, layer_type, primary_prev, primary_new, step_idx
        )
        dt = time.perf_counter() - t0
        self.telemetry.compression_time_s += dt
        self.telemetry.num_compress_calls += 1
        self._update_byte_totals(layer_idx, prim_gpu_b, prim_gpu_b + aux_b, ram_b, pred_b)
        return CompressedLayerProxy(
            layer_type=layer_type,
            payload=payload,
            aux_tensors=aux_new,
            persistent_gpu_bytes=prim_gpu_b,
            system_ram_bytes=ram_b,
        )

    def _compress_primary(
        self,
        layer_idx: int,
        layer_type: str,
        primary_prev: Dict[str, torch.Tensor],
        primary_new: Dict[str, torch.Tensor],
        step_idx: int,
    ) -> Tuple[Dict[str, Any], int, int, int]:
        raise NotImplementedError

    def _reconstruct_primary(
        self, layer_idx: int, layer_type: str, payload: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def reconstruct_full_state(self, state: Any) -> Any:
        """Utility to materialize all layers of a DeltaStreamState for NMSE/Cosine measurement."""
        from .deltastream import DeltaStreamState

        layers = []
        for idx, (ltype, st) in enumerate(zip(state.layer_types, state.layers)):
            if isinstance(st, CompressedLayerProxy):
                primary = self._reconstruct_primary(idx, ltype, st.payload)
                layers.append(_rebuild_layer_state(ltype, primary, st.aux_tensors))
            else:
                layers.append(st)
        return DeltaStreamState(layers=layers, layer_types=list(state.layer_types), step_count=state.step_count)


# ---------------------------------------------------------------------------
# B0: Uncompressed Baseline
# ---------------------------------------------------------------------------


class UncompressedManager(BaseStateManager):
    name = "B0"

    def compress_layer_state(self, layer_idx, layer_type, prev_state, new_state, step_idx=0):
        primary_new, aux_new = _extract_primary_tensors(layer_type, new_state)
        prim_b = sum(tensor_nbytes(v) for v in primary_new.values())
        aux_b = sum(tensor_nbytes(v) for v in aux_new.values() if isinstance(v, torch.Tensor))
        self._update_byte_totals(layer_idx, prim_b, prim_b + aux_b, 0, 0)
        return new_state


# ---------------------------------------------------------------------------
# E1: Temporal Delta Compression
# ---------------------------------------------------------------------------


class TemporalDeltaManager(BaseStateManager):
    """Method 1: Temporal Delta Compression (Delta S_t = S_t - S_{t-1}).

    - lossless=True (Phase 1): stores S_0 + exact delta history and sums S_0 + sum(Delta S_i).
    - lossless=False (Phase 2):
        * offload_base=False: compresses resident state via quantized/sparse delta updates
          applied directly into compact quantized persistent storage (genuine GPU VRAM reduction).
        * offload_base=True: stores periodic anchor S_base in CPU RAM and only quantized/sparse
          accumulated delta on GPU (measures PCIe & RAM vs GPU tradeoff).
    """

    def __init__(
        self,
        precision: str = "int8",
        lossless: bool = False,
        zero_thresh: float = 0.0,
        sparse_ratio: float = 0.25,
        offload_base: bool = False,
        sync_interval: int = 32,
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.precision = precision
        self.lossless = lossless
        self.zero_thresh = zero_thresh
        self.sparse_ratio = sparse_ratio
        self.offload_base = offload_base
        self.sync_interval = sync_interval
        self.group_size = group_size
        self.name = f"E1_{'lossless' if lossless else precision}"
        # State trackers per layer
        self._base_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
        self._delta_history: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        self._s0_gpu: Dict[Tuple[int, str], torch.Tensor] = {}

    def reset(self) -> None:
        super().reset()
        self._base_cpu.clear()
        self._delta_history.clear()
        self._s0_gpu.clear()

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        ram_b = 0

        for key, tensor in primary_new.items():
            tk = (layer_idx, key)
            if key == "occ_s":
                # Keep tiny occupancy vector in fp16
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            prev_t = primary_prev[key]
            delta = tensor.float() - prev_t.float()

            if self.lossless:
                # Phase 1: Exact S_0 + sum_{i=1}^t Delta S_i (stored in FP32 for exact reversibility)
                if tk not in self._s0_gpu:
                    self._s0_gpu[tk] = prev_t.float().clone()
                    self._delta_history[tk] = []
                self._delta_history[tk].append(delta.float())
                hist = self._delta_history[tk]
                payload[key] = ("lossless_hist", tk, tensor.dtype)
                prim_gpu_b += tensor_nbytes(self._s0_gpu[tk]) + sum(tensor_nbytes(d) for d in hist)
                continue

            if self.zero_thresh > 0.0:
                rms = delta.pow(2).mean().sqrt().clamp(min=1e-8)
                delta = torch.where(delta.abs() < self.zero_thresh * rms, torch.zeros_like(delta), delta)

            if self.offload_base:
                # Base anchor resides in System RAM; GPU holds ONLY quantized accumulated delta!
                if tk not in self._base_cpu or (step_idx % self.sync_interval == 0):
                    cpu_t = tensor.detach().cpu()
                    self._base_cpu[tk] = cpu_t
                    self.telemetry.pcie_d2h_bytes += tensor_nbytes(cpu_t)
                    acc_delta = torch.zeros_like(tensor)
                else:
                    base_gpu = self._base_cpu[tk].to(tensor.device, non_blocking=False)
                    self.telemetry.pcie_h2d_bytes += tensor_nbytes(base_gpu)
                    acc_delta = tensor.float() - base_gpu.float()
                    if self.zero_thresh > 0.0:
                        rms = acc_delta.pow(2).mean().sqrt().clamp(min=1e-8)
                        acc_delta = torch.where(
                            acc_delta.abs() < self.zero_thresh * rms, torch.zeros_like(acc_delta), acc_delta
                        )
                q_delta = quantize_tensor(
                    acc_delta.to(tensor.dtype),
                    mode=self.precision,
                    group_size=self.group_size,
                    sparse_ratio=self.sparse_ratio,
                )
                payload[key] = ("offload_delta", tk, q_delta)
                prim_gpu_b += q_delta.nbytes()
                ram_b += tensor_nbytes(self._base_cpu[tk])
            else:
                # Pure GPU compressed state updated via quantized/sparse temporal delta:
                # 1. Compress delta -> reconstruct delta_q
                # 2. Apply S_hat = S_prev + delta_q and store S_hat in compact quantized representation
                q_delta = quantize_tensor(
                    delta.to(tensor.dtype),
                    mode=self.precision,
                    group_size=self.group_size,
                    sparse_ratio=self.sparse_ratio,
                )
                delta_rec = dequantize_tensor(q_delta)
                s_updated = (prev_t.float() + delta_rec.float()).to(tensor.dtype)
                # Store resident state in compact format matching precision (if sparse, store INT8 resident)
                res_mode = "int8" if self.precision == "sparse" else self.precision
                q_res = quantize_tensor(s_updated, mode=res_mode, group_size=self.group_size)
                payload[key] = ("direct", q_res)
                prim_gpu_b += q_res.nbytes()

        return payload, prim_gpu_b, ram_b, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            kind = item[0]
            if kind == "direct":
                out[key] = dequantize_tensor(item[1])
            elif kind == "lossless_hist":
                _, tk, orig_dtype = item
                acc = self._s0_gpu[tk].float().clone()
                for d in self._delta_history[tk]:
                    acc = acc + d.float()
                out[key] = acc.to(orig_dtype)
            elif kind == "offload_delta":
                _, tk, q_delta = item
                d_rec = dequantize_tensor(q_delta)
                base_gpu = self._base_cpu[tk].to(d_rec.device, non_blocking=False)
                self.telemetry.pcie_h2d_bytes += tensor_nbytes(base_gpu)
                out[key] = (base_gpu.float() + d_rec.float()).to(q_delta.orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E2: Basis Projection / Spectral Compression
# ---------------------------------------------------------------------------


class BasisProjectionManager(BaseStateManager):
    """Method 2: Basis Projection / Spectral Compression (C = S B^T, S ~= C B).

    Supports: 'dct', 'fft', 'hadamard', 'random', 'pca'.
    Compresses by truncating coefficients to `keep_ratio` + quantizing coefficients.
    """

    def __init__(
        self,
        basis_type: str = "dct",
        keep_ratio: float = 0.5,
        precision: str = "int8",
        lossless: bool = False,
        pca_bases: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.basis_type = basis_type
        self.keep_ratio = 1.0 if lossless else keep_ratio
        self.precision = "fp32" if lossless else precision
        self.lossless = lossless
        self.pca_bases = pca_bases or {}
        self.group_size = group_size
        self.name = f"E2_{basis_type}_{'lossless' if lossless else f'r{keep_ratio}_{precision}'}"
        self._basis_cache: Dict[Tuple[str, int, str], torch.Tensor] = {}

    def _get_basis(self, n: int, device: torch.device, layer_idx: int, key: str) -> torch.Tensor:
        if self.basis_type == "pca" and (layer_idx, key) in self.pca_bases:
            return self.pca_bases[(layer_idx, key)].to(device)
        ck = (self.basis_type, n, str(device))
        if ck not in self._basis_cache:
            if self.basis_type == "dct":
                self._basis_cache[ck] = build_dct_matrix(n, device)
            elif self.basis_type == "hadamard":
                self._basis_cache[ck] = build_hadamard_matrix(n, device)
            elif self.basis_type in ("random", "pca"):
                self._basis_cache[ck] = build_random_ortho_basis(n, device)
            else:
                raise ValueError(f"Unsupported matrix basis: {self.basis_type}")
        return self._basis_cache[ck]

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0

        for key, tensor in primary_new.items():
            if key == "occ_s":
                qt = quantize_tensor(tensor, mode="fp32" if self.lossless else "fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            x_f = tensor.float()  # (..., m, n)
            n = x_f.shape[-1]

            if self.basis_type == "fft":
                # Real FFT along last axis (feature dimension d_k / d_v)
                spec = torch.fft.rfft(x_f, dim=-1, norm="ortho")  # complex (..., m, n//2 + 1)
                n_freq = spec.shape[-1]
                k_keep = n_freq if self.lossless else max(1, int(round(n_freq * self.keep_ratio)))
                spec_trunc = spec[..., :k_keep]
                q_real = quantize_tensor(spec_trunc.real, mode=self.precision, group_size=self.group_size)
                q_imag = quantize_tensor(spec_trunc.imag, mode=self.precision, group_size=self.group_size)
                payload[key] = ("fft", q_real, q_imag, n, tensor.dtype)
                prim_gpu_b += q_real.nbytes() + q_imag.nbytes()
            else:
                B = self._get_basis(n, tensor.device, layer_idx, key)
                p_dim = B.shape[0]
                if p_dim > n:
                    x_pad = F.pad(x_f, (0, p_dim - n))
                else:
                    x_pad = x_f
                # Project: C = X @ B^T
                C = torch.matmul(x_pad, B.transpose(0, 1))
                k_keep = p_dim if self.lossless else max(1, int(round(p_dim * self.keep_ratio)))

                if self.basis_type == "hadamard" and not self.lossless:
                    # Energy-adaptive top-k coefficients per row/head for Hadamard (frequencies aren't ordered)
                    energy = C.pow(2).mean(dim=tuple(range(C.dim() - 1)))  # (p_dim,)
                    keep_idx = torch.topk(energy, k_keep, largest=True).indices.sort().values
                    C_kept = C[..., keep_idx]
                    q_c = quantize_tensor(C_kept, mode=self.precision, group_size=self.group_size)
                    idx_t = keep_idx.to(torch.int16)
                    payload[key] = ("basis_idx", q_c, idx_t, n, p_dim, tensor.dtype, layer_idx, key)
                    prim_gpu_b += q_c.nbytes() + tensor_nbytes(idx_t)
                else:
                    # Ordered basis (DCT low-frequency, PCA top eigenvectors, Random JL prefix)
                    C_kept = C[..., :k_keep]
                    q_c = quantize_tensor(C_kept, mode=self.precision, group_size=self.group_size)
                    payload[key] = ("basis_prefix", q_c, k_keep, n, p_dim, tensor.dtype, layer_idx, key)
                    prim_gpu_b += q_c.nbytes()

        return payload, prim_gpu_b, 0, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            kind = item[0]
            if kind == "direct":
                out[key] = dequantize_tensor(item[1])
            elif kind == "fft":
                _, q_real, q_imag, n, orig_dtype = item
                real = dequantize_tensor(q_real).float()
                imag = dequantize_tensor(q_imag).float()
                n_freq = n // 2 + 1
                if real.shape[-1] < n_freq:
                    pad_f = n_freq - real.shape[-1]
                    real = F.pad(real, (0, pad_f))
                    imag = F.pad(imag, (0, pad_f))
                spec = torch.complex(real, imag)
                rec = torch.fft.irfft(spec, n=n, dim=-1, norm="ortho")
                out[key] = rec.to(orig_dtype)
            elif kind == "basis_prefix":
                _, q_c, k_keep, n, p_dim, orig_dtype, l_idx, k_name = item
                C_kept = dequantize_tensor(q_c).float()
                B = self._get_basis(n, C_kept.device, l_idx, k_name)
                rec = torch.matmul(C_kept, B[:k_keep, :])
                out[key] = rec[..., :n].to(orig_dtype)
            elif kind == "basis_idx":
                _, q_c, idx_t, n, p_dim, orig_dtype, l_idx, k_name = item
                C_kept = dequantize_tensor(q_c).float()
                B = self._get_basis(n, C_kept.device, l_idx, k_name)
                rec = torch.matmul(C_kept, B[idx_t.long(), :])
                out[key] = rec[..., :n].to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E3: Predictive Delta Coding + Error Feedback
# ---------------------------------------------------------------------------


class PredictiveDeltaManager(BaseStateManager):
    """Method 3: Predictive Delta Coding with Error Feedback.

    Predicts S_hat_t from past reconstructed states, encodes only residual
    R_t = S_t - S_hat_t + ef * e_{t-1}, quantizes Q(R_t), updates e_t = R_t - Q(R_t).
    Stores persistent state AND compact predictor state, tracking overhead explicitly.
    """

    def __init__(
        self,
        predictor: str = "ema",  # 'first_order', 'second_order', 'ema'
        alpha_pred: float = 0.5,
        ema_mu: float = 0.7,
        precision: str = "int8",
        use_error_feedback: bool = True,
        ef_decay: float = 0.9,
        lossless: bool = False,
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.predictor = predictor
        self.alpha_pred = alpha_pred
        self.ema_mu = ema_mu
        self.precision = "fp32" if lossless else precision
        self.use_error_feedback = use_error_feedback and (not lossless)
        self.ef_decay = ef_decay
        self.lossless = lossless
        self.group_size = group_size
        self.name = f"E3_{predictor}_{'lossless' if lossless else precision}{'_ef' if self.use_error_feedback else ''}"

        # Compact predictor memory per (layer, key)
        self._vel_q: Dict[Tuple[int, str], QuantizedTensor] = {}
        self._prev_vel_q: Dict[Tuple[int, str], QuantizedTensor] = {}
        self._ef_q: Dict[Tuple[int, str], QuantizedTensor] = {}

    def reset(self) -> None:
        super().reset()
        self._vel_q.clear()
        self._prev_vel_q.clear()
        self._ef_q.clear()

    def _predict_next(self, tk: Tuple[int, str], s_prev: torch.Tensor) -> torch.Tensor:
        if tk not in self._vel_q:
            return s_prev
        vel = dequantize_tensor(self._vel_q[tk]).float()
        if self.predictor == "first_order":
            return s_prev + self.alpha_pred * vel
        if self.predictor == "ema":
            return s_prev + self.alpha_pred * vel
        if self.predictor == "second_order":
            if tk in self._prev_vel_q:
                prev_vel = dequantize_tensor(self._prev_vel_q[tk]).float()
                accel = vel - prev_vel
                return s_prev + self.alpha_pred * vel + 0.25 * self.alpha_pred * accel
            return s_prev + self.alpha_pred * vel
        return s_prev

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        pred_overhead_b = 0

        for key, tensor in primary_new.items():
            tk = (layer_idx, key)
            if key == "occ_s":
                qt = quantize_tensor(tensor, mode="fp32" if self.lossless else "fp16")
                payload[key] = qt
                prim_gpu_b += qt.nbytes()
                continue

            s_prev = primary_prev[key].float()
            s_cur = tensor.float()
            s_pred = self._predict_next(tk, s_prev)

            # Residual + Error Feedback
            residual = s_cur - s_pred
            if self.use_error_feedback and tk in self._ef_q:
                e_prev = dequantize_tensor(self._ef_q[tk]).float()
                residual = residual + self.ef_decay * e_prev

            q_res = quantize_tensor(residual.to(tensor.dtype), mode=self.precision, group_size=self.group_size)
            res_rec = dequantize_tensor(q_res).float()

            if self.use_error_feedback:
                e_new = residual - res_rec
                self._ef_q[tk] = quantize_tensor(e_new.to(tensor.dtype), mode="int4", group_size=self.group_size)
                pred_overhead_b += self._ef_q[tk].nbytes()

            s_tilde = s_pred + res_rec

            # Update compact velocity predictor state
            new_delta = s_tilde - s_prev
            if self.predictor == "ema" and tk in self._vel_q:
                old_vel = dequantize_tensor(self._vel_q[tk]).float()
                vel_upd = self.ema_mu * old_vel + (1.0 - self.ema_mu) * new_delta
            else:
                if self.predictor == "second_order" and tk in self._vel_q:
                    self._prev_vel_q[tk] = self._vel_q[tk]
                    pred_overhead_b += self._prev_vel_q[tk].nbytes()
                vel_upd = new_delta

            vel_mode = "fp32" if self.lossless else "int4"
            self._vel_q[tk] = quantize_tensor(vel_upd.to(tensor.dtype), mode=vel_mode, group_size=self.group_size)
            pred_overhead_b += self._vel_q[tk].nbytes()

            # Resident state stored compactly
            q_state = quantize_tensor(s_tilde.to(tensor.dtype), mode=self.precision, group_size=self.group_size)
            payload[key] = q_state
            prim_gpu_b += q_state.nbytes() + pred_overhead_b

        return payload, prim_gpu_b, 0, pred_overhead_b

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        return {key: dequantize_tensor(qt) for key, qt in payload.items()}


# ---------------------------------------------------------------------------
# E4: Low-Rank Delta + Sparse Residual
# ---------------------------------------------------------------------------


def low_rank_decompose(
    M: torch.Tensor, rank: int, method: str = "svd"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Low-rank factorization M ~= U_r @ V_r^T for batched matrices (..., m, n)."""
    m, n = M.shape[-2], M.shape[-1]
    r = min(rank, m, n)
    M_f = M.float()
    if method == "rsvd" and r < min(m, n) // 2:
        # Fast 1-pass randomized range finder
        oversamp = min(4, min(m, n) - r)
        q_dim = r + oversamp
        omega = torch.randn(*M_f.shape[:-2], n, q_dim, device=M_f.device, dtype=torch.float32)
        Y = torch.matmul(M_f, omega)
        Q, _ = torch.linalg.qr(Y)
        B_proj = torch.matmul(Q.transpose(-1, -2), M_f)
        Ub, S, Vh = torch.linalg.svd(B_proj, full_matrices=False)
        U = torch.matmul(Q, Ub[..., :r])
        S_r = S[..., :r]
        Vh_r = Vh[..., :r, :]
    else:
        U, S, Vh = torch.linalg.svd(M_f, full_matrices=False)
        U = U[..., :r]
        S_r = S[..., :r]
        Vh_r = Vh[..., :r, :]

    sqrt_s = torch.sqrt(S_r.clamp(min=0.0))
    U_fac = U * sqrt_s.unsqueeze(-2)          # (..., m, r)
    V_fac = Vh_r.transpose(-1, -2) * sqrt_s.unsqueeze(-2)  # (..., n, r)
    return U_fac, V_fac


class LowRankSparseManager(BaseStateManager):
    """Method 4: Low-Rank Decomposition + Sparse Residual (S ~= U_k V_k^T + E_sparse).

    Directly exploits the 2D matrix geometry of DeltaFlow (d_v x d_k), SynapseCore (d_v x d_k),
    and AnchorVault (N_s x d_k, N_s x d_v). Supports amortized SVD intervals to avoid
    per-token SVD latency stalls.
    """

    def __init__(
        self,
        rank_ratio: float = 0.25,
        sparse_ratio: float = 0.05,
        factor_precision: str = "int8",
        svd_method: str = "svd",
        lossless: bool = False,
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.rank_ratio = 1.0 if lossless else rank_ratio
        self.sparse_ratio = 0.0 if lossless else sparse_ratio
        self.factor_precision = "fp32" if lossless else factor_precision
        self.svd_method = svd_method
        self.lossless = lossless
        self.group_size = group_size
        self.name = f"E4_{'lossless' if lossless else f'r{rank_ratio}_s{sparse_ratio}_{factor_precision}'}"

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0

        for key, tensor in primary_new.items():
            if key == "occ_s" or tensor.dim() < 2:
                qt = quantize_tensor(tensor, mode="fp32" if self.lossless else "fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            m, n = tensor.shape[-2], tensor.shape[-1]
            r_max = min(m, n)
            rank = r_max if self.lossless else max(1, int(round(r_max * self.rank_ratio)))

            U_fac, V_fac = low_rank_decompose(tensor, rank=rank, method=self.svd_method)
            q_U = quantize_tensor(U_fac.to(tensor.dtype), mode=self.factor_precision, group_size=self.group_size)
            q_V = quantize_tensor(V_fac.to(tensor.dtype), mode=self.factor_precision, group_size=self.group_size)

            approx = torch.matmul(dequantize_tensor(q_U).float(), dequantize_tensor(q_V).float().transpose(-1, -2))
            resid = tensor.float() - approx

            if self.lossless:
                # Phase 1: store exact full residual so reconstruction error == 0.0
                q_E = quantize_tensor(resid.to(tensor.dtype), mode="fp32")
            elif self.sparse_ratio > 0.0:
                q_E = quantize_tensor(
                    resid.to(tensor.dtype),
                    mode="sparse",
                    sparse_ratio=self.sparse_ratio,
                    group_size=self.group_size,
                )
            else:
                q_E = None

            payload[key] = ("lr_sparse", q_U, q_V, q_E, tensor.dtype)
            prim_gpu_b += q_U.nbytes() + q_V.nbytes() + (q_E.nbytes() if q_E is not None else 0)

        return payload, prim_gpu_b, 0, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            if item[0] == "direct":
                out[key] = dequantize_tensor(item[1])
            else:
                _, q_U, q_V, q_E, orig_dtype = item
                U = dequantize_tensor(q_U).float()
                V = dequantize_tensor(q_V).float()
                rec = torch.matmul(U, V.transpose(-1, -2))
                if q_E is not None:
                    rec = rec + dequantize_tensor(q_E).float()
                out[key] = rec.to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E5: Hierarchical State + Residual Archive (GPU Tier 1 + Compressed Tier 2 + CPU RAM Tier 3)
# ---------------------------------------------------------------------------


class HierarchicalArchiveManager(BaseStateManager):
    """Method 5: Three-Tier Hierarchical State + Residual Archive.

    Supports two regimes:
      1. `mode='compress'` (E5-Compress): keeps compact quantized Tier-1 GPU state +
         offloads exact residuals & cold states to Tier-3 System RAM, selectively
         reintegrating top-error blocks/residuals on demand.
      2. `mode='retain'` (E5-Retain / Context-Retention Augmentation): keeps strictly fixed
         O(1) Tier-1 GPU VRAM while archiving evicted/overflow AnchorVault facts (K, V) into
         Tier-3 System RAM with a tiny INT8 Tier-2 key index. On read, retrieves top-k matching
         archived facts from System RAM and fuses them into attention readout!
    """

    supports_av_archive = True

    def __init__(
        self,
        mode: str = "compress",  # 'compress' or 'retain'
        tier1_precision: str = "int4",
        archive_retrieve_k: int = 8,
        archive_surprise_thresh: float = 0.35,
        archive_occ_evict_thresh: float = 0.85,
        max_archive_slots: int = 4096,
        tier1_active_ratio: float = 0.5,  # For compress mode on AV/DF
        enable_df_residual_archive: bool = True,
        strict_o1_gpu: bool = False,  # If True, even Tier-2 INT8 key index resides in System RAM (strict O(1) GPU VRAM)
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.mode = mode
        self.tier1_precision = tier1_precision
        self.archive_retrieve_k = archive_retrieve_k
        self.archive_surprise_thresh = archive_surprise_thresh
        self.archive_occ_evict_thresh = archive_occ_evict_thresh
        self.max_archive_slots = max_archive_slots
        self.tier1_active_ratio = tier1_active_ratio
        self.enable_df_residual_archive = enable_df_residual_archive
        self.strict_o1_gpu = strict_o1_gpu
        self.group_size = group_size
        self.name = f"E5_{mode}_{tier1_precision}{'_o1gpu' if strict_o1_gpu else ''}"

        # Pre-allocated growing archive buffers per layer (avoids O(M) torch.cat per token)
        # layer_idx -> {'V_cpu': (B,H,cap,dv) fp16, 'K_q': (B,H,cap,dk) int8, 'K_s': (B,H,cap,1) fp16, 'len': int}
        self._av_arch: Dict[int, Dict[str, Any]] = {}
        # Tier-3 Residual Archive for DF/SC (CPU RAM)
        self._tier3_residuals_cpu: Dict[Tuple[int, str], torch.Tensor] = {}

    def reset(self) -> None:
        super().reset()
        self._av_arch.clear()
        self._tier3_residuals_cpu.clear()

    def has_archived_slots(self, layer_idx: int) -> bool:
        return (self.mode == "retain") and (layer_idx in self._av_arch) and (self._av_arch[layer_idx]["len"] > 0)

    def maybe_archive_av_write(
        self,
        layer_idx: int,
        kt: torch.Tensor,   # (B, H, dk)
        vt: torch.Tensor,   # (B, H, dv)
        g_t: torch.Tensor,  # (B, H, 1)
        p_t: torch.Tensor,  # (B, H, N_s)
        K_s: torch.Tensor,  # (B, H, N_s, dk)
        V_s: torch.Tensor,  # (B, H, N_s, dv)
        occ_s: torch.Tensor,  # (B, H, N_s)
    ) -> None:
        """Archive high-surprise writes / evicted busy slots into Tier-3 System RAM + Tier-2 compact key index."""
        if self.mode != "retain":
            return
        mean_g = float(g_t.mean().item())
        max_slot_idx = p_t.argmax(dim=-1)  # (B, H)
        target_occ = occ_s.gather(2, max_slot_idx.unsqueeze(-1)).squeeze(-1)  # (B, H)
        if mean_g < self.archive_surprise_thresh and float(target_occ.mean().item()) < self.archive_occ_evict_thresh:
            return

        B, H, dk = kt.shape
        dv = vt.shape[-1]
        if layer_idx not in self._av_arch:
            cap = min(256, self.max_archive_slots)
            idx_dev = torch.device("cpu") if self.strict_o1_gpu else kt.device
            self._av_arch[layer_idx] = {
                "V_cpu": torch.empty(B, H, cap, dv, dtype=torch.float16, device="cpu"),
                "K_q": torch.empty(B, H, cap, dk, dtype=torch.int8, device=idx_dev),
                "K_s": torch.empty(B, H, cap, 1, dtype=torch.float16, device=idx_dev),
                "len": 0,
                "cap": cap,
            }

        arch = self._av_arch[layer_idx]
        cur_len = arch["len"]
        if cur_len >= self.max_archive_slots:
            return

        # Grow buffer if needed (doubling strategy)
        if cur_len >= arch["cap"]:
            new_cap = min(arch["cap"] * 2, self.max_archive_slots)
            idx_dev = arch["K_q"].device
            new_V = torch.empty(B, H, new_cap, dv, dtype=torch.float16, device="cpu")
            new_Kq = torch.empty(B, H, new_cap, dk, dtype=torch.int8, device=idx_dev)
            new_Ks = torch.empty(B, H, new_cap, 1, dtype=torch.float16, device=idx_dev)
            new_V[:, :, :cur_len] = arch["V_cpu"][:, :, :cur_len]
            new_Kq[:, :, :cur_len] = arch["K_q"][:, :, :cur_len]
            new_Ks[:, :, :cur_len] = arch["K_s"][:, :, :cur_len]
            arch["V_cpu"] = new_V
            arch["K_q"] = new_Kq
            arch["K_s"] = new_Ks
            arch["cap"] = new_cap

        # Quantize key to INT8 for Tier-2 index
        k_f = kt.detach().float()
        amax = k_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        k_scale = (amax / 127.0).half()
        k_q = torch.round(k_f / k_scale.float()).clamp(-127, 127).to(torch.int8)

        v_cpu = vt.detach().half().cpu()
        arch["V_cpu"][:, :, cur_len, :] = v_cpu
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(v_cpu)
        if self.strict_o1_gpu:
            k_q_cpu = k_q.cpu()
            k_s_cpu = k_scale.cpu()
            arch["K_q"][:, :, cur_len, :] = k_q_cpu
            arch["K_s"][:, :, cur_len, :] = k_s_cpu
            self.telemetry.pcie_d2h_bytes += tensor_nbytes(k_q_cpu) + tensor_nbytes(k_s_cpu)
        else:
            arch["K_q"][:, :, cur_len, :] = k_q
            arch["K_s"][:, :, cur_len, :] = k_scale

        arch["len"] = cur_len + 1
        self.telemetry.archive_stores += 1

    def hierarchical_av_read(
        self,
        layer_idx: int,
        qt: torch.Tensor,           # (B, H, dk)
        K_s: torch.Tensor,          # (B, H, N_s, dk)
        V_s: torch.Tensor,          # (B, H, N_s, dv)
        occ_s: torch.Tensor,        # (B, H, N_s)
        active_scores: torch.Tensor,  # (B, H, N_s)
        scale: float,
    ) -> Tuple[torch.Tensor, float]:
        """Search Tier-2 compact key index -> fetch top-k values from Tier-3 System RAM -> merge with Tier-1."""
        t0 = time.perf_counter()
        arch = self._av_arch[layer_idx]
        M = arch["len"]
        k_ret = min(self.archive_retrieve_k, M)

        K_q = arch["K_q"][:, :, :M, :]
        K_sc = arch["K_s"][:, :, :M, :]

        if self.strict_o1_gpu:
            # Tier-2 INT8 key search executes in System RAM (0 bytes GPU growth!)
            qt_cpu = qt.detach().float().cpu()
            self.telemetry.pcie_d2h_bytes += tensor_nbytes(qt_cpu)
            K_t2_f = K_q.float() * K_sc.float()
            arch_scores_cpu = torch.einsum("bhk,bhmk->bhm", qt_cpu, K_t2_f) * scale
            top_scores_cpu, top_idx_cpu = torch.topk(arch_scores_cpu, k_ret, dim=-1)
            V_all_cpu = arch["V_cpu"][:, :, :M, :]
            idx_exp = top_idx_cpu.unsqueeze(-1).expand(-1, -1, -1, V_all_cpu.shape[-1])
            V_ret_cpu = torch.gather(V_all_cpu, dim=2, index=idx_exp)
            top_scores = top_scores_cpu.to(qt.device, non_blocking=False)
            V_ret_gpu = V_ret_cpu.to(qt.device, non_blocking=False).float()
            self.telemetry.pcie_h2d_bytes += tensor_nbytes(V_ret_cpu) + tensor_nbytes(top_scores_cpu)
        else:
            # Tier-2 compact INT8 key search on GPU; only top-k Values fetched from CPU RAM!
            K_t2_f = K_q.float() * K_sc.float()
            arch_scores = torch.einsum("bhk,bhmk->bhm", qt, K_t2_f) * scale  # (B, H, M)
            top_scores, top_idx = torch.topk(arch_scores, k_ret, dim=-1)     # (B, H, k_ret)
            V_all_cpu = arch["V_cpu"][:, :, :M, :]
            idx_cpu = top_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, V_all_cpu.shape[-1])
            V_ret_cpu = torch.gather(V_all_cpu, dim=2, index=idx_cpu)
            V_ret_gpu = V_ret_cpu.to(qt.device, non_blocking=False).float()
            self.telemetry.pcie_h2d_bytes += tensor_nbytes(V_ret_cpu)

        self.telemetry.archive_hits += 1

        # Unified softmax over Tier-1 active slots + retrieved Tier-3 top-k slots
        combined_scores = torch.cat([active_scores, top_scores], dim=-1)  # (B, H, N_s + k_ret)
        combined_V = torch.cat([V_s, V_ret_gpu], dim=2)                   # (B, H, N_s + k_ret, dv)
        attn = F.softmax(combined_scores, dim=-1)
        v_hat = torch.einsum("bhn,bhnv->bhv", attn, combined_V)

        self.telemetry.reconstruction_time_s += (time.perf_counter() - t0)
        return v_hat, float(active_scores.max().item())

    def _archive_memory_bytes(self, layer_idx: int) -> Tuple[int, int]:
        """Returns (tier2_gpu_bytes, tier3_ram_bytes) for AnchorVault archive."""
        if layer_idx not in self._av_arch:
            return 0, 0
        arch = self._av_arch[layer_idx]
        M = arch["len"]
        if M == 0:
            return 0, 0
        k_bytes = tensor_nbytes(arch["K_q"][:, :, :M, :]) + tensor_nbytes(arch["K_s"][:, :, :M, :])
        v_bytes = tensor_nbytes(arch["V_cpu"][:, :, :M, :])
        if self.strict_o1_gpu:
            return 0, k_bytes + v_bytes
        return k_bytes, v_bytes

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        ram_b = 0

        for key, tensor in primary_new.items():
            tk = (layer_idx, key)
            if key == "occ_s":
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            if self.mode == "retain" and layer_type == "AV":
                # In retain mode, Tier-1 GPU state stays compact (tier1_precision) while
                # overflow slots live in Tier-3 RAM + Tier-2 compact key index!
                qt = quantize_tensor(tensor, mode=self.tier1_precision, group_size=self.group_size)
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
            else:
                # Tier-1 compressed GPU state + Tier-3 System RAM residual archive
                qt = quantize_tensor(tensor, mode=self.tier1_precision, group_size=self.group_size)
                prim_gpu_b += qt.nbytes()
                if self.enable_df_residual_archive:
                    approx = dequantize_tensor(qt).float()
                    res_cpu = (tensor.float() - approx).half().cpu()
                    self._tier3_residuals_cpu[tk] = res_cpu
                    self.telemetry.pcie_d2h_bytes += tensor_nbytes(res_cpu)
                    ram_b += tensor_nbytes(res_cpu)
                    payload[key] = ("tier1_plus_ram_res", qt, tk, tensor.dtype)
                else:
                    payload[key] = ("direct", qt)

        if layer_type == "AV":
            t2_b, av_ram_b = self._archive_memory_bytes(layer_idx)
            prim_gpu_b += t2_b
            ram_b += av_ram_b

        return payload, prim_gpu_b, ram_b, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            kind = item[0]
            if kind == "direct":
                out[key] = dequantize_tensor(item[1])
            elif kind == "tier1_plus_ram_res":
                _, qt, tk, orig_dtype = item
                rec = dequantize_tensor(qt).float()
                # Fetch residual from Tier-3 System RAM to restore high-precision Active State
                res_cpu = self._tier3_residuals_cpu[tk]
                res_gpu = res_cpu.to(rec.device, non_blocking=False).float()
                self.telemetry.pcie_h2d_bytes += tensor_nbytes(res_cpu)
                out[key] = (rec + res_gpu).to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E6: Method 1 + Method 2 (Temporal Delta in Basis/Spectral Domain)
# ---------------------------------------------------------------------------


class TemporalBasisManager(BaseStateManager):
    """E6 = E1 + E2: Transform temporal delta into DCT/Hadamard basis, truncate + quantize."""

    def __init__(
        self,
        basis_type: str = "dct",
        keep_ratio: float = 0.5,
        precision: str = "int8",
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.basis_type = basis_type
        self.keep_ratio = keep_ratio
        self.precision = precision
        self.group_size = group_size
        self.name = f"E6_E1+E2_{basis_type}_r{keep_ratio}_{precision}"
        self._basis_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _get_basis(self, n: int, device: torch.device) -> torch.Tensor:
        ck = (n, str(device))
        if ck not in self._basis_cache:
            if self.basis_type == "dct":
                self._basis_cache[ck] = build_dct_matrix(n, device)
            else:
                self._basis_cache[ck] = build_hadamard_matrix(n, device)
        return self._basis_cache[ck]

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0

        for key, tensor in primary_new.items():
            if key == "occ_s":
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            # Project state in DCT domain, apply spectral truncation on delta + store compact spectral state
            n = tensor.shape[-1]
            B = self._get_basis(n, tensor.device)
            p_dim = B.shape[0]
            s_prev = primary_prev[key].float()
            delta = tensor.float() - s_prev
            if p_dim > n:
                s_prev = F.pad(s_prev, (0, p_dim - n))
                delta = F.pad(delta, (0, p_dim - n))

            C_prev = torch.matmul(s_prev, B.transpose(0, 1))
            C_delta = torch.matmul(delta, B.transpose(0, 1))
            k_keep = max(1, int(round(p_dim * self.keep_ratio)))

            # Compress delta coefficients (truncated + quantized), update compact spectral coefficients
            q_cd = quantize_tensor(C_delta[..., :k_keep], mode=self.precision, group_size=self.group_size)
            cd_rec = dequantize_tensor(q_cd).float()
            C_new = C_prev[..., :k_keep] + cd_rec
            q_c = quantize_tensor(C_new, mode=self.precision, group_size=self.group_size)
            payload[key] = ("spectral", q_c, k_keep, n, tensor.dtype)
            prim_gpu_b += q_c.nbytes()

        return payload, prim_gpu_b, 0, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            if item[0] == "direct":
                out[key] = dequantize_tensor(item[1])
            else:
                _, q_c, k_keep, n, orig_dtype = item
                C = dequantize_tensor(q_c).float()
                B = self._get_basis(n, C.device)
                rec = torch.matmul(C, B[:k_keep, :])[..., :n]
                out[key] = rec.to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E7: Method 3 + Method 4 (Predictive Delta + Low-Rank & Sparse Residual + EF)
# ---------------------------------------------------------------------------


class PredictiveLowRankManager(BaseStateManager):
    """E7 = E3 + E4: Predictive Delta Coding + Low-Rank & Sparse Residual + Error Feedback."""

    def __init__(
        self,
        rank_ratio: float = 0.25,
        sparse_ratio: float = 0.05,
        precision: str = "int8",
        alpha_pred: float = 0.4,
        ema_mu: float = 0.7,
        ef_decay: float = 0.85,
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(target_tiers=target_tiers)
        self.rank_ratio = rank_ratio
        self.sparse_ratio = sparse_ratio
        self.precision = precision
        self.alpha_pred = alpha_pred
        self.ema_mu = ema_mu
        self.ef_decay = ef_decay
        self.group_size = group_size
        self.name = f"E7_E3+E4_r{rank_ratio}_s{sparse_ratio}_{precision}"

        self._vel_q: Dict[Tuple[int, str], QuantizedTensor] = {}
        self._ef_q: Dict[Tuple[int, str], QuantizedTensor] = {}

    def reset(self) -> None:
        super().reset()
        self._vel_q.clear()
        self._ef_q.clear()

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        pred_b = 0

        for key, tensor in primary_new.items():
            tk = (layer_idx, key)
            if key == "occ_s" or tensor.dim() < 2:
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            s_prev = primary_prev[key].float()
            s_cur = tensor.float()

            # E3: Predict next state from EMA velocity
            if tk in self._vel_q:
                vel = dequantize_tensor(self._vel_q[tk]).float()
                s_pred = s_prev + self.alpha_pred * vel
            else:
                s_pred = s_prev

            # Error feedback injection
            target_delta = s_cur - s_pred
            if tk in self._ef_q:
                target_delta = target_delta + self.ef_decay * dequantize_tensor(self._ef_q[tk]).float()

            # Apply E4 Low-Rank + Sparse compression to the *reconstructed target state* S_target = s_pred + target_delta
            s_target = s_pred + target_delta
            m, n = tensor.shape[-2], tensor.shape[-1]
            rank = max(1, int(round(min(m, n) * self.rank_ratio)))
            U_fac, V_fac = low_rank_decompose(s_target, rank=rank, method="svd")
            q_U = quantize_tensor(U_fac.to(tensor.dtype), mode=self.precision, group_size=self.group_size)
            q_V = quantize_tensor(V_fac.to(tensor.dtype), mode=self.precision, group_size=self.group_size)

            lr_approx = torch.matmul(dequantize_tensor(q_U).float(), dequantize_tensor(q_V).float().transpose(-1, -2))
            resid = s_target - lr_approx
            if self.sparse_ratio > 0.0:
                q_E = quantize_tensor(resid.to(tensor.dtype), mode="sparse", sparse_ratio=self.sparse_ratio)
                s_tilde = lr_approx + dequantize_tensor(q_E).float()
            else:
                q_E = None
                s_tilde = lr_approx

            # Update Error Feedback & EMA Velocity (compact INT4)
            ef_err = s_target - s_tilde
            self._ef_q[tk] = quantize_tensor(ef_err.to(tensor.dtype), mode="int4", group_size=self.group_size)
            new_delta = s_tilde - s_prev
            if tk in self._vel_q:
                vel_upd = self.ema_mu * dequantize_tensor(self._vel_q[tk]).float() + (1.0 - self.ema_mu) * new_delta
            else:
                vel_upd = new_delta
            self._vel_q[tk] = quantize_tensor(vel_upd.to(tensor.dtype), mode="int4", group_size=self.group_size)

            cur_pred_b = self._ef_q[tk].nbytes() + self._vel_q[tk].nbytes()
            pred_b += cur_pred_b
            payload[key] = ("lr_sparse", q_U, q_V, q_E, tensor.dtype)
            prim_gpu_b += q_U.nbytes() + q_V.nbytes() + (q_E.nbytes() if q_E is not None else 0) + cur_pred_b

        return payload, prim_gpu_b, 0, pred_b

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            if item[0] == "direct":
                out[key] = dequantize_tensor(item[1])
            else:
                _, q_U, q_V, q_E, orig_dtype = item
                rec = torch.matmul(
                    dequantize_tensor(q_U).float(),
                    dequantize_tensor(q_V).float().transpose(-1, -2),
                )
                if q_E is not None:
                    rec = rec + dequantize_tensor(q_E).float()
                out[key] = rec.to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E8: Method 3 + Method 4 + Method 5 (Full Combined: Predictive Low-Rank+Sparse + Hierarchical RAM Archive)
# ---------------------------------------------------------------------------


class FullCombinedManager(HierarchicalArchiveManager):
    """E8 = E3 + E4 + E5: Predictive Low-Rank+Sparse GPU Tier-1 + Tier-2 Index + Tier-3 System RAM Archive."""

    def __init__(
        self,
        mode: str = "retain",  # 'compress' or 'retain'
        rank_ratio: float = 0.35,
        sparse_ratio: float = 0.05,
        precision: str = "int8",
        archive_retrieve_k: int = 8,
        archive_surprise_thresh: float = 0.30,
        archive_occ_evict_thresh: float = 0.80,
        max_archive_slots: int = 4096,
        alpha_pred: float = 0.35,
        ema_mu: float = 0.7,
        ef_decay: float = 0.85,
        enable_df_residual_archive: bool = False,
        strict_o1_gpu: bool = False,
        group_size: int = 32,
        target_tiers: Tuple[str, ...] = ("DF", "SC", "AV"),
    ):
        super().__init__(
            mode=mode,
            tier1_precision=precision,
            archive_retrieve_k=archive_retrieve_k,
            archive_surprise_thresh=archive_surprise_thresh,
            archive_occ_evict_thresh=archive_occ_evict_thresh,
            max_archive_slots=max_archive_slots,
            enable_df_residual_archive=enable_df_residual_archive,
            strict_o1_gpu=strict_o1_gpu,
            group_size=group_size,
            target_tiers=target_tiers,
        )
        self.rank_ratio = rank_ratio
        self.sparse_ratio = sparse_ratio
        self.precision = precision
        self.alpha_pred = alpha_pred
        self.ema_mu = ema_mu
        self.ef_decay = ef_decay
        self.name = f"E8_E3+E4+E5_{mode}_r{rank_ratio}_{precision}{'_o1gpu' if strict_o1_gpu else ''}"
        self._vel_q: Dict[Tuple[int, str], QuantizedTensor] = {}
        self._ef_q: Dict[Tuple[int, str], QuantizedTensor] = {}

    def reset(self) -> None:
        super().reset()
        self._vel_q.clear()
        self._ef_q.clear()

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        ram_b = 0
        pred_b = 0

        for key, tensor in primary_new.items():
            tk = (layer_idx, key)
            if key == "occ_s" or tensor.dim() < 2:
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            s_prev = primary_prev[key].float()
            s_cur = tensor.float()
            if tk in self._vel_q:
                s_pred = s_prev + self.alpha_pred * dequantize_tensor(self._vel_q[tk]).float()
            else:
                s_pred = s_prev
            target_delta = s_cur - s_pred
            if tk in self._ef_q:
                target_delta = target_delta + self.ef_decay * dequantize_tensor(self._ef_q[tk]).float()
            s_target = s_pred + target_delta

            m, n = tensor.shape[-2], tensor.shape[-1]
            rank = max(1, int(round(min(m, n) * self.rank_ratio)))
            U_fac, V_fac = low_rank_decompose(s_target, rank=rank, method="svd")
            q_U = quantize_tensor(U_fac.to(tensor.dtype), mode=self.precision, group_size=self.group_size)
            q_V = quantize_tensor(V_fac.to(tensor.dtype), mode=self.precision, group_size=self.group_size)
            lr_approx = torch.matmul(dequantize_tensor(q_U).float(), dequantize_tensor(q_V).float().transpose(-1, -2))
            resid = s_target - lr_approx

            if self.sparse_ratio > 0.0:
                q_E = quantize_tensor(resid.to(tensor.dtype), mode="sparse", sparse_ratio=self.sparse_ratio)
                s_tilde = lr_approx + dequantize_tensor(q_E).float()
            else:
                q_E = None
                s_tilde = lr_approx

            # Optional Tier-3 RAM residual archive for exact restoration in compress mode
            if self.enable_df_residual_archive and self.mode == "compress":
                rem_cpu = (s_cur - s_tilde).half().cpu()
                self._tier3_residuals_cpu[tk] = rem_cpu
                self.telemetry.pcie_d2h_bytes += tensor_nbytes(rem_cpu)
                ram_b += tensor_nbytes(rem_cpu)
                payload[key] = ("lr_sparse_ram", q_U, q_V, q_E, tk, tensor.dtype)
            else:
                payload[key] = ("lr_sparse", q_U, q_V, q_E, tensor.dtype)

            ef_err = s_target - s_tilde
            self._ef_q[tk] = quantize_tensor(ef_err.to(tensor.dtype), mode="int4", group_size=self.group_size)
            new_delta = s_tilde - s_prev
            if tk in self._vel_q:
                vel_upd = self.ema_mu * dequantize_tensor(self._vel_q[tk]).float() + (1.0 - self.ema_mu) * new_delta
            else:
                vel_upd = new_delta
            self._vel_q[tk] = quantize_tensor(vel_upd.to(tensor.dtype), mode="int4", group_size=self.group_size)

            cur_pred_b = self._ef_q[tk].nbytes() + self._vel_q[tk].nbytes()
            pred_b += cur_pred_b
            prim_gpu_b += q_U.nbytes() + q_V.nbytes() + (q_E.nbytes() if q_E is not None else 0) + cur_pred_b

        if layer_type == "AV":
            t2_b, av_ram_b = self._archive_memory_bytes(layer_idx)
            prim_gpu_b += t2_b
            ram_b += av_ram_b

        return payload, prim_gpu_b, ram_b, pred_b

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            kind = item[0]
            if kind == "direct":
                out[key] = dequantize_tensor(item[1])
            elif kind == "lr_sparse":
                _, q_U, q_V, q_E, orig_dtype = item
                rec = torch.matmul(
                    dequantize_tensor(q_U).float(),
                    dequantize_tensor(q_V).float().transpose(-1, -2),
                )
                if q_E is not None:
                    rec = rec + dequantize_tensor(q_E).float()
                out[key] = rec.to(orig_dtype)
            elif kind == "lr_sparse_ram":
                _, q_U, q_V, q_E, tk, orig_dtype = item
                rec = torch.matmul(
                    dequantize_tensor(q_U).float(),
                    dequantize_tensor(q_V).float().transpose(-1, -2),
                )
                if q_E is not None:
                    rec = rec + dequantize_tensor(q_E).float()
                rem_cpu = self._tier3_residuals_cpu[tk]
                rec = rec + rem_cpu.to(rec.device, non_blocking=False).float()
                self.telemetry.pcie_h2d_bytes += tensor_nbytes(rem_cpu)
                out[key] = rec.to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# E5-DF-Retain / E8-DF-Retain: Hierarchical Tier-3 System RAM Archive on DeltaFlow QAKS Keys
# ---------------------------------------------------------------------------


class DeltaFlowHierarchicalArchiveManager(BaseStateManager):
    """Method 5 / E8 Context-Retention Extension for DeltaFlow's QAKS Key-Value Stream.

    Key finding from Phase 4A ablation: in trained DeltaStream models, primary associative
    binding lives in DeltaFlow's unit-norm QAKS-rotated keys (k_tilde_t) and scaled values
    (beta_t * v_t), which saturate once kv > d_k.

    This manager:
      - Keeps Tier-1 GPU state strictly O(1) and compressed (INT8 for E5-DF, or Tier-Aware
        Low-Rank SVD+INT8 for E8-DF).
      - Archives quantized INT8 keys (k_tilde) and FP16 values (beta * v) into Tier-3 System RAM
        (zero GPU VRAM growth across arbitrary context length T!).
      - On readout, searches the compact INT8 key archive in System RAM, transfers ONLY the
        top-k matched values over PCIe to GPU, and confidence-gates the interference-free
        retrieval into DeltaFlow's readout when max cosine similarity exceeds `sim_threshold`.
    """

    supports_df_archive = True
    supports_av_archive = False

    def __init__(
        self,
        tier1_mode: str = "int8",  # 'int8' (E5-DF-Retain) or 'lr_tieraware' (E8-DF-Retain)
        rank_ratio: float = 0.35,
        top_k: int = 4,
        temp: float = 0.06,
        sim_threshold: float = 0.65,
        sim_sharpness: float = 12.0,
        blend: float = 0.85,
        max_archive_entries: int = 8192,
        target_df_layers: Optional[Tuple[int, ...]] = None,  # None = all DF layers
        group_size: int = 32,
    ):
        super().__init__(target_tiers=("DF", "SC", "AV"))
        self.tier1_mode = tier1_mode
        self.rank_ratio = rank_ratio
        self.top_k = top_k
        self.temp = temp
        self.sim_threshold = sim_threshold
        self.sim_sharpness = sim_sharpness
        self.blend = blend
        self.max_archive_entries = max_archive_entries
        self.target_df_layers = target_df_layers
        self.group_size = group_size
        self.name = f"{'E8' if tier1_mode == 'lr_tieraware' else 'E5'}_DF_Retain_O1GPU"

        # Tier-3 CPU System RAM Archive per DF layer:
        # layer_idx -> {'K_q': (B,H,cap,dk) int8 CPU, 'K_s': (B,H,cap,1) fp16 CPU, 'V': (B,H,cap,dv) fp16 CPU, 'len': int, 'cap': int}
        self._df_arch: Dict[int, Dict[str, Any]] = {}

    def reset(self) -> None:
        super().reset()
        self._df_arch.clear()

    def _df_archive_ram_bytes(self, layer_idx: int) -> int:
        if layer_idx not in self._df_arch:
            return 0
        a = self._df_arch[layer_idx]
        M = a["len"]
        if M == 0:
            return 0
        return (
            tensor_nbytes(a["K_q"][:, :, :M, :])
            + tensor_nbytes(a["K_s"][:, :, :M, :])
            + tensor_nbytes(a["V"][:, :, :M, :])
        )

    def hierarchical_df_step(
        self,
        layer_idx: int,
        q_hat: torch.Tensor,    # (B, H, T, dk) fp32 on GPU
        k_tilde: torch.Tensor,  # (B, H, T, dk) fp32 on GPU
        v_f32: torch.Tensor,    # (B, H, T, dv) fp32 on GPU
        beta: torch.Tensor,     # (B, H, T) fp32 on GPU
        o_df: torch.Tensor,     # (B, H, T, dv) fp32 on GPU
    ) -> torch.Tensor:
        if self.target_df_layers is not None and layer_idx not in self.target_df_layers:
            return o_df

        t0 = time.perf_counter()
        B, H, T, dk = q_hat.shape
        dv = v_f32.shape[-1]
        device = q_hat.device

        # 1. Quantize incoming k_tilde -> INT8 and beta*v -> FP16 and offload to Tier-3 System RAM
        amax = k_tilde.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        k_sc = (amax / 127.0).half()
        k_q = torch.round(k_tilde / k_sc.float()).clamp(-127, 127).to(torch.int8)
        v_scaled = (v_f32 * beta.unsqueeze(-1)).half()

        k_q_cpu = k_q.detach().cpu()
        k_sc_cpu = k_sc.detach().cpu()
        v_cpu = v_scaled.detach().cpu()
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(k_q_cpu) + tensor_nbytes(k_sc_cpu) + tensor_nbytes(v_cpu)

        if layer_idx not in self._df_arch:
            cap = max(512, min(self.max_archive_entries, T * 2))
            self._df_arch[layer_idx] = {
                "K_q": torch.empty(B, H, cap, dk, dtype=torch.int8, device="cpu"),
                "K_s": torch.empty(B, H, cap, 1, dtype=torch.float16, device="cpu"),
                "V": torch.empty(B, H, cap, dv, dtype=torch.float16, device="cpu"),
                "len": 0,
                "cap": cap,
            }
        arch = self._df_arch[layer_idx]
        cur_len = arch["len"]
        add_n = min(T, self.max_archive_entries - cur_len)
        if add_n > 0:
            if cur_len + add_n > arch["cap"]:
                new_cap = min(self.max_archive_entries, max(arch["cap"] * 2, cur_len + add_n))
                nKq = torch.empty(B, H, new_cap, dk, dtype=torch.int8, device="cpu")
                nKs = torch.empty(B, H, new_cap, 1, dtype=torch.float16, device="cpu")
                nV = torch.empty(B, H, new_cap, dv, dtype=torch.float16, device="cpu")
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
        if M == 0:
            return o_df

        # 2. Strict-causal INT8 key search in System RAM (0 bytes GPU VRAM growth!)
        q_cpu = q_hat.detach().cpu()  # (B, H, T, dk)
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(q_cpu)

        K_all = arch["K_q"][:, :, :M].float() * arch["K_s"][:, :, :M].float()  # (B, H, M, dk) CPU
        sim = torch.matmul(q_cpu, K_all.transpose(-1, -2))  # (B, H, T, M) CPU

        # Enforce strict causality when T > 1: token i in this call sits at archive index (cur_len + i)
        if T > 1 and add_n > 0:
            q_pos = torch.arange(T).unsqueeze(1) + cur_len   # (T, 1)
            k_pos = torch.arange(M).unsqueeze(0)             # (1, M)
            causal_mask = k_pos <= q_pos                     # (T, M)
            sim = sim.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), -1e9)

        k_ret = min(self.top_k, M)
        top_s_cpu, top_i_cpu = torch.topk(sim, k=k_ret, dim=-1)  # (B, H, T, k_ret)

        # Fetch ONLY top-k values from Tier-3 System RAM -> GPU over PCIe!
        V_all = arch["V"][:, :, :M]  # (B, H, M, dv) FP16 CPU
        flat_idx = top_i_cpu.reshape(B, H, T * k_ret).unsqueeze(-1).expand(-1, -1, -1, dv)
        V_ret_cpu = torch.gather(V_all, dim=2, index=flat_idx).reshape(B, H, T, k_ret, dv)

        top_s_gpu = top_s_cpu.to(device, non_blocking=False)
        V_ret_gpu = V_ret_cpu.to(device, non_blocking=False).float()
        self.telemetry.pcie_h2d_bytes += tensor_nbytes(V_ret_cpu) + tensor_nbytes(top_s_cpu)
        self.telemetry.archive_hits += T

        # 3. Confidence-gated blend into DeltaFlow readout
        w_top = F.softmax(top_s_gpu / self.temp, dim=-1)  # (B, H, T, k_ret)
        o_arch = torch.einsum("bhtk,bhtkd->bhtd", w_top, V_ret_gpu)
        sim_conf = torch.sigmoid((top_s_gpu[..., 0:1] - self.sim_threshold) * self.sim_sharpness) * self.blend
        o_comb = (1.0 - sim_conf) * o_df + sim_conf * o_arch

        self.telemetry.reconstruction_time_s += (time.perf_counter() - t0)
        return o_comb

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        ram_b = self._df_archive_ram_bytes(layer_idx) if layer_type == "DF" else 0

        for key, tensor in primary_new.items():
            if key == "occ_s":
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
                continue

            if self.tier1_mode == "lr_tieraware" and layer_type in ("DF", "AV") and tensor.dim() >= 2:
                # Phase-0-guided Tier-Aware Low-Rank + INT8 on low-rank DF/AV, INT8 on full-rank SC
                m, n = tensor.shape[-2], tensor.shape[-1]
                rank = max(1, int(round(min(m, n) * self.rank_ratio)))
                U_f, V_f = low_rank_decompose(tensor, rank=rank, method="svd")
                qU = quantize_tensor(U_f.to(tensor.dtype), mode="int8", group_size=self.group_size)
                qV = quantize_tensor(V_f.to(tensor.dtype), mode="int8", group_size=self.group_size)
                payload[key] = ("lr", qU, qV, tensor.dtype)
                prim_gpu_b += qU.nbytes() + qV.nbytes()
            else:
                qt = quantize_tensor(tensor, mode="int8", group_size=self.group_size)
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()

        return payload, prim_gpu_b, ram_b, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            if item[0] == "direct":
                out[key] = dequantize_tensor(item[1])
            else:
                _, qU, qV, orig_dtype = item
                rec = torch.matmul(
                    dequantize_tensor(qU).float(),
                    dequantize_tensor(qV).float().transpose(-1, -2),
                )
                out[key] = rec.to(orig_dtype)
        return out


# ---------------------------------------------------------------------------
# Co-Trained Learnable Archive Gate: Strict O(1) GPU + Tier-3 CPU System RAM Manager
# ---------------------------------------------------------------------------


class CoTrainedSystemRAMArchiveManager(BaseStateManager):
    """Inference StateManager for Co-Trained Archive-Gated DeltaStream.

    - Tier-1 Active Recurrent State (DF.S, SC.W, AV.K_s/V_s) lives in fixed O(1) GPU VRAM
      (in 'bf16', 'int8' [E5], or 'lr_tieraware' [E8] compressed precision).
    - Tier-3 Long-Range Archive (INT8 QAKS keys + FP16 values) lives STRICTLY in CPU System RAM
      (0 bytes of GPU VRAM growth as context length T scales!).
    - On each chunk or single-token decode step, searches valid causal archive entries
      `j <= pos - min_lag` in CPU System RAM and transfers ONLY the top-k matched values
      over PCIe to GPU, feeding DeltaFlow's co-trained retrieval gate with exact QAT parity.
    """

    supports_co_archive = True
    supports_df_archive = False
    supports_av_archive = False

    def __init__(
        self,
        tier1_mode: str = "int8",  # 'bf16', 'int8', or 'lr_tieraware'
        rank_ratio: float = 0.35,
        max_archive_entries: int = 16384,
        group_size: int = 32,
    ):
        super().__init__(target_tiers=("DF", "SC", "AV"))
        self.tier1_mode = tier1_mode
        self.rank_ratio = rank_ratio
        self.max_archive_entries = max_archive_entries
        self.group_size = group_size
        self.name = f"CoTrain_RAM_{tier1_mode}"
        self._arch: Dict[int, Dict[str, Any]] = {}

    def reset(self) -> None:
        super().reset()
        self._arch.clear()

    def get_layer_archive_len(self, layer_idx: int) -> int:
        if layer_idx not in self._arch:
            return 0
        return int(self._arch[layer_idx]["len"])

    def _layer_archive_ram_bytes(self, layer_idx: int) -> int:
        if layer_idx not in self._arch:
            return 0
        a = self._arch[layer_idx]
        M = a["len"]
        if M == 0:
            return 0
        return (
            tensor_nbytes(a["K_q"][:, :, :M, :])
            + tensor_nbytes(a["K_s"][:, :, :M, :])
            + tensor_nbytes(a["V"][:, :, :M, :])
        )

    def co_archive_retrieve_and_store(
        self,
        layer_idx: int,
        q_hat: torch.Tensor,    # (B, H, T, dk) fp32 GPU
        k_tilde: torch.Tensor,  # (B, H, T, dk) fp32 GPU
        v_f32: torch.Tensor,    # (B, H, T, dv) fp32 GPU
        topk: int = 8,
        min_lag: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t0 = time.perf_counter()
        B, H, T, dk = q_hat.shape
        dv = v_f32.shape[-1]
        device = q_hat.device

        # 1. Quantize incoming k_tilde -> INT8 and v -> FP16 and offload to CPU System RAM
        amax = k_tilde.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        k_sc = (amax / 127.0).half()
        k_q = torch.round(k_tilde.detach() / k_sc.float()).clamp(-127, 127).to(torch.int8)
        v_h = v_f32.detach().half()

        k_q_cpu = k_q.cpu()
        k_sc_cpu = k_sc.cpu()
        v_cpu = v_h.cpu()
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(k_q_cpu) + tensor_nbytes(k_sc_cpu) + tensor_nbytes(v_cpu)

        if layer_idx not in self._arch:
            cap = max(512, min(self.max_archive_entries, T * 2))
            self._arch[layer_idx] = {
                "K_q": torch.empty(B, H, cap, dk, dtype=torch.int8, device="cpu"),
                "K_s": torch.empty(B, H, cap, 1, dtype=torch.float16, device="cpu"),
                "V": torch.empty(B, H, cap, dv, dtype=torch.float16, device="cpu"),
                "len": 0,
                "cap": cap,
            }

        arch = self._arch[layer_idx]
        cur_len = arch["len"]
        add_n = min(T, self.max_archive_entries - cur_len)
        if add_n > 0:
            if cur_len + add_n > arch["cap"]:
                new_cap = min(self.max_archive_entries, max(arch["cap"] * 2, cur_len + add_n))
                nKq = torch.empty(B, H, new_cap, dk, dtype=torch.int8, device="cpu")
                nKs = torch.empty(B, H, new_cap, 1, dtype=torch.float16, device="cpu")
                nV = torch.empty(B, H, new_cap, dv, dtype=torch.float16, device="cpu")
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
        global_pos = torch.arange(T, device="cpu") + cur_len  # (T,)
        valid_cpu = (global_pos >= min_lag).float()           # (T,)

        if float(valid_cpu.sum().item()) == 0.0:
            dummy_sim = torch.zeros(B, H, T, 1, device=device, dtype=torch.float32)
            dummy_v = torch.zeros(B, H, T, 1, dv, device=device, dtype=torch.float32)
            valid_gpu = torch.zeros(1, 1, T, 1, device=device, dtype=torch.float32)
            self.telemetry.reconstruction_time_s += (time.perf_counter() - t0)
            return dummy_sim, dummy_v, valid_gpu

        # 2. CPU System RAM INT8 Key Search (strictly j <= global_pos - min_lag)
        q_cpu = q_hat.detach().cpu()  # (B, H, T, dk)
        self.telemetry.pcie_d2h_bytes += tensor_nbytes(q_cpu)

        if T == 1:
            # Fast single-token decode path: slice ONLY valid prefix 0 .. cur_len - min_lag!
            m_valid = min(M, int(cur_len - min_lag + 1))
            K_val = arch["K_q"][:, :, :m_valid].float() * arch["K_s"][:, :, :m_valid].float()
            sim = torch.matmul(q_cpu, K_val.transpose(-1, -2))  # (B, H, 1, m_valid)
            k_take = min(topk, m_valid)
            top_s_cpu, top_i_cpu = torch.topk(sim, k=k_take, dim=-1)
            V_val = arch["V"][:, :, :m_valid]
            idx_e = top_i_cpu.reshape(B, H, k_take).unsqueeze(-1).expand(-1, -1, -1, dv)
            V_ret_cpu = torch.gather(V_val, dim=2, index=idx_e).reshape(B, H, 1, k_take, dv)

            # Pad with -1e4 if m_valid < min(topk, M) to match full-sequence QAT softmax exactly
            k_target = min(topk, M)
            if k_take < k_target:
                pad_k = k_target - k_take
                top_s_cpu = F.pad(top_s_cpu, (0, pad_k), value=-1e4)
                V_ret_cpu = F.pad(V_ret_cpu, (0, 0, 0, pad_k), value=0.0)
        else:
            K_all = arch["K_q"][:, :, :M].float() * arch["K_s"][:, :, :M].float()
            sim = torch.matmul(q_cpu, K_all.transpose(-1, -2))  # (B, H, T, M)
            j_idx = torch.arange(M).unsqueeze(0)                # (1, M)
            t_lim = (global_pos - min_lag).unsqueeze(1)         # (T, 1)
            mask = j_idx <= t_lim                               # (T, M)
            sim = sim.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e4)
            invalid_rows = (global_pos < min_lag)
            if invalid_rows.any():
                sim[:, :, invalid_rows, 0] = 0.0
            k_eff = min(topk, M)
            top_s_cpu, top_i_cpu = torch.topk(sim, k=k_eff, dim=-1)
            V_all = arch["V"][:, :, :M]
            flat_idx = top_i_cpu.reshape(B, H, T * k_eff).unsqueeze(-1).expand(-1, -1, -1, dv)
            V_ret_cpu = torch.gather(V_all, dim=2, index=flat_idx).reshape(B, H, T, k_eff, dv)

        # 3. Transfer ONLY top-k retrieved values & scores over PCIe to GPU
        top_s_gpu = top_s_cpu.to(device, non_blocking=False)
        V_ret_gpu = V_ret_cpu.to(device, non_blocking=False).float()
        valid_gpu = valid_cpu.to(device, non_blocking=False).view(1, 1, T, 1)
        self.telemetry.pcie_h2d_bytes += (
            tensor_nbytes(V_ret_cpu) + tensor_nbytes(top_s_cpu) + tensor_nbytes(valid_cpu)
        )
        self.telemetry.archive_hits += int(valid_cpu.sum().item())
        self.telemetry.reconstruction_time_s += (time.perf_counter() - t0)
        return top_s_gpu, V_ret_gpu, valid_gpu

    def _compress_primary(self, layer_idx, layer_type, primary_prev, primary_new, step_idx):
        payload: Dict[str, Any] = {}
        prim_gpu_b = 0
        ram_b = self._layer_archive_ram_bytes(layer_idx) if layer_type == "DF" else 0

        for key, tensor in primary_new.items():
            if self.tier1_mode == "bf16":
                qt = quantize_tensor(tensor, mode="bf16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
            elif key == "occ_s":
                qt = quantize_tensor(tensor, mode="fp16")
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()
            elif self.tier1_mode == "lr_tieraware" and layer_type in ("DF", "AV") and tensor.dim() >= 2:
                m, n = tensor.shape[-2], tensor.shape[-1]
                rank = max(1, int(round(min(m, n) * self.rank_ratio)))
                U_f, V_f = low_rank_decompose(tensor, rank=rank, method="svd")
                qU = quantize_tensor(U_f.to(tensor.dtype), mode="int8", group_size=self.group_size)
                qV = quantize_tensor(V_f.to(tensor.dtype), mode="int8", group_size=self.group_size)
                payload[key] = ("lr", qU, qV, tensor.dtype)
                prim_gpu_b += qU.nbytes() + qV.nbytes()
            else:
                qt = quantize_tensor(tensor, mode="int8", group_size=self.group_size)
                payload[key] = ("direct", qt)
                prim_gpu_b += qt.nbytes()

        return payload, prim_gpu_b, ram_b, 0

    def _reconstruct_primary(self, layer_idx, layer_type, payload):
        out: Dict[str, torch.Tensor] = {}
        for key, item in payload.items():
            if item[0] == "direct":
                out[key] = dequantize_tensor(item[1])
            else:
                _, qU, qV, orig_dtype = item
                rec = torch.matmul(
                    dequantize_tensor(qU).float(),
                    dequantize_tensor(qV).float().transpose(-1, -2),
                )
                out[key] = rec.to(orig_dtype)
        return out
