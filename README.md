# DeltaStream State Compression, Archive Co-Training & Fujitsu PHOTON Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25119924.svg)](https://doi.org/10.5281/zenodo.25119924)

- **Preprint (English PDF)**: [`preprint/DeltaStream_State_Archive_Preprint_en.pdf`](preprint/DeltaStream_State_Archive_Preprint_en.pdf) ([Typst Source](preprint/DeltaStream_State_Archive_Preprint_en.typ))
- **Preprint (日本語版 PDF)**: [`preprint/DeltaStream_State_Archive_Preprint_ja.pdf`](preprint/DeltaStream_State_Archive_Preprint_ja.pdf) ([Typst Source](preprint/DeltaStream_State_Archive_Preprint_ja.typ))
- **Zenodo Record / DOI**: [`10.5281/zenodo.25119924`](https://doi.org/10.5281/zenodo.25119924) — Author: **Zzzz...**

Controlled empirical benchmark comparing four long-context autoregressive LLM architectures on consumer GPU hardware (NVIDIA GeForce RTX 4060, 8 GB VRAM):

1. **RoPE Transformer (`MHA` / `GQA`)** — Horizontal $O(T)$ KV-cache baseline.
2. **Original DeltaStream ([Zenodo: 25099160](https://zenodo.org/records/25099160))** — 3-tier strict-$O(1)$-VRAM recurrent architecture (`DeltaFlow` [QAKS-GDN + Chunkwise-WY + StateFlow] + `SynapseCore` [1-Step Newton-Schulz Elastic TTT] + `AnchorVault` [Surprise-Gated Slot Memory]).
3. **DeltaStream + State Compression (`E1`–`E8`) & Archive-Aware Retrieval Gate Co-Training (`Shared-QK` / `Decoupled-QK` + System-RAM Tier-3)** — Strict $O(1)$ GPU VRAM (`85.1 KB` at 3.3M / `0.81 MB` at 128M) paired with INT8/FP16 System-RAM associative archiving.
4. **Fujitsu PHOTON ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))** — Multi-resolution vertical hierarchical autoregressive architecture (`L=2`, `(4,4)` & `(2,2)`, `HierGen` & `RecGen`).

![Cross-Paradigm Evaluation Summary](results/plots/fig6_photon_comparison.png)

---

## Key Empirical Findings

| Paradigm (`128M / 16L` & Matched `3.3M` / `700k` Tasks) | GPU State / KV (`@128k`) | `128k` Decode Speed | Byte-LM BPC (`T=2048`) | Saturated MQAR (`kv=128`) | Multi-Query DE State-TPM (`B=16`) |
|---|---:|---:|---:|---:|---:|
| **RoPE Transformer (`MHA`)** | `6,442.4 MB` ($O(T)$) | `7.7 tok/s` | `2.2769` | `1.6%` *(RoPE OOD)* | `218.2 K tok/s/GiB` (`1.0x`) |
| **Original DeltaStream (`B0`)** | **`1.22 MB` ($O(1)$)** | `18.8 tok/s` | `1.9753` | `16.7%` *(capacity wall)* | `9,849.1 K tok/s/GiB` (`45.1x`) |
| **DeltaStream + `Decoupled-CoTrain` / `E8-DF-Retain`** | **`0.81 MB` ($O(1)$ GPU)** | `15.2 tok/s` | **`1.9555` (Best)** | **`100.0%` (Exact)** | `6,521.3 K tok/s/GiB` (`29.9x`) |
| **Fujitsu PHOTON `2x2` (`HierGen`)** | `1,208.1 MB` ($O(T/2)$) | `92.4 tok/s` | `2.9970` | `24.5%` *(`100%` @ meta-bnd)* | `3,365.4 K tok/s/GiB` (`15.4x`) |
| **Fujitsu PHOTON `4x4` (`RecGen`)** | `100.9 MB` ($O(T/16)$, **1/64 TF**) | **`271.0 tok/s` (Best)** | `3.6797` (`Hier`: `3.2290`) | `2.0%` | **`94,244.3 K tok/s/GiB` (`431.9x`)** |

Full experimental tables, ablations, and architectural diagnostics are documented in **[results/experiment_report.md](results/experiment_report.md)**.

---

## Scale-Up Validation: Qwen4-35B-A3B (Base vs Abliterated) DF-Retain & DF-Retrain

We scaled Phase 4 (`E5/E8-DF-Retain`) and Phase 5 (`DF-Retrain`: Decoupled-QK + Scale-Matched Archive Retrieval Gate) to the 57B-total / 35B-A3B hybrid MoE model **`Qwen/Qwen4-35B-A3B`** (30 Gated DeltaNet layers + 10 Qwen Sparse Attention layers) and its refusal-ablated counterpart **`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated`** (layers 3–31 output projections) on an RTX PRO 6000 Blackwell (96 GB VRAM, PLE CPU offload):

- **Pareto Dominance at 35B-A3B Scale**: With only 30 steps of frozen-base `DF-Retrain` (64.9M adapter params = `0.11%` of total weights, `130 MB`), strict $O(1)$ GPU state compression (`E8-RAM-SVD32`: **`8.36 MB`**, **7.52× smaller** than uncompressed `62.91 MB`) + CPU System-RAM archiving improves long-context PPL over uncompressed `B0` on both models (**Base `12.49 → 12.16`**, **Abliterated `12.61 → 12.25`**) with `100%` (3/3) multi-needle recall.
- **High-Rank Spectral Diffusion & Deep-Layer Amplification**: Although static abliteration weight diffs $\Delta W$ are `99.80%–99.86%` Rank-1 (`~3.6%` relative norm), Gated DeltaNet recurrence diffuses $\Delta S$ into a **1.7×–1.8× higher effective rank** (`42–47 / 128`) and amplifies state divergence up to **`82.1%`** in weight-identical deep layers (`L32–L38`).
- **Mirror-Inversion Law in Backward Retraining**: While forward state diffs are strictly `0%` in identical shallow layers (`L0–L2`) and peak in `L32–L38`, backward-propagated gradients traverse all 29 abliterated Jacobians (`L31 → L3`), causing **`L0–L2` to exhibit the largest adapter gate divergence** (`step-1 grad rel=1.031`, `final gate_proj rel=0.889`, `cos=0.599`), whereas Decoupled-QK lexical keys stay **`99.3%` aligned** across all 30 layers.

![Qwen4-35B-A3B Mirror-Inversion Law](experiments/qwen4_35b_a3b/results/plots/fig4_mirror_inversion_backward_vs_forward.png)

- **Full Report & Data**: [`experiments/qwen4_35b_a3b/results/experiment_report.md`](experiments/qwen4_35b_a3b/results/experiment_report.md)
- **Code & Plots**: [`experiments/qwen4_35b_a3b/`](experiments/qwen4_35b_a3b/)
- **Trained Adapter Weights (Base & Abliterated, 130 MB each)**: GitHub Release [`v0.2-qwen4-df-retrain`](https://github.com/Zzzz-o-o-o/deltastream-state/releases/tag/v0.2-qwen4-df-retrain)

---

## Repository Structure

- `src/`
  - `common.py` — `RMSNorm`, `SwiGLU`, `RoPE`, `ModelConfig`, and CUDA VRAM / timing utilities.
  - `transformer.py` — Matched `RoPETransformerLM` (`MHA` & `GQA`) with explicit `TransformerKVCache`.
  - `deltastream.py` — `DeltaStreamLM` (`DeltaFlowMixer`, `SynapseCoreMixer`, `AnchorVaultMixer`, plus optional Co-Trained `Shared-QK` / `Decoupled-QK` Archive Gate).
  - `state_compression.py` — State managers `B0`, `E1`–`E8`, `DeltaFlowHierarchicalArchiveManager` (`E5/E8-DF-Retain`), and `CoTrainedSystemRAMArchiveManager`.
  - `photon.py` — Fujitsu `PhotonLM` (`L=2` Bottom-Up Encoder, Top-Down Bounded-Attention Parallel Decoder, Recursive Consistency Loss, `HierGen`, and `RecGen`).
  - `datasets.py` & `metrics.py` — `TinyShakespeare` byte-LM loader, leak-free `MQARGenerator`, and fidelity/quality metrics.
- `scripts/`
  - Verification suites: `verify_core.py`, `verify_cotrain_archive.py`, `verify_photon.py`
  - Benchmark runners: `train_models.py`, `train_mqar_fair.py`, `run_phase0.py`, `run_phase1_2_3.py`, `run_phase4_longctx.py`, `run_df_archive_eval.py`, `run_cotrain_lm_experiment.py`, `run_decoupled_cotrain.py`, `run_photon_lm_experiment.py`, `run_photon_mqar_and_scaling.py`
  - Plotting & preprint compiler scripts: `generate_plots.py`, `plot_cotrain_results.py`, `plot_photon_comparison.py`, `compile_preprints.py`
- `preprint/`
  - `DeltaStream_State_Archive_Preprint_en.typ` / `.pdf` — English academic preprint (`DOI: 10.5281/zenodo.25119924`).
  - `DeltaStream_State_Archive_Preprint_ja.typ` / `.pdf` — Japanese academic preprint (`DOI: 10.5281/zenodo.25119924`).
- `results/`
  - `experiment_report.md` — Comprehensive Japanese technical report covering Phases 0–6.
  - `*.json`, `*.csv`, and `plots/fig1_*.png` .. `plots/fig6_*.png` — Raw benchmark measurements and figures.

---

## Quick Start & Verification

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify strict causality (future_leak == 0) & streaming decode parity across all architectures
python scripts/verify_core.py
python scripts/verify_cotrain_archive.py
python scripts/verify_photon.py

# 2. Run controlled benchmarks
python scripts/train_models.py
python scripts/run_phase0.py
python scripts/run_phase1_2_3.py
python scripts/train_mqar_fair.py
python scripts/run_phase4_longctx.py
python scripts/run_df_archive_eval.py
python scripts/run_cotrain_lm_experiment.py
python scripts/run_decoupled_cotrain.py
python scripts/run_photon_lm_experiment.py
python scripts/run_photon_mqar_and_scaling.py
```

---

## Citation & References

```bibtex
@misc{zzzz2026deltastream_state_archive,
  author       = {Zzzz...},
  title        = {Overcoming the O(1)-State Capacity Wall in Constant-Memory Sequence Models: State Compression, Decoupled-Key System-RAM Archive Co-Training, and Cross-Paradigm Benchmarking against Transformers and PHOTON},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25119924},
  url          = {https://doi.org/10.5281/zenodo.25119924}
}
```

- **DeltaStream**: *DeltaStream: A Three-Tier O(1)-State Sequence Architecture with Tied-Key Iterative Depth*, Zenodo Preprint [`10.5281/zenodo.25099160`](https://zenodo.org/records/25099160).
- **PHOTON**: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai (Fujitsu Limited / RIKEN / Institute of Science Tokyo / Tokai University), *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, [`arXiv:2512.20687`](https://arxiv.org/abs/2512.20687) (2026).
