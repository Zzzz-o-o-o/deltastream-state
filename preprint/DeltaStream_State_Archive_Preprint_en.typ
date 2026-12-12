// English Academic Preprint (Typst 0.15)
// Author: Zzzz...

#set document(
  title: "Overcoming the O(1)-State Capacity Wall in Constant-Memory Sequence Models: State Compression, Decoupled-Key System-RAM Archive Co-Training, and Cross-Paradigm Benchmarking against Transformers and PHOTON",
  author: "Zzzz...",
)

#let accent = rgb("#1e40af")
#let accent_soft = rgb("#eff6ff")
#let border_col = rgb("#cbd5e1")
#let muted = rgb("#475569")
#let row_alt = rgb("#f8fafc")

#set page(
  paper: "a4",
  margin: (x: 17.5mm, y: 19mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: muted, font: ("Segoe UI", "Arial"))
      #grid(
        columns: (1fr, auto),
        align: (left, right),
        [Overcoming the $O(1)$-State Capacity Wall in Constant-Memory Sequence Models],
        [Zzzz... · DOI: #link("https://doi.org/10.5281/zenodo.25119924")[10.5281/zenodo.25119924]],
      )
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + border_col)
    ]
  },
  footer: context {
    set text(size: 8.5pt, fill: muted, font: ("Segoe UI", "Arial"))
    align(center)[
      #counter(page).display("1 / 1", both: true)
    ]
  },
)

#set text(
  font: ("Libertinus Serif", "Times New Roman"),
  size: 9.8pt,
  lang: "en",
  fill: rgb("#0f172a"),
)

#set par(
  justify: true,
  leading: 0.62em,
  spacing: 0.95em,
)

#show heading: it => {
  set text(font: ("Segoe UI", "Arial"), fill: rgb("#0f172a"), weight: "bold")
  if it.level == 1 {
    v(0.85em)
    block(below: 0.55em)[
      #text(size: 12.2pt, fill: accent)[#it.body]
      #v(-4pt)
      #line(length: 100%, stroke: 0.5pt + rgb("#dbeafe"))
    ]
  } else if it.level == 2 {
    v(0.65em)
    block(below: 0.45em)[
      #text(size: 10.4pt, fill: rgb("#1e293b"))[#it.body]
    ]
  } else {
    v(0.45em)
    block(below: 0.35em)[
      #text(size: 9.8pt)[#it.body]
    ]
  }
}

#show raw: set text(font: ("Consolas", "Courier New"), size: 8.5pt)

#let callout(title, body, col: accent, bg: accent_soft) = block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 3pt,
  fill: bg,
  stroke: (left: 3pt + col, rest: 0.45pt + border_col),
  above: 0.75em,
  below: 0.85em,
)[
  #text(font: ("Segoe UI", "Arial"), weight: "bold", size: 9pt, fill: col)[#title.] #h(3pt) #body
]

#let booktable(columns: auto, align_spec: auto, ..cells) = {
  set text(size: 8.1pt, font: ("Segoe UI", "Arial"))
  table(
    columns: columns,
    align: align_spec,
    inset: (x: 5pt, y: 4.2pt),
    stroke: (x, y) => (
      top: if y == 0 { 1.1pt + rgb("#0f172a") } else if y == 1 { 0.65pt + rgb("#334155") } else { 0pt },
      bottom: 0.35pt + rgb("#e2e8f0"),
    ),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if calc.even(y) { row_alt } else { white },
    ..cells,
  )
}

// -------------------- TITLE BLOCK --------------------
#align(center)[
  #set par(justify: false)
  #set text(hyphenate: false)
  #text(font: ("Segoe UI", "Arial"), size: 15.6pt, weight: "bold", fill: rgb("#0f172a"))[
    Overcoming the $O(1)$-State Capacity Wall in Constant-Memory Sequence Models:
  ]
  #v(2pt)
  #text(font: ("Segoe UI", "Arial"), size: 11.8pt, weight: "semibold", fill: accent)[
    State Compression, Decoupled-Key System-RAM Archive Co-Training, and \
    Cross-Paradigm Benchmarking against Transformers and PHOTON
  ]
  #v(8pt)
  #text(font: ("Segoe UI", "Arial"), size: 10.8pt, weight: "bold", fill: rgb("#1e293b"))[
    Zzzz...
  ]
  #v(3pt)
  #text(font: ("Segoe UI", "Arial"), size: 8.5pt, fill: muted)[
    Preprint · December 2026 · Unified PyTorch `2.11.0+cu128` Controlled Evaluation on NVIDIA GeForce RTX 4060 (8 GB) \
    DOI: #link("https://doi.org/10.5281/zenodo.25119924")[`10.5281/zenodo.25119924`] · Code & Data: #link("https://github.com/Zzzz-o-o-o/deltastream-state")[`https://github.com/Zzzz-o-o-o/deltastream-state`]
  ]
]

#v(6pt)

// -------------------- ABSTRACT --------------------
#block(
  width: 100%,
  inset: (x: 12pt, y: 10pt),
  radius: 4pt,
  fill: rgb("#f8fafc"),
  stroke: (left: 3.2pt + accent, rest: 0.5pt + border_col),
)[
  #text(font: ("Segoe UI", "Arial"), size: 8.8pt, weight: "bold", fill: accent)[ABSTRACT]
  #v(3pt)
  #set text(size: 9.1pt)
  Constant-state $O(1)$ sequence architectures such as *DeltaStream* (`kv_layers = 0`) eliminate the $O(L dot T dot d_"kv")$ KV-cache memory and bandwidth wall of standard Transformers (`1.22 MB` constant vs. `6,442.4 MB` at `128M` scale, $T = 128"k"$). However, compressing arbitrarily long histories into a fixed-dimensional recurrent state imposes a fundamental *information-theoretic capacity wall*: on converged English language modeling (`TinyShakespeare`, $approx 3.3"M"$ parameters, $T = 256$), original 3-tier DeltaStream trails a matched RoPE Transformer (`2.1673` vs. `2.0977` BPC), and on capacity-saturated Multi-Query Associative Recall (`MQAR`, $approx 700"k"$ parameters), exact recall collapses from `99.2%` (`kv = 16`) to `43.8%` (`kv = 64`) and `16.7%` (`kv = 128`), falling further to `12.5%` under `N = 512 > N_s = 64` multi-needle oversaturation at $T = 32"k"$.

  In this work, we conduct a six-phase controlled empirical study on consumer GPU hardware (RTX 4060, 8 GB VRAM) to resolve this accuracy-memory dilemma and position our findings against both horizontal $O(T)$ Transformers and Fujitsu's vertical multi-rate hierarchical model *PHOTON* (`arXiv:2512.20687`). First, *Phase 0 structural anatomy* demonstrates that DeltaStream's recurrent state occupies only `0.369%–0.783%` of peak inference VRAM (`1.22 MB / 340.7 MB` at `128M`) and exhibits strong tier-wise spectral dichotomy: extreme low rank in `DeltaFlow` ($"effRank" = 2.97–4.32 \/ 32$, `SVD@50%` $= 99.8%–100%$) and `AnchorVault` ($1.66–2.21$), versus high rank in `SynapseCore` ($25.44 \/ 32$) enforced by 1-step Newton-Schulz orthogonalization. Second, across a *38-condition state-compression benchmark* (`B0` vs. `E1–E8`), `E1-INT8` (`1.55x`, $"KLD" = 0.0001$, `64/64` exact generation parity), tier-aware `E4-TierAware-DF_AV` (`1.95x`, `13x` lower NMSE than uniform SVD), and `E5-Compress-INT4+RAM` (`2.19x`, $"KLD" = 0.0000$) dominate the Pareto frontier, whereas 4-bit quantization (`E1-INT4`) severely degrades associative recall (`88.8%` $->$ `43.8%`) despite minimal LM perplexity loss. Third, layer-knockout ablation reveals that associative bindings reside in `DeltaFlow`'s unit-norm QAKS stream ($tilde(k)_t, beta_t v_t$); archiving this stream to CPU System RAM in INT8/FP16 (*`E5/E8-DF-Retain`*) restores *`100.0%` zero-retraining recall across all saturated regimes* (`kv = 16..128, dist = 512` and `N = 512, T = 32k`) while shrinking GPU state by `37%` (`171.5 KB` constant, `56x` smaller than Transformer KV). Fourth, to eliminate post-hoc natural-language BPC degradation (`+0.124` BPC), we introduce *Quantization-Aware Archive Retrieval Gate Co-Training with Decoupled 4-Gram Lexical Keys (`Decoupled-QK`)*, matching a $T = 512$-continued RoPE Transformer (`2.0622` vs. `2.0600` BPC) with fewer parameters (`3.285M` vs. `3.307M` `B0`) and achieving the *best overall long-context BPC at $T = 1024$ and $T = 2048$ (`1.9575 / 1.9555` vs. Transformer `2.0043 / 2.2769`)* at a constant `85.1 KB` GPU state. Finally, controlled benchmarking against *PHOTON* (`4x4` & `2x2`, `HierGen` & `RecGen`) confirms PHOTON `4x4 RecGen`'s unmatched multi-query throughput (`14.07 K tok/s`, `7.8x` Transformer) and State-TPM (`94,244 K tok/s/GiB`, `432x` Transformer; `271 tok/s` and `100.9 MB` KV at `128M`, $T = 128"k"$), while uncovering a *query-blind top-down bottleneck* ($X_g^((2)) in RR^D$) that limits mid-chunk associative recall and fine-grained byte-level modeling—establishing a clear complementary frontier between vertical multi-rate compression and strict-$O(1)$-GPU + Tier-3-RAM recurrent archiving.
]

// -------------------- 1. INTRODUCTION --------------------
= 1. Introduction and Cross-Paradigm Positioning

Autoregressive language modeling over long contexts ($T = 32"k"–128"k"+$ tokens) faces an acute tension between *representational fidelity*, *GPU memory footprint*, and *decode-time memory-bandwidth traffic*. Standard Transformers with Rotary Position Embeddings (RoPE) [1, 2] store an exact token-level key-value (KV) history of size $O(L dot T dot d_"kv")$, causing long-context decoding to become severely memory-bandwidth bound and exhausting 8 GB consumer GPUs by $T = 128"k"$.

Recent architectural proposals attack this bottleneck along two distinct structural axes:
1. *Strict-$O(1)$ Fixed-State Recurrent Models*: *DeltaStream* [3] eliminates self-attention (`kv_layers = 0`) by combining three complementary fixed-state mixers—`DeltaFlow` (Chunkwise-WY Gated DeltaNet [4, 5] with cross-layer `StateFlow`, causal Query-Aligned Key Shift `QAKS`, and `ShortConv` $k=4$), `SynapseCore` (strictly causal 1-step Newton-Schulz Elastic Test-Time Training [6, 7]), and `AnchorVault` (zero-decay surprise-gated slot memory with $N_s = 64$ slots).
2. *Vertical Multi-Rate Hierarchical Autoregression*: Fujitsu's *PHOTON* [8] replaces horizontal token-by-token scanning with a bottom-up hierarchical chunk encoder ($cal(E)^((l)) = cal(F)^((l)) compose cal(C)^((l))$) and top-down bounded-attention chunk-parallel decoders ($cal(D)^((l)) = cal(G)^((l)) compose cal(U)^((l))$), introducing *Recursive Generation (`RecGen`)* to retain only the coarsest top-level KV cache $O(T \/ C_(<= L))$ while decoding $C_1 C_2$ tokens per global update.

Despite their impressive memory savings, a critical scientific question remains unanswered under strictly controlled, single-hardware evaluation: *How severely do fixed-state saturation and hierarchical chunk bottlenecks degrade converged language modeling and exact factual recall, and can a hybrid memory hierarchy retain strict $O(1)$ GPU VRAM without sacrificing Transformer-level accuracy?*

#figure(
  booktable(
    columns: (1.35fr, 0.9fr, 0.9fr, 1.0fr, 1.15fr, 1.25fr),
    align_spec: (left, left, left, left, left, left),
    [*Architecture Paradigm*], [*GPU State / KV*], [*CPU RAM Tier*], [*Decode Step*], [*Byte-LM Fidelity*], [*Saturated Exact Recall*],
    [RoPE Transformer (`MHA`/`GQA`)], [$O(L T d_"kv")$ linear], [$0$], [1 tok / global read], [Strong in-dist; RoPE OOD drop], [Exact in-dist; degrades OOD],
    [Original DeltaStream (`B0`) [3]], [Strict $O(1)$ constant], [$0$], [1 tok / $O(1)$ state], [Stable long-ctx; lags TF \@256], [Collapses when $"kv" > d_k, N > N_s$],
    [DeltaStream + `E1/E4` Compressed], [Strict $O(1)$ ($1.55–1.95 times$ smaller)], [$0$], [1 tok / $O(1)$ state], [`E1-INT8` lossless (`KLD=1e-4`)], [`INT8` intact; `INT4` collapses],
    [*DS + `Decoupled-CoTrain` / `E8-Retain` (Ours)*], [*Strict $O(1)$ (`0.67x` `B0`)*], [$O(T)$ INT8/FP16], [1 tok + gated top-$k$], [*Best long-ctx (`1.9555` BPC)*], [*`100.0%` through `kv=128, N=512`*],
    [Fujitsu PHOTON (`HierGen`) [8]], [$O(sum_l T \/ C_(<= l))$], [$0$], [$C_1 C_2$ tok chunk-parallel], [Chunk-boundary byte penalty], [`100%` \@meta-bnd; low mid-chunk],
    [Fujitsu PHOTON (`RecGen`) [8]], [$O(T \/ C_(<= L))$ (`1/64` TF)], [$0$ *(Enc1 offload)*], [$C_1 C_2$ tok (`432x` TPM)], [Requires stop-grad $alpha = 0.3$], [Query-blind ($2.0–8.8%$)],
  ),
  caption: [Structural taxonomy of the four sequence-modeling paradigms benchmarked under unified PyTorch `2.11+cu128` on RTX 4060 (8 GB).],
)

Table 1 summarizes the structural taxonomy and our empirical findings across all four paradigms. Every model, compression manager, co-training gate, and evaluation harness is implemented from scratch in a unified PyTorch `2.11.0+cu128` codebase with verified zero future leakage (`future_leak = 0.0000e+00`) and exact streaming parity.

// -------------------- 2. PHASE 0 --------------------
= 2. Phase 0: DeltaStream State Anatomy and VRAM Decomposition

Before designing state compression or context-extension algorithms, we decompose total GPU inference memory into model weights, persistent recurrent state, and transient activations/workspaces:
$ M_"total" = M_"weights" + M_"state" + M_"act+ws" $
Evaluating matched 4-layer to 16-layer DeltaStream geometries in BF16 ($B = 1$ single-token decode) on an RTX 4060 (8,188 MiB) reveals a foundational constraint (Table 2): *across all scales from 3.3M to 128M parameters, persistent recurrent state $M_"state"$ accounts for only `0.369%` to `0.783%` of peak GPU VRAM* (`1.22 MB` out of `340.7 MB` at `128M`, versus `6,442.4 MB` for a matched 16-layer MHA Transformer KV cache at $T = 128"k"$—a `5,137x` state reduction). Consequently, compressing existing recurrent states in isolation cannot reduce total single-stream GPU VRAM by more than `< 0.8%`; rather, *the true leverage of state compression is freeing on-GPU budget and pairing with a hierarchical archive to expand effective memory capacity without violating strict $O(1)$ GPU VRAM*.

#figure(
  booktable(
    columns: (1.2fr, 0.75fr, 0.85fr, 1.55fr, 0.9fr, 0.95fr, 0.95fr),
    align_spec: (left, right, right, right, right, right, right),
    [*Scale Config*], [*Params*], [*$M_"weights"$*], [*$M_"state"$ (DF / SC / AV)*], [*State / Peak*], [*TF MHA KV \@128k*], [*KV / State Ratio*],
    [Trained 4L (`d=256`)], [3.31M], [6.61 MB], [127.1 KB (38.5 / 28.0 / 60.6)], [*0.783%*], [0.54 GB], [4,124$times$],
    [Paper 8L (`d=384`)], [31.22M], [62.44 MB], [306.2 KB (173.2 / 42.0 / 90.9)], [*0.430%*], [1.61 GB], [5,137$times$],
    [Paper 12L (`d=576`)], [65.08M], [130.16 MB], [745.3 KB (346.5 / 126.0 / 272.8)], [*0.528%*], [3.62 GB], [4,748$times$],
    [Paper 16L (`d=768`)], [160.37M], [320.74 MB], [1,224.8 KB (693.0 / 168.0 / 363.8)], [*0.369%*], [6.44 GB], [*5,137$times$*],
  ),
  caption: [Phase 0 GPU memory breakdown (`BF16`, $B=1$) across model scales versus matched RoPE Transformer MHA KV-cache at $T=128"k"$.],
)

Next, we profile the temporal, spatial, and spectral dynamics of every state tensor inside a converged 4-layer `DS_LM_3tier` checkpoint (`DF, SC, DF, AV`; $d = 256, H = 4, d_k = 32, d_v = 64, N_s = 64$) over $T = 512$ bytes of held-out English prose (Table 3, Figure 1).

#figure(
  booktable(
    columns: (1.22fr, 0.86fr, 0.64fr, 0.68fr, 1.06fr, 0.80fr, 0.96fr, 0.74fr, 0.74fr, 0.74fr),
    align_spec: (left, left, right, right, right, right, right, right, right, right),
    [*State Tensor*], [*Shape*], [*Bytes*], [*Upd.*], [*$norm(Delta S)_F \/ norm(S)_F$*], [*Autocorr.*], [*EffRank / Max*], [*SVD\@50%*], [*PCA\@50%*], [*DCT\@50%*],
    [`L0_DF_S` (`DeltaFlow`)], [`[1,4,64,32]`], [16,384], [1.00], [*0.7641*], [$-0.205$], [*2.97 / 32*], [*100.0%*], [84.0%], [60.0%],
    [`L1_SC_W` (`SynapseCore`)], [`[1,4,64,32]`], [16,384], [0.06], [*0.0013*], [$+0.000$], [*25.44 / 32*], [78.0%], [64.3%], [50.5%],
    [`L2_DF_S` (`DeltaFlow`)], [`[1,4,64,32]`], [16,384], [1.00], [*0.6196*], [$-0.137$], [*4.32 / 32*], [*99.8%*], [81.1%], [51.1%],
    [`L3_AV_K_s` (`AnchorVault`)], [`[1,4,64,32]`], [16,384], [0.06], [0.0068], [$+0.000$], [*1.66 / 32*], [*100.0%*], [*99.7%*], [54.6%],
    [`L3_AV_V_s` (`AnchorVault`)], [`[1,4,64,64]`], [32,768], [0.06], [0.0155], [$+0.000$], [*2.21 / 64*], [*100.0%*], [*98.6%*], [51.2%],
  ),
  caption: [Layer-wise temporal and spectral statistics of converged `DS_LM_3tier` ($T = 512$ English text).],
)

#figure(
  image("../results/plots/fig1_phase0_anatomy.png", width: 96%),
  caption: [Phase 0 state-to-weight VRAM scaling (left) and per-tier singular-value / basis energy spectra (right).],
)

Three actionable mathematical principles emerge from Table 3:
1. *Spectral Dichotomy across Tiers*: `DeltaFlow` ($"effRank" = 2.97–4.32 \/ 32$) and `AnchorVault` ($1.66–2.21$) concentrate $> 99.8%$ of their Frobenius energy in the top 50% singular vectors, whereas `SynapseCore` maintains *high rank* ($"effRank" = 25.44 \/ 32$) precisely because its 1-step Newton-Schulz update $"NS"_1(hat(G)_c) = 1.5 hat(G)_c - 0.5 hat(G)_c hat(G)_c^top hat(G)_c$ amplifies small singular values toward unity. Applying uniform low-rank SVD across all layers therefore corrupts `SynapseCore`.
2. *Negative Temporal Autocorrelation in `DeltaFlow`*: `DeltaFlow` modifies state aggressively at every token ($norm(Delta S)_F \/ norm(S)_F = 0.62–0.76$) with *negative* lag-1 autocorrelation ($-0.14$ to $-0.21$) caused by Householder reflections $(I - beta_t tilde(k)_t tilde(k)_t^top)$, whereas `SynapseCore` updates only at chunk boundaries ($C = 16$, $"rel" Delta W = 0.0013$).
3. *Failure of Fixed Frequency Bases*: Because learned hidden channels carry no spatial adjacency ordering, fixed Type-II DCT and FFT bases capture only `50.5%–60.0%` of state energy at 50% bandwidth—barely above random projection—whereas data-adaptive SVD and offline PCA capture `81.1%–100.0%`.

// -------------------- 3. PHASES 1-3 --------------------
= 3. Unified State Compression Taxonomy and Pareto Evaluation (E1–E8)

Guided by Phase 0, we implement five state-management families and three composite pipelines under a unified `BaseStateManager` interface with exact byte accounting (including all auxiliary scales, low-rank factors, predictor velocities, error-feedback buffers, and CPU-RAM / PCIe transfers):
- *`E1` (Temporal Delta Quantization)*: Group-wise symmetric INT8, Block-Mixed INT4/INT8, or packed INT4 quantization over state updates/tensors.
- *`E2` (Orthonormal Basis Projection)*: Energy compaction via $C = X B^top$ using DCT-II, FFT, Walsh-Hadamard, or offline calibration PCA bases, retaining fraction $r in (0, 1]$ quantized to INT8.
- *`E3` (Predictive Residual + Error Feedback)*: Exponential moving-average (EMA) velocity predictor $hat(S)_t = S_(t-1) + v_(t-1)$ with error-feedback residual accumulation $r_t = (S_t - hat(S)_t) + e_(t-1)$, $q_t = Q(r_t)$, $e_t = r_t - Q^(-1)(q_t)$.
- *`E4` (Tier-Aware Low-Rank + Sparse Decomposition)*: Approximates low-rank `DeltaFlow` and `AnchorVault` states via $S approx U_r V_r^top + S_"sparse"$ (INT8 factors + top-5% outlier entries) while leaving high-rank `SynapseCore` in INT8 (`E4-TierAware-DF_AV`).
- *`E5` (Three-Tier GPU / Pinned-Buffer / System-RAM Hierarchy)*: Separates fast on-GPU compressed working state (Tier 1) from asynchronous pinned staging (Tier 2) and high-capacity CPU System-RAM storage (Tier 3), operating in either *VRAM-minimization mode (`E5-Compress`)* or *context-retention mode (`E5-Retain`)*.
- *Composite Pipelines (`E6–E8`)*: `E6` (`E1+E2`), `E7` (`E3+E4` predictive low-rank), and `E8` (`E3+E4+E5` full hierarchy).

#figure(
  booktable(
    columns: (1.45fr, 0.78fr, 0.62fr, 0.72fr, 0.78fr, 0.72fr, 0.72fr, 0.68fr, 0.68fr, 1.05fr),
    align_spec: (left, right, right, right, right, right, right, right, right, right),
    [*Method (`DS_LM_3tier`)*], [*GPU State*], [*CR*], [*CPU RAM*], [*State NMSE*], [*KLD*], [*Top-1*], [*BPC*], [*tok/s*], [*Free-Gen 64B (Grd/Smp)*],
    [`T0_LM` (RoPE TF Ref.)], [1,024.0 KB], [—], [0 KB], [—], [—], [—], [1.6536], [117], [—],
    [`B0` (Uncompressed DS)], [127.1 KB], [1.00$times$], [0 KB], [`0.00e+00`], [0.0000], [100.0%], [1.5784], [*78*], [64/64 (100% / 100%)],
    [`E1-INT8` *(Pure-GPU Best)*], [*82.1 KB*], [*1.55$times$*], [0 KB], [`1.17e-04`], [*0.0001*], [*100.0%*], [*1.5784*], [55], [*64/64 (100% / 100%)*],
    [`E1-BlockMixed` (INT4/8)], [67.1 KB], [1.89$times$], [0 KB], [`1.64e-02`], [0.0069], [96.1%], [1.5948], [31], [9/64 (32.8% / 39.1%)],
    [`E1-INT4` (Packed 4-bit)], [58.1 KB], [2.19$times$], [0 KB], [`2.59e-02`], [0.0284], [89.1%], [1.6529], [46], [24/64 (39.1% / 29.7%)],
    [`E2-DCT-r50-INT8`], [56.6 KB], [2.25$times$], [0 KB], [`4.91e-01`], [0.2855], [71.9%], [1.9562], [62], [—],
    [`E2-PCA-r50-INT8`], [56.6 KB], [2.25$times$], [0 KB], [`2.75e-02`], [0.0624], [88.3%], [1.7477], [60], [2/64 (14.1% / 50.0%)],
    [`E3-EMA-INT4-EF`], [121.1 KB], [1.05$times$], [0 KB], [`2.74e-02`], [0.0152], [90.6%], [1.6026], [30], [24/64 (37.5% / 26.6%)],
    [`E4-LR25-INT8` (Uniform)], [52.4 KB], [*2.43$times$*], [0 KB], [`2.52e-02`], [0.0332], [93.0%], [1.6724], [21], [—],
    [`E4-TierAware-DF_AV`], [*65.2 KB*], [*1.95$times$*], [0 KB], [*`1.94e-03`*], [*0.0074*], [*100.0%*], [1.6316], [24], [—],
    [`E5-Compress-INT4+RAM`], [*58.1 KB*], [*2.19$times$*], [96.0 KB], [*`2.97e-20`*], [*0.0000*], [*100.0%*], [*1.5784*], [48], [*64/64 (100% / 100%)*],
    [`E7-LR35-Sp5` (`E3+E4`)], [121.6 KB], [1.05$times$], [0 KB], [`2.12e-02`], [0.0274], [91.4%], [1.6327], [15], [24/64 (40.6% / 20.3%)],
  ),
  caption: [Representative subset of the 38-condition Phase 1–3 benchmark (`DS_LM_3tier`, 128B prefill + 128B 1-token streaming decode, BF16).],
)

#figure(
  image("../results/plots/fig2_phase2_3_pareto.png", width: 96%),
  caption: [Phase 2–3 Pareto frontier of GPU state compression ratio vs. logit KL divergence (left) and streaming decode throughput (right).],
)

Phase 1 lossless checks confirm `0.0000` KLD and `100.0%` Top-1 agreement across all reversible paths. In lossy compression (Table 4, Figure 2), *`E4-TierAware-DF_AV` reduces state NMSE by `13x` (`2.52e-2` $->$ `1.94e-3`) and KLD by `4.5x` over uniform SVD, restoring `100.0%` Top-1 agreement at `1.95x` pure-GPU compression*. Meanwhile, honest byte accounting exposes a crucial pitfall in `E3` and `E7`: storing FP16 EMA velocity and error-feedback tensors consumes nearly all memory saved by 4-bit residual quantization, reducing net compression to `1.05x` while incurring per-token SVD latency (`15 tok/s`). Pure-GPU `E1-INT8` (`1.55x`, `64/64` exact free-generation match) and hybrid `E5-Compress-INT4+RAM` (`2.19x`, $"KLD" = 0.0000$) form the practical Pareto optimum.

// -------------------- 4. PHASE 4 --------------------
= 4. Breaking the Associative Capacity Wall via System-RAM QAKS Archiving

To test whether fixed-state models suffer severe degradation relative to Transformers when factual density exceeds state dimension, we train matched $approx 700"k"$-parameter models (`T0_MQAR`: `698.5k` Pre-Norm RoPE Transformer; `DS_MQAR_3tier`: `705.0k` `DF+SC+AV` with $d_k = 16, d_v = 32, N_s = 32$) to convergence on leak-free MQAR (`kv` $<= 32$), then evaluate zero-shot across saturated loads `kv = 48, 64, 96, 128` and long distractors `dist = 256, 512` ($T <= 801$; Table 5).

Original `B0_DS_3Tier` matches or exceeds `T0_RoPE_TF` in-distribution (`99.2%` vs. `96.3%` at `kv = 16`), *but collapses monotonically once `num_kv` exceeds $d_k = 16$ and $N_s = 32$ (`88.8%` $->$ `65.8%` $->$ `43.8%` $->$ `21.9%` $->$ `16.7%`)*. Furthermore, `E1-INT4`—which appeared benign on LM BPC (`+0.07` BPC)—*suffers a catastrophic `-45.0 pt` recall collapse at `kv = 32` (`88.8%` $->$ `43.8%`)*, proving that aggregate state NMSE does not guarantee associative-recall survival, whereas `E1-INT8` remains intact (`88.4%`).

#callout("Layer-Knockout Discovery and QAKS Stream Archiving")[
  Zeroing individual tiers of converged `DS_MQAR_3tier` reveals that knocking out `L2 AnchorVault` changes recall by only `99.6%` $->$ `98.8%`, whereas knocking out `L0 DeltaFlow` collapses recall to `1.8%`. Thus, gradient descent stores associative bindings almost entirely inside `DeltaFlow`'s unit-norm QAKS key-value stream $(tilde(k)_t, beta_t v_t)$ rather than soft-routed `AnchorVault` slots—explaining why archiving `AnchorVault` alone (`E5_AV_Retain`, `42.3%` at `kv = 64`) fails to prevent saturation.
]

#figure(
  booktable(
    columns: (1.30fr, 1.04fr, 1.04fr, 0.74fr, 0.74fr, 1.04fr, 1.12fr, 1.12fr),
    align_spec: (left, right, right, right, right, right, right, right),
    [*MQAR Condition*], [*`T0_RoPE_TF`*], [*`B0_DS_3Tier`*], [*`E1_INT8`*], [*`E1_INT4`*], [*`E5_AV_Retain`*], [*`E5_DF_Retain`*], [*`E8_DF_Retain`*],
    [`kv=16, d=32 (T=81)`], [96.3% (972KB)], [99.2% (272KB)], [99.0%], [79.3%], [99.4%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=32, d=32 (T=129)`], [89.6% (1.55MB)], [88.8% (272KB)], [88.4%], [*43.8%*], [87.9%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=48, d=64 (T=193)`], [75.4% (2.32MB)], [65.8% (272KB)], [65.3%], [30.1%], [66.0%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=64, d=64 (T=225)`], [35.4%\* (2.70MB)], [43.8% (272KB)], [43.2%], [18.0%], [42.3%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=96, d=64 (T=289)`], [5.4%\* (3.47MB)], [21.9% (272KB)], [21.9%], [11.8%], [20.9%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=128, d=64 (T=353)`], [1.6%\* (4.24MB)], [16.7% (272KB)], [16.6%], [7.8%], [15.9%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=32, d=256 (T=353)`], [34.9%\* (4.24MB)], [87.9% (272KB)], [88.5%], [41.2%], [87.6%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=128, d=512 (T=801)`], [1.8%\* (9.61MB)], [17.0% (272KB)], [—], [—], [—], [*100.0%* (197KB)], [*100.0%* (172KB)],
  ),
  caption: [Phase 4A end-to-end MQAR capacity saturation ($B = 8$ GPU state bytes shown). \*`T0_RoPE_TF` degrades beyond $T approx 193$ due to unseen RoPE positions (trained at $T <= 160$), whereas position-invariant QAKS keys do not extrapolate poorly over distractor length.],
)

Extending `E5/E8` to archive `DeltaFlow`'s causal QAKS keys $tilde(k)_j$ in INT8 and scaled values $beta_j v_j$ in FP16 inside CPU System RAM (`E5_DF_Retain_O1GPU` / `E8_DF_Retain_O1GPU`) while compressing Tier-1 GPU state via `E1-INT8` or `E4-TierAware` (`171.5 KB` constant at $B=8$, `37%` smaller than `B0` and `56x` smaller than `T0_RoPE_TF` at $T = 801$) *restores `100.0%` exact recall across every single condition from `kv = 16` to `kv = 128, dist = 512` with zero retraining* (Table 5, Figure 3 left). Similarly, in an isolated multi-needle oversaturation stress test ($N = 16..512$ needles $> N_s = 64$ slots across $T = 1"k"..32"k"$; Figure 3 right), original `AnchorVault` drops to $64 \/ 512 = 12.5%$, same-VRAM INT4-expanded `ExpAV-256` doubles capacity to `100.0%` through $N = 256$ (`50.0%` at $N = 512$), and `E5-Hierarchical-RAM` sustains *`100.0%` recall at $N = 512, T = 32"k"$ using `8.6 KB` constant GPU state (`952x` smaller than `8,192 KB` Exact KV) plus `85.8 KB` CPU RAM*. Over 4,096 tokens of continuous English text (Figure 4 left), `E1-INT8` exhibits negligible state drift ($"KLD" = 0.0002$, `99.2%` Top-1), and `E5-Compress-RAM` maintains exact $"KLD" = 0.0000$.

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  align: top,
  figure(
    image("../results/plots/fig3_saturation_and_retention.png", width: 100%),
    caption: [MQAR saturation recovery via `E5/E8-DF-Retain` and $N=512$ multi-needle scaling across $T = 1"k"..32"k"$.],
  ),
  figure(
    image("../results/plots/fig4_drift_and_vram_scaling.png", width: 100%),
    caption: [4,096-token continuous LM state-drift stability and 128M RTX 4060 VRAM scaling ($T = 1"k" -> 128"k"$).],
  ),
)

// -------------------- 5. PHASE 5 CO-TRAINING --------------------
= 5. Archive-Aware Retrieval Gate Co-Training (`Decoupled-QK`)

While zero-retraining `E5_DF_Retain` achieves `100.0%` on discrete associative recall, applying heuristic post-hoc top-$k$ archive blending directly to a pre-trained natural-language LM (`PostHoc_E5_DF`) degrades held-out English BPC by `+0.08` to `+0.12` bits/byte (Table 6), because `DeltaFlow`'s recurrent output in continuous prose represents a smooth syntactic superposition that uncalibrated sparse injections perturb.

To unify strict-$O(1)$-GPU natural-language modeling and exact long-range retrieval, we introduce *Quantization-Aware Archive Retrieval Gate Co-Training*:
1. *Local Window Exclusion and Straight-Through INT8/FP16 QAT*: Because `ShortConv` ($k = 4$) and $S_t$ already capture immediate local syntax with full fidelity, we exclude the local window and restrict archive search strictly to causal history $cal(H)_t = {1, dots, t - L_min}$ ($L_min = 4$). Keys and values pass through Straight-Through Estimator (STE) INT8 and FP16 quantizers during training so parallel training matches CPU-RAM streaming inference (`future_leak = 0.0`, $"KLD" = 0.0001$, `100.0%` Top-1 parity).
2. *Scale-Matched Confidence-Gated Interpolation*: Given top-$k$ ($k = 8$) retrieved archive scores $s_(t,m) = chevron.l q_t^"arch", hat(k)_(j_m)^"arch" chevron.r$ ($j_m in cal(H)_t$) and retrieved value mixture $o_t^"arch" = sum_(m=1)^k "softmax"_m (s_(t,m) \/ tau_h) hat(v)_(j_m)$, both recurrent and archive branches are normalized to unit RMS before blending via a context- and similarity-dependent gate initialized closed ($b_h = -3.0$):
   $ g_("arch", t, h) = sigma((W_"ag" x_t)_h + a_h max_(1 <= m <= k) s_(t,m) + b_h), quad o_t = (1 - g_"arch") "RMSNorm"(o_t^"df") + g_"arch" "RMSNorm"_"arch" (o_t^"arch") $
3. *Resolving the Key-Rank Conflict via `Decoupled-QK`*: When sharing `DeltaFlow`'s recurrent QAKS keys (`Shared-QK`, `3.309M`), Phase 0's low-rank recurrence bias ($"effRank" approx 3 \/ 32$) conflicts with the high-rank orthogonal key geometry required for lexical lookup (`effRank` rises only to `5.8 / 32`, penalizing short-offset `pos 0..64` BPC). Introducing a dedicated causal 4-gram Conv1D archive Q/K projection (*`Decoupled-QK`*, reducing SwiGLU `d_ff` from `704` to `656` so total parameters `3.285M` remain *smaller* than `B0_DS_LM` `3.307M`) decouples the two roles: recurrent $S_t$ stays clean for local syntax while archive keys reach high effective rank (`19.8–24.6 / 32`), firing selectively on `23.3%` of tokens (primarily recurring proper nouns and rare stems, yielding up to `+11.68 bits` gain on repeated Shakespeare character/lexical stems such as `"scie[n]"`, `"GREMIO:\nSav[i]"`, and `"Anton[i]"`).

#figure(
  booktable(
    columns: (1.55fr, 0.72fr, 0.82fr, 0.82fr, 0.75fr, 0.75fr, 0.78fr, 0.82fr, 0.92fr),
    align_spec: (left, right, right, right, right, right, right, right, right),
    [*Model (`TinyShakespeare`)*], [*Params*], [*Val `T=256`*], [*Val `T=512`*], [*Cont. `256`*], [*Cont. `512`*], [*Cont. `1024`*], [*Cont. `2048`*], [*GPU State \@1024*],
    [`T0_RoPE_TF` ($T=512$ cont.)], [3.281M], [*2.0977*], [*2.0600*], [*1.9627*], [*1.9489*], [2.0043], [2.2769], [4,096.0 KB ($O(T)$)],
    [`B0_DS_3Tier` ($T=512$ cont.)], [3.307M], [2.1397], [2.1116], [1.9951], [1.9830], [1.9772], [1.9753], [127.1 KB ($O(1)$)],
    [`PostHoc_E5_DF` (Zero-retrain)], [3.307M], [—], [—], [2.0633], [2.0649], [2.0676], [2.0714], [82.1 KB ($O(1)$)],
    [`DS_ArchCoTrain` (`Shared-QK`)], [3.309M], [2.1591], [2.1005], [1.9790], [1.9659], [1.9597], [1.9577], [*82.1 KB* ($O(1)$)],
    [*`DS_DecoupledCoTrain` (Ours)*], [*3.285M*], [*2.1238*], [*2.0622*], [1.9716], [1.9605], [*1.9575*], [*1.9555*], [*85.1 KB* ($O(1)$)],
  ),
  caption: [Phase 5 English Byte-LM convergence (`1,200` steps \@$T=256$ + `400` steps \@$T=512$) and 32,768-byte contiguous multi-length BPC scaling.],
)

#figure(
  image("../results/plots/fig5_cotrain_lm_analysis.png", width: 95%),
  caption: [Archive Gate Co-Training results: learning curves, multi-length BPC scaling ($T = 256..2048$), position-bucket gains at $T = 2048$, and learned gate activation distributions.],
)

As shown in Table 6 and Figure 5, `DS_DecoupledCoTrain` completely eliminates post-hoc degradation (`-0.116 BPC` vs. `PostHoc_E5_DF`), improves over original `B0_DS_3Tier` by `-0.0494` Val BPC at $T = 512$ (`2.0622` vs. `2.1116`, matching `T0_RoPE_TF`'s `2.0600` within `0.0022` BPC), and *achieves the lowest BPC of all architectures at $T = 1024$ (`1.9575`) and $T = 2048$ (`1.9555`; `1.9105` BPC in `pos 1024..2048`)* while holding GPU state strictly constant at `85.1 KB` (`48x` smaller than `T0_RoPE_TF` at $T = 1024$) plus `1,296 KB` CPU System RAM.

// -------------------- 6. PHASE 6 FUJITSU PHOTON --------------------
= 6. Cross-Paradigm Reference Benchmark: Fujitsu PHOTON

To situate constant-state recurrent archiving against vertical multi-resolution autoregression, we implement Fujitsu's *PHOTON* (`L = 2` hierarchy) [8] faithfully to Section 2, Appendix A, and Table 10 (verified exact module-by-module match to Table 10's `646,399,104` parameters on `meta` device, `future_leak = 0.0000e+00`, and `3.58e-7` streaming `HierGen` parity):
- *Bottom-Up Encoder*: Token embedder $E_"enc": cal(V) -> RR^(D_0)$ ($D_0 = D \/ C_1$), concatenation chunker $cal(C)^((1))$, causal LLaMA stack $cal(F)^((1))$ over $M_1 = T \/ C_1$ units, normalized linear chunker $cal(C)^((2))$ (`RMSNorm` + `Linear(C_2 D, D)`), and top-level causal stack $cal(F)^((2))$ over $M_2 = T \/ (C_1 C_2)$ meta-chunks.
- *Top-Down Bounded-Attention Parallel Decoder*: Conditioned strictly causally on the shifted meta-chunk latent $hat(X)_(g-1)^((2))$ (with learned $hat(X)_0^((2)) in RR^D$), converter $cal(U)^((2))$ produces $R_2 = 2$ prefix vectors and local stack $cal(G)^((2))$ autoregressively reconstructs $C_2$ chunk latents $hat(X)_(I_g^((2)))^((1))$. All $C_2$ chunks are then decoded *simultaneously in parallel* by $cal(U)^((1))$ ($R_1 = 2$) and token decoder $cal(G)^((1))$ within strictly bounded attention span $R_1 + C_1$.
- *Stop-Gradient Recursive Consistency & `RecGen`*: During `RecGen`, encoder cache $"KV"^((1))$ and bottom-up weights (`E_enc`, `Enc1`) are discarded after prefill; top-level $"KV"^((2))$ updates directly via $hat(A)_(g+1)^((2)) = cal(C)^((2))(hat(X)_(I_(g+1)^((2)))^((1)))$. Crucially, our ablations uncover an essential implementation requirement for Eq. (1) of [8]: optimizing $cal(L)_"rec" = 1 - cos(hat(X)^((1)), X^((1)))$ at $alpha = 0.3$ *without* a stop-gradient on target $X^((1))$ causes `Enc1` to collapse to a trivial constant vector ($cos = 1.000$, degrading `2x2` BPC to `4.16`). Applying stop-gradient $cal(L)_"rec" = "mean"(1 - cos(hat(X)^((1)), "sg"[X^((1))]))$ prevents collapse ($cos = 0.759$ on `4x4`, $0.535$ on `2x2`), improves `4x4 HierGen` BPC from `3.3249` to `3.2518`, and cuts `RecGen` continuation drift by nearly half (`+0.792` $->$ `+0.454` BPC at $T = 2048$).

#figure(
  booktable(
    columns: (1.78fr, 0.72fr, 0.78fr, 0.78fr, 0.85fr, 0.82fr, 0.92fr, 0.82fr, 0.98fr),
    align_spec: (left, right, right, right, right, right, right, right, right),
    [*Model ($approx$3.3M, $B=16$ PF/DE)*], [*Params*], [*`T=512` BPC*], [*`T=2048` BPC*], [*PF State/KV*], [*PF Thru*], [*PF State-TPM*], [*DE Thru*], [*DE State-TPM*],
    [`T0_RoPE_Transformer`], [3.281M], [*1.9489*], [2.2769], [8,700.0 KB], [1.50 K/s], [180.6], [1.81 K/s], [218.2 (`1.0x`)],
    [`B0_DeltaStream_3Tier`], [3.307M], [1.9830], [1.9753], [127.1 KB], [0.87 K/s], [7,191.6], [1.19 K/s], [9,849.1 (`45.1x`)],
    [`DS_DecoupledCoTrain_E5`], [*3.285M*], [1.9605], [*1.9555*], [*85.1 KB*], [0.29 K/s], [3,518.7], [0.53 K/s], [6,521.3 (`29.9x`)],
    [`PHOTON_2x2_HierGen` ($alpha=0$)], [3.282M], [2.9312], [2.9970], [1,636.5 KB], [3.59 K/s], [2,302.5], [5.25 K/s], [3,365.4 (`15.4x`)],
    [`PHOTON_2x2_RecGen` ($alpha=0.3$)], [3.282M], [3.0032\*], [5.1612], [550.5 KB], [5.87 K/s], [11,189.2], [6.28 K/s], [11,962.7 (`54.8x`)],
    [`PHOTON_4x4_HierGen` ($alpha=0.3$)], [3.299M], [3.2323], [3.2290], [696.5 KB], [11.05 K/s], [16,638.3], [12.83 K/s], [19,316.6 (`88.5x`)],
    [*`PHOTON_4x4_RecGen` ($alpha=0.3$)*], [3.299M], [—], [3.6797], [*156.5 KB*], [*12.58 K/s*], [*84,284.9*], [*14.07 K/s*], [*94,244.3 (`431.9x`)*],
  ),
  caption: [Controlled Byte-LM quality and Fujitsu PF (`2048 in / 128 out`) & DE (`128 in / 2048 out`) multi-query serving efficiency ($B = 16$). TPM is Throughput-per-Memory in `K tok/s/GiB`. \*`3.0032` is teacher-forced BPC; streaming `RecGen` BPC at $T=2048$ is shown in col. 4.],
)

#figure(
  booktable(
    columns: (1.55fr, 0.78fr, 0.78fr, 0.78fr, 0.92fr, 0.92fr, 0.92fr, 0.95fr),
    align_spec: (left, right, right, right, right, right, right, right),
    [*Architecture Paradigm*], [*MQAR `kv=16`*], [*MQAR `kv=64`*], [*MQAR `kv=128`*], [*128M KV \@1k*], [*128M KV \@128k*], [*128M Peak \@128k*], [*128M `tok/s` \@128k*],
    [`RoPE Transformer (MHA)`], [96.3%], [35.4%\*], [1.6%\*], [50.3 MB], [6,442.4 MB], [7,602.2 MB], [7.7 tok/s],
    [`RoPE Transformer (GQA-4)`], [—], [—], [—], [16.8 MB], [2,147.5 MB], [2,520.4 MB], [6.5 tok/s],
    [`Original DeltaStream (B0)`], [99.2%], [43.8%], [16.7%], [*1.22 MB*], [*1.22 MB*], [*340.7 MB*], [18.8 tok/s],
    [*`DS + E8/E5-Retain` (Ours)*], [*100.0%*], [*100.0%*], [*100.0%*], [*0.81 MB*], [*0.81 MB*], [*339.9 MB*], [15.2 tok/s],
    [`PHOTON 2x2 (HierGen)`], [33.0%], [27.8%], [24.5%], [9.52 MB], [1,208.1 MB], [2,786.6 MB], [92.4 tok/s],
    [↳ *Meta-Chunk Boundary (25%)*], [*100.0%*], [*100.0%*], [*86.7%*], [—], [—], [—], [—],
    [↳ *Interior Positions (75%)*], [10.7%], [3.8%], [3.8%], [—], [—], [—], [—],
    [`PHOTON 4x4 (HierGen)`], [7.8%], [4.1%], [2.5%], [4.19 MB], [503.6 MB], [1,358.4 MB], [239.0 tok/s],
    [*`PHOTON 4x4 (RecGen, Offload)`*], [7.4%], [3.9%], [2.0%], [*1.05 MB*], [*100.9 MB*], [*477.7 MB*], [*271.0 tok/s*],
  ),
  caption: [Cross-paradigm comparison on $approx 700"k"$ MQAR exact associative recall (with PHOTON structural zone breakdown) and 128M (`16L`, $d=768, H=12$) single-stream RTX 4060 scaling from $T = 1"k"$ to $128"k"$.],
)

#figure(
  image("../results/plots/fig6_photon_comparison.png", width: 99%),
  caption: [Six-panel synthesis comparing RoPE Transformer, Original DeltaStream, Co-Trained / `E8-Retain` DeltaStream, and Fujitsu PHOTON across Byte-LM quality, chunk-offset entropy, DE State-TPM Pareto frontier, MQAR saturation, and 128M `1k->128k` VRAM & throughput.],
)

Tables 7–8 and Figure 6 reveal a sharp, illuminating duality between PHOTON and Archive-Co-Trained DeltaStream:
1. *Lightspeed Throughput and `432x` TPM Advantage of PHOTON*: By decoding $C_2 = 4$ chunks in parallel ($16$ tokens per top-level step) and retaining only $"KV"^((2))$ on $1\/4$ of layers (`64x` global KV reduction vs. 16L MHA!), `PHOTON_4x4_RecGen` achieves *`14.07 K tok/s`* (`7.8x` RoPE TF, `11.8x` DeltaStream) and *`94,244 K tok/s/GiB` State-TPM (`431.9x` RoPE TF)* in multi-query DE serving—reproducing Fujitsu's order-of-magnitude TPM gains on an 8 GB consumer GPU. At `128M` scale ($T = 128"k"$), `PHOTON_4x4_RecGen` (with `Enc1` offloaded) sustains *`271 tok/s` (`3.69 ms/tok`)* inside *`477.7 MB` Peak VRAM* (`100.9 MB` KV), while compressing RoPE steps by `16x` eliminates RoPE OOD perplexity degradation at $T = 2048$.
2. *Parallel Chunk-Boundary Byte Penalty and Query-Blind Top-Down Bottleneck*: Dissecting BPC by byte offset within PHOTON's 16-byte meta-context (Figure 6b) shows that while local autoregression inside each 4-byte chunk rapidly lowers BPC (`4.53 -> 3.32 -> 2.75 -> 2.42`), parallel chunk starts (`offset = 4, 8, 12`) cannot observe characters sampled in sibling chunks, spiking to `4.53–4.83` BPC when chunk boundaries slice mid-word (a penalty amortized over $approx 4.5$ bytes under 32k subword tokenizers [8] but exposed on raw bytes). Even more strikingly, dissecting MQAR accuracy by structural query zone (Table 8) proves why `PHOTON_2x2_HierGen` averages `27.8%–33.0%`: *when a query key lands on a meta-chunk boundary (`25%` of positions), `Enc2` attends directly over global $"KV"^((2))$ with the query visible and achieves `100.0%` exact recall through `kv = 64` (`86.7%` at `kv = 128`!)*; however, on the remaining `75%` interior positions (and in `RecGen`, which skips bottom-up re-encoding), `Dec1` has no attention path to $"KV"^((2))$ and must rely solely on the pre-query vector $X_g^((2)) in RR^128$, collapsing to `3.8%–10.7%`.

// -------------------- 7. LIMITATIONS & CONCLUSION --------------------
= 7. Methodological Scope, Limitations, and Conclusion

#callout("Scope and Limitations Disclosure", col: rgb("#9a3412"), bg: rgb("#fff7ed"))[
  (1) *Unfused Eager-PyTorch Latency*: All wall-clock timings are measured in unified eager PyTorch `2.11+cu128` without custom Triton/CUDA kernel fusion or CUDAGraph capture; fused recurrent kernels (e.g., FLA) and asynchronous pinned-memory DMA prefetching would substantially raise DeltaStream and System-RAM archive `tok/s`. (2) *Tokenization Granularity*: Language-modeling convergence experiments use UTF-8 byte-level `TinyShakespeare` ($approx 3.3"M"$ params); evaluating `Decoupled-QK` Co-Training vs. PHOTON under 32k–64k subword BPE at `125M–1B+` scale is an important next step. (3) *Asymptotic CPU-RAM Growth*: While Tier-3 archiving keeps *GPU VRAM* strictly $O(1)$, *System RAM* grows as $O(T)$ (`~1.3 MB/1k` tokens at 3.3M); ultra-long million-token streams should pair `Decoupled-QK` with surprise-gated RAM pruning or coarse sub-linear summarization.
]

*Conclusion.* Neither raw $O(1)$ recurrence nor vertical chunk compression alone universally dominates all deployment regimes. When *maximum multi-query generation throughput and TPM under subword tokenization* are paramount, *PHOTON (`4x4 RecGen` with stop-gradient $cal(L)_"rec"$)* delivers extraordinary `7.8x–35x` speedups and `64x` KV compression. Conversely, when *strictly constant $O(1)$ GPU VRAM across unbounded horizons, fine-grained token-level perplexity, and `100.0%` exact factual recall under heavy saturation* are required, *DeltaStream paired with `E1-INT8` / `E4-TierAware` Tier-1 state compression and `Decoupled-QK` System-RAM Archive Co-Training* bridges the gap to full-attention Transformers inside an `85 KB – 0.81 MB` fixed GPU state budget.

// -------------------- REFERENCES --------------------
= References

#set text(size: 8.6pt)
#set par(leading: 0.52em, spacing: 0.55em)

+ A. Vaswani et al., _Attention Is All You Need_, NeurIPS 2017.
+ J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, and Y. Liu, _RoFormer: Enhanced Transformer with Rotary Position Embedding_, Neurocomputing 2024 (`arXiv:2104.09864`).
+ _DeltaStream: A Three-Tier $O(1)$-State Sequence Architecture with Tied-Key Iterative Depth_, Zenodo Preprint Record `25099160`, 2026 (`https://zenodo.org/records/25099160`).
+ S. Yang, B. Wang, Y. Zhang, Y. Shen, and Y. Kim, _Parallelizing Linear Transformers with the Delta Rule over Sequence Length_, NeurIPS 2024 (`arXiv:2406.06484`).
+ S. Yang, J. Kautz, and A. Hatamizadeh, _Gated Delta Networks: Improving Mamba2 with Delta Rule_, ICLR 2025 (`arXiv:2412.06464`).
+ Y. Sun et al., _Learning to (Learn at Test Time): RNNs with Expressive Hidden States_, ICML / `arXiv:2407.04620`, 2024.
+ T. Zhang et al., _Test-Time Training Done Right (LaCT)_, `arXiv:2505.23884`, 2025.
+ Y. Ichikawa, N. Takagi, T. Nakagawa, Y. Kanazawa, and A. Sakai (Fujitsu Limited / RIKEN / Institute of Science Tokyo / Tokai University), _PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation_, `arXiv:2512.20687v2`, Jan 2026.
+ N. Ho, S. Bae, T. Kim, H. Jo, Y. Kim, T. Schuster, A. Fisch, J. Thorne, and S.-Y. Yun, _Block Transformer: Global-to-Local Language Modeling for Fast Inference_, NeurIPS 2024.
+ L. Yu, D. Simig, C. Flaherty, A. Aghajanyan, L. Zettlemoyer, and M. Lewis, _MEGABYTE: Predicting Million-Byte Sequences with Multiscale Transformers_, NeurIPS 2023.
+ P. Nawrot et al., _Hierarchical Transformers Are More Efficient Language Models (Hourglass)_, NAACL 2022.
+ S. Arora et al., _Zoology: Measuring and Improving Recall in Efficient Language Models (MQAR)_, ICLR 2024.
