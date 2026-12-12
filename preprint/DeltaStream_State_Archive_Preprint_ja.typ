// Japanese Academic Preprint (Typst 0.15)
// Author: Zzzz...

#set document(
  title: "定数状態系列モデルにおける O(1) 容量壁の克服：State 圧縮・分離鍵 System-RAM アーカイブ協調学習および Transformer・PHOTON との横断対照実証",
  author: "Zzzz...",
)

#let accent = rgb("#1e40af")
#let accent_soft = rgb("#eff6ff")
#let border_col = rgb("#cbd5e1")
#let muted = rgb("#475569")
#let row_alt = rgb("#f8fafc")
#let sans_ja = ("Segoe UI", "Yu Gothic", "BIZ UDGothic", "Meiryo")
#let serif_ja = ("Libertinus Serif", "Yu Mincho", "BIZ UDMincho", "MS Mincho")

#set page(
  paper: "a4",
  margin: (x: 17.5mm, y: 19mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.8pt, fill: muted, font: sans_ja)
      #grid(
        columns: (1fr, auto),
        column-gutter: 12pt,
        align: (left, right),
        [定数状態系列モデルにおける $O(1)$ 容量壁の克服],
        [Zzzz... · DOI: #link("https://doi.org/10.5281/zenodo.25119924")[10.5281/zenodo.25119924]],
      )
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + border_col)
    ]
  },
  footer: context {
    set text(size: 8.5pt, fill: muted, font: sans_ja)
    align(center)[
      #counter(page).display("1 / 1", both: true)
    ]
  },
)

#set text(
  font: serif_ja,
  size: 9.4pt,
  lang: "ja",
  cjk-latin-spacing: auto,
  fill: rgb("#0f172a"),
)

#set par(
  justify: true,
  leading: 0.72em,
  spacing: 1.0em,
)

#show heading: it => {
  set text(font: sans_ja, fill: rgb("#0f172a"), weight: "bold")
  if it.level == 1 {
    v(0.85em)
    block(below: 0.55em)[
      #text(size: 11.8pt, fill: accent)[#it.body]
      #v(-4pt)
      #line(length: 100%, stroke: 0.5pt + rgb("#dbeafe"))
    ]
  } else if it.level == 2 {
    v(0.65em)
    block(below: 0.45em)[
      #text(size: 10.2pt, fill: rgb("#1e293b"))[#it.body]
    ]
  } else {
    v(0.45em)
    block(below: 0.35em)[
      #text(size: 9.5pt)[#it.body]
    ]
  }
}

#show raw: set text(font: ("Consolas", "BIZ UDGothic", "Yu Gothic"), size: 8.3pt)

#let callout(title, body, col: accent, bg: accent_soft) = block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 3pt,
  fill: bg,
  stroke: (left: 3pt + col, rest: 0.45pt + border_col),
  above: 0.75em,
  below: 0.85em,
)[
  #text(font: sans_ja, weight: "bold", size: 8.9pt, fill: col)[#title：] #body
]

#let booktable(columns: auto, align_spec: auto, ..cells) = {
  set text(size: 7.9pt, font: sans_ja)
  table(
    columns: columns,
    align: align_spec,
    inset: (x: 4.8pt, y: 4.2pt),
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
  #text(font: sans_ja, size: 14.8pt, weight: "bold", fill: rgb("#0f172a"))[
    定数状態系列モデルにおける $O(1)$ 容量壁の克服：
  ]
  #v(3pt)
  #text(font: sans_ja, size: 11.0pt, weight: "bold", fill: accent)[
    State 圧縮・分離鍵 System-RAM アーカイブ協調学習および \
    Transformer・富士通 PHOTON との横断対照実証
  ]
  #v(8pt)
  #text(font: sans_ja, size: 10.8pt, weight: "bold", fill: rgb("#1e293b"))[
    Zzzz...
  ]
  #v(3pt)
  #text(font: sans_ja, size: 8.3pt, fill: muted)[
    Preprint · 2026年12月 · 単一 PyTorch `2.11.0+cu128` 統制環境（NVIDIA GeForce RTX 4060 8 GB）における実証研究 \
    DOI: #link("https://doi.org/10.5281/zenodo.25119924")[`10.5281/zenodo.25119924`] · 公開コード・全実験データ: #link("https://github.com/Zzzz-o-o-o/deltastream-state")[`https://github.com/Zzzz-o-o-o/deltastream-state`]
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
  #text(font: sans_ja, size: 8.8pt, weight: "bold", fill: accent)[ABSTRACT（要旨）]
  #v(3pt)
  #set text(size: 8.9pt)
  KV キャッシュを完全に排除した定数状態 $O(1)$ 系列アーキテクチャ #strong[DeltaStream]（`kv_layers = 0`）は、標準 Transformer が抱える $O(L dot T dot d_"kv")$ の KV キャッシュ肥大化および長文脈デコード帯域ボトルネックを解消する（`128M` 規模・$T = 128"k"$ 時点で MHA KV `6,442.4 MB` に対し `1.22 MB` 一定）。しかし、任意長の文脈を固定次元テンソルへ圧縮する構造上、情報理論的な#strong[容量壁（Capacity Wall）]が不可避となる。実際、収束後の実英語テキスト言語モデリング（`TinyShakespeare`, 約 `3.3M` パラメータ, $T = 256$）ではオリジナル 3 層 DeltaStream は同規模 RoPE Transformer に劣後し（Val BPC `2.1673` vs. `2.0977`）、容量飽和域の多クエリ連想記憶（`MQAR`, 約 `700k` パラメータ）では正答率が `kv = 16` の `99.2%` から `kv = 64` で `43.8%`、`kv = 128` で `16.7%` へ急落、過飽和 Multi-Needle 検証（$N = 512 > N_s = 64, T = 32"k"$）でも `12.5%` まで崩壊する。

  本稿では、単一の民生用 GPU（RTX 4060, 8 GB VRAM）上の統一 PyTorch 環境において Phase 0〜6 の完全対照実験を実施し、「Transformer の精度維持と DeltaStream の厳密 $O(1)$ GPU VRAM の両立」を検証するとともに、水平走査型 $O(T)$ Transformer および富士通らの垂直多解像度階層モデル #strong[PHOTON]（`arXiv:2512.20687`）との横断的な位置づけを明らかにする。(1) #strong[Phase 0 構造解剖]により、DeltaStream の永続 State は全規模で Peak VRAM のわずか `0.369%〜0.783%`（`128M` で `1.22 MB / 340.7 MB`）に過ぎず、`DeltaFlow`（有効ランク `2.97〜4.32 / 32`, `SVD@50%` $= 99.8%–100%$）と `AnchorVault`（`1.66〜2.21`）が極端な低ランク性を示す一方、1-step Newton-Schulz 直交化を持つ `SynapseCore` は高ランク（`25.44 / 32`）を維持することを解明した。(2) #strong[全38条件 State 圧縮 Pareto 比較（`B0` vs. `E1〜E8`）]により、純 GPU では `E1-INT8`（`1.55x`, $"KLD" = 0.0001$, 自由生成 `64/64` 完全一致）および高ランク層温存型 `E4-TierAware-DF_AV`（`1.95x`, 一律 SVD 比 NMSE 1/13）、RAM 併用では `E5-Compress-INT4+RAM`（`2.19x`, $"KLD" = 0.0000$）が最良である一方、4-bit 量子化（`E1-INT4`）は LM BPC 劣化が軽微に見えても連想記憶を半減させる（`88.8% -> 43.8%`）ことを実証した。(3) 層ノックアウト解析により連想記憶が `DeltaFlow` の単位ノルム QAKS 鍵・値ストリーム $(tilde(k)_t, beta_t v_t)$ に集中していることを特定し、これを INT8/FP16 で CPU System RAM へ階層退避する #strong[`E5/E8-DF-Retain`] により、#strong[再学習ゼロかつ厳密 $O(1)$ GPU State（`171.5 KB`：B0 比 `37%` 減、TF KV の `1/56`）のまま全飽和条件（`kv = 16..128, dist = 512` および `N = 512, T = 32k`）で `100.0%` 完全想起]を達成した。(4) 後付け適用時の自然言語 LM 劣化（`+0.124` BPC）を解決するため、#strong[分離 4-gram 語彙鍵を持つ量子化考慮アーカイブ参照ゲート協調学習（`Decoupled-QK Co-Training`）]を提案し、オリジナル `B0` より少ないパラメータ（`3.285M` vs. `3.307M`）で $T = 512$ 継続学習済み RoPE Transformer と同等精度（`2.0622` vs. `2.0600` BPC）に到達、長文脈 $T = 1024$・$2048$ では #strong[全モデル中最良の `1.9575 / 1.9555` BPC]（定数 `85.1 KB` GPU State）を達成した。(5) 参考ベンチマークとして実装・計測した #strong[PHOTON]（`4x4 RecGen`）はマルチクエリ推論で #strong[Transformer 比 `7.8倍` のスループット（`14.07 K tok/s`）・`432倍` の State-TPM（`94,244 K tok/s/GiB`）]および `128M` $T = 128"k"$ での `271 tok/s`・KV `1/64`（`100.9 MB`）を記録した一方、文字単位 LM での並列チャンク境界損失と MQAR での#strong[クエリ盲目トップダウン・ボトルネック]（メタ境界 25% では `100%` 想起だが内部 75% および `RecGen` では単一潜在ベクトル $X_g^((2)) in RR^D$ 制約により `2〜10%`）を明らかにし、両パラダイムの補完的最適領域を確定した。
]

// -------------------- 1. INTRODUCTION --------------------
= 1. 序論および 4 パラダイムの構造的位置づけ

長文脈（$T = 32"k"〜128"k"+$ トークン）を対象とする自己回帰言語モデルでは、#strong[文脈保持精度]・#strong[GPU メモリ消費量]・#strong[デコード時のメモリ帯域トラフィック]の 3 要素が鋭くトレードオフする。標準的な RoPE Transformer [1, 2] は全過去トークンの Key-Value（KV）状態を $O(L dot T dot d_"kv")$ で保持するため高い厳密想起能力を持つ反面、長文脈デコードでは毎回巨大な KV キャッシュを HBM から読み出す帯域律速に陥り、8 GB クラスの民生用 GPU では $T = 128"k"$ で VRAM 上限に達する。

この構造的ボトルネックに対し、近年大きく異なる 2 つのアプローチが提案されている。
1. #strong[厳密 $O(1)$ 定数状態の再帰型系列モデル（DeltaStream）]：DeltaStream [3] は自己注意層を完全に廃し（`kv_layers = 0`）、役割の異なる 3 種の固定状態ミキサー——骨格層の `DeltaFlow`（Chunkwise-WY Gated DeltaNet [4, 5] + 層間状態伝達 `StateFlow` + 因果鍵回転 `QAKS` + `ShortConv` $k=4$）、非線形高速重み層の `SynapseCore`（1-step Newton-Schulz 直交化 Elastic TTT [6, 7]）、無減衰スロット記憶層の `AnchorVault`（予測誤差ゲート付き $N_s = 64$ スロット）——を統合する。
2. #strong[垂直多解像度の階層型自己回帰モデル（富士通 PHOTON）]：PHOTON [8] は水平方向の毎トークン走査を廃し、ボトムアップ階層エンコーダ $cal(E)^((l)) = cal(F)^((l)) compose cal(C)^((l))$ でトークン列を低レート潜在系列へ段階圧縮した上で、局所制限アテンション（最大窓幅 $R_l + C_l$）を持つトップダウンデコーダ $cal(D)^((l)) = cal(G)^((l)) compose cal(U)^((l))$ で複数チャンクを並列復元する。さらに再帰生成（`RecGen`）では最上位の粗視化 KV キャッシュ $O(T \/ C_(<= L))$ のみを保持しボトムアップ再符号化を省略する。

本研究の問いは明確である。(i) 固定状態 $O(1)$ モデルおよび階層チャンク圧縮モデルは、公平に収束させた Transformer と比較してどの領域でどの程度の精度劣化を起こすのか？ (ii) State 圧縮と階層型 System-RAM アーカイブ参照ゲートの協調学習により、#strong[厳密 $O(1)$ GPU VRAM を一切崩さずに Transformer 同等以上の言語モデリング精度と飽和域 `100%` 連想検索を両立できるか]？ 表 1 に本研究で同一ハードウェア・同一データセット上に実装・比較した全 4 パラダイムの特性を要約する。

#figure(
  booktable(
    columns: (1.4fr, 0.9fr, 0.85fr, 0.95fr, 1.15fr, 1.25fr),
    align_spec: (left, left, left, left, left, left),
    [*アーキテクチャ分類*], [*GPU State / KV*], [*CPU RAM 層*], [*デコード単位*], [*細粒度 Byte-LM 特性*], [*飽和連想検索（MQAR）*],
    [RoPE Transformer (`MHA`/`GQA`)], [$O(L T d_"kv")$ 線形増大], [$0$], [1 tok / 全KV読出], [学習長内で最良・外挿で劣化], [学習長内で高精度・外挿崩壊],
    [Original DeltaStream (`B0`) [3]], [厳密 $O(1)$ 定数], [$0$], [1 tok / $O(1)$ 更新], [長文脈安定・短文脈でTFに劣後], [$"kv" > d_k, N > N_s$ で急落],
    [DeltaStream + `E1/E4` 純GPU圧縮], [厳密 $O(1)$ (`1.55–1.95x`圧縮)], [$0$], [1 tok / $O(1)$ 更新], [`E1-INT8` 無劣化 (`KLD=1e-4`)], [`INT8` 維持・`INT4` は崩壊],
    [*DS + `Decoupled-CoTrain` / `E8` (提案)*], [*厳密 $O(1)$ (`B0`比 `0.67x`)*], [$O(T)$ INT8/FP16], [1 tok + ゲートTop-$k$], [*長文脈で全体最良 (`1.9555`)*], [*`kv=128, N=512` 全条件 `100%`*],
    [富士通 PHOTON (`HierGen`) [8]], [$O(sum_l T \/ C_(<= l))$], [$0$], [$C_1 C_2$ tok チャンク並列], [並列チャンク境界で文字損失], [メタ境界 `100%`・内部は低精度],
    [富士通 PHOTON (`RecGen`) [8]], [$O(T \/ C_(<= L))$ (TFの`1/64`)], [$0$ *(Enc1退避可)*], [$C_1 C_2$ tok (`432x` TPM)], [stop-grad $alpha=0.3$ が必須], [クエリ再符号化なしで低精度],
  ),
  caption: [統一 PyTorch `2.11+cu128`（RTX 4060 8 GB）上で対照検証した 4 系列モデリング・パラダイムの構造比較。],
)

// -------------------- 2. PHASE 0 --------------------
= 2. Phase 0：DeltaStream State の構造解剖と VRAM 分解

State 圧縮・拡張手法の設計に先立ち、推論時の総 GPU メモリを重み・永続 State・活性および作業領域に厳密分解する：
$ M_"total" = M_"weights" + M_"state" + M_"act+ws" $
4 層（3.31M）から 16 層（160.37M, 公称 128M 級）までの BF16 1-token デコード実測（表 2）から、極めて重要な前提事実が判明した。#strong[全規模において永続 State $M_"state"$ が Peak VRAM に占める割合はわずか `0.369%〜0.783%` に過ぎない]（16 層構成で `1.22 MB / 340.7 MB`；同条件 Transformer MHA の $T = 128"k"$ KV キャッシュ `6,442.4 MB` の `1/5,137`）。したがって、既存 State を単純圧縮するだけでは単一ストリーム全体の VRAM 削減は `< 0.8%` に留まる。State 圧縮の本質的価値は、#strong[GPU 常駐枠を `B0` 以下に圧縮しつつ CPU System RAM 上の階層アーカイブと結合し、厳密 $O(1)$ GPU VRAM のまま記憶容量の上限を撤廃すること]にある。

#figure(
  booktable(
    columns: (1.2fr, 0.75fr, 0.85fr, 1.55fr, 0.9fr, 0.95fr, 0.95fr),
    align_spec: (left, right, right, right, right, right, right),
    [*モデル規模*], [*Params*], [*$M_"weights"$*], [*$M_"state"$ 合計 (DF / SC / AV)*], [*State / Peak*], [*TF MHA KV \@128k*], [*状態削減倍率*],
    [Trained 4L (`d=256`)], [3.31M], [6.61 MB], [127.1 KB (38.5 / 28.0 / 60.6)], [*0.783%*], [0.54 GB], [4,124$times$],
    [Paper 8L (`d=384`)], [31.22M], [62.44 MB], [306.2 KB (173.2 / 42.0 / 90.9)], [*0.430%*], [1.61 GB], [5,137$times$],
    [Paper 12L (`d=576`)], [65.08M], [130.16 MB], [745.3 KB (346.5 / 126.0 / 272.8)], [*0.528%*], [3.62 GB], [4,748$times$],
    [Paper 16L (`d=768`)], [160.37M], [320.74 MB], [1,224.8 KB (693.0 / 168.0 / 363.8)], [*0.369%*], [6.44 GB], [*5,137$times$*],
  ),
  caption: [規模別 GPU メモリ分解（`BF16`, $B=1$）と $T=128"k"$ 時点の RoPE Transformer MHA KV キャッシュ比較。],
)

さらに学習済み `DS_LM_3tier`（`DF, SC, DF, AV`）に実英語テキスト（$T = 512$）を入力した際の層別ダイナミクス・特異値スペクトル計測（表 3、図 1）により、3 つの設計指針が導かれた。(1) `DeltaFlow`（有効ランク `2.97〜4.32 / 32`, `SVD@50%` $= 99.8%–100%$）と `AnchorVault`（`1.66〜2.21`）は極端な低ランクである一方、`SynapseCore` は 1-step Newton-Schulz 直交化 $"NS"_1(hat(G)_c) = 1.5 hat(G)_c - 0.5 hat(G)_c hat(G)_c^top hat(G)_c$ により#strong[高ランク（`25.44 / 32`）]を維持しており、全層一律の低ランク SVD は `SynapseCore` を破壊する。(2) `DeltaFlow` は Householder 反射により毎トークン大きく更新され（相対差分 `0.62〜0.76`）時間差分自己相関が#strong[負（$-0.14$ 〜 $-0.21$）]となる。(3) 学習済み特徴軸には空間的な隣接周波数構造がないため、固定基底（DCT / FFT）の 50% 帯域はエネルギーの `50〜60%` しか捕捉できず、データ適応基底（SVD / PCA）が不可欠である。

#figure(
  booktable(
    columns: (1.22fr, 0.86fr, 0.64fr, 0.70fr, 1.06fr, 0.80fr, 0.98fr, 0.74fr, 0.74fr, 0.74fr),
    align_spec: (left, left, right, right, right, right, right, right, right, right),
    [*State Tensor*], [*Shape*], [*Bytes*], [*更新率*], [*$norm(Delta S)_F \/ norm(S)_F$*], [*自己相関*], [*有効ランク / 最大*], [*SVD\@50%*], [*PCA\@50%*], [*DCT\@50%*],
    [`L0_DF_S` (`DeltaFlow`)], [`[1,4,64,32]`], [16,384], [1.00], [*0.7641*], [$-0.205$], [*2.97 / 32*], [*100.0%*], [84.0%], [60.0%],
    [`L1_SC_W` (`SynapseCore`)], [`[1,4,64,32]`], [16,384], [0.06], [*0.0013*], [$+0.000$], [*25.44 / 32*], [78.0%], [64.3%], [50.5%],
    [`L2_DF_S` (`DeltaFlow`)], [`[1,4,64,32]`], [16,384], [1.00], [*0.6196*], [$-0.137$], [*4.32 / 32*], [*99.8%*], [81.1%], [51.1%],
    [`L3_AV_K_s` (`AnchorVault`)], [`[1,4,64,32]`], [16,384], [0.06], [0.0068], [$+0.000$], [*1.66 / 32*], [*100.0%*], [*99.7%*], [54.6%],
    [`L3_AV_V_s` (`AnchorVault`)], [`[1,4,64,64]`], [32,768], [0.06], [0.0155], [$+0.000$], [*2.21 / 64*], [*100.0%*], [*98.6%*], [51.2%],
  ),
  caption: [学習済み `DS_LM_3tier`（$T = 512$ 英語テキスト）における各層 State の時間的・スペクトル統計。],
)

#figure(
  image("../results/plots/fig1_phase0_anatomy.png", width: 95%),
  caption: [Phase 0 規模別重み・State・KV メモリ比較（左）および層別特異値・直交基底エネルギー集中曲線（右）。],
)

// -------------------- 3. PHASES 1-3 --------------------
= 3. State 圧縮手法群（E1〜E8）の統一実装と Phase 1〜3 Pareto 評価

補助スケール・低ランク因子・予測速度テンソル・誤差フィードバック（EF）状態・CPU RAM / PCIe 転送量をすべて厳密計上する統一インターフェースのもと、5 基本手法と 3 複合手法（全 38 条件）を対照評価した（表 4、図 2）：
`E1`（時間差分＋INT8 / BlockMixed / INT4 量子化）、`E2`（DCT / FFT / Hadamard / オフライン PCA 基底射影）、`E3`（EMA 速度予測器 $hat(S)_t = S_(t-1) + v_(t-1)$ ＋量子化誤差フィードバック $e_t$）、`E4`（低ランク層限定 `SVD + Top-5% Sparse` 分解）、`E5`（Tier-1 GPU / Tier-2 Pinned / Tier-3 System RAM 階層管理）、および複合系 `E6 (E1+E2)`・`E7 (E3+E4)`・`E8 (E3+E4+E5)`。

#figure(
  booktable(
    columns: (1.48fr, 0.78fr, 0.62fr, 0.72fr, 0.78fr, 0.70fr, 0.70fr, 0.68fr, 0.65fr, 1.08fr),
    align_spec: (left, right, right, right, right, right, right, right, right, right),
    [*手法 ID (`DS_LM_3tier`)*], [*GPU State*], [*圧縮率*], [*RAM退避*], [*State NMSE*], [*KLD*], [*Top-1*], [*BPC*], [*tok/s*], [*自由生成 64B (Grd/Smp)*],
    [`T0_LM` (RoPE TF 基準)], [1,024.0 KB], [—], [0 KB], [—], [—], [—], [1.6536], [117], [—],
    [`B0` (Original DS)], [127.1 KB], [1.00$times$], [0 KB], [`0.00e+00`], [0.0000], [100.0%], [1.5784], [*78*], [64/64 (100% / 100%)],
    [`E1-INT8` *(純GPU最良)*], [*82.1 KB*], [*1.55$times$*], [0 KB], [`1.17e-04`], [*0.0001*], [*100.0%*], [*1.5784*], [55], [*64/64 (100% / 100%)*],
    [`E1-BlockMixed` (INT4/8)], [67.1 KB], [1.89$times$], [0 KB], [`1.64e-02`], [0.0069], [96.1%], [1.5948], [31], [9/64 (32.8% / 39.1%)],
    [`E1-INT4` (Packed 4-bit)], [58.1 KB], [2.19$times$], [0 KB], [`2.59e-02`], [0.0284], [89.1%], [1.6529], [46], [24/64 (39.1% / 29.7%)],
    [`E2-DCT-r50-INT8`], [56.6 KB], [2.25$times$], [0 KB], [`4.91e-01`], [0.2855], [71.9%], [1.9562], [62], [—],
    [`E2-PCA-r50-INT8`], [56.6 KB], [2.25$times$], [0 KB], [`2.75e-02`], [0.0624], [88.3%], [1.7477], [60], [2/64 (14.1% / 50.0%)],
    [`E3-EMA-INT4-EF`], [121.1 KB], [1.05$times$], [0 KB], [`2.74e-02`], [0.0152], [90.6%], [1.6026], [30], [24/64 (37.5% / 26.6%)],
    [`E4-LR25-INT8` (全層一律SVD)], [52.4 KB], [*2.43$times$*], [0 KB], [`2.52e-02`], [0.0332], [93.0%], [1.6724], [21], [—],
    [`E4-TierAware-DF_AV`], [*65.2 KB*], [*1.95$times$*], [0 KB], [*`1.94e-03`*], [*0.0074*], [*100.0%*], [1.6316], [24], [—],
    [`E5-Compress-INT4+RAM`], [*58.1 KB*], [*2.19$times$*], [96.0 KB], [*`2.97e-20`*], [*0.0000*], [*100.0%*], [*1.5784*], [48], [*64/64 (100% / 100%)*],
    [`E7-LR35-Sp5` (`E3+E4`)], [121.6 KB], [1.05$times$], [0 KB], [`2.12e-02`], [0.0274], [91.4%], [1.6327], [15], [24/64 (40.6% / 20.3%)],
  ),
  caption: [Phase 1〜3 全38条件からの主要結果（`DS_LM_3tier`, Prefill 128B + 1-token Decode 128B, BF16）。],
)

#figure(
  image("../results/plots/fig2_phase2_3_pareto.png", width: 95%),
  caption: [Phase 2–3 GPU State 圧縮率 vs. KL 情報量劣化（左）およびデコード速度（右）の Pareto フロンティア。],
)

Phase 0 知見に基づき高ランク `SynapseCore` を保護した #strong[`E4-TierAware-DF_AV` は、全層一律 SVD 比で NMSE を 1/13・KLD を 1/4.5 に低減し `1.95x` 純 GPU 圧縮で `Top-1 = 100.0%` を達成]した。一方、`E3` や `E7` は Error Feedback により KLD 自体は半減するものの、予測器および誤差蓄積バッファのメモリを厳密計上すると実質圧縮率が `1.05x` に留まることが判明した。実用上の Pareto 最良解は純 GPU の #strong[`E1-INT8`]（`1.55x`, 自由生成 `64/64` 完全一致）および RAM 併用の #strong[`E5-Compress-INT4+RAM`]（GPU `2.19x`, $"KLD" = 0.0000$）である。

// -------------------- 4. PHASE 4 --------------------
= 4. System-RAM QAKS アーカイブ（`E5/E8-DF-Retain`）による飽和連想記憶の完全回復

固定状態モデルの容量飽和を検証するため、`T0_MQAR`（698.5k, Pre-Norm RoPE TF）と `DS_MQAR_3tier`（705.0k, `DF+SC+AV`, $d_k = 16, N_s = 32$）を同一カリキュラム（`kv` $<= 32$）で完全収束させた後、未学習の飽和負荷 `kv = 48..128` および長距離 distractor `dist = 256..512`（$T <= 801$）で評価した（表 5）。オリジナル `B0_DS_3Tier` は `kv = 16` で `99.2%` と Transformer（`96.3%`）を上回るが、負荷増加に伴い `88.8% -> 65.8% -> 43.8% -> 21.9% -> 16.7%` と単調崩壊する。さらに LM では軽微な劣化に見えた `E1-INT4` が `kv = 32` で `88.8% -> 43.8%`（`-45.0 pt`）と壊滅し、「State NMSE $!=$ タスク精度」を鮮明に実証した。

#callout("層ノックアウト解析による連想記憶局在の発見")[
  学習済み `DS_MQAR_3tier` の各層出力を個別にゼロ化すると、`L2 AnchorVault` 除去では正答率が `99.6% -> 98.8%` とほぼ変化しないのに対し、`L0 DeltaFlow` 除去では `1.8%` へ完全に崩壊した。すなわち勾配学習下では連想バインディングの主役は `DeltaFlow` の単位ノルム QAKS ストリーム $(tilde(k)_t, beta_t v_t)$ であり、`AnchorVault` のみを退避する `E5_AV_Retain`（`kv=64` で `42.3%`）では飽和を救えない。
]

#figure(
  booktable(
    columns: (1.30fr, 1.04fr, 1.04fr, 0.74fr, 0.74fr, 1.04fr, 1.12fr, 1.12fr),
    align_spec: (left, right, right, right, right, right, right, right),
    [*MQAR 評価条件*], [*`T0_RoPE_TF`*], [*`B0_DS_3Tier`*], [*`E1_INT8`*], [*`E1_INT4`*], [*`E5_AV_Retain`*], [*`E5_DF_Retain`*], [*`E8_DF_Retain`*],
    [`kv=16, d=32 (T=81)`], [96.3% (972KB)], [99.2% (272KB)], [99.0%], [79.3%], [99.4%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=32, d=32 (T=129)`], [89.6% (1.55MB)], [88.8% (272KB)], [88.4%], [*43.8%*], [87.9%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=48, d=64 (T=193)`], [75.4% (2.32MB)], [65.8% (272KB)], [65.3%], [30.1%], [66.0%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=64, d=64 (T=225)`], [35.4%\* (2.70MB)], [43.8% (272KB)], [43.2%], [18.0%], [42.3%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=96, d=64 (T=289)`], [5.4%\* (3.47MB)], [21.9% (272KB)], [21.9%], [11.8%], [20.9%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=128, d=64 (T=353)`], [1.6%\* (4.24MB)], [16.7% (272KB)], [16.6%], [7.8%], [15.9%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=32, d=256 (T=353)`], [34.9%\* (4.24MB)], [87.9% (272KB)], [88.5%], [41.2%], [87.6%], [*100.0%* (197KB)], [*100.0%* (172KB)],
    [`kv=128, d=512 (T=801)`], [1.8%\* (9.61MB)], [17.0% (272KB)], [—], [—], [—], [*100.0%* (197KB)], [*100.0%* (172KB)],
  ),
  caption: [Phase 4A 飽和 MQAR 比較（括弧内は $B=8$ 時の GPU State/KV 容量）。\*`T0_RoPE_TF` は学習最大長 $T approx 160$ を超える領域で RoPE 外挿劣化により低下。一方 QAKS 鍵は位置不変であるため distractor 延長に対して頑健である。],
)

そこで `DeltaFlow` の QAKS 鍵 $tilde(k)_j$ を INT8、スケール値 $beta_j v_j$ を FP16 で CPU System RAM（Tier 3）へ因果退避し、GPU 上の Tier-1 State は `E1-INT8` / `E4-TierAware` で厳密 $O(1)$ 圧縮状態（`171.5 KB`：B0 比 `37%` 削減、`T0_RoPE_TF` `9.61 MB` の `1/56`）に保つ #strong[`E5/E8-DF-Retain`] を構築した結果、#strong[再学習一切なしで `kv = 16` から `kv = 128, dist = 512 (T=801)` の全条件で `100.0%` 完全想起]を達成した（図 3 左）。単体 Multi-Needle 過飽和検証（$N = 16..512 > N_s = 64, T = 1"k"..32"k"$；図 3 右）でも、オリジナル `AnchorVault` が `12.5%` に落ちるのに対し、`E5-Hierarchical-RAM` は GPU `8.6 KB`（Exact KV の `1/952`）＋ RAM `85.8 KB` で #strong[`100.0%` Recall] を維持した。また 4,096 トークン連続英語推論（図 4 左）でも発散ドリフトは生じず（`E1-INT8` で $"KLD" = 0.0002$、`E5-Compress` で `0.0000`）、長期安定性が確認された。

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  align: top,
  figure(
    image("../results/plots/fig3_saturation_and_retention.png", width: 100%),
    caption: [飽和 MQAR における `E5/E8-DF-Retain` の完全回復（左）と $N=512$ Multi-Needle 過飽和特性（右）。],
  ),
  figure(
    image("../results/plots/fig4_drift_and_vram_scaling.png", width: 100%),
    caption: [4,096 トークン連続英語推論時の State Drift 推移（左）と 128M RTX 4060 VRAM スケーリング（右）。],
  ),
)

// -------------------- 5. PHASE 5 CO-TRAINING --------------------
= 5. 自然言語 LM における分離鍵アーカイブ参照ゲート協調学習（`Decoupled-QK`）

一方、学習済み自然言語 LM へ再学習なしで `E5_DF_Retain` を後付け適用（`PostHoc_E5_DF`）すると、連続文章における `DeltaFlow` の滑らかな構文混合出力に未調整のスパース検索値が混入し、BPC が `+0.08〜+0.12` 悪化する（表 6）。これを根本解決するため、#strong[INT8 鍵・FP16 値の Straight-Through 量子化考慮協調学習（QAT）] と #strong[学習可能なアーカイブ参照ゲート] を導入した：
1. #strong[局所窓除外（$j <= t - 4$）とスケール整合ゲート補間]：直近 4 トークン（`ShortConv` $k=4$ と GPU State $S_t$ が無劣化保持する領域）を検索対象から除外し、過去履歴 $cal(H)_t = {1, dots, t - 4}$ から INT8 量子化鍵の内積上位 $k = 8$ 件（スコア $s_(t,m) = chevron.l q_t^"arch", hat(k)_(j_m)^"arch" chevron.r$）を抽出する。再帰出力 $o_t^"df"$ と検索混合出力 $o_t^"arch"$ の双方を単位 RMS に正規化した上で、初期閉状態（$b_h = -3.0$）のゲートで補間する：
   $ g_("arch", t, h) = sigma((W_"ag" x_t)_h + a_h max_(1 <= m <= k) s_(t,m) + b_h), quad o_t = (1 - g_"arch") "RMSNorm"(o_t^"df") + g_"arch" "RMSNorm"_"arch" (o_t^"arch") $
2. #strong[共有鍵（`Shared-QK`）のランク競合と分離 4-gram 鍵（`Decoupled-QK`）の優位]：再帰用 QAKS 鍵をそのままアーカイブ検索に共用する `Shared-QK` では、局所 Householder 再帰が好む低ランク性（有効ランク `~3/32`）と長期語彙照合が求める高ランク直交性が競合し、短距離区間（`pos 0..64`）の BPC が微増する。そこでアーカイブ専用の因果 4-gram Conv1D Q/K 射影を分離し FFN 幅を `704 -> 656` に調整して総パラメータ数を `B0`（`3.307M`）より少ない #strong[`3.285M`] に統制した #strong[`Decoupled-QK`] を設計した結果、アーカイブ鍵の有効ランクは `19.8〜24.6 / 32` へ拡大し、全体の `23.3%` のトークン位置（特に既出の固有名詞や特徴語幹の再出現箇所、例：`"scie[n]"` で `+11.68 bits`、`"GREMIO:\nSav[i]"` で `+7.63 bits` 改善）で的確に発火した。

#figure(
  booktable(
    columns: (1.58fr, 0.72fr, 0.80fr, 0.80fr, 0.75fr, 0.75fr, 0.78fr, 0.82fr, 0.92fr),
    align_spec: (left, right, right, right, right, right, right, right, right),
    [*モデル (`TinyShakespeare`)*], [*Params*], [*Val `T=256`*], [*Val `T=512`*], [*連続 `256`*], [*連続 `512`*], [*連続 `1024`*], [*連続 `2048`*], [*GPU State \@1024*],
    [`T0_RoPE_TF` ($T=512$ 継続)], [3.281M], [*2.0977*], [*2.0600*], [*1.9627*], [*1.9489*], [2.0043], [2.2769], [4,096.0 KB ($O(T)$)],
    [`B0_DS_3Tier` ($T=512$ 継続)], [3.307M], [2.1397], [2.1116], [1.9951], [1.9830], [1.9772], [1.9753], [127.1 KB ($O(1)$)],
    [`PostHoc_E5_DF` (再学習なし)], [3.307M], [—], [—], [2.0633], [2.0649], [2.0676], [2.0714], [82.1 KB ($O(1)$)],
    [`DS_ArchCoTrain` (`Shared-QK`)], [3.309M], [2.1591], [2.1005], [1.9790], [1.9659], [1.9597], [1.9577], [*82.1 KB* ($O(1)$)],
    [*`DS_DecoupledCoTrain` (提案)*], [*3.285M*], [*2.1238*], [*2.0622*], [1.9716], [1.9605], [*1.9575*], [*1.9555*], [*85.1 KB* ($O(1)$)],
  ),
  caption: [Phase 5 英語 Byte-LM 収束比較（$T=256$ 1,200st + $T=512$ 400st）および連続 32,768 Bytes における系列長別 BPC。],
)

#figure(
  image("../results/plots/fig5_cotrain_lm_analysis.png", width: 95%),
  caption: [アーカイブ参照ゲート協調学習の学習曲線、系列長スケーリング（$T=256..2048$）、位置区間別 BPC 利得およびゲート発火分布。],
)

表 6・図 5 の通り、`DS_DecoupledCoTrain` は $T = 512$ 標準検証でオリジナル `B0`（`2.1116`）を `-0.0494 BPC` 改善する #strong[`2.0622 BPC`] に到達し、KV キャッシュ 24 倍を持つ $T = 512$ 継続学習済み RoPE Transformer（`2.0600`）と `0.0022 BPC` 差の同等精度を達成した。さらに長文脈 $T = 1024$ および $T = 2048$ では #strong[`1.9575 / 1.9555 BPC` で全モデル中最良]となり、実機 CPU System RAM Tier-3 1-token 逐次推論でも定数 `85.1 KB` GPU State（`B0` 比 `33%` 減、$T=1024$ TF KV の `1/48`）で並列 QAT と $"KLD" = 0.0001$・`Top-1 = 100.0%` の完全一致を確認した。

// -------------------- 6. PHASE 6 FUJITSU PHOTON --------------------
= 6. 参考対照ベンチマーク：富士通 PHOTON（`arXiv:2512.20687`）との横断比較

さらに垂直階層型モデルとの客観的な比較を行うため、富士通らの #strong[PHOTON]（`L = 2` 階層、`Enc1/Enc2/Dec2/Dec1`）[8] を論文 Section 2・Appendix A・Table 10 仕様に完全準拠して実装した（`meta` デバイス上で論文 Table 10 600M モデルの全モジュールパラメータ合計 `646,399,104` ＋開始潜在 `1,664` との 1 パラメータ誤差なき整数一致、`future_leak = 0.0000e+00`、並列 `forward()` と逐次 `HierGen` の誤差 `3.58e-7` を検証済み）。
なお実装上極めて重要な発見として、論文式 (1) の再帰整合損失 $cal(L)_"rec" = 1 - cos(hat(X)^((1)), X^((1)))$ を $alpha = 0.3$ で学習する際、ボトムアップ側ターゲット $X^((1))$ に stop-gradient を入れないと `Enc1` が定数ベクトルへ崩壊（`cos = 1.000`, `2x2` BPC が `4.16` へ退化）することが判明した。$cal(L)_"rec" = "mean"(1 - cos(hat(X)^((1)), "sg"[X^((1))]))$ とすることで健全に収束し（`4x4` で `cos = 0.759`）、`4x4 HierGen` BPC が `3.3249 -> 3.2518` へ改善するとともに `RecGen` の長文脈ドリフトもほぼ半減（`+0.792 -> +0.454` BPC）した。

#figure(
  booktable(
    columns: (1.78fr, 0.72fr, 0.78fr, 0.78fr, 0.85fr, 0.80fr, 0.92fr, 0.80fr, 0.98fr),
    align_spec: (left, right, right, right, right, right, right, right, right),
    [*モデル (約3.3M, $B=16$ PF/DE)*], [*Params*], [*`T=512` BPC*], [*`T=2048` BPC*], [*PF State/KV*], [*PF 速度*], [*PF State-TPM*], [*DE 速度*], [*DE State-TPM*],
    [`T0_RoPE_Transformer`], [3.281M], [*1.9489*], [2.2769], [8,700.0 KB], [1.50 K/s], [180.6], [1.81 K/s], [218.2 (`1.0x`)],
    [`B0_DeltaStream_3Tier`], [3.307M], [1.9830], [1.9753], [127.1 KB], [0.87 K/s], [7,191.6], [1.19 K/s], [9,849.1 (`45.1x`)],
    [`DS_DecoupledCoTrain_E5`], [*3.285M*], [1.9605], [*1.9555*], [*85.1 KB*], [0.29 K/s], [3,518.7], [0.53 K/s], [6,521.3 (`29.9x`)],
    [`PHOTON_2x2_HierGen` ($alpha=0$)], [3.282M], [2.9312], [2.9970], [1,636.5 KB], [3.59 K/s], [2,302.5], [5.25 K/s], [3,365.4 (`15.4x`)],
    [`PHOTON_2x2_RecGen` ($alpha=0.3$)], [3.282M], [3.0032\*], [5.1612], [550.5 KB], [5.87 K/s], [11,189.2], [6.28 K/s], [11,962.7 (`54.8x`)],
    [`PHOTON_4x4_HierGen` ($alpha=0.3$)], [3.299M], [3.2323], [3.2290], [696.5 KB], [11.05 K/s], [16,638.3], [12.83 K/s], [19,316.6 (`88.5x`)],
    [*`PHOTON_4x4_RecGen` ($alpha=0.3$)*], [3.299M], [—], [3.6797], [*156.5 KB*], [*12.58 K/s*], [*84,284.9*], [*14.07 K/s*], [*94,244.3 (`431.9x`)*],
  ),
  caption: [同一条件英語 Byte-LM 品質および論文 Table 1 準拠の PF（`2048 in / 128 out`）・DE（`128 in / 2048 out`）マルチクエリ効率（$B=16$）。TPM の単位は `K tok/s/GiB`。\*`3.0032` は教師強制 BPC、第 4 列は逐次 `RecGen` BPC。],
)

#figure(
  booktable(
    columns: (1.58fr, 0.76fr, 0.76fr, 0.76fr, 0.90fr, 0.92fr, 0.92fr, 0.95fr),
    align_spec: (left, right, right, right, right, right, right, right),
    [*アーキテクチャ / 推論モード*], [*MQAR `kv=16`*], [*MQAR `kv=64`*], [*MQAR `kv=128`*], [*128M KV \@1k*], [*128M KV \@128k*], [*128M Peak \@128k*], [*128M 速度 \@128k*],
    [`RoPE Transformer (MHA)`], [96.3%], [35.4%\*], [1.6%\*], [50.3 MB], [6,442.4 MB], [7,602.2 MB], [7.7 tok/s],
    [`RoPE Transformer (GQA-4)`], [—], [—], [—], [16.8 MB], [2,147.5 MB], [2,520.4 MB], [6.5 tok/s],
    [`Original DeltaStream (B0)`], [99.2%], [43.8%], [16.7%], [*1.22 MB*], [*1.22 MB*], [*340.7 MB*], [18.8 tok/s],
    [*`DS + E8/E5-Retain` (提案)*], [*100.0%*], [*100.0%*], [*100.0%*], [*0.81 MB*], [*0.81 MB*], [*339.9 MB*], [15.2 tok/s],
    [`PHOTON 2x2 (HierGen)` 全体平均], [33.0%], [27.8%], [24.5%], [9.52 MB], [1,208.1 MB], [2,786.6 MB], [92.4 tok/s],
    [↳ *メタチャンク境界位置 (25%)*], [*100.0%*], [*100.0%*], [*86.7%*], [—], [—], [—], [—],
    [↳ *チャンク内部位置 (75%)*], [10.7%], [3.8%], [3.8%], [—], [—], [—], [—],
    [`PHOTON 4x4 (HierGen)`], [7.8%], [4.1%], [2.5%], [4.19 MB], [503.6 MB], [1,358.4 MB], [239.0 tok/s],
    [*`PHOTON 4x4 (RecGen, Offload)`*], [7.4%], [3.9%], [2.0%], [*1.05 MB*], [*100.9 MB*], [*477.7 MB*], [*271.0 tok/s*],
  ),
  caption: [約700k パラメータ MQAR 飽和連想検索（PHOTON の構造的位置別分解を含む）および 128M（`16L`, $d=768, H=12$）RTX 4060 実機長文脈スケーリング（$T = 1"k" -> 128"k"$）。],
)

#figure(
  image("../results/plots/fig6_photon_comparison.png", width: 99%),
  caption: [全 4 パラダイム横断の 6 パネル比較：(a) 英語 Byte-LM 系列長スケーリング、(b) PHOTON メタチャンク内オフセット別 BPC、(c) DE State-TPM vs. BPC トレードオフ、(d) MQAR 飽和想起、(e) 128M GPU State/KV スケーリング、(f) 128M デコード速度。],
)

表 7・表 8 および図 6 から、PHOTON と提案手法の本質的な強み・弱みが明確に分離された：
1. #strong[PHOTON の圧倒的スループットと `432倍` TPM]：1 ステップのトップレベル更新あたり 16 トークンをチャンク並列生成し最上位 1/4 層の $"KV"^((2))$ のみを保持することで、`PHOTON_4x4_RecGen` はマルチクエリ DE で #strong[`14.07 K tok/s`（Transformer の `7.8倍`）・State-TPM `94,244 K tok/s/GiB`（`431.9倍`）]を達成し、128M $T = 128"k"$ でも KV #strong[`100.9 MB`（MHA の `1/64`）・Peak VRAM `477.7 MB`・`271 tok/s`] を維持した。また RoPE 進行レートが 1/16 に圧縮されるため $T = 2048$ でも外挿劣化が一切生じない。
2. #strong[細粒度トークン境界損失と「クエリ盲目トップダウン・ボトルネック」]：一方、16-byte メタチャンク内のオフセット別 BPC（図 6b）を解析すると、各 4-byte チャンク内では局所自己回帰により `4.53 -> 3.32 -> 2.75 -> 2.42` と急減するが、並列デコードされるチャンク先頭（`offset = 4, 8, 12`）では先行チャンクの文字を見られないため単語途中の境界で `4.53〜4.83` BPC へ跳ね上がる（サブワード語彙前提の設計特性）。さらに MQAR をクエリ位置別に分解（表 8）すると、#strong[`PHOTON_2x2_HierGen` はクエリ鍵がメタチャンク末尾に来て `Enc2` がグローバル KV を直接検索できた位置（25%）では `kv = 64` まで `100.0%`・`kv = 128` でも `86.7%` 正答する一方、残り 75% のチャンク内部位置および再符号化を省く `RecGen` では局所デコーダが単一ベクトル $X_g^((2)) in RR^128$ のみに依存するため `2〜10%` に留まる]ことが初めて定量的に実証された。

// -------------------- 7. LIMITATIONS & CONCLUSION --------------------
= 7. 制約事項の開示および結論

#callout("実験スコープと制約の明示", col: rgb("#9a3412"), bg: rgb("#fff7ed"))[
  (1) #strong[非融合 Eager-PyTorch 実装での速度計測]：全レイテンシはカスタム Triton/CUDA 融合カーネルや CUDAGraph を用いない統一 Eager PyTorch 実測値であり、融合カーネル化および Pinned DMA 非同期プリフェッチにより DeltaStream・System-RAM アーカイブの実測 `tok/s` はさらに向上し得る。(2) #strong[トークナイザ粒度]：言語モデリング学習比較は UTF-8 バイト単位（`TinyShakespeare`, 約 3.3M）で実施しており、32k〜64k サブワード BPE・125M〜1B 規模での `Decoupled-QK` 対 PHOTON 比較が次段階の重要課題である。(3) #strong[System RAM の漸近成長]：Tier-3 退避は #strong[GPU VRAM を厳密 $O(1)$] に保つ一方、CPU System RAM は $O(T)$（3.3M で約 `1.3 MB / 1k tok`）で増加するため、100万トークン超では重要度付き RAM 剪定との併用が有効となる。
]

#strong[結論]：#strong[サブワード語彙下での超高スループット・マルチクエリ TPM 最優先領域]では stop-gradient 再帰整合損失を備えた #strong[PHOTON（`4x4 RecGen`）]が圧倒的な速度優位（Transformer 比 `7.8倍` 速度・`432倍` TPM・KV `1/64`）を発揮する。対照的に、#strong[任意長ストリームでの厳密 $O(1)$ GPU VRAM 保証・細粒度言語モデリング精度・高密度知識の `100%` 厳密連想検索]が求められる領域では、#strong[DeltaStream に Tier-1 圧縮（`E1-INT8` / `E4-TierAware`）と分離鍵 System-RAM アーカイブ協調学習（`Decoupled-QK`）を統合した提案アーキテクチャ]が、わずか `85 KB〜0.81 MB` の固定 GPU State 枠内で Transformer の精度維持と定数 VRAM 推論を高い次元で両立する。

// -------------------- REFERENCES --------------------
= 参考文献（References）

#set text(size: 8.4pt)
#set par(leading: 0.54em, spacing: 0.55em)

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
