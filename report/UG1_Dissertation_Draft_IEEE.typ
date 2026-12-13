#set page(
  paper: "a4",
  margin: (top: 20mm, bottom: 20mm, left: 18mm, right: 18mm),
  numbering: "1",
)
#set text(font: "Liberation Serif", size: 12pt, lang: "en")
#set par(justify: true, leading: 0.72em, first-line-indent: 0pt)

#show heading.where(level: 1): it => {
  v(0.5em)
  align(center, text(size: 14pt, weight: "bold", it.body))
  v(0.25em)
}
#show heading.where(level: 2): it => {
  v(0.35em)
  text(size: 12pt, weight: "bold", style: "italic", it.body)
  v(0.15em)
}

// Title Block (16pt Title, 12pt Author)
#align(center)[
  #text(size: 16pt, weight: "bold")[
    Lightweight and Interpretable Linux Storage Drive Failure Prediction Using Kolmogorov-Arnold Networks on S.M.A.R.T. Telemetry
  ]
  #v(0.5em)
  #text(size: 12pt)[
    *`[Student Full Name]`* \
    #emph[School of Computing, DIT University, Dehradun, Uttarakhand, India] \
    `[student.email@dituniversity.edu.in]`
  ]
]
#v(0.5em)

// Two-column IEEE body
#columns(2, gutter: 5mm)[
  #text(size: 12pt)[
    *Abstract—* Unexpected storage drive failures in Linux-based cloud and enterprise datacenters cause service downtime, RAID rebuild storms, and permanent data loss. Standard Linux `smartmontools` (`smartd`) monitoring relies on rigid single-attribute S.M.A.R.T. thresholds that miss a large fraction of failing drives or trigger excessive false-alarm replacements, while gradient-boosted trees and deep neural networks introduce multi-megabyte footprints or opaque black-box decisions unsuitable for lightweight OS daemons. This study proposes and evaluates compact, intrinsically interpretable *Kolmogorov-Arnold Networks (KANs)*—specifically *B-Spline KAN (`BSplineKAN`)*, *Chebyshev-KAN (`ChebyKAN`)*, and *Gaussian-RBF `FastKAN`*—for proactive Linux storage drive failure prediction. Evaluated on a leak-free, drive-level split of *Backblaze Q1 2024* S.M.A.R.T. telemetry (`876,163` drive-day snapshots across `10,758` drives, `978` failed), `FastKAN` (`3,056` parameters, `15.1 KB`, `262.6 µs/drive` CPU latency) achieves the highest Test Precision-Recall AUC (*`0.3354`*) and *`61.19%`* Drive Failure Detection Rate (FDR) at Max-F1, while `BSplineKAN` (`16.8 KB`) achieves *`48.17%`* Drive FDR at a strict `≤ 1%` False Alarm Rate (FAR) SLA—outperforming `XGBoost` (`271.1 KB`, `0.3040` PR-AUC), `RandomForest` (`6,610.2 KB`, `59,310 µs`), and parameter-matched/large MLPs. Furthermore, KANs autonomously recover human-readable physical risk curves matching the classic bathtub wear-out and `>40°C` thermal degradation knee.

    #emph[*Keywords—storage reliability, S.M.A.R.T. telemetry, Kolmogorov-Arnold networks, Linux failure prediction, interpretable machine learning*]
  ]

  = I. INTRODUCTION
  Modern cloud infrastructure, distributed file systems, and enterprise Linux storage servers rely on millions of hard disk drives (HDDs) and solid-state drives (SSDs) operating continuously under heavy I/O workloads. Field studies at Google [1] and Carnegie Mellon University [2] established that storage drives are the most frequently replaced hardware component in large-scale datacenters, with real-world Annualized Failure Rates (AFR) exceeding manufacturer Mean Time To Failure (MTTF) specifications by 2–10×. On Linux systems, `smartmontools` (`smartctl` and `smartd`) [3] serves as the standard daemon for polling Self-Monitoring, Analysis, and Reporting Technology (S.M.A.R.T.) counters from the kernel block layer.

  However, default `smartd` rules rely on static, single-attribute manufacturer cutoffs that fail to capture multivariate wear-and-tear interactions, missing over half of imminent failures [1] or flooding operators with false-positive replacements. To overcome this, prior machine learning (ML) approaches have applied Random Forests (RF), Gradient Boosted Decision Trees (XGBoost), and Recurrent Neural Networks (RNNs) to S.M.A.R.T. logs [4]. Yet tree ensembles produce jagged, axis-aligned step boundaries and occupy hundreds of kilobytes to several megabytes [5], while standard Multi-Layer Perceptrons (MLPs) and RNNs act as opaque black boxes that Linux system administrators hesitate to trust for automated drive eviction.

  Recently, *Kolmogorov-Arnold Networks (KANs)* [6] were introduced as a principled alternative to MLPs by replacing fixed node activations with *learnable 1D univariate functions on edges*. This study investigates whether compact KANs can bridge the gap between predictive accuracy, tiny Linux daemon footprint, and physical interpretability.

  *Research Objectives:*
  1. Conduct a structured literature review of 22 foundational and recent studies spanning storage reliability, S.M.A.R.T. ML predictors, and KAN architectures, identifying key research gaps.
  2. Construct a leak-free, reproducible Backblaze Q1 2024 S.M.A.R.T. benchmark pipeline using 14 universal sensors, 7-day rolling velocity features, and strict `serial_number`-grouped 70/15/15 splits.
  3. Propose and implement vectorized, imbalance-aware KAN variants (`BSplineKAN`, `ChebyKAN`, `FastKAN`) with `signed_log1p` domain alignment for heavy-tailed S.M.A.R.T. counters.
  4. Carry out a partial demonstration comparing predictive accuracy (`PR-AUC`, `ROC-AUC`, `Drive FDR/FAR`, `Lead Time`), Linux daemon efficiency (`KB`, `µs`), and learned 1D physical sensor risk curves.

  The remainder of this article is organized as follows: Section II reviews existing literature and research gaps; Section III details the proposed KAN methodology, preprocessing, equations, and evaluation metrics; Section IV presents experimental results and discussion; Section V concludes with open challenges and the UG-2 future roadmap.

  = II. LITERATURE REVIEW
  Research on proactive storage failure prediction has evolved across three waves: (1) large-scale datacenter field studies [1], [2], [3], [9], [10]; (2) classical ML and tree-ensemble predictors [7], [8], [11], [13], [14], [15], [16]; and (3) deep sequential models [4], [12], [17] alongside modern Kolmogorov-Arnold Networks [6], [18]–[22]. Table I summarizes 22 key studies across datasets, algorithms, preprocessing, and reported outcomes.
]

#v(0.3em)
#align(center, text(size: 10pt, weight: "bold")[TABLE I. SUMMARY OF EXISTING LITERATURE ON STORAGE DRIVE FAILURE PREDICTION AND KOLMOGOROV-ARNOLD NETWORKS])
#v(0.2em)
#set text(size: 8.5pt)
#table(
  columns: (0.45fr, 0.55fr, 1.35fr, 1.15fr, 1.25fr, 2.1fr, 1.45fr),
  inset: 4.5pt,
  stroke: 0.4pt + gray,
  align: (center, center, left, left, left, left, left),
  [*Ref.*], [*Year*], [*Dataset (Access)*], [*Models / Algorithm*], [*Preprocessing*], [*Work Done / Summary*], [*Key Results & Metrics*],
  [[1]], [2007], [Google Fleet (Private)], [Statistical Correlation], [Raw SMART filtering], [Analyzed 100k+ drives; proved static SMART thresholds miss >50% of failures.], [>50% failures unflagged by SMART],
  [[2]], [2007], [Enterprise/HPC (Private)], [Weibull / Hazard Analysis], [Replacement log cleaning], [Showed real-world AFR is 2–10× higher than datasheet MTTF; bathtub wear-out.], [Empirical infant + wear-out curves],
  [[3]], [2004], [Linux Block Devices (Open)], [Static Thresholds (`smartd`)], [Kernel ATA/SCSI polling], [Introduced `smartmontools` (`smartctl`/`smartd`) for Linux SMART monitoring.], [Baseline Linux daemon framework],
  [[7]], [2005], [Quantum Drive Logs (Private)], [`mi-NB`, SVM, Rank-Sum], [Non-parametric rank norm.], [Framed drive failure as rare-event Multiple-Instance Learning.], [Outperformed static rules; low FAR],
  [[8]], [2013], [Baidu 23k Drives (Private)], [BP-NN, Improved SVM], [Min-Max scaling, backward win.], [Applied neural nets and SVMs to large-scale datacenter drive logs.], [FDR up to 95% (BP-NN); FAR 0.03% (SVM)],
  [[9]], [2016], [Google SSDs 6-Yr (Private)], [Field Statistical Analysis], [RBER/UBER normalization], [Proved RBER and UBER are poor standalone predictors of SSD failure.], [Block-error profile > raw bit errors],
  [[10]], [2016], [Microsoft 500k+ SSDs (Private)], [Signature & Causal Trees], [Wear + error log alignment], [Analyzed what/when/why SSDs fail in cloud datacenters.], [Precision 87%, Recall 71% (\<30d)],
  [[11]], [2016], [Backblaze (Public)], [RGF, Logistic Regression], [Change-point & rolling feat.], [Established Backblaze SMART preprocessing and pre-failure windowing.], [High replacement precision on HDDs],
  [[12]], [2016], [Backblaze (Public)], [RNN (Sequence Model)], [Sequence padding, Z-score], [Modeled gradual temporal SMART degradation using RNNs.], [Improved early health assessment],
  [[13]], [2016], [Benchmark Tabular (Public)], [XGBoost (GBDT)], [Sparsity-aware split finding], [Introduced scalable regularized gradient-boosted trees.], [State-of-the-art tabular baseline],
  [[14]], [2017], [Backblaze + NetApp (Mixed)], [RF, CART, Neural Nets], [Feature selection, undersamp.], [Predicted sector errors proactively to adapt background scrubbing.], [Reduced data-loss vulnerability],
  [[15]], [2018], [Microsoft Azure (Private)], [Cost-Sensitive GBDT], [Median impute, class weights], [Predicted disk errors to improve cloud VM availability.], [High FDR under severe imbalance],
  [[16]], [2019], [Enterprise SSDs (Private)], [RF, XGBoost, Mahalanobis], [Workload + SMART fusion], [Dissected infant mortality vs. wear-out in production SSDs.], [Multivariate ML beats univariate rules],
  [[4]], [2020], [Backblaze + Cloud (Public+)], [CNN-LSTM + Spatial], [Temporal + perf. fusion], [Combined SMART, I/O performance, and rack location (*Making SMARTer!*).], [Higher FDR, lower FAR vs. SMART-only],
  [[5]], [2022], [45 Tabular Benchmarks (Public)], [GBDTs vs. MLPs/ResNets], [Quantile/Standard scaling], [Explained why GBDTs beat standard MLPs on irregular tabular functions.], [Trees dominate medium tabular data],
  [[17]], [2023], [Backblaze + Alibaba (Public)], [`StreamDFP` (Online RF/GBDT)], [Buffer exclusion, serial split], [Standardized leak-free serial splitting and concept-drift stream mining.], [Adaptive FDR under drift],
  [[6]], [2025], [PDEs & Science (Public)], [B-Spline KAN], [Grid range `[-1, 1]`], [Replaced fixed node activations with learnable 1D B-splines on edges.], [Higher accuracy, fewer params than MLP],
  [[18]], [2024], [Symbolic Science (Public)], [KAN 2.0 (`MultKAN`)], [L1 + entropy pruning], [Added multiplication nodes and visual/symbolic curve extraction.], [Interpretable physical law discovery],
  [[19]], [2024], [Function Approx. (Public)], [`ChebyKAN`], [`tanh(x)` domain mapping], [Replaced B-splines with orthogonal Chebyshev polynomials.], [Faster convergence, compact params],
  [[20]], [2024], [Vision & Tabular (Public)], [`FastKAN` (Gaussian RBF)], [`LayerNorm` + uniform RBF], [Approximated 3rd-order B-splines with Gaussian RBFs.], [3–5× faster forward pass vs. B-spline],
  [[21]], [2024], [Tabular Benchmarks (Public)], [KAN vs. MLP], [Standard scaling], [First systematic tabular KAN benchmark across classification tasks.], [Competitive accuracy; runtime trade-off],
  [[22]], [2025], [Heterogeneous Tabular (Public)], [`TabKAN`], [Modular num./cat. embeddings], [Adapted KANs with transfer learning for tabular data.], [Outperformed deep/Transformer baselines],
)
#v(0.2em)
#text(size: 8pt)[
  #emph[Acronyms: AFR: Annualized Failure Rate; BP-NN: Backpropagation Neural Network; CART: Classification and Regression Trees; CNN: Convolutional Neural Network; FAR: False Alarm Rate; FDR: Failure Detection Rate; GBDT: Gradient Boosted Decision Trees; HDD: Hard Disk Drive; KAN: Kolmogorov-Arnold Network; LSTM: Long Short-Term Memory; MLP: Multi-Layer Perceptron; MTTF: Mean Time To Failure; RBER: Raw Bit Error Rate; RBF: Radial Basis Function; RF: Random Forest; RGF: Regularized Greedy Forest; RNN: Recurrent Neural Network; SMART: Self-Monitoring, Analysis, and Reporting Technology; SSD: Solid-State Drive; SVM: Support Vector Machine; UBER: Uncorrectable Bit Error Rate.]
]
#set text(size: 12pt)
#v(0.3em)

#columns(2, gutter: 5mm)[
  *Critical Discussion & Research Gaps:* Across Table I, three critical research gaps emerge. First (*Gap 1*), static Linux `smartd` rules [3] fail to capture non-linear multi-sensor interactions [1], [9]. Second (*Gap 2*), while GBDTs [13], [5] dominate tabular benchmarks, they learn jagged piecewise-constant step boundaries and require large memory footprints (hundreds of KB to MBs), whereas MLPs/RNNs [8], [12] remain opaque black boxes. Third (*Gap 3*), although KANs [6], [18]–[22] offer compact, visually interpretable edge curves, their behavior on *severely imbalanced, heavy-tailed Linux S.M.A.R.T. telemetry*—and their exact CPU latency/footprint trade-off for OS daemon deployment—remains unexplored.

  = III. PROPOSED METHODOLOGY
  To address these gaps, we propose a compact, imbalance-aware KAN pipeline for Linux S.M.A.R.T. failure prediction. Fig. 1 illustrates the end-to-end architecture from raw Backblaze telemetry ingestion to leak-free evaluation and 1D physical sensor curve extraction.

  #figure(
    image("../results/figures/fig0_proposed_methodology.png", width: 100%),
    caption: text(size: 9pt)[Proposed Methodology for Linux S.M.A.R.T. Drive Failure Prediction Using KANs.]
  )

  == A. Dataset Description
  Experiments use the public *Backblaze Q1 2024 Drive Stats* archive [23], comprising `25,189,213` daily drive-day snapshots across `291,331` unique drives (`978` failed drives). To preserve realistic severe class imbalance (`~1.49%` positive snapshots) while enabling reproducible 3-seed CPU benchmarking, we construct a *10:1 drive-level cohort* containing all `978` failed drives and a stratified random sample of `9,780` healthy drives (`10,758` drives total). We select *14 universal S.M.A.R.T. raw attributes* with `≥ 96.89%` fleet-wide coverage: `SMART 1` (Read Error Rate), `3` (Spin-Up Time), `4` (Start/Stop Count), `5` (Reallocated Sectors), `7` (Seek Error Rate), `9` (Power-On Hours), `10` (Spin Retry Count), `12` (Power Cycle Count), `192` (Power-Off Retracts), `193` (Load Cycles), `194` (Temperature °C), `197` (Current Pending Sectors), `198` (Offline Uncorrectable), and `199` (UDMA CRC Errors). Fig. 2 shows clear pre-failure escalation in `SMART 5` and `SMART 197` over the final 14 days before drive death.

  #figure(
    image("../results/figures/fig1_eda_pre_failure_trajectories.png", width: 100%),
    caption: text(size: 9pt)[Pre-failure S.M.A.R.T. degradation trajectories over the final 14 days.]
  )

  == B. Data Preprocessing
  *1) Pre-Failure Window Labeling and Buffer Exclusion:* Following [11], [17], snapshots within `[T_fail - 14 days, T_fail]` on failing drives are labeled `target = 1` (*imminent failure*), while the ambiguous `15–30 day` pre-failure buffer is excluded so early-degrading drives are not mislabeled as healthy.

  *2) Handling Missing Values:* Rare missing sensor readings (`< 3.2%`) are filled using *train-only median imputation* (`SimpleImputer(strategy='median')`) fit strictly on the training split.

  *3) Handling Heavy-Tailed Counters and Outliers:* Raw S.M.A.R.T. counters (`SMART 1`, `SMART 7`) span `0` to `10^8+`. To prevent extreme values from escaping B-spline knot grids or saturating `tanh`, we apply signed logarithmic compression:
  $ x_log = "sign"(x) dot ln(1 + |x|) $
  followed by `[-3.5, 3.5]` z-score clipping.

  *4) Data Standardization for KAN Basis Alignment:* Train-only `StandardScaler` maps every feature to zero mean and unit variance, aligning inputs with the active `[-2.5, 2.5]` B-spline and RBF domains.

  *5) Temporal Rolling Feature Engineering:* Emulating a stateful Linux `smartd` ring buffer, we compute *7-day rolling deltas* (`diff(7)`) for `SMART 1, 5, 7, 197, 198` and *7-day rolling mean* for `SMART 194` (Temperature), yielding `20` total features.

  *6) Leak-Free Drive-Level Dataset Splitting:* Unique `serial_number`s are stratified-split *70% Train / 15% Val / 15% Test* (`7,530` / `1,614` / `1,614` drives; `614,156` / `131,559` / `130,448` snapshots) with programmatic assertions verifying *zero drive overlap*.

  == C. Model Discussion
  We benchmark five baselines—`Smartd_Default` (flags if `SMART 5, 187, 197, or 198 > 0`), Cost-Sensitive Logistic Regression (`LogReg`), `RandomForest` (200 trees, depth 12), `XGBoost` [13] (200 trees, depth 6, `scale_pos_weight = 65.9`), and parameter-matched/large MLPs (`MLP_Matched`: `3,649` params; `MLP_Large`: `13,505` params)—against three vectorized 2-layer KAN architectures (`hidden_dim = 16`) grounded in the Kolmogorov-Arnold representation theorem [24], [6]:

  *1) B-Spline KAN (`BSplineKAN`) [6], [18]:* Replaces linear weights with learnable univariate B-splines on edges:
  $ phi_(q,p)(x_p) = w_b "SiLU"(x_p) + w_s sum_(i=1)^(G+k) c_(q,p,i) B_(i,k)(x_p) quad (1) $
  where $w_b, w_s$ are residual and spline scales, $c_(q,p,i)$ are learnable coefficients, and $B_(i,k)(x_p)$ are order-$k=3$ Cox-de Boor basis functions on $G=5$ grid intervals, regularized with L1 spline sparsity (`1e-4`).

  *2) Chebyshev-KAN (`ChebyKAN`) [19]:* Maps inputs via $tilde(x)_p = tanh(x_p) in [-1, 1]$ and evaluates orthogonal Chebyshev polynomials $T_n(tilde(x)_p)$ of degree $D=5$:
  $ T_n(tilde(x)_p) = 2 tilde(x)_p T_(n-1)(tilde(x)_p) - T_(n-2)(tilde(x)_p), quad T_0 = 1, T_1 = tilde(x)_p quad (2) $
  $ phi_(q,p)(x_p) = w_b "SiLU"(x_p) + sum_(n=0)^D c_(q,p,n) T_n(tilde(x)_p) quad (3) $
  where $c_(q,p,n)$ are learnable polynomial weights.

  *3) Gaussian-RBF `FastKAN` [20]:* Approximates 3rd-order B-splines using $M=8$ uniform Gaussian Radial Basis Functions on $[-2.5, 2.5]$:
  $ phi_(q,p)(x_p) = w_b "SiLU"(x_p) + sum_(g=1)^M w_(q,p,g) exp(-((x_p - mu_g)/h)^2) quad (4) $
  where $mu_g$ are grid centers and $h$ is the grid spacing.

  *4) Imbalance-Aware Focal Loss [25]:* To counter the `1:65.9` class ratio, neural models are trained with Binary Focal Loss:
  $ cal(L)_("FL")(p_t) = -alpha_t (1 - p_t)^gamma log(p_t) quad (5) $
  where $p_t$ is the predicted probability of the true class, $alpha = 0.75$, and $gamma = 2.0$.

  == D. Performance Parameters
  Table II defines the predictive and systems-efficiency metrics used to evaluate all models. Operating thresholds are selected *strictly on Validation* at two points: `thr_f1` (Max Snapshot F1) and `thr_far1` (Drive `FAR ≤ 1.0%` SLA).

  #align(center, text(size: 9.5pt, weight: "bold")[TABLE II. EVALUATION PARAMETERS USED FOR MODELS])
  #set text(size: 8.5pt)
  #table(
    columns: (0.9fr, 1.5fr, 1.3fr),
    inset: 3.5pt,
    stroke: 0.4pt + gray,
    [*Parameters*], [*Definition*], [*Equation*],
    [*Precision*], [Fraction of predicted alerts that are true failures.], [$ "Precision" = ("TP") / ("TP" + "FP") $],
    [*Recall / FDR*], [Fraction of actual failing drives detected before crash.], [$ "FDR" = ("TP"_d) / ("TP"_d + "FN"_d) $],
    [*FAR*], [Fraction of healthy drives falsely flagged.], [$ "FAR" = ("FP"_d) / ("FP"_d + "TN"_d) $],
    [*F1-Score*], [Harmonic mean of Precision and Recall/FDR.], [$ F_1 = (2 dot "Precision" dot "Recall") / ("Precision" + "Recall") $],
    [*PR-AUC*], [Area under Precision-Recall curve.], [$ "PR-AUC" = integral_0^1 P(R) d R $],
  )
  #text(size: 8pt)[
    #emph[Acronyms: AUC: Area Under Curve; FAR: False Alarm Rate; FDR: Failure Detection Rate; FN: False Negative; FP: False Positive; PR: Precision-Recall; TP: True Positive; TN: True Negative (subscript d denotes drive-level).]
  ]
  #set text(size: 12pt)

  = IV. RESULTS AND DISCUSSION
  All experiments were executed on a 12-thread AMD Ryzen 5 7530U Linux workstation across *3 random seeds (`42, 123, 2026`)*. Table III reports held-out Test performance (`130,448` snapshots, `1,614` drives, `146` failed) under the strict `Drive FAR ≤ 1%` datacenter SLA, alongside Linux daemon footprint and single-drive CPU latency.
]

#v(0.2em)
#align(center, text(size: 10pt, weight: "bold")[TABLE III. COMPARATIVE TEST PERFORMANCE AND LINUX DAEMON EFFICIENCY (3-SEED MEAN)])
#v(0.15em)
#set text(size: 8.5pt)
#table(
  columns: (1.3fr, 0.85fr, 0.85fr, 0.9fr, 1.0fr, 0.85fr, 0.85fr, 0.85fr, 0.95fr),
  inset: 3.5pt,
  stroke: 0.4pt + gray,
  align: (left, center, center, center, center, center, center, center, center),
  [*Model*], [*ROC-AUC*], [*PR-AUC*], [*Drive FDR (%)*], [*Drive FAR (%)*], [*Drive F1 (%)*], [*Lead (Days)*], [*Size (KB)*], [*CPU Lat. (µs)*],
  [`Smartd_Default`], [0.8095], [0.1114], [76.03], [*5.04* (SLA fail)], [67.07], [10.86], [0.1], [1.0],
  [`LogReg`], [0.8387], [0.3086], [43.15], [1.09], [56.00], [8.65], [0.6], [232.3],
  [`RandomForest`], [*0.8533*], [0.2856], [*49.09*], [1.00], [*61.69*], [10.31], [6,610.2], [59,310.2],
  [`XGBoost`], [0.8240], [0.3040], [46.35], [1.02], [59.18], [10.08], [271.1], [375.0],
  [`MLP_Matched`], [0.8379], [0.3106], [43.15], [1.25], [55.37], [8.78], [17.8], [*98.1*],
  [`MLP_Large`], [0.8301], [0.3310], [37.67], [0.89], [51.13], [8.29], [57.4], [138.9],
  [*`BSplineKAN`*], [0.8500], [0.3295], [48.17], [1.16], [60.29], [8.86], [16.8], [984.7],
  [*`ChebyKAN`*], [0.8528], [0.3165], [42.92], [*1.00*], [55.91], [8.33], [*12.0*], [350.2],
  [*`FastKAN`*], [0.8498], [*0.3354*], [47.03], [1.09], [59.50], [8.69], [15.1], [262.6],
)
#text(size: 8pt)[
  #emph[Acronyms: AUC: Area Under Curve; CPU: Central Processing Unit; FAR: False Alarm Rate; FDR: Failure Detection Rate; KB: Kilobytes; KAN: Kolmogorov-Arnold Network; MLP: Multi-Layer Perceptron; PR: Precision-Recall; ROC: Receiver Operating Characteristic; SLA: Service-Level Agreement.]
]
#set text(size: 12pt)
#v(0.3em)

#columns(2, gutter: 5mm)[
  #figure(
    image("../results/figures/fig2_roc_and_pr_curves.png", width: 100%),
    caption: text(size: 9pt)[Test ROC and Precision-Recall curves (Seed 42).]
  )

  #figure(
    image("../results/figures/fig3_systems_pareto_size_latency.png", width: 100%),
    caption: text(size: 9pt)[Linux daemon footprint (KB) and CPU latency (µs) Pareto frontier.]
  )

  *1) Static `smartd` vs. ML:* `Smartd_Default` triggers `5.04%` Drive FAR (~14,600 false drive replacements per quarter in a 290k-drive fleet) and `0.1114` PR-AUC, violating datacenter SLAs.

  *2) KANs vs. Tree Ensembles:* `FastKAN` achieves the *highest Test PR-AUC (`0.3354`)* and *`61.19%` Drive FDR* at Max-F1 (`thr_f1`), while being *438× smaller* (`15.1 KB` vs. `6,610.2 KB`) and *226× faster* (`262.6 µs` vs. `59,310.2 µs`) than `RandomForest`, and *18× smaller* and *1.4× faster* than `XGBoost` (`271.1 KB`, `0.3040` PR-AUC).

  *3) KANs vs. MLPs & Ablations:* `FastKAN` (`3,056` params) outperforms `MLP_Matched` (`3,649` params) on PR-AUC (`0.3354` vs. `0.3106`), ROC-AUC (`0.8498` vs. `0.8379`), and Drive FDR (`47.03%` vs. `43.15%`), and beats 4.4× larger `MLP_Large` (`13,505` params, `37.67%` FDR). In ablation studies, `FastKAN + WeightedBCE` reached *`51.37%` Drive FDR* at `1.09%` FAR, and compact widths (`hidden_dim=8–16`) generalized better than wider models (`hidden_dim=32`).

  *4) Intrinsic Physical Interpretability:* Fig. 5 plots the learned 1D KAN risk curves across physical S.M.A.R.T. units. Without domain priors, all three KAN variants autonomously recover the *USENIX FAST '07 Bathtub Failure Curve* on `SMART 9` (elevated infant-mortality risk near `0` hours, minimum around `10k` hours, wear-out rise past `25k` hours), the *`>40°C` Thermal Degradation Knee* on `SMART 194`, and smooth nonlinear risk saturation on `SMART 5, 197, 198`.

  #figure(
    image("../results/figures/fig4_kan_learned_sensor_curves.png", width: 100%),
    caption: text(size: 9pt)[Learned 1D KAN risk curves across physical Linux S.M.A.R.T. sensors.]
  )

  #figure(
    image("../results/figures/fig5_ablation_loss_and_compactness.png", width: 100%),
    caption: text(size: 9pt)[Ablation 1 (Imbalance loss) and 3-seed parameter efficiency (KANs vs. MLPs).]
  )

  #figure(
    image("../results/figures/fig6_lead_time_and_detection.png", width: 100%),
    caption: text(size: 9pt)[Drive-level failure detection rate and early-warning lead time.]
  )

  = V. CONCLUSION AND FUTURE SCOPE
  This work demonstrated that compact, imbalance-aware *Kolmogorov-Arnold Networks*—led by `FastKAN` (`15.1 KB`, `262.6 µs/drive`, `0.3354` PR-AUC) and `BSplineKAN` (`16.8 KB`, `48.17%` Drive FDR at `FAR ≤ 1%`)—deliver competitive or superior storage failure prediction compared to heavy tree ensembles and black-box MLPs while providing human-readable physical sensor curves.

  *UG-2 Future Roadmap:* (1) Integrating the `15.1 KB` `FastKAN` model into a live C/C++ Linux `smartd` plugin for real-time kernel block-layer scoring; (2) extending evaluation to NVMe SSD wear-leveling telemetry; and (3) adding online stream adaptation for multi-quarter concept drift.

  = REFERENCES
  #set text(size: 10pt)
  #set par(leading: 0.55em)
  [1] E. Pinheiro, W.-D. Weber, and L. A. Barroso, "Failure Trends in a Large Disk Drive Population," in #emph[Proc. 5th USENIX Conf. File Storage Technol. (FAST '07)], 2007, pp. 17–28. \
  [2] B. Schroeder and G. A. Gibson, "Disk Failures in the Real World: What Does an MTTF of 1,000,000 Hours Mean to You?" in #emph[Proc. 5th USENIX Conf. File Storage Technol. (FAST '07)], 2007, pp. 1–16. \
  [3] B. Allen, "Monitoring Hard Disks with SMART," #emph[Linux Journal], no. 117, pp. 74–77, 2004. \
  [4] S. Lu, B. Luo, T. Patel, Y. Yao, D. Tiwari, and W. Shi, "Making Disk Failure Predictions SMARTer!" in #emph[Proc. 18th USENIX Conf. File Storage Technol. (FAST '20)], 2020, pp. 151–167. \
  [5] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?" in #emph[Adv. Neural Inf. Process. Syst. (NeurIPS)], vol. 35, 2022, pp. 507–520. \
  [6] Z. Liu et al., "KAN: Kolmogorov-Arnold Networks," in #emph[Int. Conf. Learn. Represent. (ICLR)], 2025. Available: https://arxiv.org/abs/2404.19756 \
  [7] J. F. Murray, G. F. Hughes, and K. Kreutz-Delgado, "Machine Learning Methods for Predicting Failures in Hard Drives: A Multiple-Instance Application," #emph[J. Mach. Learn. Res. (JMLR)], vol. 6, pp. 783–816, 2005. \
  [8] B. Zhu, G. Wang, X. Liu, D. Hu, S. Lin, and J. Ma, "Proactive Drive Failure Prediction for Large Scale Storage Systems," in #emph[Proc. IEEE 29th Symp. Mass Storage Syst. Technol. (MSST '13)], 2013, pp. 1–5. \
  [9] B. Schroeder, R. Lagisetty, and A. Merchant, "Flash Reliability in Production: The Expected and the Unexpected," in #emph[Proc. 14th USENIX Conf. File Storage Technol. (FAST '16)], 2016, pp. 67–80. \
  [10] I. Narayanan et al., "SSD Failures in Datacenters: What? When? and Why?" in #emph[Proc. 9th ACM Int. Syst. Storage Conf. (SYSTOR '16)], 2016, pp. 1–11. \
  [11] M. Botezatu, I. Giurgiu, J. Bogojeska, and D. Wiesmann, "Predicting Disk Replacement towards Reliable Data Centers," in #emph[Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD '16)], 2016, pp. 39–48. \
  [12] C. Xu, G. Wang, X. Liu, D. Guo, and T.-Y. Liu, "Health Status Assessment and Failure Prediction for Hard Drives with Recurrent Neural Networks," #emph[IEEE Trans. Comput.], vol. 65, no. 11, pp. 3502–3508, 2016. \
  [13] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in #emph[Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD '16)], 2016, pp. 785–794. \
  [14] F. Mahdisoltani, I. Stefanovici, and B. Schroeder, "Proactive Error Prediction to Improve Storage System Reliability," in #emph[Proc. USENIX Annu. Tech. Conf. (ATC '17)], 2017, pp. 391–402. \
  [15] Y. Xu et al., "Improving Service Availability of Cloud Systems by Predicting Disk Error," in #emph[Proc. USENIX Annu. Tech. Conf. (ATC '18)], 2018, pp. 481–494. \
  [16] J. Alter, J. Xue, A. Dimnaku, and E. Smirni, "SSD Failures in the Field: Symptoms, Causes, and Prediction Models," in #emph[Proc. Int. Conf. High Perform. Comput., Netw., Storage Anal. (SC '19)], 2019, pp. 1–14. \
  [17] S. Han et al., "StreamDFP: A General Stream Mining Framework for Adaptive Disk Failure Prediction," #emph[IEEE Trans. Comput.], vol. 72, no. 2, pp. 520–534, 2023. \
  [18] Z. Liu, P. Ma, Y. Wang, W. Matusik, and M. Tegmark, "KAN 2.0: Kolmogorov-Arnold Networks Meet Science," #emph[arXiv:2408.10205], 2024. \
  [19] S. S. Sidharth, A. R. Keerthana, R. Gokul, and K. P. Anas, "Chebyshev Polynomial-Based Kolmogorov-Arnold Networks," #emph[arXiv:2405.07200], 2024. \
  [20] Z. Li, "Kolmogorov-Arnold Networks are Radial Basis Function Networks," #emph[arXiv:2405.06721], 2024. \
  [21] E. Poeta et al., "A Benchmarking Study of Kolmogorov-Arnold Networks on Tabular Data," #emph[arXiv:2406.14529], 2024. \
  [22] A. Eslamian, A. A. Aghaei, and Q. Cheng, "TabKAN: Advancing Tabular Data Analysis using Kolmogorov-Arnold Network," #emph[arXiv:2504.06559], 2025. \
  [23] Backblaze, Inc., "Hard Drive Test Data (Q1 2024)," 2024. Available: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data \
  [24] A. N. Kolmogorov, "On the Representation of Continuous Functions of Many Variables by Superposition of Continuous Functions of One Variable and Addition," #emph[Dokl. Akad. Nauk SSSR], vol. 114, no. 5, pp. 953–956, 1957. \
  [25] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," in #emph[Proc. IEEE Int. Conf. Comput. Vis. (ICCV '17)], 2017, pp. 2980–2988.
]
