# Literature Survey & Research Gap Notes

**Topic:** Lightweight and Interpretable Linux Storage Drive Failure Prediction Using Kolmogorov-Arnold Networks (KANs) on S.M.A.R.T. Telemetry

---

## 1. Linux S.M.A.R.T. Monitoring & Datacenter Reliability Studies

### [1] Allen (2004) — *Monitoring Hard Disks with SMART* (*Linux Journal*)
- **Core Contribution:** Introduced `smartmontools` (`smartctl` and `smartd`) for Linux systems.
- **Mechanism:** Reads ATA/SATA/NVMe S.M.A.R.T. attributes from the kernel block layer and triggers alerts when normalized attribute values fall below manufacturer-defined static thresholds.
- **Limitation:** Static single-attribute thresholds ignore multivariate interactions (e.g., rising temperature + pending sectors + age) and miss ~40–55% of imminent failures.

### [2] Pinheiro, Weber, & Barroso (USENIX FAST '07) — *Failure Trends in a Large Disk Drive Population*
- **Dataset:** >100,000 consumer/enterprise drives in Google datacenters.
- **Key Findings:** First large-scale empirical proof that manufacturer SMART thresholds fail to predict a large fraction of drive failures (over 50% of failed drives showed no threshold-crossing SMART warning prior to death), though specific SMART counters (scan errors, reallocation counts, offline uncorrectables) strongly correlate with failure probability.

### [3] Schroeder & Gibson (USENIX FAST '07) — *Disk Failures in the Real World*
- **Key Findings:** Real-world Annualized Failure Rates (AFR) are 2–10× higher than datasheet MTTF specifications, and drive failure rates do not follow a simple constant hazard—showing both early infant mortality and wear-out phases.

### [4] Schroeder, Lagisetty, & Merchant (USENIX FAST '16) & [5] Narayanan et al. (ACM SYSTOR '16)
- **Key Findings:** Extended field reliability analysis to enterprise NAND Flash/SSDs across Google and Microsoft datacenters. Proved that single-metric thresholds (like RBER or UBER) are poor standalone predictors, whereas multivariate combinations of uncorrectable errors, reallocated sectors, and wear-out counters provide actionable early warning.

---

## 2. Machine Learning & Deep Learning for Disk Failure Prediction

| Paper | Venue | Models Used | Dataset | Key Findings & Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Murray et al. (2005)** | JMLR | Multiple-Instance Naive Bayes (`mi-NB`), SVM, Rank-Sum | 369 drives | ML beats static SMART thresholds with low False Alarm Rate (FAR), but early small-scale dataset. |
| **Zhu et al. (2013)** | IEEE MSST | Backpropagation Neural Net (BP-NN), SVM | 23,000+ drives | Achieved up to 95% FDR (BP-NN) and 0.03% FAR (SVM); however, BP-NN is an opaque black box. |
| **Botezatu et al. (2016)** | ACM KDD | Regularized Greedy Forest (RGF), Logistic Regression | Backblaze | Established Backblaze SMART preprocessing and pre-failure windowing; tree ensembles lack smooth physical curves. |
| **Xu et al. (2016)** | IEEE TC | Recurrent Neural Networks (RNN) | Backblaze | Modeled temporal degradation sequences; requires sequential state buffering and higher compute/RAM. |
| **Mahdisoltani et al. (2017)** | USENIX ATC | Random Forest, CART, Neural Nets | Backblaze + NetApp | Predicted sector errors proactively to adapt scrubbing; noted RF/GBDT interpretability limits. |
| **Xu et al. (2018)** | USENIX ATC | Cost-sensitive Gradient Boosted Trees | Microsoft Azure | Improved cloud service availability by predicting disk errors; highlighted extreme class imbalance. |
| **Alter et al. (2019)** | ACM/IEEE SC | Random Forest, XGBoost, Anomaly Detection | Enterprise SSDs | Multivariate ML captures hidden correlations across SMART counters. |
| **Lu et al. (2020)** | USENIX FAST | CNN-LSTM + Performance + Spatial features | Backblaze + Cloud | Showed combining SMART with temporal deltas/context improves FDR and lowers FAR. |
| **Han et al. (2023)** | IEEE TC | `StreamDFP` (Online Stream Mining) | Backblaze + Alibaba | Standardized strict drive-level splitting, pre-failure lookahead windows, and concept-drift evaluation. |

---

## 3. Kolmogorov-Arnold Networks (KANs) & Tabular Deep Learning

### [16] Liu et al. (ICLR 2025, `arXiv:2404.19756`) — *KAN: Kolmogorov-Arnold Networks*
- **Core Idea:** Based on the Kolmogorov-Arnold representation theorem (1957), replaces fixed node activations (`ReLU` in MLPs) with **learnable 1D univariate functions parameterized as B-splines on edges**:
  $$\phi(x) = w_b \, \text{SiLU}(x) + w_s \sum_i c_i B_{i,k}(x)$$
- **Strengths:** Achieves high accuracy with significantly fewer parameters than MLPs and allows direct visual inspection of each learned 1D edge curve $\phi_{i,j}(x)$.
- **Limitation:** Original B-spline Cox-de Boor evaluation is slower on CPU/GPU than standard dense matrix multiplications.

### [17] Liu et al. (`arXiv:2408.10205`) — *KAN 2.0: Kolmogorov-Arnold Networks Meet Science*
- **Core Idea:** Introduces L1 + entropy sparsity regularization on edge activations, edge pruning, and symbolic/visual curve extraction.

### [18] Sidharth et al. (`arXiv:2405.07200`) — *Chebyshev-KAN (ChebyKAN)*
- **Core Idea:** Replaces B-splines with orthogonal **Chebyshev polynomials** $T_n(\tilde{x})$ where $\tilde{x} = \tanh(x) \in [-1, 1]$ and $T_n(\tilde{x}) = 2\tilde{x}T_{n-1}(\tilde{x}) - T_{n-2}(\tilde{x})$. Faster convergence and no spline knot-grid management.

### [19] Li (`arXiv:2405.06721`) — *FastKAN*
- **Core Idea:** Approximates 3rd-order B-splines using **Gaussian Radial Basis Functions (RBFs)** $\exp(-((x - \mu_g)/h)^2)$ with `LayerNorm`, yielding 3–5× faster forward/backward passes.

### [20] Poeta et al. (`arXiv:2406.14529`) & Eslamian et al. (`arXiv:2504.06559`, *TabKAN*)
- **Core Idea:** Evaluated KANs on tabular benchmarks, showing KANs can match or beat MLPs with compact parameter budgets and intrinsic interpretability, while noting runtime/scaling trade-offs.

### [21–23] Tabular Baselines & Imbalance Loss
- **Grinsztajn et al. (NeurIPS '22):** Showed why GBDTs (XGBoost, Chen & Guestrin KDD '16) remain strong on tabular data due to axis-aligned splits and robustness to uninformative features.
- **Lin et al. (ICCV '17):** Introduced **Focal Loss** $\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ to handle extreme class imbalance without collapsing minority-class recall.

---

## 4. Synthesized Research Gap Matrix

| Approach | Accuracy / Imbalance Handling | Smooth Physical Curves? | Interpretable to Sysadmins? | Lightweight for Linux Daemon (KB / µs)? |
| :--- | :---: | :---: | :---: | :---: |
| **Linux `smartd` Static Rules** | Poor (misses ~50% failures) | No (rigid step cutoffs) | Yes | Yes |
| **Random Forest / XGBoost** | High | No (jagged step-functions) | Partial (post-hoc SHAP) | Medium (hundreds of KB–MBs) |
| **Standard MLP / RNN** | Medium–High | Smooth | No (black box) | Medium |
| **Proposed Cost-Sensitive KANs (B-Spline / ChebyKAN / FastKAN)** | **High (Focal/Weighted Loss)** | **Yes (learnable 1D splines/polynomials)** | **Yes (intrinsic 1D sensor risk curves)** | **Yes (few KB, <100 µs CPU latency)** |
