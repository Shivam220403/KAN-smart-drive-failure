"""
Generates IEEE-formatted, Type-42 TrueType serif vector (.pdf) and 300-DPI (.png) figures
sized to exact IEEE column width (3.48 in) or page width (7.16 in) so no LaTeX downscaling
shrinks fonts:
  1. fig1_eda_pre_failure_trajectories (7.16 x 2.30 in): Non-zero prevalence + 95% bootstrap CI
     for SMART 5 & 197, and median + IQR for SMART 194 (no outlier-skewed raw means).
  2. fig2_roc_and_pr_curves (3.48 x 4.45 in): Stacked ROC & PR curves with RawRule-Sum, colorblind-safe
     palette, distinct linestyles, zero in-plot duplicate titles.
  3. fig3_systems_pareto_size_latency (3.48 x 4.40 in): Stacked Size (KB) and 1-thread p50 Latency (us)
     vs. Exact-1% FAR Drive FDR (including RF-Small and RawRule-Sum).
  4. fig4_kan_learned_sensor_curves (7.16 x 4.35 in): Panels (a)-(e) Platt-calibrated 1D partial-dependence
     profiles comparing FastKAN, BSplineKAN, ChebyKAN against XGBoost and MLP-Matched (y-axis from 0,
     quantile rug strip, z=+3.0 clip marker); Panel (f) direct 1st-layer learned edge functions phi(z).
  5. fig5_ablation_loss_and_compactness (3.48 x 4.40 in): 3-seed Loss ablation (including Focal gamma=2)
     and 3-seed Width scaling (H in {8, 16, 32}).
  6. fig6_lead_time_and_detection (3.48 x 4.45 in): Distinct palettes for Operating-Point FDR (left/top)
     vs. Model-Family Lead Time (bottom), non-overlapping legend, raw-counter & ML baselines labeled cleanly.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
ROOT = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation")
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.baselines import MatchedMLP
from src.kan_models import BSplineKAN, ChebyKAN, FastKAN, extract_1d_pdp
from src.preprocessing import KANSafePreprocessor

# Enforce IEEE Times-compatible serif fonts and TrueType (Type 42) embedding
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_BLACK = "#111111"

DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
LATEX_FIG_DIR = ROOT / "report" / "latex" / "figures"


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(LATEX_FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


class DictPlatt:
    def __init__(self, coef: float, intercept: float):
        self.coef = coef
        self.intercept = intercept

    def predict_proba(self, p_col: np.ndarray) -> np.ndarray:
        p = np.clip(p_col.ravel(), 1e-7, 1.0 - 1e-7)
        logit = np.log(p / (1.0 - p))
        cal = 1.0 / (1.0 + np.exp(-np.clip(self.coef * logit + self.intercept, -40.0, 40.0)))
        return np.column_stack([1.0 - cal, cal])


def fig1_eda(train_df: pd.DataFrame):
    """Full-width (7.16 in): Non-zero prevalence + 95% bootstrap CI & median/IQR temperature."""
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.25))
    failed_only = train_df[
        train_df["days_to_fail"].notna()
        & (train_df["days_to_fail"] >= 0)
        & (train_df["days_to_fail"] <= 14)
    ].copy()
    healthy = train_df[train_df["target"] == 0]
    rng = np.random.default_rng(42)

    for ax, (col, tag, ylabel) in zip(
        axes[:2],
        [
            ("smart_5_raw", "(a) SMART 5 > 0 Prevalence", "Drives with Counter > 0 (%)"),
            ("smart_197_raw", "(b) SMART 197 > 0 Prevalence", "Drives with Counter > 0 (%)"),
        ],
    ):
        days = sorted(failed_only["days_to_fail"].unique(), reverse=True)
        means, lo, hi = [], [], []
        for d in days:
            arr = (failed_only.loc[failed_only["days_to_fail"] == d, col].dropna().to_numpy() > 0).astype(float) * 100.0
            means.append(arr.mean())
            boots = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(400)]
            lo.append(np.percentile(boots, 2.5))
            hi.append(np.percentile(boots, 97.5))
        ax.plot(days, means, color=C_VERM, lw=1.8, marker="o", ms=3.0, label="Failing (<=14d)")
        ax.fill_between(days, lo, hi, color=C_VERM, alpha=0.18, label="95% Bootstrap CI")
        h_pct = float((healthy[col].dropna().to_numpy() > 0).mean() * 100.0)
        ax.axhline(h_pct, color=C_BLUE, ls="--", lw=1.4, label=f"Healthy ({h_pct:.1f}%)")
        ax.invert_xaxis()
        ax.set_title(tag, loc="left", fontsize=8.5, pad=4)
        ax.set_xlabel("Days to Failure")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (c): Median + IQR for SMART 194 Temperature
    ax3 = axes[2]
    grp = failed_only.groupby("days_to_fail")["smart_194_raw"]
    days_t = sorted(failed_only["days_to_fail"].unique(), reverse=True)
    med = [float(grp.get_group(d).median()) for d in days_t]
    q25 = [float(grp.get_group(d).quantile(0.25)) for d in days_t]
    q75 = [float(grp.get_group(d).quantile(0.75)) for d in days_t]
    ax3.plot(days_t, med, color=C_GREEN, lw=1.8, marker="s", ms=3.0, label="Failing Median")
    ax3.fill_between(days_t, q25, q75, color=C_GREEN, alpha=0.18, label="Failing IQR")
    h_med = float(healthy["smart_194_raw"].median())
    ax3.axhline(h_med, color=C_BLUE, ls="--", lw=1.4, label=f"Healthy Med. ({h_med:.0f} °C)")
    ax3.invert_xaxis()
    ax3.set_ylim(20, 46)
    ax3.set_title("(c) SMART 194 Temperature", loc="left", fontsize=8.5, pad=4)
    ax3.set_xlabel("Days to Failure")
    ax3.set_ylabel("Temperature (°C)")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.5)
    save_fig(fig, "fig1_eda_pre_failure_trajectories")


def fig2_roc_pr(preds_npz):
    """Single-column stacked (3.50 x 4.60 in): ROC & PR curves with distinct styles & markers."""
    y_true = preds_npz["y_true"]
    specs = [
        ("FastKAN",      C_BLUE,  "-",  "o", 1.8),
        ("BSplineKAN",   C_VERM,  "--", "s", 1.6),
        ("ChebyKAN",     C_GREEN, "-.", "^", 1.6),
        ("RawRule-Sum",  C_BLACK, ":",  "D", 1.5),
        ("XGBoost",      C_AMBER, "-",  "v", 1.3),
        ("RandomForest", C_SKY,   "--", "P", 1.3),
        ("MLP-Matched",  C_PURP,  "-.", "X", 1.3),
        ("LogReg",       C_GRAY,  ":",  "*", 1.2),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 4.65))
    for name, col, ls, mk, lw in specs:
        if name not in preds_npz:
            continue
        p = preds_npz[name]
        fpr, tpr, _ = roc_curve(y_true, p)
        roc_v = roc_auc_score(y_true, p)
        me1 = max(1, len(fpr) // 10)
        ax1.plot(fpr, tpr, color=col, lw=lw, ls=ls, marker=mk, ms=3.2, markevery=me1, label=f"{name} ({roc_v:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, p)
        pr_v = average_precision_score(y_true, p)
        me2 = max(1, len(rec) // 10)
        ax2.plot(rec, prec, color=col, lw=lw, ls=ls, marker=mk, ms=3.2, markevery=me2, label=f"{name} ({pr_v:.3f})")

    ax1.plot([0, 1], [0, 1], color="#888888", ls=":", lw=0.9)
    ax1.set_title("(a) ROC Curves", loc="left", fontsize=8.5, pad=4)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", ncol=1, fontsize=7.5, frameon=True, framealpha=0.92, handlelength=1.8)

    ax2.axhline(float(y_true.mean()), color="#888888", ls=":", lw=0.9)
    ax2.set_title("(b) Precision-Recall Curves", loc="left", fontsize=8.5, pad=4)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="upper right", ncol=1, fontsize=7.5, frameon=True, framealpha=0.92, handlelength=1.8)

    fig.tight_layout(pad=0.55)
    save_fig(fig, "fig2_roc_and_pr_curves")


def fig3_pareto(summary_df: pd.DataFrame):
    """Single-column stacked (3.48 x 4.45 in): Size (KB) & 1-thread p50 Latency vs. Exact-1% FAR FDR."""
    sub = summary_df[
        (summary_df["op_point"] == "thr_far1") & (summary_df["model"] != "RawRule-Binary")
    ].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 4.65))
    style_map = {
        "FastKAN":      (C_BLUE,  "D"),
        "BSplineKAN":   (C_VERM,  "s"),
        "ChebyKAN":     (C_GREEN, "^"),
        "RawRule-Sum":  (C_BLACK, "P"),
        "LogReg":       (C_GRAY,  "v"),
        "MLP-Matched":  (C_PURP,  "o"),
        "MLP-Large":    (C_PURP,  "X"),
        "RF-Small":     (C_SKY,   "<"),
        "XGBoost":      (C_AMBER, ">"),
        "RandomForest": (C_GRAY,  "h"),
    }
    off_kb = {
        "RawRule-Sum": (5, -9),
        "LogReg": (5, 4),
        "ChebyKAN": (-12, -13),
        "FastKAN": (-38, 6),
        "BSplineKAN": (5, 5),
        "MLP-Matched": (5, -10),
        "MLP-Large": (5, 4),
        "RF-Small": (5, -9),
        "XGBoost": (5, 4),
        "RandomForest": (-58, -11),
    }
    off_lat = {
        "RawRule-Sum": (5, -8),
        "LogReg": (5, 5),
        "MLP-Matched": (5, -10),
        "MLP-Large": (5, 4),
        "FastKAN": (-22, 7),
        "ChebyKAN": (5, -10),
        "BSplineKAN": (5, 5),
        "XGBoost": (-42, -11),
        "RF-Small": (-45, 5),
        "RandomForest": (-62, -10),
    }

    for _, r in sub.iterrows():
        m = r["model"]
        col, mk = style_map.get(m, (C_GRAY, "o"))
        yv = r["drive_fdr_exact1_mean"] * 100.0
        ax1.scatter(r["model_size_kb_mean"], yv, s=46, color=col, marker=mk, edgecolor=C_BLACK, lw=0.4, zorder=3, label=m)
        ax2.scatter(r["lat_p50_us_mean"], yv, s=46, color=col, marker=mk, edgecolor=C_BLACK, lw=0.4, zorder=3)

    y_min = max(34.0, sub["drive_fdr_exact1_mean"].min() * 100.0 - 4.0)
    y_max = min(54.0, sub["drive_fdr_exact1_mean"].max() * 100.0 + 3.5)

    ax1.set_xscale("log")
    ax1.set_ylim(y_min, y_max)
    ax1.set_title("(a) Memory Footprint", loc="left", fontsize=8.5, pad=4)
    ax1.set_xlabel("Artifact Size (KB, log)")
    ax1.set_ylabel("Drive FDR @ 1% FAR (%)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=7.5, frameon=True, handletextpad=0.3, columnspacing=0.8)

    ax2.set_xscale("log")
    ax2.set_ylim(y_min, y_max)
    ax2.set_title("(b) CPU Latency", loc="left", fontsize=8.5, pad=4)
    ax2.set_xlabel("1-Thread p50 Latency (µs, log)")
    ax2.set_ylabel("Drive FDR @ 1% FAR (%)")

    fig.tight_layout(pad=0.55)
    save_fig(fig, "fig3_systems_pareto_size_latency")


def fig4_kan_curves(train_df: pd.DataFrame, feature_cols: list[str]):
    """
    Full-width (7.16 x 4.35 in):
      (a)-(e): Platt-calibrated 1D partial-dependence profiles across FastKAN, BSplineKAN,
               ChebyKAN, MLP-Matched, and XGBoost (y-axis from 0, decile rug ticks, z=+3 clip line).
      (f): Direct 1st-layer learned univariate edge functions phi_{q,p}(z) of FastKAN.
    """
    prep = KANSafePreprocessor(feature_cols, clip_z=3.0)
    X_tr = prep.fit_transform(train_df)
    bg_idx = np.random.default_rng(42).choice(len(X_tr), size=min(1000, len(X_tr)), replace=False)
    X_bg = X_tr[bg_idx]

    cal_json = json.loads((RES_DIR / "platt_calibrators_seed42.json").read_text())

    net_fk = FastKAN(len(feature_cols), hidden_dim=16, num_grids=8, grid_range=(-3.0, 3.0))
    net_bs = BSplineKAN(len(feature_cols), hidden_dim=16, grid_size=6, spline_order=3, grid_range=(-3.0, 3.0))
    net_ch = ChebyKAN(len(feature_cols), hidden_dim=16, degree=5)
    net_mlp = MatchedMLP(len(feature_cols), hidden_dims=(64, 32))
    net_fk.load_state_dict(torch.load(RES_DIR / "FastKAN_seed42.pt", map_location="cpu"))
    net_bs.load_state_dict(torch.load(RES_DIR / "BSplineKAN_seed42.pt", map_location="cpu"))
    net_ch.load_state_dict(torch.load(RES_DIR / "ChebyKAN_seed42.pt", map_location="cpu"))
    net_mlp.load_state_dict(torch.load(RES_DIR / "MLP_Matched_seed42.pt", map_location="cpu"))
    for n in (net_fk, net_bs, net_ch, net_mlp):
        n.eval()
    xgb_clf = joblib.load(RES_DIR / "XGBoost_seed42.joblib")

    @torch.no_grad()
    def torch_fn(net):
        return lambda arr: torch.sigmoid(net(torch.from_numpy(arr))).numpy()

    models = [
        ("FastKAN",     torch_fn(net_fk),  DictPlatt(**cal_json["FastKAN"]),     C_BLUE,  "-",  "o", 1.7),
        ("BSplineKAN",  torch_fn(net_bs),  DictPlatt(**cal_json["BSplineKAN"]),  C_VERM,  "--", "s", 1.5),
        ("ChebyKAN",    torch_fn(net_ch),  DictPlatt(**cal_json["ChebyKAN"]),    C_GREEN, "-.", "^", 1.5),
        ("MLP-Matched", torch_fn(net_mlp), DictPlatt(**cal_json["MLP-Matched"]), C_PURP,  ":",  "D", 1.5),
        ("XGBoost",     lambda a: xgb_clf.predict_proba(a)[:, 1], DictPlatt(**cal_json["XGBoost"]), C_GRAY, "-", "x", 1.2),
    ]

    sensors = [
        ("smart_5_raw",   "(a) SMART 5 (Reallocated)",    "Reallocated Sectors", np.linspace(0, 80, 60)),
        ("smart_197_raw", "(b) SMART 197 (Pending)",      "Pending Sectors",     np.linspace(0, 25, 60)),
        ("smart_198_raw", "(c) SMART 198 (Uncorrect.)",   "Uncorrect. Sectors",  np.linspace(0, 25, 60)),
        ("smart_9_raw",   "(d) SMART 9 (Power-On Hours)", "Power-On Hours",      np.linspace(0, 60000, 60)),
        ("smart_194_raw", "(e) SMART 194 (Temperature)",  "Temperature (°C)",    np.linspace(18, 52, 60)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.70))
    legend_handles, legend_labels = None, None
    for ax, (col, title_tag, xlab, raw_grid) in zip(axes.flat[:5], sensors):
        idx = feature_cols.index(col)
        z_grid = prep.raw_to_scaled_1d(raw_grid, idx)
        ymax_panel = 0.0
        handles = []
        for name, fn, cal, color, ls, mk, lw in models:
            risk = extract_1d_pdp(fn, X_bg, idx, z_grid, calibrator=cal) * 100.0
            ymax_panel = max(ymax_panel, float(risk.max()))
            ln, = ax.plot(raw_grid, risk, color=color, ls=ls, lw=lw, marker=mk, ms=3.0, markevery=10, label=name)
            handles.append(ln)
        if legend_handles is None:
            legend_handles = handles
            legend_labels = [m[0] for m in models]

        ax.set_ylim(0.0, max(ymax_panel * 1.18, 3.0))
        # Mark z = +3.0 clip threshold if within plotted physical range
        clip_raw = prep.scaled_to_raw_1d(3.0, idx)
        if raw_grid[0] < clip_raw < raw_grid[-1]:
            ax.axvline(clip_raw, color="#aa0000", ls=":", lw=1.0)
            ax.text(clip_raw, ax.get_ylim()[1] * 0.86, " z=+3 clip", fontsize=7.5, color="#aa0000")

        # Add empirical decile rug ticks along bottom x-axis to indicate data support
        raw_col_vals = train_df[col].dropna().to_numpy()
        qs = np.quantile(raw_col_vals, np.linspace(0.02, 0.98, 15))
        qs = qs[(qs >= raw_grid[0]) & (qs <= raw_grid[-1])]
        ax.plot(qs, np.zeros_like(qs) + ax.get_ylim()[1] * 0.02, "|", color=C_BLACK, ms=4.5, alpha=0.65)

        ax.set_title(title_tag, loc="left", fontsize=8.5, pad=4)
        ax.set_xlabel(xlab)
        ax.set_ylabel("Cohort-calibrated score (%)")

    # Panel (f): True 1st-layer FastKAN learned univariate edge functions phi_{q,p}(z)
    axf = axes.flat[5]
    z_lin = torch.linspace(-3.0, 3.0, 100)
    feat_show = [
        ("smart_5_raw",   "SMART 5",   C_BLUE,  "-",  "o"),
        ("smart_197_raw", "SMART 197", C_VERM,  "--", "s"),
        ("smart_9_raw",   "SMART 9",   C_GREEN, "-.", "^"),
        ("smart_194_raw", "SMART 194", C_PURP,  ":",  "D"),
    ]
    chosen_q = {}
    for col, lbl, color, ls, mk in feat_show:
        f_idx = feature_cols.index(col)
        curves = net_fk.layer1.edge_curves(f_idx, z_lin).numpy()  # (100, 16)
        # Pick the hidden node q with largest L1 activation amplitude
        best_q = int(np.argmax(np.mean(np.abs(curves), axis=0)))
        chosen_q[lbl] = best_q
        c_q = curves[:, best_q]
        # Orient sign by layer2 base+mean weight so positive = higher failure logit direction
        l2_sign = float(net_fk.layer2.base_weight[0, best_q].item() + net_fk.layer2.rbf_weight[0, best_q].mean().item())
        if l2_sign < 0:
            c_q = -c_q
        axf.plot(z_lin.numpy(), c_q, color=color, ls=ls, lw=1.6, marker=mk, ms=3.0, markevery=14, label=f"{lbl} (q={best_q})")
    print("Panel (f) largest-L1-norm hidden units:", chosen_q)
    axf.set_title("(f) Direct FastKAN Edge φ(z)", loc="left", fontsize=8.5, pad=4)
    axf.set_xlabel("Scaled z in [-3, 3]")
    axf.set_ylabel("Edge Activation φ(z)")
    axf.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.legend(legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=7.6, frameon=True, handlelength=2.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=0.5)
    save_fig(fig, "fig4_kan_learned_sensor_curves")


def fig5_ablations(ab_sum: pd.DataFrame):
    """Single-column stacked (3.50 x 4.85 in): 3-Seed Loss Ablation & Width Scaling."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 4.85))

    loss_sub = ab_sum[ab_sum["ablation"] == "loss"].copy()
    variants = ["BCE", "WeightedBCE", "Focal (g=1)", "Focal (g=2)"]
    x = np.arange(len(variants))
    w = 0.35

    for offset, mname, col, hatch in [(-w / 2, "FastKAN", C_BLUE, ""), (w / 2, "ChebyKAN", C_GREEN, "//")]:
        ms = loss_sub[loss_sub["model"] == mname].set_index("variant").loc[variants]
        ax1.bar(
            x + offset,
            ms["drive_fdr_exact1_mean"] * 100.0,
            yerr=ms["drive_fdr_exact1_std"] * 100.0,
            width=w,
            color=col,
            hatch=hatch,
            edgecolor=C_BLACK,
            linewidth=0.5,
            capsize=2.5,
            label=mname,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["BCE", "W-BCE", "Focal γ=1", "Focal γ=2"])
    ax1.set_title("(a) 3-Seed Loss Sensitivity", loc="left", fontsize=8.5, pad=4)
    ax1.set_ylabel("Drive FDR @ 1% FAR (%)")
    ax1.set_xlabel("Training Loss")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=True, fontsize=7.5)

    width_sub = ab_sum[ab_sum["ablation"] == "width"].copy()
    for mname, col, mk, ls in [
        ("FastKAN", C_BLUE, "D", "-"),
        ("ChebyKAN", C_GREEN, "^", "--"),
        ("MLP", C_PURP, "o", ":"),
    ]:
        ms = width_sub[width_sub["model"] == mname].sort_values("params_mean")
        if len(ms) == 0:
            continue
        ax2.errorbar(
            ms["params_mean"],
            ms["snap_pr_auc_mean"],
            yerr=ms["snap_pr_auc_std"],
            color=col,
            marker=mk,
            ls=ls,
            lw=1.5,
            ms=4.8,
            capsize=2.5,
            label=f"{mname} (H=8,16,32)",
        )
    ax2.set_title("(b) 3-Seed Width Scaling", loc="left", fontsize=8.5, pad=4)
    ax2.set_xlabel("Trainable Parameters")
    ax2.set_ylabel("Test PR-AUC")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=True, fontsize=7.5)

    fig.tight_layout(pad=0.6)
    save_fig(fig, "fig5_ablation_loss_and_compactness")


def fig6_lead_time_and_detection(summary_df: pd.DataFrame):
    """Single-column stacked (3.50 x 4.95 in): Distinct colors per panel, zero overlapping legends."""
    models = ["RandomForest", "XGBoost", "FastKAN", "BSplineKAN", "RawRule-Sum", "ChebyKAN", "MLP-Matched", "MLP-Large", "LogReg"]
    models = [m for m in models if m in set(summary_df["model"])]
    sub_far1 = summary_df[(summary_df["op_point"] == "thr_far1") & (summary_df["model"].isin(models))].set_index("model").loc[models]
    sub_f1 = summary_df[(summary_df["op_point"] == "thr_f1") & (summary_df["model"].isin(models))].set_index("model").loc[models]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 4.95))
    y_pos = np.arange(len(models))
    h = 0.36

    # Panel (a): Distinct teal/amber colors for Operating Points (never reused in Panel b)
    ax1.barh(y_pos - h / 2, sub_far1["drive_fdr_exact1_mean"] * 100.0, height=h, color=C_SKY, edgecolor=C_BLACK, lw=0.4, label="Exact 1% FAR")
    ax1.barh(y_pos + h / 2, sub_f1["drive_fdr_mean"] * 100.0, height=h, color=C_AMBER, hatch="//", edgecolor=C_BLACK, lw=0.4, label="Val Max-F1")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 76)
    ax1.set_title("(a) Detection", loc="left", fontsize=8.5, pad=4)
    ax1.set_xlabel("Drive Failure Detection Rate (%)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=True, fontsize=7.5)

    # Panel (b): Distinct blue (KAN) vs. gray (Baseline) with explicit legend key above bars
    is_kan = ["KAN" in m for m in models]
    for idx, m in enumerate(models):
        c = C_BLUE if is_kan[idx] else "#8c8c8c"
        ht = "" if is_kan[idx] else ".."
        lbl = ("KAN Variant" if idx == is_kan.index(True) else ("Baseline" if idx == is_kan.index(False) else None))
        ax2.barh(
            idx,
            sub_far1.loc[m, "lead_time_mean_days_mean"],
            xerr=sub_far1.loc[m, "lead_time_mean_days_std"],
            height=0.58,
            color=c,
            hatch=ht,
            edgecolor=C_BLACK,
            lw=0.4,
            capsize=2.0,
            label=lbl,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(models)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 13.0)
    ax2.set_title("(b) Warning Horizon", loc="left", fontsize=8.5, pad=4)
    ax2.set_xlabel("Mean Lead Time (Days)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=True, fontsize=7.5)

    fig.tight_layout(pad=0.6)
    save_fig(fig, "fig6_lead_time_and_detection")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "dataset_summary.json") as f:
        feature_cols = json.load(f)["feature_cols"]

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    summary_df = pd.read_csv(RES_DIR / "metrics_summary.csv")
    ab_sum = pd.read_csv(RES_DIR / "ablation_summary.csv")
    preds_npz = np.load(RES_DIR / "test_predictions_seed42.npz")

    fig1_eda(train_df)
    fig2_roc_pr(preds_npz)
    fig3_pareto(summary_df)
    fig4_kan_curves(train_df, feature_cols)
    fig5_ablations(ab_sum)
    fig6_lead_time_and_detection(summary_df)
    print("Generated all 6 IEEE Type-42 serif vector/PNG figures.")


if __name__ == "__main__":
    main()
