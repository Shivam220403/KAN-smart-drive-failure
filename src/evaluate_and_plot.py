"""
Evaluation protocol, pooled threshold calibration, exact-1% test FAR evaluation,
true-fleet Bayes precision conversion, drive-level bootstrap 95% CIs, and uniform
single-thread (batch=1, p50/p95) systems resource profiling.
"""
import io
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from src.numpy_inference import export_model_to_npz_bytes, predict_proba_numpy

# Full Backblaze Q1 2024 fleet prevalence: 978 failed / 291,331 total drives
FLEET_DRIVE_PREVALENCE = 978.0 / 291331.0


def fleet_bayes_precision(fdr: float, far: float, pi_fleet: float = FLEET_DRIVE_PREVALENCE) -> float:
    """Converts drive-level (FDR, FAR) to true full-fleet precision via Bayes' rule."""
    num = fdr * pi_fleet
    den = num + far * (1.0 - pi_fleet)
    return float(num / den) if den > 1e-12 else 0.0


def select_thresholds_leak_free(
    train_df: pd.DataFrame,
    train_probs: np.ndarray,
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    target_far: float = 0.01,
) -> dict[str, float]:
    """
    Selects operating thresholds without touching Test:
      1. `thr_f1`: maximizes snapshot F1-score strictly on Validation.
      2. `thr_far1`: pools Train + Validation healthy drive maximum scores (~8,312 healthy
         drives) to reduce 99th-percentile quantile variance vs. validation-only (~1,467 drives).
    """
    y_val = val_df["target"].to_numpy()
    candidates = np.unique(np.quantile(val_probs, np.linspace(0.50, 0.9995, 160)))

    best_f1, thr_f1 = -1.0, 0.5
    for thr in candidates:
        preds = (val_probs >= thr).astype(np.int64)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, thr_f1 = f1, float(thr)

    tr_drv = pd.DataFrame({
        "serial_number": train_df["serial_number"].values,
        "target": train_df["target"].to_numpy(),
        "prob": train_probs,
    }).groupby("serial_number").agg(is_fail=("target", "max"), max_prob=("prob", "max"))

    va_drv = pd.DataFrame({
        "serial_number": val_df["serial_number"].values,
        "target": y_val,
        "prob": val_probs,
    }).groupby("serial_number").agg(is_fail=("target", "max"), max_prob=("prob", "max"))

    pooled_healthy = np.concatenate([
        tr_drv.loc[tr_drv["is_fail"] == 0, "max_prob"].to_numpy(),
        va_drv.loc[va_drv["is_fail"] == 0, "max_prob"].to_numpy(),
    ])
    thr_far1 = float(np.quantile(pooled_healthy, 1.0 - target_far)) + 1e-7
    return {"thr_f1": thr_f1, "thr_far1": thr_far1}


def compute_exact_far_fdr(df: pd.DataFrame, probs: np.ndarray, exact_far: float = 0.01) -> tuple[float, int]:
    """
    Computes Drive FDR at exact <= 1.0% FAR on the evaluated split's drive-level ROC curve
    (max_prob over all evaluated snapshots of each drive).
    """
    tmp = pd.DataFrame({
        "serial_number": df["serial_number"].values,
        "target": df["target"].to_numpy(),
        "prob": probs,
    })
    drv = tmp.groupby("serial_number").agg(is_fail=("target", "max"), max_prob=("prob", "max"))
    healthy_scores = np.sort(drv.loc[drv["is_fail"] == 0, "max_prob"].to_numpy())
    n_h = len(healthy_scores)
    max_fp = int(np.floor(exact_far * n_h))
    # Threshold allowing at most max_fp healthy drives >= thr
    if max_fp <= 0:
        thr_exact = float(healthy_scores[-1]) + 1e-7
    else:
        thr_exact = float(healthy_scores[n_h - max_fp - 1]) + 1e-9
    fail_scores = drv.loc[drv["is_fail"] == 1, "max_prob"].to_numpy()
    tp_exact = int((fail_scores >= thr_exact).sum())
    return float(tp_exact / max(len(fail_scores), 1)), tp_exact


def compute_all_metrics(
    df: pd.DataFrame, probs: np.ndarray, thr: float
) -> dict[str, float]:
    """
    Explicit Evaluation Protocol:
      - Evaluated snapshots exclude the 15-30d pre-failure ambiguity buffer removed during
        preprocessing; healthy drives and >30d pre-failure rows have y=0, [0, 14]d rows have y=1.
      - A drive `d` is alerted (`A_d = 1`) iff max_{t in S_d} (prob_{d,t} >= thr) == 1 across all
        retained snapshots S_d of drive d in the quarter.
      - A drive is a true failure (`Y_d = 1`) iff it fails during Q1 2024 (max_{t in S_d} y_{d,t} == 1).
      - Warning lead time for detected failing drives (`Y_d = 1` and `A_d = 1`) is measured from
        the earliest positive alert within the 14-day pre-failure horizon (`[0, 14]` days).
    """
    y_true = df["target"].to_numpy()
    preds = (probs >= thr).astype(np.int64)

    snap_roc = roc_auc_score(y_true, probs)
    snap_pr = average_precision_score(y_true, probs)
    snap_prec = precision_score(y_true, preds, zero_division=0)
    snap_rec = recall_score(y_true, preds, zero_division=0)
    snap_f1 = f1_score(y_true, preds, zero_division=0)

    tmp = pd.DataFrame({
        "serial_number": df["serial_number"].values,
        "target": y_true,
        "pred": preds,
        "days_to_fail": df["days_to_fail"].values,
    })
    drv = tmp.groupby("serial_number").agg(
        is_fail=("target", "max"),
        alerted=("pred", "max"),
    )
    tp_d = int(((drv["is_fail"] == 1) & (drv["alerted"] == 1)).sum())
    fp_d = int(((drv["is_fail"] == 0) & (drv["alerted"] == 1)).sum())
    fn_d = int(((drv["is_fail"] == 1) & (drv["alerted"] == 0)).sum())
    tn_d = int(((drv["is_fail"] == 0) & (drv["alerted"] == 0)).sum())

    drive_fdr = tp_d / max(tp_d + fn_d, 1)
    drive_far = fp_d / max(fp_d + tn_d, 1)
    drive_prec = tp_d / max(tp_d + fp_d, 1)
    drive_f1 = (2 * drive_prec * drive_fdr) / max(drive_prec + drive_fdr, 1e-12)
    fleet_prec = fleet_bayes_precision(drive_fdr, drive_far)
    fdr_exact1, tp_exact1 = compute_exact_far_fdr(df, probs, exact_far=0.01)

    detected_alerts = tmp[(tmp["target"] == 1) & (tmp["pred"] == 1)]
    if len(detected_alerts) > 0:
        first_lead = detected_alerts.groupby("serial_number")["days_to_fail"].max()
        mean_lead = float(first_lead.mean())
        median_lead = float(first_lead.median())
    else:
        mean_lead, median_lead = 0.0, 0.0

    return {
        "snap_roc_auc": float(snap_roc),
        "snap_pr_auc": float(snap_pr),
        "snap_precision": float(snap_prec),
        "snap_recall": float(snap_rec),
        "snap_f1": float(snap_f1),
        "drive_fdr": float(drive_fdr),
        "drive_fdr_exact1": float(fdr_exact1),
        "drive_far": float(drive_far),
        "drive_precision": float(drive_prec),
        "fleet_precision": float(fleet_prec),
        "drive_f1": float(drive_f1),
        "tp_drives": tp_d,
        "tp_drives_exact1": tp_exact1,
        "fp_drives": fp_d,
        "n_fail_drives": tp_d + fn_d,
        "n_healthy_drives": fp_d + tn_d,
        "lead_time_mean_days": mean_lead,
        "lead_time_median_days": median_lead,
    }


def bootstrap_drive_ci(
    df: pd.DataFrame, probs: np.ndarray, thr: float, n_boot: int = 1000, seed: int = 42
) -> dict[str, tuple[float, float]]:
    """Cluster bootstrap over unique drives (1,000 replicates) for 95% CIs."""
    rng = np.random.default_rng(seed)
    y_true = df["target"].to_numpy()
    preds = (probs >= thr).astype(np.int64)
    tmp = pd.DataFrame({
        "serial_number": df["serial_number"].values,
        "target": y_true,
        "prob": probs,
        "pred": preds,
    })
    drv = tmp.groupby("serial_number").agg(
        is_fail=("target", "max"),
        alerted=("pred", "max"),
        max_prob=("prob", "max"),
    )
    fail_d = drv[drv["is_fail"] == 1]
    hlth_d = drv[drv["is_fail"] == 0]
    nf, nh = len(fail_d), len(hlth_d)

    fdr_samples = []
    fdr_ex1_samples = []
    drv_auroc_samples = []
    fa_arr = fail_d["alerted"].to_numpy()
    fp_arr = fail_d["max_prob"].to_numpy()
    hp_arr = hlth_d["max_prob"].to_numpy()
    max_fp = int(np.floor(0.01 * nh))

    for _ in range(n_boot):
        fi = rng.integers(0, nf, size=nf)
        hi = rng.integers(0, nh, size=nh)
        fdr_samples.append(float(fa_arr[fi].mean()))
        hs = np.sort(hp_arr[hi])
        thr_ex = float(hs[nh - max_fp - 1]) + 1e-9 if max_fp > 0 else float(hs[-1]) + 1e-7
        fdr_ex1_samples.append(float((fp_arr[fi] >= thr_ex).mean()))
        yb = np.concatenate([np.ones(nf), np.zeros(nh)])
        pb = np.concatenate([fp_arr[fi], hp_arr[hi]])
        drv_auroc_samples.append(float(roc_auc_score(yb, pb)))

    return {
        "drive_fdr_ci95": (float(np.percentile(fdr_samples, 2.5)), float(np.percentile(fdr_samples, 97.5))),
        "drive_fdr_exact1_ci95": (float(np.percentile(fdr_ex1_samples, 2.5)), float(np.percentile(fdr_ex1_samples, 97.5))),
        "drive_auroc_ci95": (float(np.percentile(drv_auroc_samples, 2.5)), float(np.percentile(drv_auroc_samples, 97.5))),
    }


def profile_single_thread_uniform(
    name: str, model, X_sample: np.ndarray, n_runs: int = 800
) -> dict[str, float]:
    """
    Apples-to-apples single-thread (1 thread, batch=1) latency & serialized size profiler:
      - LogReg, MLPs, and KANs are exported to pure-NumPy float32 (.npz) and timed identically.
      - Tree ensembles (RF-Small, RandomForest, XGBoost) are forced to n_jobs=1 under
        threadpool_limits(limits=1) and timed on batch=1 float32 NumPy inputs.
      - Reports p50 and p95 latency (µs) plus compressed float32 / joblib artifact size (KB).
    """
    x1 = np.ascontiguousarray(X_sample[:1], dtype=np.float32)

    if name in ("RawRule-Binary", "RawRule-Sum"):
        times = []
        raw3 = x1[:, [3, 11, 12]]
        for _ in range(50):
            _ = 1.0 - np.exp(-np.log1p(np.maximum(raw3, 0.0)).sum())
        for _ in range(n_runs):
            t0 = time.perf_counter_ns()
            _ = 1.0 - np.exp(-np.log1p(np.maximum(raw3, 0.0)).sum())
            times.append((time.perf_counter_ns() - t0) / 1000.0)
        return {
            "params": 0,
            "model_size_kb": 0.1,
            "lat_p50_us": float(np.percentile(times, 50)),
            "lat_p95_us": float(np.percentile(times, 95)),
        }

    if name in ("LogReg", "MLP-Matched", "MLP-Large", "BSplineKAN", "ChebyKAN", "FastKAN"):
        n_params = (
            int(model.coef_.size + model.intercept_.size)
            if name == "LogReg"
            else sum(p.numel() for p in model.parameters() if p.requires_grad)
        )
        sd, size_kb = export_model_to_npz_bytes(name, model)
        times = []
        with threadpool_limits(limits=1):
            for _ in range(80):
                _ = predict_proba_numpy(sd, x1)
            for _ in range(n_runs):
                t0 = time.perf_counter_ns()
                _ = predict_proba_numpy(sd, x1)
                times.append((time.perf_counter_ns() - t0) / 1000.0)
        return {
            "params": int(n_params),
            "model_size_kb": float(size_kb),
            "lat_p50_us": float(np.percentile(times, 50)),
            "lat_p95_us": float(np.percentile(times, 95)),
        }

    # Tree ensembles: force 1 thread
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    if hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=1)
        except Exception:
            pass
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    size_kb = len(buf.getvalue()) / 1024.0
    times = []
    n_tree_runs = 250 if name == "RandomForest" else n_runs
    with threadpool_limits(limits=1):
        for _ in range(20):
            _ = model.predict_proba(x1)
        for _ in range(n_tree_runs):
            t0 = time.perf_counter_ns()
            _ = model.predict_proba(x1)
            times.append((time.perf_counter_ns() - t0) / 1000.0)
    return {
        "params": -1,
        "model_size_kb": float(size_kb),
        "lat_p50_us": float(np.percentile(times, 50)),
        "lat_p95_us": float(np.percentile(times, 95)),
    }
