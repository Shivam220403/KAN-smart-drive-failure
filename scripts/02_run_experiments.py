"""
Cool Safe Mode (<=3 CPU threads, per-split checkpointing, gc.collect) experimental suite:
  1. Reuses already-completed 3-seed ablations (`ablation_results.csv`) if present.
  2. Runs 3 distinct seeded drive-level stratified splits (seeds 42, 123, 2026) with
     per-split checkpoints in `results/checkpoints/`.
  3. Computes 1,000-rep drive-level bootstrap 95% CIs, paired tests, uniform 1-thread
     pure-NumPy / sklearn p50 & p95 latency, full-fleet Bayes precision, and exact-1% FAR FDR.
  4. Runs Jan-Feb -> March 2024 causal temporal holdout (`results/temporal_holdout.csv`).
  5. Exports pure-NumPy FastKAN daemon artifacts (`results/daemon_export/`).
"""
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# Hard cap all native thread pools to 3 threads max to keep laptop cool & responsive
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["NUMEXPR_NUM_THREADS"] = "3"

ROOT = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation")
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

torch.set_num_threads(3)
torch.set_num_interop_threads(1)

from src.baselines import (
    MatchedMLP,
    RawCounterRule,
    build_logreg,
    build_rf,
    build_rf_small,
    build_tuned_xgb,
)
from src.evaluate_and_plot import (
    bootstrap_drive_ci,
    compute_all_metrics,
    profile_single_thread_uniform,
    select_thresholds_leak_free,
)
from src.kan_models import BSplineKAN, ChebyKAN, FastKAN
from src.losses import BinaryFocalLoss, WeightedBCELoss
from src.numpy_inference import export_model_to_npz_bytes, predict_proba_numpy
from src.preprocessing import KANSafePreprocessor

DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints"
SPLIT_SEEDS = [42, 123, 2026]
ABLATION_SEEDS = [42, 123, 2026]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_torch_fast(
    model: torch.nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    loss_fn: torch.nn.Module,
    seed: int,
    epochs: int = 22,
    batch_size: int = 2048,
    lr: float = 2.5e-3,
    reg_weight: float = 1e-4,
):
    set_seed(seed)
    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    X_va_t = torch.from_numpy(X_va)
    n = len(X_tr_t)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    patience, wait = 5, 0
    gen = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(X_tr_t[idx])
            loss = loss_fn(logits, y_tr_t[idx])
            if hasattr(model, "reg_loss") and reg_weight > 0:
                loss = loss + reg_weight * model.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = predict_torch(model, X_va, X_va_t)
        va_ap = average_precision_score(y_va, va_probs)
        if va_ap > best_ap:
            best_ap = va_ap
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, train_time


@torch.no_grad()
def predict_torch(model: torch.nn.Module, X: np.ndarray, X_t: torch.Tensor | None = None) -> np.ndarray:
    model.eval()
    if X_t is None:
        X_t = torch.from_numpy(X)
    probs = []
    for i in range(0, len(X_t), 16384):
        probs.append(torch.sigmoid(model(X_t[i : i + 16384])).numpy())
    return np.concatenate(probs)


def make_drive_split(full_df: pd.DataFrame, seed: int):
    drive_labels = full_df.groupby("serial_number")["target"].max()
    serials = drive_labels.index.to_numpy()
    y_drive = drive_labels.to_numpy()

    s_tr, s_tmp, _, y_tmp = train_test_split(
        serials, y_drive, test_size=0.30, stratify=y_drive, random_state=seed
    )
    s_va, s_te, _, _ = train_test_split(
        s_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    set_tr, set_va, set_te = set(s_tr), set(s_va), set(s_te)
    assert not (set_tr & set_va) and not (set_tr & set_te) and not (set_va & set_te)
    return (
        full_df[full_df["serial_number"].isin(set_tr)].reset_index(drop=True),
        full_df[full_df["serial_number"].isin(set_va)].reset_index(drop=True),
        full_df[full_df["serial_number"].isin(set_te)].reset_index(drop=True),
    )


def fit_platt_calibrator(val_probs: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    eps = 1e-7
    p = np.clip(val_probs, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    cal = LogisticRegression(solver="lbfgs")
    cal.fit(logits, y_val)
    return cal


def main():
    t_global = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_DIR / "dataset_summary.json") as f:
        summary = json.load(f)
    feature_cols = summary["feature_cols"]

    tr0 = pd.read_parquet(DATA_DIR / "train.parquet")
    va0 = pd.read_parquet(DATA_DIR / "val.parquet")
    te0 = pd.read_parquet(DATA_DIR / "test.parquet")

    # Ensure cohort_serials.csv + SHA256 exist
    serial_csv_path = DATA_DIR / "cohort_serials.csv"
    if not serial_csv_path.exists():
        tr_s = tr0.groupby("serial_number", as_index=False).agg(model=("model", "first"), is_failed=("target", "max")).assign(split_seed42="train")
        va_s = va0.groupby("serial_number", as_index=False).agg(model=("model", "first"), is_failed=("target", "max")).assign(split_seed42="val")
        te_s = te0.groupby("serial_number", as_index=False).agg(model=("model", "first"), is_failed=("target", "max")).assign(split_seed42="test")
        serials_df = pd.concat([tr_s, va_s, te_s], ignore_index=True).sort_values("serial_number").reset_index(drop=True)
        serials_df.to_csv(serial_csv_path, index=False)
    serial_sha256 = hashlib.sha256(serial_csv_path.read_bytes()).hexdigest()
    summary["cohort_serials_sha256"] = serial_sha256
    summary["clip_z"] = 3.0
    summary["kan_grid_range"] = [-3.0, 3.0]
    with open(DATA_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    prep0 = KANSafePreprocessor(feature_cols, clip_z=3.0)
    X_tr0 = prep0.fit_transform(tr0)
    X_va0 = prep0.transform(va0)
    X_te0 = prep0.transform(te0)
    y_tr0 = tr0["target"].to_numpy()
    y_va0 = va0["target"].to_numpy()
    neg_pos0 = float((y_tr0 == 0).sum() / max((y_tr0 == 1).sum(), 1))

    loss_builders = {
        "BCE": lambda: BinaryFocalLoss(alpha=0.5, gamma=0.0),
        "WeightedBCE": lambda: WeightedBCELoss(pos_weight=min(neg_pos0, 20.0)),
        "Focal (g=1)": lambda: BinaryFocalLoss(alpha=0.75, gamma=1.0),
        "Focal (g=2)": lambda: BinaryFocalLoss(alpha=0.75, gamma=2.0),
    }

    # Step 1: Reuse already-completed 3-seed ablations if present
    ab_csv = RES_DIR / "ablation_results.csv"
    ab_sum_csv = RES_DIR / "ablation_summary.csv"
    if ab_csv.exists() and ab_sum_csv.exists():
        ab_df = pd.read_csv(ab_csv)
        ab_loss_df = ab_df[ab_df["ablation"] == "loss"]
        val_scores = ab_loss_df.groupby("variant")[["val_pr_auc", "val_fdr_exact1"]].mean()
        val_scores["composite"] = val_scores["val_pr_auc"] + 0.35 * val_scores["val_fdr_exact1"]
        selected_loss_name = str(val_scores["composite"].idxmax())
        print(f"=== Step 1: Reusing saved 3-seed ablations -> selected loss: {selected_loss_name} ===")
    else:
        raise RuntimeError("ablation_results.csv missing; run full ablation step first.")

    # Tune XGBoost strictly on Split 42 Validation
    _, best_xgb_cfg = build_tuned_xgb(X_tr0, y_tr0, X_va0, y_va0, neg_pos0, seed=42, best_cfg=None)
    print(f"  -> Validation-tuned XGBoost config: {best_xgb_cfg}")

    full_df = pd.concat([tr0, va0, te0], ignore_index=True)

    # Step 2: 3-Split Seeded Drive-Level Benchmark (with per-split checkpointing & gc.collect)
    print("\n=== Step 2: 3-Split Drive-Level Benchmark (Cool Safe Mode: 3 threads) ===")
    all_rows = []
    test_probs_seed42 = {}
    boot_ci_seed42 = {}
    calibrators_seed42 = {}
    prof_cache = {}

    for s_idx, seed in enumerate(SPLIT_SEEDS):
        ckpt_path = CKPT_DIR / f"split_{seed}.csv"
        if ckpt_path.exists() and seed != 42:
            print(f"\n--- Split {s_idx + 1}/3 (seed={seed}) [Loaded from checkpoint] ---")
            all_rows.extend(pd.read_csv(ckpt_path).to_dict(orient="records"))
            continue

        print(f"\n--- Split {s_idx + 1}/3 (seed={seed}) ---")
        split_rows = []
        if seed == 42:
            tr_df, va_df, te_df = tr0, va0, te0
            prep = prep0
            X_tr, X_va, X_te = X_tr0, X_va0, X_te0
        else:
            tr_df, va_df, te_df = make_drive_split(full_df, seed=seed)
            prep = KANSafePreprocessor(feature_cols, clip_z=3.0)
            X_tr = prep.fit_transform(tr_df)
            X_va = prep.transform(va_df)
            X_te = prep.transform(te_df)

        y_tr = tr_df["target"].to_numpy()
        y_va = va_df["target"].to_numpy()
        neg_pos = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        # A) Raw-counter baselines
        raw_rule = RawCounterRule()
        te_bin = raw_rule.predict_binary(te_df).astype(np.float64)
        if "RawRule-Binary" not in prof_cache:
            prof_cache["RawRule-Binary"] = profile_single_thread_uniform("RawRule-Binary", raw_rule, X_te)
        m_bin = compute_all_metrics(te_df, te_bin, 0.5)
        m_bin.update({"model": "RawRule-Binary", "seed": seed, "op_point": "thr_far1", "train_time_s": 0.0, **prof_cache["RawRule-Binary"]})
        split_rows.append(m_bin)

        tr_sum_p = raw_rule.predict_score(tr_df)
        va_sum_p = raw_rule.predict_score(va_df)
        te_sum_p = raw_rule.predict_score(te_df)
        thrs_sum = select_thresholds_leak_free(tr_df, tr_sum_p, va_df, va_sum_p, target_far=0.01)
        if "RawRule-Sum" not in prof_cache:
            prof_cache["RawRule-Sum"] = profile_single_thread_uniform("RawRule-Sum", raw_rule, X_te)
        for op_name, thr in thrs_sum.items():
            m_s = compute_all_metrics(te_df, te_sum_p, thr)
            m_s.update({"model": "RawRule-Sum", "seed": seed, "op_point": op_name, "train_time_s": 0.0, **prof_cache["RawRule-Sum"]})
            split_rows.append(m_s)
        if seed == 42:
            test_probs_seed42["RawRule-Sum"] = te_sum_p
            boot_ci_seed42["RawRule-Sum"] = bootstrap_drive_ci(te_df, te_sum_p, thrs_sum["thr_far1"])

        # B) Classical & Tree Baselines
        for name, builder in [
            ("LogReg", lambda: build_logreg(seed)),
            ("RF-Small", lambda: build_rf_small(seed)),
            ("RandomForest", lambda: build_rf(seed)),
        ]:
            clf = builder()
            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr)
            tr_time = time.perf_counter() - t0
            tr_p = clf.predict_proba(X_tr)[:, 1]
            va_p = clf.predict_proba(X_va)[:, 1]
            te_p = clf.predict_proba(X_te)[:, 1]
            thrs = select_thresholds_leak_free(tr_df, tr_p, va_df, va_p, target_far=0.01)
            prof = profile_single_thread_uniform(name, clf, X_te)
            prof_cache[name] = prof
            for op_name, thr in thrs.items():
                m = compute_all_metrics(te_df, te_p, thr)
                m.update({"model": name, "seed": seed, "op_point": op_name, "train_time_s": tr_time, **prof})
                split_rows.append(m)
            if seed == 42:
                test_probs_seed42[name] = te_p
                boot_ci_seed42[name] = bootstrap_drive_ci(te_df, te_p, thrs["thr_far1"])
            print(f"  {name:13s} | AUROC={m['snap_roc_auc']:.3f} | PR-AUC={m['snap_pr_auc']:.3f} | Ex1-FDR={m['drive_fdr_exact1']*100:.1f}% | p50={prof['lat_p50_us']:.1f}us")

        # Tuned XGBoost
        t0 = time.perf_counter()
        xgb_clf, _ = build_tuned_xgb(X_tr, y_tr, X_va, y_va, neg_pos, seed=seed, best_cfg=best_xgb_cfg)
        tr_time = time.perf_counter() - t0
        tr_p = xgb_clf.predict_proba(X_tr)[:, 1]
        va_p = xgb_clf.predict_proba(X_va)[:, 1]
        te_p = xgb_clf.predict_proba(X_te)[:, 1]
        thrs = select_thresholds_leak_free(tr_df, tr_p, va_df, va_p, target_far=0.01)
        if seed == 42:
            joblib.dump(xgb_clf, RES_DIR / "XGBoost_seed42.joblib", compress=3)
            calibrators_seed42["XGBoost"] = fit_platt_calibrator(va_p, y_va)
            test_probs_seed42["XGBoost"] = te_p
            boot_ci_seed42["XGBoost"] = bootstrap_drive_ci(te_df, te_p, thrs["thr_far1"])
        prof = profile_single_thread_uniform("XGBoost", xgb_clf, X_te)
        prof_cache["XGBoost"] = prof
        for op_name, thr in thrs.items():
            m = compute_all_metrics(te_df, te_p, thr)
            m.update({"model": "XGBoost", "seed": seed, "op_point": op_name, "train_time_s": tr_time, **prof})
            split_rows.append(m)
        print(f"  {'XGBoost':13s} | AUROC={m['snap_roc_auc']:.3f} | PR-AUC={m['snap_pr_auc']:.3f} | Ex1-FDR={m['drive_fdr_exact1']*100:.1f}% | p50={prof['lat_p50_us']:.1f}us")

        # C) Neural MLPs & KANs
        torch_specs = [
            ("MLP-Matched", MatchedMLP(len(feature_cols), hidden_dims=(64, 32))),
            ("MLP-Large",   MatchedMLP(len(feature_cols), hidden_dims=(128, 64, 32))),
            ("BSplineKAN",  BSplineKAN(len(feature_cols), hidden_dim=16, grid_size=6, spline_order=3, grid_range=(-3.0, 3.0))),
            ("ChebyKAN",    ChebyKAN(len(feature_cols), hidden_dim=16, degree=5)),
            ("FastKAN",     FastKAN(len(feature_cols), hidden_dim=16, num_grids=8, grid_range=(-3.0, 3.0))),
        ]
        for name, net in torch_specs:
            lfn = loss_builders[selected_loss_name]()
            net, tr_time = train_torch_fast(net, X_tr, y_tr, X_va, y_va, lfn, seed=seed)
            tr_p = predict_torch(net, X_tr)
            va_p = predict_torch(net, X_va)
            te_p = predict_torch(net, X_te)
            thrs = select_thresholds_leak_free(tr_df, tr_p, va_df, va_p, target_far=0.01)
            prof = profile_single_thread_uniform(name, net, X_te)
            prof_cache[name] = prof
            for op_name, thr in thrs.items():
                m = compute_all_metrics(te_df, te_p, thr)
                m.update({"model": name, "seed": seed, "op_point": op_name, "train_time_s": tr_time, **prof})
                split_rows.append(m)

            if seed == 42:
                test_probs_seed42[name] = te_p
                boot_ci_seed42[name] = bootstrap_drive_ci(te_df, te_p, thrs["thr_far1"])
                calibrators_seed42[name] = fit_platt_calibrator(va_p, y_va)
                safe_name = name.replace("-", "_")
                torch.save(net.state_dict(), RES_DIR / f"{safe_name}_seed42.pt")
                if name == "FastKAN":
                    sd_np, _ = export_model_to_npz_bytes("FastKAN", net)
                    np_p = predict_proba_numpy(sd_np, X_te[:256])
                    max_diff = float(np.max(np.abs(np_p - te_p[:256])))
                    assert max_diff < 1e-5, f"NumPy vs PyTorch mismatch: {max_diff}"
                    export_dir = RES_DIR / "daemon_export"
                    export_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(export_dir / "FastKAN_export.npz", **sd_np)
                    p_cfg = prep.export_params()
                    p_cfg["thr_far1"] = thrs["thr_far1"]
                    p_cfg["thr_f1"] = thrs["thr_f1"]
                    p_cfg["platt_coef"] = float(calibrators_seed42["FastKAN"].coef_[0, 0])
                    p_cfg["platt_intercept"] = float(calibrators_seed42["FastKAN"].intercept_[0])
                    p_cfg["selected_loss"] = selected_loss_name
                    (export_dir / "preprocessor_params.json").write_text(json.dumps(p_cfg, indent=2))
                    print(f"    [Verified FastKAN pure-NumPy parity max_diff={max_diff:.2e}]")

            print(f"  {name:13s} | AUROC={m['snap_roc_auc']:.3f} | PR-AUC={m['snap_pr_auc']:.3f} | Ex1-FDR={m['drive_fdr_exact1']*100:.1f}% | p50={prof['lat_p50_us']:.1f}us")

        pd.DataFrame(split_rows).to_csv(ckpt_path, index=False)
        all_rows.extend(split_rows)
        if seed != 42:
            del tr_df, va_df, te_df, X_tr, X_va, X_te
        gc.collect()
        time.sleep(2.0)  # Brief thermal cooldown between splits

    per_seed_df = pd.DataFrame(all_rows)
    per_seed_df.to_csv(RES_DIR / "metrics_per_seed.csv", index=False)

    num_cols = [c for c in per_seed_df.columns if c not in ("model", "seed", "op_point")]
    summary_df = per_seed_df.groupby(["model", "op_point"], as_index=False)[num_cols].agg(["mean", "std"])
    summary_df.columns = ["_".join(c).strip("_") for c in summary_df.columns]
    summary_df.to_csv(RES_DIR / "metrics_summary.csv", index=False)

    cal_export = {
        k: {"coef": float(v.coef_[0, 0]), "intercept": float(v.intercept_[0])}
        for k, v in calibrators_seed42.items()
    }
    (RES_DIR / "platt_calibrators_seed42.json").write_text(json.dumps(cal_export, indent=2))
    (RES_DIR / "bootstrap_ci_seed42.json").write_text(json.dumps(boot_ci_seed42, indent=2))

    sub_far = per_seed_df[per_seed_df["op_point"] == "thr_far1"]
    fk = sub_far[sub_far["model"] == "FastKAN"].sort_values("seed")
    paired_out = {"selected_loss": selected_loss_name, "tuned_xgb": best_xgb_cfg, "vs_FastKAN": {}}
    for comp in ["RawRule-Sum", "LogReg", "RandomForest", "XGBoost", "MLP-Matched", "MLP-Large", "BSplineKAN", "ChebyKAN"]:
        oth = sub_far[sub_far["model"] == comp].sort_values("seed")
        if len(oth) == len(fk):
            _, p_pr = ttest_rel(fk["snap_pr_auc"].to_numpy(), oth["snap_pr_auc"].to_numpy())
            _, p_fdr = ttest_rel(fk["drive_fdr_exact1"].to_numpy(), oth["drive_fdr_exact1"].to_numpy())
            paired_out["vs_FastKAN"][comp] = {"p_pr_auc": float(p_pr), "p_fdr_exact1": float(p_fdr)}
    (RES_DIR / "paired_stats.json").write_text(json.dumps(paired_out, indent=2))

    np.savez_compressed(
        RES_DIR / "test_predictions_seed42.npz",
        y_true=te0["target"].to_numpy(),
        **test_probs_seed42,
    )
    del tr0, va0, te0, X_tr0, X_va0, X_te0
    gc.collect()

    # Step 3: Causal Temporal Holdout (Train Jan 1-Feb 14, Val Feb 15-29, Test Mar 1-31)
    print("\n=== Step 3: Temporal Holdout Benchmark (Jan-Feb -> March 2024) ===")
    full_df["date"] = pd.to_datetime(full_df["date"])
    full_df["t_fail"] = pd.to_datetime(full_df["t_fail"])

    t_tr_end = pd.Timestamp("2024-02-14")
    t_va_end = pd.Timestamp("2024-02-29")

    tr_temp = full_df[full_df["date"] <= t_tr_end].copy()
    known_tr_fail = tr_temp["t_fail"].notna() & (tr_temp["t_fail"] <= t_tr_end)
    dtf_tr = (tr_temp["t_fail"] - tr_temp["date"]).dt.days
    tr_temp = tr_temp[~(known_tr_fail & (dtf_tr > 14) & (dtf_tr <= 30))].copy()
    tr_temp["target"] = (known_tr_fail & (dtf_tr >= 0) & (dtf_tr <= 14)).loc[tr_temp.index].astype(np.int64)

    va_temp = full_df[(full_df["date"] > t_tr_end) & (full_df["date"] <= t_va_end)].copy()
    known_va_fail = va_temp["t_fail"].notna() & (va_temp["t_fail"] <= t_va_end)
    dtf_va = (va_temp["t_fail"] - va_temp["date"]).dt.days
    va_temp = va_temp[~(known_va_fail & (dtf_va > 14) & (dtf_va <= 30))].copy()
    va_temp["target"] = (known_va_fail & (dtf_va >= 0) & (dtf_va <= 14)).loc[va_temp.index].astype(np.int64)

    te_temp = full_df[full_df["date"] > t_va_end].reset_index(drop=True)
    del full_df
    gc.collect()

    prep_t = KANSafePreprocessor(feature_cols, clip_z=3.0)
    Xt_tr = prep_t.fit_transform(tr_temp)
    Xt_va = prep_t.transform(va_temp)
    Xt_te = prep_t.transform(te_temp)
    yt_tr = tr_temp["target"].to_numpy()
    yt_va = va_temp["target"].to_numpy()
    np_t = float((yt_tr == 0).sum() / max((yt_tr == 1).sum(), 1))

    temp_rows = []
    raw_t = RawCounterRule()
    th_r = select_thresholds_leak_free(tr_temp, raw_t.predict_score(tr_temp), va_temp, raw_t.predict_score(va_temp))
    mt_r = compute_all_metrics(te_temp, raw_t.predict_score(te_temp), th_r["thr_far1"])
    mt_r["model"] = "RawRule-Sum"
    temp_rows.append(mt_r)

    for name, clf in [("LogReg", build_logreg(42)), ("RandomForest", build_rf(42))]:
        clf.fit(Xt_tr, yt_tr)
        th = select_thresholds_leak_free(tr_temp, clf.predict_proba(Xt_tr)[:, 1], va_temp, clf.predict_proba(Xt_va)[:, 1])
        mt = compute_all_metrics(te_temp, clf.predict_proba(Xt_te)[:, 1], th["thr_far1"])
        mt["model"] = name
        temp_rows.append(mt)

    xgb_t, _ = build_tuned_xgb(Xt_tr, yt_tr, Xt_va, yt_va, np_t, seed=42, best_cfg=best_xgb_cfg)
    th_x = select_thresholds_leak_free(tr_temp, xgb_t.predict_proba(Xt_tr)[:, 1], va_temp, xgb_t.predict_proba(Xt_va)[:, 1])
    mt_x = compute_all_metrics(te_temp, xgb_t.predict_proba(Xt_te)[:, 1], th_x["thr_far1"])
    mt_x["model"] = "XGBoost"
    temp_rows.append(mt_x)

    for name, net in [
        ("MLP-Matched", MatchedMLP(len(feature_cols), hidden_dims=(64, 32))),
        ("BSplineKAN",  BSplineKAN(len(feature_cols), hidden_dim=16, grid_size=6, spline_order=3, grid_range=(-3.0, 3.0))),
        ("ChebyKAN",    ChebyKAN(len(feature_cols), hidden_dim=16, degree=5)),
        ("FastKAN",     FastKAN(len(feature_cols), hidden_dim=16, num_grids=8, grid_range=(-3.0, 3.0))),
    ]:
        lfn_t = WeightedBCELoss(pos_weight=min(np_t, 20.0)) if selected_loss_name == "WeightedBCE" else loss_builders[selected_loss_name]()
        net, _ = train_torch_fast(net, Xt_tr, yt_tr, Xt_va, yt_va, lfn_t, seed=42)
        th = select_thresholds_leak_free(tr_temp, predict_torch(net, Xt_tr), va_temp, predict_torch(net, Xt_va))
        mt = compute_all_metrics(te_temp, predict_torch(net, Xt_te), th["thr_far1"])
        mt["model"] = name
        temp_rows.append(mt)

    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(RES_DIR / "temporal_holdout.csv", index=False)
    print(temp_df[["model", "snap_roc_auc", "snap_pr_auc", "drive_fdr", "drive_fdr_exact1", "drive_far", "n_fail_drives"]])
    print(f"\nALL EXPERIMENTS COMPLETE in {(time.perf_counter() - t_global)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
