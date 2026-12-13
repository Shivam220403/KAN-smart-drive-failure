"""
Baseline models for S.M.A.R.T. drive failure prediction:
  1. RawCounterRule:
     - RawRule-Binary: alerts when any critical raw sector counter (SMART 5, 197, 198) > 0.
     - RawRule-Sum: monotonic log-sum score across SMART 5, 197, 198, thresholded identically to ML models.
  2. LogReg: class-balanced L2 logistic regression.
  3. RF-Small (20 trees) and RandomForest (200 trees).
  4. XGBoost: validation-tuned histogram gradient-boosted trees.
  5. MLP-Matched (~3.6k params) and MLP-Large (~13.5k params).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier


class RawCounterRule:
    """
    Transparent non-ML raw-counter heuristics using only universal critical attributes
    present in the 14-sensor feature set (SMART 5, SMART 197, SMART 198).
    Note: Real Linux `smartd` compares normalized attributes against drive-firmware
    ATA threshold tables omitted from Backblaze CSVs; hence we name these rules explicitly.
    """

    CRITICAL_COLS = ["smart_5_raw", "smart_197_raw", "smart_198_raw"]

    def predict_score(self, df_raw) -> np.ndarray:
        """Continuous monotonic score in [0, 1): 1 - exp(-sum log1p(x_c))."""
        score = np.zeros(len(df_raw), dtype=np.float64)
        for col in self.CRITICAL_COLS:
            vals = np.nan_to_num(df_raw[col].to_numpy(dtype=np.float64), nan=0.0)
            score += np.log1p(np.maximum(vals, 0.0))
        return 1.0 - np.exp(-score)

    def predict_binary(self, df_raw) -> np.ndarray:
        """Binary indicator: 1 iff SMART 5 > 0 or SMART 197 > 0 or SMART 198 > 0."""
        alert = np.zeros(len(df_raw), dtype=np.int64)
        for col in self.CRITICAL_COLS:
            vals = np.nan_to_num(df_raw[col].to_numpy(dtype=np.float64), nan=0.0)
            alert = np.maximum(alert, (vals > 0).astype(np.int64))
        return alert


class MatchedMLP(nn.Module):
    """Multi-Layer Perceptron with LayerNorm, SiLU activations, and Dropout."""

    def __init__(self, in_features: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_logreg(seed: int) -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)


def build_rf_small(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=20,
        max_depth=8,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        n_jobs=3,
        random_state=seed,
    )


def build_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        n_jobs=3,
        random_state=seed,
    )


def build_tuned_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    neg_pos_ratio: float,
    seed: int,
    best_cfg: dict | None = None,
) -> tuple[XGBClassifier, dict]:
    """
    Selects regularized XGBoost hyperparameters strictly on Validation (PR-AUC + 0.2*AUROC)
    if `best_cfg` is not already supplied, preventing leaf-overfitting under severe imbalance.
    """
    if best_cfg is None:
        candidates = [
            {"max_depth": 4, "min_child_weight": 25, "reg_lambda": 10.0, "learning_rate": 0.04, "spw": 12.0},
            {"max_depth": 4, "min_child_weight": 15, "reg_lambda": 5.0,  "learning_rate": 0.05, "spw": float(np.sqrt(neg_pos_ratio))},
            {"max_depth": 5, "min_child_weight": 25, "reg_lambda": 15.0, "learning_rate": 0.04, "spw": 15.0},
            {"max_depth": 6, "min_child_weight": 20, "reg_lambda": 10.0, "learning_rate": 0.05, "spw": min(neg_pos_ratio, 30.0)},
        ]
        best_score = -1.0
        for cfg in candidates:
            clf = XGBClassifier(
                n_estimators=250,
                max_depth=cfg["max_depth"],
                min_child_weight=cfg["min_child_weight"],
                reg_lambda=cfg["reg_lambda"],
                learning_rate=cfg["learning_rate"],
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=cfg["spw"],
                eval_metric="aucpr",
                early_stopping_rounds=25,
                n_jobs=3,
                random_state=seed,
                tree_method="hist",
            )
            clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            va_p = clf.predict_proba(X_va)[:, 1]
            score = average_precision_score(y_va, va_p) + 0.25 * roc_auc_score(y_va, va_p)
            if score > best_score:
                best_score = score
                best_cfg = cfg

    clf = XGBClassifier(
        n_estimators=250,
        max_depth=best_cfg["max_depth"],
        min_child_weight=best_cfg["min_child_weight"],
        reg_lambda=best_cfg["reg_lambda"],
        learning_rate=best_cfg["learning_rate"],
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=best_cfg["spw"],
        eval_metric="aucpr",
        early_stopping_rounds=25,
        n_jobs=-1,
        random_state=seed,
        tree_method="hist",
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return clf, best_cfg
