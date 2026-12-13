"""
KAN-safe preprocessing:
  1. signed_log1p(x) = sign(x) * log1p(|x|) to compress heavy-tailed raw SMART counters.
  2. Median imputation (fit strictly on Train).
  3. StandardScaler + [-3.0, 3.0] clipping aligned identically to the [-3.0, 3.0]
     B-spline knot grids and Gaussian RBF centers (zero out-of-grid extrapolation).
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def signed_log1p(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))


class KANSafePreprocessor:
    def __init__(self, feature_cols: list[str], clip_z: float = 3.0):
        self.feature_cols = feature_cols
        self.clip_z = clip_z
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=np.float64)
        X = signed_log1p(X)
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        return np.clip(X, -self.clip_z, self.clip_z).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=np.float64)
        X = signed_log1p(X)
        X = self.imputer.transform(X)
        X = self.scaler.transform(X)
        return np.clip(X, -self.clip_z, self.clip_z).astype(np.float32)

    def raw_to_scaled_1d(self, raw_vals: np.ndarray, col_idx: int) -> np.ndarray:
        """Maps physical SMART values for a single feature into scaled KAN input space."""
        log_v = signed_log1p(raw_vals.astype(np.float64))
        z = (log_v - self.scaler.mean_[col_idx]) / max(self.scaler.scale_[col_idx], 1e-8)
        return np.clip(z, -self.clip_z, self.clip_z).astype(np.float32)

    def scaled_to_raw_1d(self, z_val: float, col_idx: int) -> float:
        """Inverts z-score back to physical non-negative SMART scale."""
        log_v = z_val * self.scaler.scale_[col_idx] + self.scaler.mean_[col_idx]
        return float(np.sign(log_v) * np.expm1(np.abs(log_v)))

    def export_params(self) -> dict:
        return {
            "feature_cols": list(self.feature_cols),
            "clip_z": float(self.clip_z),
            "medians": [float(v) for v in self.imputer.statistics_],
            "means": [float(v) for v in self.scaler.mean_],
            "scales": [float(v) for v in self.scaler.scale_],
        }
