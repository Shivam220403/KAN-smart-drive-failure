"""
Vectorized PyTorch implementations of Kolmogorov-Arnold Network (KAN) variants:
  1. BSplineKAN (Liu et al., ICLR 2025, arXiv:2404.19756)
  2. ChebyKAN   (Sidharth et al., 2024, arXiv:2405.07200)
  3. FastKAN    (Li, 2024, arXiv:2405.06721)

All grid domains default to [-3.0, 3.0], matching KANSafePreprocessor(clip_z=3.0).
Includes both 1D partial-dependence extractor and direct 1st-layer edge-function extractor.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# 1. B-Spline KAN Layer & Network (Liu et al., ICLR 2025)
# ---------------------------------------------------------------------------
class BSplineKANLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 6,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-3.0, 3.0),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = grid_range
        self.num_bases = grid_size + spline_order

        # Uniform knot vector over [-3.0, 3.0] with boundary padding
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(
            -spline_order, grid_size + spline_order + 1, dtype=torch.float32
        ) * h + grid_range[0]
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, self.num_bases)
        )
        self.spline_scaler = nn.Parameter(torch.ones(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.1)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        x_clamped = torch.clamp(x, self.grid[0].item(), self.grid[-1].item()).unsqueeze(-1)
        bases = ((x_clamped >= self.grid[:-1]) & (x_clamped < self.grid[1:])).float()
        at_right = (x_clamped == self.grid[-1]).float()
        bases[..., -1] = torch.maximum(bases[..., -1], at_right.squeeze(-1))

        for k in range(1, self.spline_order + 1):
            left_num = x_clamped - self.grid[: -(k + 1)]
            left_den = self.grid[k:-1] - self.grid[: -(k + 1)]
            right_num = self.grid[k + 1 :] - x_clamped
            right_den = self.grid[k + 1 :] - self.grid[1:-k]

            left = torch.where(left_den > 0, left_num / left_den, torch.zeros_like(left_num))
            right = torch.where(right_den > 0, right_num / right_den, torch.zeros_like(right_num))
            bases = left * bases[..., :-1] + right * bases[..., 1:]
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        splines = self.b_splines(x)
        scaled_w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum("bin,oin->bo", splines, scaled_w)
        return base_out + spline_out

    @torch.no_grad()
    def edge_curves(self, feature_idx: int, z_grid: torch.Tensor) -> torch.Tensor:
        """Evaluates learned 1D univariate edge functions phi_{q, feature_idx}(z)."""
        x_dummy = torch.zeros(len(z_grid), self.in_features, dtype=torch.float32)
        x_dummy[:, feature_idx] = z_grid
        spl = self.b_splines(x_dummy)[:, feature_idx, :]  # (G, num_bases)
        scaled_w = (self.spline_weight[:, feature_idx, :] * self.spline_scaler[:, feature_idx].unsqueeze(-1))  # (O, num_bases)
        base = F.silu(z_grid).unsqueeze(1) * self.base_weight[:, feature_idx].unsqueeze(0)  # (G, O)
        return base + spl @ scaled_w.T  # (G, O)

    def reg_loss(self) -> torch.Tensor:
        return torch.mean(torch.abs(self.spline_weight * self.spline_scaler.unsqueeze(-1)))


class BSplineKAN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 16,
        grid_size: int = 6,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-3.0, 3.0),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layer1 = BSplineKANLayer(
            in_features, hidden_dim, grid_size=grid_size, spline_order=spline_order, grid_range=grid_range
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.layer2 = BSplineKANLayer(
            hidden_dim, 1, grid_size=grid_size, spline_order=spline_order, grid_range=grid_range
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        h = self.drop(self.norm1(h))
        return self.layer2(h).squeeze(-1)

    def reg_loss(self) -> torch.Tensor:
        return self.layer1.reg_loss() + self.layer2.reg_loss()


# ---------------------------------------------------------------------------
# 2. Chebyshev-KAN Layer & Network (Sidharth et al., 2024)
# ---------------------------------------------------------------------------
class ChebyKANLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, degree: int = 5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.cheby_coeffs = nn.Parameter(
            torch.empty(out_features, in_features, degree + 1)
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1.0 / (self.in_features * (self.degree + 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        x_tanh = torch.tanh(x / 1.5)  # Gentle scaling so [-3, 3] avoids hard +-1 saturation
        T_list = [torch.ones_like(x_tanh)]
        if self.degree >= 1:
            T_list.append(x_tanh)
        for _ in range(2, self.degree + 1):
            T_next = 2.0 * x_tanh * T_list[-1] - T_list[-2]
            T_list.append(T_next)
        T = torch.stack(T_list, dim=-1)
        poly_out = torch.einsum("bid,oid->bo", T, self.cheby_coeffs)
        return base_out + poly_out

    @torch.no_grad()
    def edge_curves(self, feature_idx: int, z_grid: torch.Tensor) -> torch.Tensor:
        xt = torch.tanh(z_grid / 1.5)
        T_list = [torch.ones_like(xt), xt]
        for _ in range(2, self.degree + 1):
            T_list.append(2.0 * xt * T_list[-1] - T_list[-2])
        T = torch.stack(T_list[: self.degree + 1], dim=-1)  # (G, D+1)
        base = F.silu(z_grid).unsqueeze(1) * self.base_weight[:, feature_idx].unsqueeze(0)
        return base + T @ self.cheby_coeffs[:, feature_idx, :].T

    def reg_loss(self) -> torch.Tensor:
        return torch.mean(torch.abs(self.cheby_coeffs))


class ChebyKAN(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 16, degree: int = 5, dropout: float = 0.1):
        super().__init__()
        self.layer1 = ChebyKANLayer(in_features, hidden_dim, degree=degree)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.layer2 = ChebyKANLayer(hidden_dim, 1, degree=degree)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        h = self.drop(self.norm1(h))
        return self.layer2(h).squeeze(-1)

    def reg_loss(self) -> torch.Tensor:
        return self.layer1.reg_loss() + self.layer2.reg_loss()


# ---------------------------------------------------------------------------
# 3. FastKAN (Gaussian RBF-KAN) Layer & Network (Li, 2024)
# ---------------------------------------------------------------------------
class FastKANLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_grids: int = 8,
        grid_range: tuple[float, float] = (-3.0, 3.0),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_grids = num_grids
        self.grid_range = grid_range

        grid = torch.linspace(grid_range[0], grid_range[1], num_grids)
        self.register_buffer("grid", grid)
        self.denominator = (grid_range[1] - grid_range[0]) / max(num_grids - 1, 1)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.rbf_weight = nn.Parameter(torch.empty(out_features, in_features, num_grids))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.rbf_weight, mean=0.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        diff = (x.unsqueeze(-1) - self.grid) / self.denominator
        rbf = torch.exp(-diff * diff)
        rbf_out = torch.einsum("big,oig->bo", rbf, self.rbf_weight)
        return base_out + rbf_out

    @torch.no_grad()
    def edge_curves(self, feature_idx: int, z_grid: torch.Tensor) -> torch.Tensor:
        diff = (z_grid.unsqueeze(-1) - self.grid) / self.denominator  # (G, M)
        rbf = torch.exp(-diff * diff)
        base = F.silu(z_grid).unsqueeze(1) * self.base_weight[:, feature_idx].unsqueeze(0)
        return base + rbf @ self.rbf_weight[:, feature_idx, :].T

    def reg_loss(self) -> torch.Tensor:
        return torch.mean(torch.abs(self.rbf_weight))


class FastKAN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 16,
        num_grids: int = 8,
        grid_range: tuple[float, float] = (-3.0, 3.0),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layer1 = FastKANLayer(in_features, hidden_dim, num_grids=num_grids, grid_range=grid_range)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.layer2 = FastKANLayer(hidden_dim, 1, num_grids=num_grids, grid_range=grid_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        h = self.drop(self.norm1(h))
        return self.layer2(h).squeeze(-1)

    def reg_loss(self) -> torch.Tensor:
        return self.layer1.reg_loss() + self.layer2.reg_loss()


# ---------------------------------------------------------------------------
# 4. Model-Agnostic Calibrated 1D Partial-Dependence Profile Extractor
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_1d_pdp(
    predict_prob_fn,
    X_background: np.ndarray,
    feature_idx: int,
    grid_scaled: np.ndarray,
    calibrator=None,
) -> np.ndarray:
    """
    Computes the calibrated 1D partial-dependence profile across `grid_scaled`
    for any model (KAN, MLP, XGBoost, etc.).
    """
    curves = []
    for val in grid_scaled:
        x_mod = X_background.copy()
        x_mod[:, feature_idx] = float(val)
        p = predict_prob_fn(x_mod)
        if calibrator is not None:
            p = calibrator.predict_proba(p.reshape(-1, 1))[:, 1]
        curves.append(float(np.mean(p)))
    return np.array(curves, dtype=np.float64)
