"""
Pure-NumPy single-drive (batch=1) inference & weight export (.npz) for:
  - LogReg
  - MatchedMLP (MLP-Matched & MLP-Large)
  - BSplineKAN
  - ChebyKAN
  - FastKAN

Eliminates Python/PyTorch dispatcher overhead for fair single-thread batch=1
latency benchmarking and powers the standalone `smartctl -A -j` Linux scorer CLI.
"""
import io
import numpy as np
import torch


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _sigmoid(x: float | np.ndarray):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def export_model_to_npz_bytes(name: str, model) -> tuple[dict[str, np.ndarray], float]:
    """Exports trained weights to float32 NumPy arrays and returns (weights_dict, size_kb)."""
    sd = {}
    if name == "LogReg":
        sd["kind"] = np.array("LogReg")
        sd["coef"] = model.coef_.astype(np.float32)
        sd["intercept"] = model.intercept_.astype(np.float32)
    elif name in ("MLP-Matched", "MLP-Large"):
        sd["kind"] = np.array("MLP")
        linear_idx = 0
        norm_idx = 0
        for m in model.net:
            if isinstance(m, torch.nn.Linear):
                sd[f"lin_w_{linear_idx}"] = m.weight.detach().cpu().numpy().astype(np.float32)
                sd[f"lin_b_{linear_idx}"] = m.bias.detach().cpu().numpy().astype(np.float32)
                linear_idx += 1
            elif isinstance(m, torch.nn.LayerNorm):
                sd[f"ln_w_{norm_idx}"] = m.weight.detach().cpu().numpy().astype(np.float32)
                sd[f"ln_b_{norm_idx}"] = m.bias.detach().cpu().numpy().astype(np.float32)
                norm_idx += 1
        sd["n_hidden"] = np.array(norm_idx, dtype=np.int32)
    elif name == "FastKAN":
        sd["kind"] = np.array("FastKAN")
        for idx, lyr in enumerate([model.layer1, model.layer2]):
            sd[f"grid_{idx}"] = lyr.grid.detach().cpu().numpy().astype(np.float32)
            sd[f"denom_{idx}"] = np.array(lyr.denominator, dtype=np.float32)
            sd[f"bw_{idx}"] = lyr.base_weight.detach().cpu().numpy().astype(np.float32)
            sd[f"rw_{idx}"] = lyr.rbf_weight.detach().cpu().numpy().astype(np.float32)
        sd["ln_w"] = model.norm1.weight.detach().cpu().numpy().astype(np.float32)
        sd["ln_b"] = model.norm1.bias.detach().cpu().numpy().astype(np.float32)
    elif name == "ChebyKAN":
        sd["kind"] = np.array("ChebyKAN")
        sd["degree"] = np.array(model.layer1.degree, dtype=np.int32)
        for idx, lyr in enumerate([model.layer1, model.layer2]):
            sd[f"bw_{idx}"] = lyr.base_weight.detach().cpu().numpy().astype(np.float32)
            sd[f"cc_{idx}"] = lyr.cheby_coeffs.detach().cpu().numpy().astype(np.float32)
        sd["ln_w"] = model.norm1.weight.detach().cpu().numpy().astype(np.float32)
        sd["ln_b"] = model.norm1.bias.detach().cpu().numpy().astype(np.float32)
    elif name == "BSplineKAN":
        sd["kind"] = np.array("BSplineKAN")
        sd["order"] = np.array(model.layer1.spline_order, dtype=np.int32)
        for idx, lyr in enumerate([model.layer1, model.layer2]):
            sd[f"grid_{idx}"] = lyr.grid.detach().cpu().numpy().astype(np.float32)
            sd[f"bw_{idx}"] = lyr.base_weight.detach().cpu().numpy().astype(np.float32)
            scaled = (lyr.spline_weight * lyr.spline_scaler.unsqueeze(-1)).detach().cpu().numpy().astype(np.float32)
            sd[f"sw_{idx}"] = scaled
        sd["ln_w"] = model.norm1.weight.detach().cpu().numpy().astype(np.float32)
        sd["ln_b"] = model.norm1.bias.detach().cpu().numpy().astype(np.float32)
    else:
        raise ValueError(f"Unsupported NumPy export model: {name}")

    buf = io.BytesIO()
    np.savez_compressed(buf, **sd)
    return sd, len(buf.getvalue()) / 1024.0


def _bspline_basis_np(x: np.ndarray, grid: np.ndarray, order: int) -> np.ndarray:
    xc = np.clip(x, grid[0], grid[-1])[..., None]
    bases = ((xc >= grid[:-1]) & (xc < grid[1:])).astype(np.float32)
    at_right = (xc[..., 0] == grid[-1]).astype(np.float32)
    bases[..., -1] = np.maximum(bases[..., -1], at_right)
    for k in range(1, order + 1):
        l_num = xc - grid[: -(k + 1)]
        l_den = grid[k:-1] - grid[: -(k + 1)]
        r_num = grid[k + 1 :] - xc
        r_den = grid[k + 1 :] - grid[1:-k]
        left = np.where(l_den > 0, l_num / np.where(l_den > 0, l_den, 1.0), 0.0)
        right = np.where(r_den > 0, r_num / np.where(r_den > 0, r_den, 1.0), 0.0)
        bases = left * bases[..., :-1] + right * bases[..., 1:]
    return bases


def predict_proba_numpy(sd: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Runs single-thread pure-NumPy forward pass on `x` of shape (B, D)."""
    kind = str(sd["kind"])
    if kind == "LogReg":
        logits = x @ sd["coef"].T + sd["intercept"]
        return _sigmoid(logits.ravel())
    if kind == "MLP":
        h = x
        n_hid = int(sd["n_hidden"])
        for i in range(n_hid):
            h = h @ sd[f"lin_w_{i}"].T + sd[f"lin_b_{i}"]
            h = _layernorm(h, sd[f"ln_w_{i}"], sd[f"ln_b_{i}"])
            h = _silu(h)
        logits = (h @ sd[f"lin_w_{n_hid}"].T + sd[f"lin_b_{n_hid}"]).ravel()
        return _sigmoid(logits)
    if kind == "FastKAN":
        h = x
        for idx in (0, 1):
            base = _silu(h) @ sd[f"bw_{idx}"].T
            diff = (h[..., None] - sd[f"grid_{idx}"]) / sd[f"denom_{idx}"]
            rbf = np.exp(-diff * diff)
            h = base + np.einsum("big,oig->bo", rbf, sd[f"rw_{idx}"])
            if idx == 0:
                h = _layernorm(h, sd["ln_w"], sd["ln_b"])
        return _sigmoid(h.ravel())
    if kind == "ChebyKAN":
        deg = int(sd["degree"])
        h = x
        for idx in (0, 1):
            base = _silu(h) @ sd[f"bw_{idx}"].T
            xt = np.tanh(h / 1.5)
            T = [np.ones_like(xt), xt]
            for _ in range(2, deg + 1):
                T.append(2.0 * xt * T[-1] - T[-2])
            T_arr = np.stack(T[: deg + 1], axis=-1)
            h = base + np.einsum("bid,oid->bo", T_arr, sd[f"cc_{idx}"])
            if idx == 0:
                h = _layernorm(h, sd["ln_w"], sd["ln_b"])
        return _sigmoid(h.ravel())
    if kind == "BSplineKAN":
        order = int(sd["order"])
        h = x
        for idx in (0, 1):
            base = _silu(h) @ sd[f"bw_{idx}"].T
            spl = _bspline_basis_np(h, sd[f"grid_{idx}"], order)
            h = base + np.einsum("bin,oin->bo", spl, sd[f"sw_{idx}"])
            if idx == 0:
                h = _layernorm(h, sd["ln_w"], sd["ln_b"])
        return _sigmoid(h.ravel())
    raise ValueError(f"Unknown model kind: {kind}")
