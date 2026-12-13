#!/usr/bin/env python3
"""
Lightweight pure-NumPy Linux userspace S.M.A.R.T. scorer (`smartctl -A -j`).
Can be invoked via `smartd.conf` (`-M exec`) or cron without PyTorch installed:

  python scripts/smartctl_kan_scorer.py --json-file data/sample_smartctl_ata.json
  smartctl -A -j /dev/sda | python scripts/smartctl_kan_scorer.py --stdin
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.numpy_inference import predict_proba_numpy

ATTR_ID_MAP = {
    1: "smart_1_raw",
    3: "smart_3_raw",
    4: "smart_4_raw",
    5: "smart_5_raw",
    7: "smart_7_raw",
    9: "smart_9_raw",
    10: "smart_10_raw",
    12: "smart_12_raw",
    192: "smart_192_raw",
    193: "smart_193_raw",
    194: "smart_194_raw",
    197: "smart_197_raw",
    198: "smart_198_raw",
    199: "smart_199_raw",
}
DELTA_COLS = ["smart_1_raw", "smart_5_raw", "smart_7_raw", "smart_197_raw", "smart_198_raw"]


def parse_smartctl_json(payload: dict) -> tuple[str, dict[str, float]]:
    serial = payload.get("serial_number", "UNKNOWN_SERIAL")
    raw_map: dict[str, float] = {}
    table = payload.get("ata_smart_attributes", {}).get("table", [])
    for entry in table:
        aid = entry.get("id")
        if aid in ATTR_ID_MAP:
            val = entry.get("raw", {}).get("value", np.nan)
            # Temperature raw value sometimes packs min/max in upper bytes; take lower byte if >120
            if aid == 194 and isinstance(val, (int, float)) and val > 120:
                val = int(val) & 0xFF
            raw_map[ATTR_ID_MAP[aid]] = float(val)
    if "smart_194_raw" not in raw_map and "temperature" in payload:
        raw_map["smart_194_raw"] = float(payload["temperature"].get("current", np.nan))
    return serial, raw_map


def update_ring_buffer_and_build_vector(
    serial: str, raw_map: dict[str, float], prep_cfg: dict, state_file: Path
) -> np.ndarray:
    state = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except Exception:
            state = {}

    hist = state.get(serial, [])
    snap = {k: (None if np.isnan(v) else v) for k, v in raw_map.items()}
    hist.append(snap)
    hist = hist[-8:]  # Keep 8 daily polls for 7-day lag
    state[serial] = hist
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2))

    oldest = hist[0]
    feats = dict(raw_map)
    for col in DELTA_COLS:
        cur = raw_map.get(col, np.nan)
        prev = oldest.get(col)
        if prev is None or np.isnan(cur) or len(hist) < 2:
            feats[f"{col}_delta7"] = 0.0
        else:
            feats[f"{col}_delta7"] = float(cur - prev)

    temps = [h.get("smart_194_raw") for h in hist[-7:] if h.get("smart_194_raw") is not None]
    feats["smart_194_raw_mean7"] = float(np.mean(temps)) if temps else np.nan

    vec = []
    for idx, col in enumerate(prep_cfg["feature_cols"]):
        v = feats.get(col, np.nan)
        if v is None or np.isnan(v):
            log_v = prep_cfg["medians"][idx]
        else:
            log_v = float(np.sign(v) * np.log1p(abs(v)))
        z = (log_v - prep_cfg["means"][idx]) / max(prep_cfg["scales"][idx], 1e-8)
        z = float(np.clip(z, -prep_cfg["clip_z"], prep_cfg["clip_z"]))
        vec.append(z)
    return np.array([vec], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Pure-NumPy FastKAN Linux smartctl scorer")
    parser.add_argument("--device", help="Block device for `smartctl -A -j <dev>`")
    parser.add_argument("--json-file", help="Path to smartctl -A -j JSON output")
    parser.add_argument("--stdin", action="store_true", help="Read smartctl JSON from stdin")
    parser.add_argument(
        "--artifact-dir",
        default=str(ROOT / "results" / "daemon_export"),
        help="Directory containing FastKAN_export.npz and preprocessor_params.json",
    )
    parser.add_argument(
        "--state-file",
        default="/tmp/kan_smartd_ringbuffer.json",
        help="7-day ring-buffer JSON path",
    )
    args = parser.parse_args()

    if args.json_file:
        payload = json.loads(Path(args.json_file).read_text())
    elif args.stdin:
        payload = json.load(sys.stdin)
    elif args.device:
        proc = subprocess.run(["smartctl", "-A", "-j", args.device], capture_output=True, text=True, check=False)
        payload = json.loads(proc.stdout)
    else:
        parser.error("Specify one of --json-file, --stdin, or --device")

    art_dir = Path(args.artifact_dir)
    prep_cfg = json.loads((art_dir / "preprocessor_params.json").read_text())
    npz = np.load(art_dir / "FastKAN_export.npz", allow_pickle=False)
    sd = {k: npz[k] for k in npz.files}

    t0 = time.perf_counter_ns()
    serial, raw_map = parse_smartctl_json(payload)
    x = update_ring_buffer_and_build_vector(serial, raw_map, prep_cfg, Path(args.state_file))
    raw_score = float(predict_proba_numpy(sd, x)[0])
    # Apply Platt calibration stored in preprocessor_params.json
    cal_a = prep_cfg.get("platt_coef", 1.0)
    cal_b = prep_cfg.get("platt_intercept", 0.0)
    logit = np.log(np.clip(raw_score, 1e-7, 1.0 - 1e-7) / np.clip(1.0 - raw_score, 1e-7, 1.0))
    cal_prob = float(1.0 / (1.0 + np.exp(-np.clip(cal_a * logit + cal_b, -40.0, 40.0))))
    elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

    thr_far1 = prep_cfg["thr_far1"]
    thr_f1 = prep_cfg["thr_f1"]
    status = "CRITICAL_SLA_ALERT" if raw_score >= thr_far1 else ("ELEVATED_MAXF1_WARN" if raw_score >= thr_f1 else "HEALTHY")

    out = {
        "serial_number": serial,
        "model_name": payload.get("model_name", "unknown"),
        "status": status,
        "kan_raw_score": round(raw_score, 5),
        "calibrated_14d_fail_prob": round(cal_prob, 5),
        "thr_far1": round(thr_far1, 5),
        "thr_f1": round(thr_f1, 5),
        "latency_us": round(elapsed_us, 1),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
