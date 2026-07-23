#!/usr/bin/env python3
"""Compare onboard-command drag identification against Betaflight-motor-rad/s identification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _load_results(result_json: Path) -> dict:
    if not result_json.exists():
        raise FileNotFoundError(f"Results file does not exist: {result_json}")
    with result_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def _extract_metric_block(data: dict) -> dict:
    return {
        "fit_rmse_world_norm": float(data.get("fit_rmse_world_norm", np.nan)),
        "rmse_world_norm": float(data.get("rmse_world_norm", np.nan)),
        "fit_rmse_world_x": float(data.get("fit_rmse_world_x", np.nan)),
        "fit_rmse_world_y": float(data.get("fit_rmse_world_y", np.nan)),
        "fit_rmse_world_z": float(data.get("fit_rmse_world_z", np.nan)),
        "rmse_world_x": float(data.get("rmse_world_x", np.nan)),
        "rmse_world_y": float(data.get("rmse_world_y", np.nan)),
        "rmse_world_z": float(data.get("rmse_world_z", np.nan)),
        "samples_total": int(data.get("samples_total", 0)),
        "samples_used": int(data.get("samples_used", 0)),
        "speed_threshold_mps": float(data.get("speed_threshold_mps", np.nan)),
        "smooth_eps": float(data.get("smooth_eps", np.nan)),
        "gravity": float(data.get("gravity", np.nan)),
        "force_key": str(data.get("force_key", "")),
    }


def _safe_argmin(values: list[float]) -> int:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return -1
    return int(np.nanargmin(arr))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare estimation quality of onboard-based vs Betaflight-rad/s-based drag identification."
    )
    parser.add_argument(
        "--onboard-result",
        default="/home/fer/payload_transportation_ws/src/data_bags/real_flight_drag_identification/drag_model_data_correct_mass_01_onboard/drag_identification_results.json",
        help="Path to onboard identification JSON.",
    )
    parser.add_argument(
        "--betaflight-result",
        default="/home/fer/payload_transportation_ws/src/data_bags/real_flight_drag_identification/drag_model_data_correct_mass_01_betaflight/drag_identification_results.json",
        help="Path to Betaflight motor-rad/s identification JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/fer/payload_transportation_ws/src/data_bags/real_flight_drag_identification/drag_model_data_correct_mass_01_method_comparison",
        help="Directory where comparison plots are stored.",
    )
    return parser.parse_args()


def print_report(name_a: str, m_a: dict, name_b: str, m_b: dict) -> None:
    print(f"{'='*70}")
    print("Drag identification error comparison")
    print(f"{'='*70}")
    print(f"{'Metric':<30} {name_a:>20} {name_b:>20}")
    rows = [
        ("RMSE (full world, norm)", m_a["rmse_world_norm"], m_b["rmse_world_norm"]),
        ("RMSE (fit world, norm)", m_a["fit_rmse_world_norm"], m_b["fit_rmse_world_norm"]),
        ("RMSE (full world, x)", m_a["rmse_world_x"], m_b["rmse_world_x"]),
        ("RMSE (full world, y)", m_a["rmse_world_y"], m_b["rmse_world_y"]),
        ("RMSE (full world, z)", m_a["rmse_world_z"], m_b["rmse_world_z"]),
        ("fit RMSE (world, x)", m_a["fit_rmse_world_x"], m_b["fit_rmse_world_x"]),
        ("fit RMSE (world, y)", m_a["fit_rmse_world_y"], m_b["fit_rmse_world_y"]),
        ("fit RMSE (world, z)", m_a["fit_rmse_world_z"], m_b["fit_rmse_world_z"]),
        ("Samples used", float(m_a["samples_used"]), float(m_b["samples_used"])),
    ]
    for label, va, vb in rows:
        print(f"{label:<30} {va:>20.6f} {vb:>20.6f}")

    better_fit = name_a if m_a["fit_rmse_world_norm"] < m_b["fit_rmse_world_norm"] else name_b
    better_full = name_a if m_a["rmse_world_norm"] < m_b["rmse_world_norm"] else name_b
    print(f"\nBetter in fit-window RMSE:   {better_fit}")
    print(f"Better in full-trajectory RMSE: {better_full}\n")


def plot_comparison(
    name_a: str,
    m_a: dict,
    name_b: str,
    m_b: dict,
    output_dir: Path,
) -> None:
    labels = [
        "fit_norm",
        "full_norm",
        "fit_x",
        "fit_y",
        "fit_z",
        "full_x",
        "full_y",
        "full_z",
    ]
    a_vals = [
        m_a["fit_rmse_world_norm"],
        m_a["rmse_world_norm"],
        m_a["fit_rmse_world_x"],
        m_a["fit_rmse_world_y"],
        m_a["fit_rmse_world_z"],
        m_a["rmse_world_x"],
        m_a["rmse_world_y"],
        m_a["rmse_world_z"],
    ]
    b_vals = [
        m_b["fit_rmse_world_norm"],
        m_b["rmse_world_norm"],
        m_b["fit_rmse_world_x"],
        m_b["fit_rmse_world_y"],
        m_b["fit_rmse_world_z"],
        m_b["rmse_world_x"],
        m_b["rmse_world_y"],
        m_b["rmse_world_z"],
    ]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    width = 0.38
    ax.bar(x - width / 2, a_vals, width=width, label=name_a)
    ax.bar(x + width / 2, b_vals, width=width, label=name_b)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("RMSE [m/s^2]")
    ax.set_title("Drag identification RMSE comparison")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "drag_method_rmse_comparison.png", dpi=180)
    fig.savefig(output_dir / "drag_method_rmse_comparison.pdf")
    plt.close(fig)

    # Optional normalized score plot
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    methods = [name_a, name_b]
    fit_vals = [m_a["fit_rmse_world_norm"], m_b["fit_rmse_world_norm"]]
    full_vals = [m_a["rmse_world_norm"], m_b["rmse_world_norm"]]
    idx = np.arange(2)
    ax.scatter(idx - 0.15, fit_vals, s=70, label="fit RMSE")
    ax.scatter(idx + 0.15, full_vals, s=70, label="full RMSE")
    ax.set_xticks(idx, methods)
    ax.set_ylabel("RMSE [m/s^2]")
    ax.set_title("Overall RMSE (world norm)")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "drag_method_overall_rmse_comparison.png", dpi=180)
    fig.savefig(output_dir / "drag_method_overall_rmse_comparison.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    onboard_json = Path(args.onboard_result).expanduser().resolve()
    betaflight_json = Path(args.betaflight_result).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    onboard_res = _extract_metric_block(_load_results(onboard_json))
    beta_res = _extract_metric_block(_load_results(betaflight_json))

    print(f"Loaded onboard results: {onboard_json}")
    print(f"Loaded betaflight results: {betaflight_json}")
    print_report("Onboard (thrust_desired)", onboard_res, "Betaflight (sum ω²)", beta_res)
    plot_comparison("Onboard (thrust_desired)", onboard_res, "Betaflight (sum ω²)", beta_res, output_dir)

    # Quick ranking output for convenience
    metrics = [
        ("fit_rmse_world_norm", "fit-window RMSE norm"),
        ("rmse_world_norm", "full RMSE norm"),
    ]
    print("Best method by metric:")
    for key, label in metrics:
        vals = [onboard_res[key], beta_res[key]]
        best = np.nanargmin(vals)
        best_name = "Onboard (thrust_desired)" if best == 0 else "Betaflight (sum ω²)"
        print(f"  {label}: {best_name} ({vals[best]:.6f})")


if __name__ == "__main__":
    main()

