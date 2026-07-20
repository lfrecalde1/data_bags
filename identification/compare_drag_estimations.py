#!/usr/bin/env python3
import csv
import json
from pathlib import Path

import casadi as ca
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from identify_drag_model import (
    MASS,
    build_regression,
    compute_model,
    find_default_mat,
    load_signals,
)


THRESHOLDS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def solve_ipopt(design: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, str]:
    params = ca.MX.sym("params", design.shape[1])
    residual = ca.DM(design) @ params - ca.DM(rhs)
    nlp = {"x": params, "f": ca.sumsqr(residual) / design.shape[0]}
    solver = ca.nlpsol(
        "solver",
        "ipopt",
        nlp,
        {
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "print_time": False,
        },
    )
    solution = solver(
        x0=np.ones(design.shape[1]) * 0.05,
        lbx=np.zeros(design.shape[1]),
        ubx=np.ones(design.shape[1]) * 100.0,
    )
    return np.array(solution["x"]).reshape(-1), solver.stats().get("return_status", "")


def linear4_regression(signals: dict, mass: float, speed_threshold: float) -> tuple[np.ndarray, np.ndarray, dict]:
    design7, rhs, extra = build_regression(
        signals,
        mass=mass,
        imu_is_specific_force=True,
        speed_threshold=speed_threshold,
        smooth_eps=0.0,
    )
    return design7[:, [0, 2, 4, 6]], rhs, extra


def linear4_model(signals: dict, params4: np.ndarray, mass: float, speed_threshold: float) -> dict:
    params7 = np.zeros(7)
    params7[[0, 2, 4, 6]] = params4
    return compute_model(
        signals,
        params=params7,
        mass=mass,
        imu_is_specific_force=True,
        speed_threshold=speed_threshold,
        smooth_eps=0.0,
    )


def rmse_norm(residual_world: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(residual_world**2, axis=0))))


def run_comparison(mat_file: Path, output_dir: Path) -> list[dict]:
    signals = load_signals(mat_file, stride=1, max_samples=None)
    rows = []

    for threshold in THRESHOLDS:
        design4, rhs4, extra4 = linear4_regression(signals, MASS, threshold)
        params4, status4 = solve_ipopt(design4, rhs4)
        model4 = linear4_model(signals, params4, MASS, threshold)
        rows.append(
            {
                "model": "linear4",
                "speed_threshold_mps": threshold,
                "samples_used": int(np.count_nonzero(extra4["sample_mask"])),
                "fit_rmse_norm": rmse_norm(model4["fit_residual_world"]),
                "full_rmse_norm": rmse_norm(model4["residual_world"]),
                "ipopt_status": status4,
                "params": params4.tolist(),
            }
        )

        design7, rhs7, extra7 = build_regression(
            signals,
            mass=MASS,
            imu_is_specific_force=True,
            speed_threshold=threshold,
            smooth_eps=0.0,
        )
        params7, status7 = solve_ipopt(design7, rhs7)
        model7 = compute_model(
            signals,
            params=params7,
            mass=MASS,
            imu_is_specific_force=True,
            speed_threshold=threshold,
            smooth_eps=0.0,
        )
        rows.append(
            {
                "model": "quad7",
                "speed_threshold_mps": threshold,
                "samples_used": int(np.count_nonzero(extra7["sample_mask"])),
                "fit_rmse_norm": rmse_norm(model7["fit_residual_world"]),
                "full_rmse_norm": rmse_norm(model7["residual_world"]),
                "ipopt_status": status7,
                "params": params7.tolist(),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "drag_estimation_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    with (output_dir / "drag_estimation_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=(
                "model",
                "speed_threshold_mps",
                "samples_used",
                "fit_rmse_norm",
                "full_rmse_norm",
                "ipopt_status",
                "params",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_comparison(rows: list[dict], output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for model in ("linear4", "quad7"):
        model_rows = [row for row in rows if row["model"] == model]
        thresholds = [row["speed_threshold_mps"] for row in model_rows]
        fit_rmse = [row["fit_rmse_norm"] for row in model_rows]
        full_rmse = [row["full_rmse_norm"] for row in model_rows]
        axes[0].plot(thresholds, fit_rmse, marker="o", label=model)
        axes[1].plot(thresholds, full_rmse, marker="o", label=model)

    axes[0].set_ylabel("fit-window RMSE norm [m/s^2]")
    axes[1].set_ylabel("full-trajectory RMSE norm [m/s^2]")
    axes[1].set_xlabel("body horizontal speed threshold [m/s]")
    for ax in axes:
        ax.grid(True)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_dir / "drag_estimation_comparison.png", dpi=180)
    fig.savefig(output_dir / "drag_estimation_comparison.pdf")
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    mat_file = find_default_mat(script_dir).resolve()
    rows = run_comparison(mat_file, script_dir)
    plot_comparison(rows, script_dir)

    best_fit = min(rows, key=lambda row: row["fit_rmse_norm"])
    best_full = min(rows, key=lambda row: row["full_rmse_norm"])
    print("Best fit-window RMSE:", best_fit)
    print("Best full-trajectory RMSE:", best_full)


if __name__ == "__main__":
    main()
