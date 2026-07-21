#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat

from identify_drag_model import (
    MASS,
    compute_model,
    load_signals,
    solve_drag_ipopt,
    build_regression,
)


def interp_columns(time: np.ndarray, values: np.ndarray, query_time: np.ndarray) -> np.ndarray:
    if values.ndim == 1:
        return np.interp(query_time, time, values).reshape(-1, 1)
    return np.column_stack([np.interp(query_time, time, values[:, i]) for i in range(values.shape[1])])


def nearest_error(source_time: np.ndarray, query_time: np.ndarray) -> np.ndarray:
    idx_right = np.searchsorted(source_time, query_time, side="left")
    idx_right = np.clip(idx_right, 0, source_time.size - 1)
    idx_left = np.clip(idx_right - 1, 0, source_time.size - 1)
    right_err = np.abs(source_time[idx_right] - query_time)
    left_err = np.abs(source_time[idx_left] - query_time)
    return np.minimum(left_err, right_err)


def make_delay_mat(summary_mat: Path, output_mat: Path, delay: float, sync_tolerance: float) -> int:
    data = loadmat(summary_mat)
    odom_time = np.asarray(data["odom_time"], dtype=float).squeeze()
    imu_time = np.asarray(data["imu_time"], dtype=float).squeeze()
    trpy_time = np.asarray(data["trpy_time"], dtype=float).squeeze()
    x_all = np.asarray(data["x"], dtype=float).T
    imu_all = np.asarray(data["imu_linear_acc"], dtype=float).T
    thrust = np.asarray(data["trpy_thrust"], dtype=float).squeeze()

    command_query_time = odom_time - delay
    imu_err = nearest_error(imu_time, odom_time)
    trpy_err = nearest_error(trpy_time, command_query_time)
    valid = (
        (imu_err <= sync_tolerance)
        & (trpy_err <= sync_tolerance)
        & (odom_time >= imu_time[0])
        & (odom_time <= imu_time[-1])
        & (command_query_time >= trpy_time[0])
        & (command_query_time <= trpy_time[-1])
    )

    x = x_all[valid, :].T
    imu_linear_acc = interp_columns(imu_time, imu_all, odom_time[valid]).T
    trpy_thrust = np.interp(command_query_time[valid], trpy_time, thrust).reshape(1, -1)
    timestamps = odom_time[valid]

    savemat(
        output_mat,
        {
            "x": x,
            "imu_linear_acc": imu_linear_acc,
            "trpy_thrust": trpy_thrust,
            "F": trpy_thrust,
            "timestamps": timestamps,
            "sync_imu_error": imu_err[valid].reshape(1, -1),
            "sync_trpy_error": trpy_err[valid].reshape(1, -1),
            "trpy_delay": np.array([[delay]], dtype=float),
            "sync_tolerance": np.array([[sync_tolerance]], dtype=float),
        },
    )
    return int(np.count_nonzero(valid))


def rmse_norm(residual_world: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(residual_world**2, axis=0))))


def run_delay(summary_mat: Path, work_dir: Path, delay: float, sync_tolerance: float, speed_threshold: float, smooth_eps: float) -> dict:
    delay_dir = work_dir / f"delay_{int(round(delay * 1000)):03d}ms"
    delay_dir.mkdir(parents=True, exist_ok=True)
    mat_file = delay_dir / "real_flight_identification.mat"
    samples = make_delay_mat(summary_mat, mat_file, delay, sync_tolerance)
    signals = load_signals(mat_file, stride=1, max_samples=None, force_key="trpy_thrust")
    design, rhs, _ = build_regression(
        signals,
        mass=MASS,
        imu_is_specific_force=True,
        speed_threshold=speed_threshold,
        smooth_eps=smooth_eps,
    )
    params, stats = solve_drag_ipopt(design, rhs)
    model = compute_model(
        signals,
        params=params,
        mass=MASS,
        imu_is_specific_force=True,
        speed_threshold=speed_threshold,
        smooth_eps=smooth_eps,
    )

    row = {
        "delay_s": delay,
        "delay_ms": delay * 1000.0,
        "samples_total": samples,
        "samples_used": int(np.count_nonzero(model["fit_sample_mask"])),
        "rmse_world_norm": rmse_norm(model["residual_world"]),
        "fit_rmse_world_norm": rmse_norm(model["fit_residual_world"]),
        "status": stats.get("return_status", ""),
        "kx1": float(params[0]),
        "kx2": float(params[1]),
        "ky1": float(params[2]),
        "ky2": float(params[3]),
        "kz1": float(params[4]),
        "kz2": float(params[5]),
        "kh": float(params[6]),
    }
    with (delay_dir / "delay_result.json").open("w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep trpy_cmd thrust delay for real-flight drag identification.")
    parser.add_argument("--summary-mat", required=True, help="real_flight_summary.mat produced by real_flight_bag_plots.")
    parser.add_argument("--output-dir", required=True, help="Output directory for delay sweep results.")
    parser.add_argument("--delay-start", type=float, default=0.0, help="First delay in seconds.")
    parser.add_argument("--delay-stop", type=float, default=0.2, help="Last delay in seconds.")
    parser.add_argument("--delay-step", type=float, default=0.01, help="Delay step in seconds.")
    parser.add_argument("--sync-tolerance", type=float, default=0.01, help="Maximum source sample gap for interpolation.")
    parser.add_argument("--speed-threshold", type=float, default=1.0)
    parser.add_argument("--smooth-eps", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_mat = Path(args.summary_mat).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    n_steps = int(np.floor((args.delay_stop - args.delay_start) / args.delay_step + 0.5))
    delays = args.delay_start + args.delay_step * np.arange(n_steps + 1)
    rows = [
        run_delay(summary_mat, output_dir, float(delay), args.sync_tolerance, args.speed_threshold, args.smooth_eps)
        for delay in delays
    ]

    with (output_dir / "trpy_delay_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "trpy_delay_sweep.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    ax.plot([row["delay_ms"] for row in rows], [row["fit_rmse_world_norm"] for row in rows], marker="o", label="fit RMSE")
    ax.plot([row["delay_ms"] for row in rows], [row["rmse_world_norm"] for row in rows], marker="o", label="full RMSE")
    ax.set_xlabel("trpy thrust delay [ms]")
    ax.set_ylabel("RMSE norm [m/s^2]")
    ax.grid(True)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "trpy_delay_sweep.png", dpi=180)
    fig.savefig(output_dir / "trpy_delay_sweep.pdf")
    plt.close(fig)

    best = min(rows, key=lambda row: row["fit_rmse_world_norm"])
    print("Best fit delay:")
    print(json.dumps(best, indent=2))
    print(f"Saved delay sweep to {output_dir}")


if __name__ == "__main__":
    main()
