#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import differential_evolution, least_squares


DEFAULT_SUMMARY = (
    "/home/fer/payload_transportation_ws/src/data_bags/real_flight_plots/"
    "drag_model_data_correct_mass_01_onboard_force_estimation/real_flight_summary.mat"
)
DEFAULT_KF = 2.063751543951938e-06


def load_summary(summary_mat: Path, kf: float) -> dict:
    data = loadmat(summary_mat)
    motor_time = np.asarray(data["motor_time"], dtype=float).reshape(-1)
    motor_omega = np.asarray(data["motor_omega"], dtype=float)
    if motor_omega.shape[0] == 4:
        motor_omega = motor_omega.T

    onboard_time = np.asarray(data["onboard_time"], dtype=float).reshape(-1)
    onboard_force = np.asarray(data["onboard_force_z_body"], dtype=float).reshape(-1)
    motor_force = kf * np.sum(motor_omega * motor_omega, axis=1)

    return {
        "motor_time": motor_time,
        "motor_omega": motor_omega,
        "motor_force": motor_force,
        "onboard_time": onboard_time,
        "onboard_force": onboard_force,
    }


def build_samples(data: dict, start_time: float, end_time: float | None, stride: int) -> dict:
    time = data["motor_time"]
    mask = time >= start_time
    if end_time is not None:
        mask &= time <= end_time
    idx = np.flatnonzero(mask)[:: max(stride, 1)]
    if idx.size < 3:
        raise ValueError("Not enough samples remain after time window and stride.")

    return {
        "time": time[idx],
        "motor_force": data["motor_force"][idx],
        "onboard_time": data["onboard_time"],
        "onboard_force": data["onboard_force"],
    }


def delayed_input(samples: dict, delay: float) -> np.ndarray:
    query_time = samples["time"] - delay
    return np.interp(
        query_time,
        samples["onboard_time"],
        samples["onboard_force"],
        left=samples["onboard_force"][0],
        right=samples["onboard_force"][-1],
    )


def simulate_first_order(samples: dict, alpha: float, tau: float, delay: float) -> tuple[np.ndarray, np.ndarray]:
    tau = max(float(tau), 1.0e-6)
    time = samples["time"]
    force_motor = samples["motor_force"]
    force_input = delayed_input(samples, delay)
    force_hat = np.zeros_like(force_motor)
    force_hat[0] = force_motor[0]

    for k in range(time.size - 1):
        dt = max(time[k + 1] - time[k], 0.0)
        a = np.exp(-dt / tau)
        force_hat[k + 1] = a * force_hat[k] + (1.0 - a) * alpha * force_input[k]
    return force_hat, force_input


def model_residual(params: np.ndarray, samples: dict, fit_start_time: float) -> np.ndarray:
    alpha, tau, delay = params
    force_hat, _ = simulate_first_order(samples, alpha, tau, delay)
    mask = samples["time"] >= fit_start_time
    return force_hat[mask] - samples["motor_force"][mask]


def fit_model(samples: dict, delay_bounds: tuple[float, float], tau_bounds: tuple[float, float], alpha_bounds: tuple[float, float]) -> dict:
    fit_start_time = samples["time"][0] + 0.5

    def scalar_cost(params: np.ndarray) -> float:
        r = model_residual(params, samples, fit_start_time)
        return float(np.mean(r * r))

    bounds = [alpha_bounds, tau_bounds, delay_bounds]
    global_result = differential_evolution(
        scalar_cost,
        bounds=bounds,
        tol=1.0e-9,
        polish=False,
        seed=7,
        updating="immediate",
        workers=1,
    )
    local_result = least_squares(
        lambda p: model_residual(p, samples, fit_start_time),
        x0=global_result.x,
        bounds=(
            np.array([alpha_bounds[0], tau_bounds[0], delay_bounds[0]], dtype=float),
            np.array([alpha_bounds[1], tau_bounds[1], delay_bounds[1]], dtype=float),
        ),
        max_nfev=200,
        xtol=1.0e-12,
        ftol=1.0e-12,
        gtol=1.0e-12,
    )

    alpha, tau, delay = local_result.x
    force_hat, force_input = simulate_first_order(samples, alpha, tau, delay)
    residual = force_hat - samples["motor_force"]
    fit_mask = samples["time"] >= fit_start_time

    return {
        "alpha": float(alpha),
        "tau": float(tau),
        "delay": float(delay),
        "fit_start_time": float(fit_start_time),
        "force_hat": force_hat,
        "force_input_delayed": force_input,
        "residual": residual,
        "fit_mask": fit_mask,
        "rmse_all": float(np.sqrt(np.mean(residual * residual))),
        "rmse_fit": float(np.sqrt(np.mean(residual[fit_mask] * residual[fit_mask]))),
        "max_abs_error_fit": float(np.max(np.abs(residual[fit_mask]))),
        "least_squares_cost": float(local_result.cost),
        "least_squares_status": int(local_result.status),
        "least_squares_message": str(local_result.message),
    }


def fit_baselines(samples: dict, selected_delay: float) -> dict:
    force_cmd = delayed_input(samples, selected_delay)
    force_cmd_no_delay = delayed_input(samples, 0.0)
    force_motor = samples["motor_force"]
    alpha = float((force_cmd @ force_motor) / (force_cmd @ force_cmd))
    pred = alpha * force_cmd
    residual = pred - force_motor
    no_delay_alpha = float((force_cmd_no_delay @ force_motor) / (force_cmd_no_delay @ force_cmd_no_delay))
    return {
        "delay_only_alpha": alpha,
        "delay_only_rmse": float(np.sqrt(np.mean(residual * residual))),
        "no_delay_alpha": no_delay_alpha,
        "no_delay_rmse": float(np.sqrt(np.mean((no_delay_alpha * force_cmd_no_delay - force_motor) ** 2))),
    }


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=180)
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def plot_results(output_dir: Path, samples: dict, result: dict) -> None:
    time = samples["time"]
    motor_force = samples["motor_force"]
    force_hat = result["force_hat"]
    force_input = result["force_input_delayed"]
    force_input_no_delay = delayed_input(samples, 0.0)
    residual = result["residual"]
    fit_mask = result["fit_mask"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(time, motor_force, label="motor force kf sum omega^2")
    axes[0].plot(time, force_input, "--", label="delayed onboard force")
    axes[0].plot(time, force_hat, ":", linewidth=2.0, label="delay + first-order lag")
    axes[0].set_ylabel("force [N]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    axes[1].plot(time, residual, label="model - motor")
    axes[1].scatter(time[fit_mask], residual[fit_mask], s=2, alpha=0.2, label="fit residual")
    axes[1].set_ylabel("error [N]")
    axes[1].legend(loc="best")
    axes[1].grid(True)

    axes[2].plot(time, force_input_no_delay, alpha=0.8, label="onboard force raw")
    axes[2].plot(time, force_input, "--", label="onboard force delayed")
    axes[2].set_ylabel("force [N]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(loc="best")
    axes[2].grid(True)
    save_figure(fig, output_dir, "onboard_to_motor_force_dynamics")

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    ax.scatter(motor_force, force_hat, s=2, alpha=0.2)
    lo = float(min(np.min(motor_force), np.min(force_hat)))
    hi = float(max(np.max(motor_force), np.max(force_hat)))
    ax.plot([lo, hi], [lo, hi], "k--", label="perfect match")
    ax.set_xlabel("motor force [N]")
    ax.set_ylabel("modeled force [N]")
    ax.legend(loc="best")
    ax.grid(True)
    save_figure(fig, output_dir, "onboard_to_motor_force_scatter")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit delay plus first-order lag from onboard force to motor-derived force.")
    parser.add_argument("--summary-mat", default=DEFAULT_SUMMARY, help="real_flight_summary.mat generated from the bag.")
    parser.add_argument("--output-dir", default=None, help="Directory for plots and results.")
    parser.add_argument("--kf", type=float, default=DEFAULT_KF, help="Motor thrust coefficient in N/(rad/s)^2.")
    parser.add_argument("--start-time", type=float, default=30.0, help="First relative time used for fitting.")
    parser.add_argument("--end-time", type=float, default=None, help="Optional final relative time used for fitting.")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth motor sample.")
    parser.add_argument("--delay-min", type=float, default=0.0, help="Minimum delay in seconds.")
    parser.add_argument("--delay-max", type=float, default=0.25, help="Maximum delay in seconds.")
    parser.add_argument("--tau-min", type=float, default=0.001, help="Minimum lag time constant in seconds.")
    parser.add_argument("--tau-max", type=float, default=0.3, help="Maximum lag time constant in seconds.")
    parser.add_argument("--alpha-min", type=float, default=0.5, help="Minimum force scale.")
    parser.add_argument("--alpha-max", type=float, default=1.5, help="Maximum force scale.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_mat = Path(args.summary_mat).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else summary_mat.parent / "onboard_to_motor_force_dynamics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_summary(summary_mat, args.kf)
    samples = build_samples(data, args.start_time, args.end_time, args.stride)
    result = fit_model(
        samples,
        delay_bounds=(args.delay_min, args.delay_max),
        tau_bounds=(args.tau_min, args.tau_max),
        alpha_bounds=(args.alpha_min, args.alpha_max),
    )
    baselines = fit_baselines(samples, result["delay"])

    result_json = {
        "alpha": result["alpha"],
        "tau": result["tau"],
        "delay": result["delay"],
        "kf": float(args.kf),
        "start_time": float(args.start_time),
        "end_time": None if args.end_time is None else float(args.end_time),
        "stride": int(args.stride),
        "samples_total": int(samples["time"].size),
        "fit_start_time": result["fit_start_time"],
        "rmse_all": result["rmse_all"],
        "rmse_fit": result["rmse_fit"],
        "max_abs_error_fit": result["max_abs_error_fit"],
        "least_squares_status": result["least_squares_status"],
        "least_squares_message": result["least_squares_message"],
        **baselines,
    }
    with (output_dir / "onboard_to_motor_force_dynamics.json").open("w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2)

    savemat(
        output_dir / "onboard_to_motor_force_dynamics.mat",
        {
            "time": samples["time"],
            "motor_force": samples["motor_force"].reshape(1, -1),
            "onboard_force": samples["onboard_force"].reshape(1, -1),
            "force_input_delayed": result["force_input_delayed"].reshape(1, -1),
            "force_hat": result["force_hat"].reshape(1, -1),
            "residual": result["residual"].reshape(1, -1),
            "fit_mask": result["fit_mask"].astype(np.uint8).reshape(1, -1),
            "alpha": np.array([[result["alpha"]]], dtype=float),
            "tau": np.array([[result["tau"]]], dtype=float),
            "delay": np.array([[result["delay"]]], dtype=float),
            "kf": np.array([[args.kf]], dtype=float),
        },
    )
    plot_results(output_dir, samples, result)

    print(f"Read {summary_mat}")
    print("Estimated onboard-to-motor force dynamics:")
    print(f"  alpha = {result['alpha']:.8g}")
    print(f"  tau   = {result['tau']:.8g} s")
    print(f"  delay = {result['delay']:.8g} s")
    print(f"RMSE all: {result['rmse_all']:.6g} N")
    print(f"RMSE fit: {result['rmse_fit']:.6g} N")
    print(f"Delay-only RMSE: {baselines['delay_only_rmse']:.6g} N")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
