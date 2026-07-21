#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat


DEFAULT_SUMMARY = (
    "/home/fer/payload_transportation_ws/src/data_bags/real_flight_plots/"
    "drag_model_data_correct_mass_01_onboard_force_estimation/real_flight_summary.mat"
)


def load_summary(summary_mat: Path) -> dict:
    data = loadmat(summary_mat)
    motor_time = np.asarray(data["motor_time"], dtype=float).reshape(-1)
    motor_omega = np.asarray(data["motor_omega"], dtype=float)
    if motor_omega.shape[0] == 4:
        motor_omega = motor_omega.T

    force_time = np.asarray(data["onboard_time"], dtype=float).reshape(-1)
    if "onboard_force_z_body" in data:
        force_z = np.asarray(data["onboard_force_z_body"], dtype=float).reshape(-1)
    else:
        mass = float(np.asarray(data.get("mass", [[0.85]]), dtype=float).reshape(-1)[0])
        force_z = -mass * np.asarray(data["onboard_thrust_desired"], dtype=float).reshape(-1)

    return {
        "motor_time": motor_time,
        "motor_omega": motor_omega,
        "force_time": force_time,
        "force_z": force_z,
    }


def synchronized_samples(
    data: dict,
    command_delay: float,
    start_time: float,
    end_time: float | None,
    min_force: float,
    min_omega: float,
) -> dict:
    motor_time = data["motor_time"]
    motor_omega = data["motor_omega"]
    force_time = data["force_time"]
    force_z = data["force_z"]

    force_query_time = motor_time - command_delay
    valid = (
        (motor_time >= start_time)
        & (force_query_time >= force_time[0])
        & (force_query_time <= force_time[-1])
    )
    if end_time is not None:
        valid &= motor_time <= end_time

    omega = motor_omega[valid, :]
    t = motor_time[valid]
    force = np.interp(force_query_time[valid], force_time, force_z)
    omega_square_sum = np.sum(omega * omega, axis=1)

    fit_mask = (
        (force >= min_force)
        & np.all(omega >= min_omega, axis=1)
        & np.isfinite(force)
        & np.isfinite(omega_square_sum)
        & (omega_square_sum > 0.0)
    )
    return {
        "time": t,
        "omega": omega,
        "force": force,
        "omega_square_sum": omega_square_sum,
        "fit_mask": fit_mask,
    }


def fit_scalar_mapping(samples: dict) -> dict:
    s = samples["omega_square_sum"][samples["fit_mask"]]
    f = samples["force"][samples["fit_mask"]]
    if s.size == 0:
        raise ValueError("No samples available for motor-force mapping fit.")

    k_no_intercept = float((s @ f) / (s @ s))
    pred_no_intercept = k_no_intercept * s
    rmse_no_intercept = float(np.sqrt(np.mean((pred_no_intercept - f) ** 2)))

    design = np.column_stack((s, np.ones_like(s)))
    k_intercept, intercept = np.linalg.lstsq(design, f, rcond=None)[0]
    pred_intercept = k_intercept * s + intercept
    rmse_intercept = float(np.sqrt(np.mean((pred_intercept - f) ** 2)))

    ratio = f / s
    return {
        "kf_no_intercept": k_no_intercept,
        "rmse_no_intercept": rmse_no_intercept,
        "kf_with_intercept": float(k_intercept),
        "intercept": float(intercept),
        "rmse_with_intercept": rmse_intercept,
        "kf_ratio_median": float(np.median(ratio)),
        "kf_ratio_mean": float(np.mean(ratio)),
        "kf_ratio_std": float(np.std(ratio)),
        "samples_used": int(s.size),
    }


def sweep_delay(
    data: dict,
    delays: np.ndarray,
    start_time: float,
    end_time: float | None,
    min_force: float,
    min_omega: float,
) -> list[dict]:
    results = []
    for delay in delays:
        samples = synchronized_samples(data, delay, start_time, end_time, min_force, min_omega)
        fit = fit_scalar_mapping(samples)
        fit["command_delay"] = float(delay)
        results.append(fit)
    return results


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=180)
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def plot_results(output_dir: Path, samples: dict, fit: dict, sweep: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    t = samples["time"]
    omega = samples["omega"]
    force = samples["force"]
    s = samples["omega_square_sum"]
    fit_mask = samples["fit_mask"]
    predicted = fit["kf_no_intercept"] * s
    predicted_intercept = fit["kf_with_intercept"] * s + fit["intercept"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for i in range(omega.shape[1]):
        axes[0].plot(t, omega[:, i], label=f"motor {i}")
    axes[0].set_ylabel("omega [rad/s]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    axes[1].plot(t, force, label="onboard force")
    axes[1].plot(t, predicted, "--", label="kf sum omega^2")
    axes[1].plot(t, predicted_intercept, ":", label="kf sum omega^2 + b")
    axes[1].scatter(t[fit_mask], force[fit_mask], s=2, alpha=0.25, label="fit samples")
    axes[1].set_ylabel("force [N]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(loc="best")
    axes[1].grid(True)
    save_figure(fig, output_dir, "motor_omega_and_force_fit")

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    ax.scatter(s, force, s=2, alpha=0.12, label="all synchronized samples")
    ax.scatter(s[fit_mask], force[fit_mask], s=2, alpha=0.35, label="fit samples")
    xline = np.linspace(float(np.min(s[fit_mask])), float(np.max(s[fit_mask])), 200)
    ax.plot(xline, fit["kf_no_intercept"] * xline, "k--", label="no-intercept fit")
    ax.plot(xline, fit["kf_with_intercept"] * xline + fit["intercept"], "r:", label="intercept fit")
    ax.set_xlabel("sum omega_i^2 [(rad/s)^2]")
    ax.set_ylabel("onboard force [N]")
    ax.legend(loc="best")
    ax.grid(True)
    save_figure(fig, output_dir, "force_vs_sum_omega_squared")

    ratio = force[fit_mask] / s[fit_mask]
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.plot(t[fit_mask], ratio, ".", markersize=2, alpha=0.35, label="F / sum omega^2")
    ax.axhline(fit["kf_no_intercept"], color="k", linestyle="--", label="least-squares kf")
    ax.axhline(fit["kf_ratio_median"], color="r", linestyle=":", label="median ratio")
    ax.set_ylabel("kf [N/(rad/s)^2]")
    ax.set_xlabel("time [s]")
    ax.legend(loc="best")
    ax.grid(True)
    save_figure(fig, output_dir, "instantaneous_kf_ratio")

    delays = np.array([item["command_delay"] for item in sweep])
    rmse = np.array([item["rmse_no_intercept"] for item in sweep])
    kf = np.array([item["kf_no_intercept"] for item in sweep])
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(delays, rmse, "o-")
    axes[0].set_ylabel("RMSE [N]")
    axes[0].grid(True)
    axes[1].plot(delays, kf, "o-")
    axes[1].set_ylabel("kf [N/(rad/s)^2]")
    axes[1].set_xlabel("command delay [s]")
    axes[1].grid(True)
    save_figure(fig, output_dir, "delay_sweep_motor_force_mapping")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate Fz = kf * sum(omega_i^2) from Betaflight motors and onboard force.")
    parser.add_argument("--summary-mat", default=DEFAULT_SUMMARY, help="real_flight_summary.mat generated from the bag.")
    parser.add_argument("--output-dir", default=None, help="Directory for plots and results.")
    parser.add_argument("--start-time", type=float, default=30.0, help="First relative time used for fitting.")
    parser.add_argument("--end-time", type=float, default=None, help="Optional final relative time used for fitting.")
    parser.add_argument("--min-force", type=float, default=1.0, help="Minimum force used in the fit.")
    parser.add_argument("--min-omega", type=float, default=1.0, help="Minimum motor omega used in the fit.")
    parser.add_argument("--command-delay", type=float, default=None, help="Fixed command delay. If omitted, the best sweep delay is used.")
    parser.add_argument("--delay-min", type=float, default=0.0, help="Minimum delay for sweep.")
    parser.add_argument("--delay-max", type=float, default=0.2, help="Maximum delay for sweep.")
    parser.add_argument("--delay-step", type=float, default=0.005, help="Delay sweep step.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_mat = Path(args.summary_mat).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else summary_mat.parent / "motor_thrust_mapping_onboard_force"
    )

    data = load_summary(summary_mat)
    delays = np.arange(args.delay_min, args.delay_max + 0.5 * args.delay_step, args.delay_step)
    sweep = sweep_delay(data, delays, args.start_time, args.end_time, args.min_force, args.min_omega)
    best = min(sweep, key=lambda item: item["rmse_no_intercept"])
    command_delay = best["command_delay"] if args.command_delay is None else args.command_delay
    samples = synchronized_samples(data, command_delay, args.start_time, args.end_time, args.min_force, args.min_omega)
    fit = fit_scalar_mapping(samples)
    fit["command_delay"] = float(command_delay)
    fit["start_time"] = float(args.start_time)
    fit["end_time"] = None if args.end_time is None else float(args.end_time)
    fit["min_force"] = float(args.min_force)
    fit["min_omega"] = float(args.min_omega)
    fit["samples_total"] = int(samples["time"].size)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "motor_thrust_mapping_results.json").open("w", encoding="utf-8") as f:
        json.dump({"selected_fit": fit, "delay_sweep": sweep}, f, indent=2)

    savemat(
        output_dir / "motor_thrust_mapping_results.mat",
        {
            "time": samples["time"],
            "motor_omega": samples["omega"].T,
            "onboard_force_z_body": samples["force"].reshape(1, -1),
            "omega_square_sum": samples["omega_square_sum"].reshape(1, -1),
            "fit_mask": samples["fit_mask"].astype(np.uint8).reshape(1, -1),
            "kf_no_intercept": np.array([[fit["kf_no_intercept"]]], dtype=float),
            "kf_with_intercept": np.array([[fit["kf_with_intercept"]]], dtype=float),
            "intercept": np.array([[fit["intercept"]]], dtype=float),
            "command_delay": np.array([[fit["command_delay"]]], dtype=float),
        },
    )
    plot_results(output_dir, samples, fit, sweep)

    print(f"Read {summary_mat}")
    print(f"Selected command delay: {fit['command_delay']:.3f} s")
    print(f"kf no intercept: {fit['kf_no_intercept']:.12g} N/(rad/s)^2")
    print(f"RMSE no intercept: {fit['rmse_no_intercept']:.6g} N")
    print(f"kf with intercept: {fit['kf_with_intercept']:.12g} N/(rad/s)^2")
    print(f"intercept: {fit['intercept']:.6g} N")
    print(f"RMSE with intercept: {fit['rmse_with_intercept']:.6g} N")
    print(f"median ratio: {fit['kf_ratio_median']:.12g} N/(rad/s)^2")
    print(f"Used {fit['samples_used']} / {fit['samples_total']} samples")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
