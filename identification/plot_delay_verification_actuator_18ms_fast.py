#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


DEFAULT_MAT = "delay_verification_actuator_18ms_fast_simulation.mat"


def row(data: dict, key: str, index: int) -> np.ndarray:
    return np.asarray(data[key], dtype=float)[index, :].squeeze()


def time_vector(data: dict) -> np.ndarray:
    t = np.asarray(data["timestamps"], dtype=float).squeeze()
    return t - t[0]


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    png_path = output_dir / f"{name}.png"
    pdf_path = output_dir / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    plt.close(fig)


def plot_position_velocity_quaternion(data: dict, t: np.ndarray, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    labels = ("x", "y", "z")
    for i, label in enumerate(labels):
        axes[0].plot(t, row(data, "x", i), label=label)
    axes[0].set_ylabel("position [m]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    for i, label in enumerate(labels):
        axes[1].plot(t, row(data, "x", i + 3), label=f"v{label}")
    axes[1].set_ylabel("velocity [m/s]")
    axes[1].legend(loc="best")
    axes[1].grid(True)

    quat_labels = ("qw", "qx", "qy", "qz")
    for i, label in enumerate(quat_labels):
        axes[2].plot(t, row(data, "x", i + 6), label=label)
    axes[2].set_ylabel("quaternion")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(loc="best")
    axes[2].grid(True)

    save_figure(fig, output_dir, "pose_velocity_quaternion")


def plot_imu(data: dict, t: np.ndarray, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    labels = ("x", "y", "z")
    for i, label in enumerate(labels):
        axes[0].plot(t, row(data, "imu_angular_velocity", i), label=f"omega_{label}")
    axes[0].set_ylabel("angular velocity [rad/s]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    for i, label in enumerate(labels):
        axes[1].plot(t, row(data, "imu_linear_acc", i), label=f"a_{label}")
    axes[1].set_ylabel("linear acceleration [m/s^2]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(loc="best")
    axes[1].grid(True)

    save_figure(fig, output_dir, "imu_angular_velocity_linear_acceleration")


def plot_control_actions(data: dict, t: np.ndarray, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axes[0].plot(t, row(data, "F", 0), label="trpy thrust command")
    axes[0].plot(t, row(data, "act_force_z", 0), label="actuated force z", alpha=0.85)
    axes[0].set_ylabel("force z [N]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    labels = ("x", "y", "z")
    for i, label in enumerate(labels):
        axes[1].plot(t, row(data, "wd", i), label=f"desired omega_{label}")
    axes[1].set_ylabel("TRPY angular velocity [rad/s]")
    axes[1].legend(loc="best")
    axes[1].grid(True)

    for i, label in enumerate(labels):
        axes[2].plot(t, row(data, "act_torque", i), label=f"actuated torque_{label}")
    axes[2].set_ylabel("actuated torque [N*m]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(loc="best")
    axes[2].grid(True)

    save_figure(fig, output_dir, "control_actions")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_mat_path = Path.cwd() / DEFAULT_MAT

    parser = argparse.ArgumentParser(
        description="Plot simulation bag data saved from data_bags main_simulation."
    )
    parser.add_argument(
        "--mat-file",
        default=str(default_mat_path),
        help="Input .mat file (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(script_dir),
        help="Folder where plots are saved (default: this script folder).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mat_file = Path(args.mat_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = loadmat(mat_file)
    t = time_vector(data)

    plot_position_velocity_quaternion(data, t, output_dir)
    plot_imu(data, t, output_dir)
    plot_control_actions(data, t, output_dir)

    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
