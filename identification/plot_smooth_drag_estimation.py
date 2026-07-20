#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=180)
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_result_dir = script_dir / "smooth_eps_0p05_threshold_1ms"
    parser = argparse.ArgumentParser(description="Plot smooth drag identification result.")
    parser.add_argument(
        "--result-dir",
        default=str(default_result_dir),
        help="Folder containing drag_identification_results.mat/json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir).expanduser().resolve()
    mat = loadmat(result_dir / "drag_identification_results.mat")
    meta = json.loads((result_dir / "drag_identification_results.json").read_text())

    t = np.asarray(mat["time"], dtype=float).squeeze()
    measured = np.asarray(mat["measured_drag_world"], dtype=float)
    predicted = np.asarray(mat["predicted_drag_world"], dtype=float)
    residual = np.asarray(mat["residual_world"], dtype=float)
    v_body = np.asarray(mat["v_body"], dtype=float)
    drag_body = np.asarray(mat["predicted_drag_body"], dtype=float)
    fit_mask = np.asarray(mat["fit_sample_mask"], dtype=bool).squeeze()
    speed = np.asarray(mat["horizontal_speed_body"], dtype=float).squeeze()

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    labels = ("x", "y", "z")

    for i, label in enumerate(labels):
        axes[0].plot(t, measured[i, :], label=f"measured {label}")
        axes[0].plot(t, predicted[i, :], "--", label=f"model {label}")
    axes[0].set_ylabel("world drag accel [m/s^2]")
    axes[0].legend(loc="upper right", ncol=3)
    axes[0].grid(True)

    for i, label in enumerate(labels):
        axes[1].plot(t, residual[i, :], label=f"residual {label}")
    axes[1].set_ylabel("residual [m/s^2]")
    axes[1].legend(loc="upper right", ncol=3)
    axes[1].grid(True)

    for i, label in enumerate(labels):
        axes[2].plot(t, drag_body[i, :], label=f"drag body {label}")
    axes[2].set_ylabel("body drag accel [m/s^2]")
    axes[2].legend(loc="upper right", ncol=3)
    axes[2].grid(True)

    axes[3].plot(t, speed, label="horizontal body speed")
    axes[3].scatter(t[fit_mask], speed[fit_mask], s=2, alpha=0.35, label="fit samples")
    axes[3].set_ylabel("speed [m/s]")
    axes[3].set_xlabel("time [s]")
    axes[3].legend(loc="upper right")
    axes[3].grid(True)

    title = (
        "Smooth drag identification "
        f"eps={meta.get('smooth_eps', 0.0)}, threshold={meta.get('speed_threshold_mps', 0.0)} m/s\n"
        f"kx1={meta['kx1']:.4f}, kx2={meta['kx2']:.4f}, "
        f"ky1={meta['ky1']:.4f}, ky2={meta['ky2']:.4f}, "
        f"kz1={meta['kz1']:.4f}, kz2={meta['kz2']:.4f}, kh={meta['kh']:.4f}"
    )
    fig.suptitle(title)
    save_figure(fig, result_dir, "smooth_drag_estimation_summary")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t, v_body[i, :], label=f"v body {label}")
        axes[i].plot(t, drag_body[i, :], label=f"drag body {label}")
        axes[i].set_ylabel(label)
        axes[i].legend(loc="upper right")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, result_dir, "smooth_drag_body_velocity_vs_drag")

    print(f"Saved smooth drag plots to {result_dir}")


if __name__ == "__main__":
    main()
