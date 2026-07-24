#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import casadi as ca
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat


DEFAULT_MAT = "delay_verification_actuator_18ms_fast_simulation.mat"
GRAVITY = 9.81
MASS = 1.24


def model_param_names(model_type: str) -> tuple[str, ...]:
    if model_type == "diagonal":
        return ("d1", "d2", "d3")
    if model_type == "cubic_xy":
        return ("dx1", "dx3", "dy1", "dy3", "dz")
    if model_type in ("linearkh", "linear_kh"):
        return ("kdx", "kdy", "kdz", "kh")
    return ("kx1", "kx2", "ky1", "ky2", "kz1", "kz2", "kh")


def find_default_mat(script_dir: Path) -> Path:
    candidates = [
        Path.cwd() / DEFAULT_MAT,
        script_dir / DEFAULT_MAT,
        script_dir.parent / DEFAULT_MAT,
        script_dir.parent.parent / DEFAULT_MAT,
        script_dir.parent.parent.parent / DEFAULT_MAT,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def quat_to_rot_wxyz(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q
    n = np.linalg.norm(q)
    if n <= 0.0:
        return np.eye(3)
    qw, qx, qy, qz = q / n
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ]
    )


def load_signals(
    mat_file: Path,
    stride: int,
    max_samples: int | None,
    force_key: str = "act_force_z",
    start_time: float = 0.0,
    end_time: float | None = None,
) -> dict:
    data = loadmat(mat_file)

    x = np.asarray(data["x"], dtype=float)
    imu_linear_acc_body = np.asarray(data["imu_linear_acc"], dtype=float)
    if force_key not in data:
        available = ", ".join(sorted(key for key in data.keys() if not key.startswith("__")))
        raise KeyError(f"Force key `{force_key}` not found in {mat_file}. Available keys: {available}")
    force_z = np.asarray(data[force_key], dtype=float).squeeze()
    timestamps = np.asarray(data["timestamps"], dtype=float).squeeze()

    n = min(x.shape[1], imu_linear_acc_body.shape[1], force_z.shape[0], timestamps.shape[0])
    relative_time = timestamps[:n] - timestamps[0]
    time_mask = relative_time >= start_time
    if end_time is not None:
        time_mask &= relative_time <= end_time
    base_idx = np.flatnonzero(time_mask)
    if base_idx.size == 0:
        raise ValueError(f"No samples remain after applying time window [{start_time}, {end_time}] s.")

    idx = base_idx[:: max(stride, 1)]
    if max_samples is not None and idx.shape[0] > max_samples:
        pick = np.linspace(0, idx.shape[0] - 1, max_samples).round().astype(int)
        idx = idx[pick]

    t = relative_time[idx]
    v_world = x[3:6, idx]
    quat_wxyz = x[6:10, idx]
    imu_linear_acc_body = imu_linear_acc_body[:, idx]
    force_z = force_z[idx]

    rotations = np.stack([quat_to_rot_wxyz(quat_wxyz[:, i]) for i in range(idx.shape[0])], axis=0)

    return {
        "t": t,
        "v_world": v_world,
        "quat_wxyz": quat_wxyz,
        "imu_linear_acc_body": imu_linear_acc_body,
        "imu_linear_acc_body_raw": imu_linear_acc_body.copy(),
        "act_force_z": force_z,
        "force_key": force_key,
        "rotations": rotations,
        "start_time": start_time,
        "end_time": np.nan if end_time is None else end_time,
        "imu_bias_body": np.zeros(3),
    }


def estimate_imu_bias_body(
    signals: dict,
    mass: float,
    imu_is_specific_force: bool,
    gravity: float,
    horizontal_speed_threshold: float,
    vertical_speed_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    v_world = signals["v_world"]
    rotations = signals["rotations"]
    imu_linear_acc_body = signals["imu_linear_acc_body"]
    act_force_z = signals["act_force_z"]

    v_body = np.zeros_like(v_world)
    residual_body = imu_linear_acc_body.copy()
    for i, R in enumerate(rotations):
        v_body[:, i] = R.T @ v_world[:, i]
        if not imu_is_specific_force:
            residual_body[:, i] += R.T @ np.array([0.0, 0.0, gravity])
    residual_body[2, :] -= act_force_z / mass

    low_speed_mask = (
        (np.sqrt(v_body[0, :] ** 2 + v_body[1, :] ** 2) <= horizontal_speed_threshold)
        & (np.abs(v_body[2, :]) <= vertical_speed_threshold)
    )
    if not np.any(low_speed_mask):
        raise ValueError(
            "No samples available for IMU bias estimation. "
            f"Try increasing --bias-speed-threshold or --bias-vertical-speed-threshold."
        )

    return np.median(residual_body[:, low_speed_mask], axis=1), low_speed_mask


def apply_imu_bias(signals: dict, imu_bias_body: np.ndarray, bias_mask: np.ndarray | None = None) -> None:
    bias = np.asarray(imu_bias_body, dtype=float).reshape(3)
    signals["imu_linear_acc_body_raw"] = signals["imu_linear_acc_body"].copy()
    signals["imu_linear_acc_body"] = signals["imu_linear_acc_body"] - bias.reshape(3, 1)
    signals["imu_bias_body"] = bias
    if bias_mask is not None:
        signals["imu_bias_sample_mask"] = bias_mask


def build_regression(
    signals: dict,
    mass: float,
    imu_is_specific_force: bool,
    speed_threshold: float,
    smooth_eps: float,
    gravity: float,
    model_type: str = "full",
) -> tuple[np.ndarray, np.ndarray, dict]:
    v_world = signals["v_world"]
    imu_linear_acc_body = signals["imu_linear_acc_body"]
    act_force_z = signals["act_force_z"]
    rotations = signals["rotations"]

    n = v_world.shape[1]
    z_body_world = np.zeros((3, n))
    v_body = np.zeros((3, n))
    target_world = np.zeros((3, n))
    if model_type == "diagonal":
        design_all = np.zeros((3 * n, 3))
    elif model_type == "cubic_xy":
        design_all = np.zeros((3 * n, 5))
    elif model_type in ("linearkh", "linear_kh"):
        design_all = np.zeros((3 * n, 4))
    else:
        design_all = np.zeros((3 * n, 7))
    rhs_all = np.zeros(3 * n)

    gravity_world = np.array([0.0, 0.0, gravity])

    for i in range(n):
        R = rotations[i]
        z_body_world[:, i] = R[:, 2]
        v_body[:, i] = R.T @ v_world[:, i]

        imu_world = R @ imu_linear_acc_body[:, i]
        target_world[:, i] = imu_world if imu_is_specific_force else imu_world + gravity_world

        thrust_acc_world = (act_force_z[i] / mass) * z_body_world[:, i]
        rhs_i = target_world[:, i] - thrust_acc_world

        vx, vy, vz = v_body[:, i]
        if model_type == "diagonal":
            design_i = np.column_stack(
                (
                    R @ np.array([-vx, 0.0, 0.0]),
                    R @ np.array([0.0, -vy, 0.0]),
                    R @ np.array([0.0, 0.0, -vz]),
                )
            )
        elif model_type == "cubic_xy":
            design_i = np.column_stack(
                (
                    R @ np.array([-vx, 0.0, 0.0]),
                    R @ np.array([-vx * vx * vx, 0.0, 0.0]),
                    R @ np.array([0.0, -vy, 0.0]),
                    R @ np.array([0.0, -vy * vy * vy, 0.0]),
                    R @ np.array([0.0, 0.0, -vz]),
                )
            )
        elif model_type in ("linearkh", "linear_kh"):
            design_i = np.column_stack(
                (
                    R @ np.array([-vx, 0.0, 0.0]),
                    R @ np.array([0.0, -vy, 0.0]),
                    R @ np.array([0.0, 0.0, -vz]),
                    R @ np.array([0.0, 0.0, vx * vx + vy * vy]),
                )
            )
        else:
            sx = np.sqrt(vx * vx + smooth_eps * smooth_eps)
            sy = np.sqrt(vy * vy + smooth_eps * smooth_eps)
            sz = np.sqrt(vz * vz + smooth_eps * smooth_eps)
            design_i = np.column_stack(
                (
                    R @ np.array([-vx, 0.0, 0.0]),
                    R @ np.array([-vx * sx, 0.0, 0.0]),
                    R @ np.array([0.0, -vy, 0.0]),
                    R @ np.array([0.0, -vy * sy, 0.0]),
                    R @ np.array([0.0, 0.0, -vz]),
                    R @ np.array([0.0, 0.0, -vz * sz]),
                    R @ np.array([0.0, 0.0, vx * vx + vy * vy]),
                )
            )

        row_slice = slice(3 * i, 3 * i + 3)
        design_all[row_slice, :] = design_i
        rhs_all[row_slice] = rhs_i

    horizontal_speed_body = np.sqrt(v_body[0, :] ** 2 + v_body[1, :] ** 2)
    sample_mask = horizontal_speed_body >= speed_threshold
    if not np.any(sample_mask):
        raise ValueError(
            f"No samples satisfy body horizontal speed >= {speed_threshold} m/s."
        )

    row_mask = np.repeat(sample_mask, 3)
    design = design_all[row_mask, :]
    rhs = rhs_all[row_mask]

    extra = {
        "z_body_world": z_body_world,
        "v_body": v_body,
        "target_world": target_world,
        "horizontal_speed_body": horizontal_speed_body,
        "sample_mask": sample_mask,
        "design_all": design_all,
        "rhs_all": rhs_all,
    }
    return design, rhs, extra


def solve_drag_ipopt(design: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, dict]:
    p = ca.MX.sym("p", design.shape[1])
    A = ca.DM(design)
    b = ca.DM(rhs)
    residual = A @ p - b
    objective = ca.sumsqr(residual) / design.shape[0]

    nlp = {"x": p, "f": objective}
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
        x0=np.full(design.shape[1], 0.1, dtype=float),
        lbx=np.zeros(design.shape[1]),
        ubx=np.full(design.shape[1], 100.0, dtype=float),
    )
    params = np.array(solution["x"]).reshape(-1)
    stats = solver.stats()
    return params, stats


def compute_model(
    signals: dict,
    params: np.ndarray,
    mass: float,
    imu_is_specific_force: bool,
    speed_threshold: float,
    smooth_eps: float,
    gravity: float,
    model_type: str = "full",
) -> dict:
    design, rhs, extra = build_regression(
        signals,
        mass,
        imu_is_specific_force,
        speed_threshold,
        smooth_eps,
        gravity,
        model_type=model_type,
    )
    predicted_fit_world_flat = design @ params
    residual_fit_flat = predicted_fit_world_flat - rhs

    n = signals["t"].shape[0]
    predicted_all_world_flat = extra["design_all"] @ params
    residual_all_flat = predicted_all_world_flat - extra["rhs_all"]
    predicted_drag_world = predicted_all_world_flat.reshape(n, 3).T
    measured_drag_world = extra["rhs_all"].reshape(n, 3).T
    residual_world = residual_all_flat.reshape(n, 3).T
    fit_sample_mask = extra["sample_mask"]
    fit_residual_world = residual_fit_flat.reshape(np.count_nonzero(fit_sample_mask), 3).T

    vx, vy, vz = extra["v_body"]
    if model_type == "diagonal":
        d1, d2, d3 = params
        predicted_drag_body = np.vstack(
            (-d1 * vx, -d2 * vy, -d3 * vz),
        )
    elif model_type == "cubic_xy":
        dx1, dx3, dy1, dy3, dz = params
        predicted_drag_body = np.vstack(
            (
                -dx1 * vx - dx3 * vx * vx * vx,
                -dy1 * vy - dy3 * vy * vy * vy,
                -dz * vz,
            )
        )
    elif model_type in ("linearkh", "linear_kh"):
        kdx, kdy, kdz, kh = params
        predicted_drag_body = np.vstack(
            (
                -kdx * vx,
                -kdy * vy,
                -kdz * vz + kh * (vx * vx + vy * vy),
            )
        )
    else:
        sx = np.sqrt(vx * vx + smooth_eps * smooth_eps)
        sy = np.sqrt(vy * vy + smooth_eps * smooth_eps)
        sz = np.sqrt(vz * vz + smooth_eps * smooth_eps)
        kx1, kx2, ky1, ky2, kz1, kz2, kh = params
        predicted_drag_body = np.vstack(
            (
                -kx1 * vx - kx2 * vx * sx,
                -ky1 * vy - ky2 * vy * sy,
                -kz1 * vz - kz2 * vz * sz + kh * (vx * vx + vy * vy),
            )
        )

    return {
        "design": design,
        "rhs": rhs,
        "v_body": extra["v_body"],
        "target_world": extra["target_world"],
        "measured_drag_world": measured_drag_world,
        "predicted_drag_world": predicted_drag_world,
        "predicted_drag_body": predicted_drag_body,
        "residual_world": residual_world,
        "fit_residual_world": fit_residual_world,
        "fit_sample_mask": fit_sample_mask,
        "horizontal_speed_body": extra["horizontal_speed_body"],
    }


def save_results(
    output_dir: Path,
    params: np.ndarray,
    stats: dict,
    model: dict,
    signals: dict,
    mass: float,
    speed_threshold: float,
    smooth_eps: float,
    gravity: float,
    model_type: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    names = model_param_names(model_type)
    result = {name: float(value) for name, value in zip(names, params)}
    result["ipopt_return_status"] = stats.get("return_status", "")
    result["mass_kg"] = float(mass)
    result["samples_total"] = int(signals["t"].shape[0])
    result["samples_used"] = int(np.count_nonzero(model["fit_sample_mask"]))
    result["speed_threshold_mps"] = float(speed_threshold)
    result["smooth_eps"] = float(smooth_eps)
    result["gravity"] = float(gravity)
    result["force_key"] = str(signals.get("force_key", "act_force_z"))
    result["start_time_s"] = float(signals.get("start_time", 0.0))
    end_time = signals.get("end_time", np.nan)
    result["end_time_s"] = None if np.isnan(end_time) else float(end_time)
    imu_bias_body = np.asarray(signals.get("imu_bias_body", np.zeros(3)), dtype=float).reshape(3)
    result["imu_bias_body_x"] = float(imu_bias_body[0])
    result["imu_bias_body_y"] = float(imu_bias_body[1])
    result["imu_bias_body_z"] = float(imu_bias_body[2])
    residual = model["residual_world"]
    fit_residual = model["fit_residual_world"]
    result["rmse_world_x"] = float(np.sqrt(np.mean(residual[0, :] ** 2)))
    result["rmse_world_y"] = float(np.sqrt(np.mean(residual[1, :] ** 2)))
    result["rmse_world_z"] = float(np.sqrt(np.mean(residual[2, :] ** 2)))
    result["rmse_world_norm"] = float(np.sqrt(np.mean(np.sum(residual**2, axis=0))))
    result["fit_rmse_world_x"] = float(np.sqrt(np.mean(fit_residual[0, :] ** 2)))
    result["fit_rmse_world_y"] = float(np.sqrt(np.mean(fit_residual[1, :] ** 2)))
    result["fit_rmse_world_z"] = float(np.sqrt(np.mean(fit_residual[2, :] ** 2)))
    result["fit_rmse_world_norm"] = float(np.sqrt(np.mean(np.sum(fit_residual**2, axis=0))))

    with (output_dir / "drag_identification_results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    savemat(
        output_dir / "drag_identification_results.mat",
        {
            "params": params.reshape(-1, 1),
            "param_names": np.array(names, dtype=object),
            "time": signals["t"],
            "v_body": model["v_body"],
            "measured_drag_world": model["measured_drag_world"],
            "predicted_drag_world": model["predicted_drag_world"],
            "predicted_drag_body": model["predicted_drag_body"],
            "residual_world": model["residual_world"],
            "fit_sample_mask": model["fit_sample_mask"].astype(np.uint8).reshape(1, -1),
            "horizontal_speed_body": model["horizontal_speed_body"].reshape(1, -1),
            "force_key": np.array([signals.get("force_key", "act_force_z")], dtype=object),
            "mass_kg": np.array([[float(mass)]], dtype=float),
            "start_time": np.array([[signals.get("start_time", 0.0)]], dtype=float),
            "end_time": np.array([[signals.get("end_time", np.nan)]], dtype=float),
            "gravity": np.array([[gravity]], dtype=float),
            "imu_bias_body": imu_bias_body.reshape(3, 1),
            "imu_linear_acc_body_raw": signals.get("imu_linear_acc_body_raw", signals["imu_linear_acc_body"]),
            "imu_linear_acc_body_corrected": signals["imu_linear_acc_body"],
            "imu_bias_sample_mask": signals.get(
                "imu_bias_sample_mask",
                np.zeros(signals["t"].shape[0], dtype=np.uint8),
            ).astype(np.uint8).reshape(1, -1),
        },
    )


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=180)
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def plot_results(output_dir: Path, signals: dict, model: dict) -> None:
    t = signals["t"]
    labels = ("x", "y", "z")
    fit_mask = model["fit_sample_mask"]
    measured_drag_body = np.zeros_like(model["measured_drag_world"])
    for i, R in enumerate(signals["rotations"]):
        measured_drag_body[:, i] = R.T @ model["measured_drag_world"][:, i]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t, model["measured_drag_world"][i, :], label=f"measured drag world {label}")
        axes[i].plot(t, model["predicted_drag_world"][i, :], "--", label=f"model drag world {label}")
        axes[i].scatter(
            t[fit_mask],
            model["measured_drag_world"][i, fit_mask],
            s=2,
            alpha=0.25,
            label="fit samples",
        )
        axes[i].set_ylabel("accel [m/s^2]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, output_dir, "drag_world_measured_vs_model")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t, model["residual_world"][i, :], label=f"residual {label}")
        axes[i].set_ylabel("accel [m/s^2]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, output_dir, "drag_model_residuals")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t, model["v_body"][i, :], label=f"v_body {label}")
        axes[i].set_ylabel("velocity [m/s]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, output_dir, "body_frame_velocity")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=False)
    for i, label in enumerate(labels):
        axes[i].scatter(
            model["v_body"][i, :],
            measured_drag_body[i, :],
            s=2,
            alpha=0.12,
            label=f"measured drag body {label}",
        )
        axes[i].scatter(
            model["v_body"][i, fit_mask],
            model["predicted_drag_body"][i, fit_mask],
            s=3,
            alpha=0.45,
            label=f"model drag body {label}",
        )
        axes[i].set_xlabel(f"v_body {label} [m/s]")
        axes[i].set_ylabel(f"drag body {label} [m/s^2]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    save_figure(fig, output_dir, "drag_body_velocity_vs_drag")

    fig, ax = plt.subplots(1, 1, figsize=(11, 4))
    ax.plot(t, model["horizontal_speed_body"], label="body horizontal speed")
    ax.scatter(t[fit_mask], model["horizontal_speed_body"][fit_mask], s=2, alpha=0.35, label="fit samples")
    ax.set_ylabel("speed [m/s]")
    ax.set_xlabel("time [s]")
    ax.legend(loc="best")
    ax.grid(True)
    save_figure(fig, output_dir, "fit_sample_speed_window")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Identify the mass-normalized quadrotor drag model with CasADi/IPOPT."
    )
    parser.add_argument(
        "--mat-file",
        default=str(find_default_mat(script_dir)),
        help="Input simulation .mat file (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(script_dir),
        help="Folder where results and plots are saved (default: this script folder).",
    )
    parser.add_argument(
        "--mass",
        type=float,
        default=MASS,
        help="Quadrotor mass in kg (default: %(default)s).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Use every Nth sample for identification (default: %(default)s).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional maximum number of samples selected uniformly after stride.",
    )
    parser.add_argument(
        "--imu-is-kinematic-acceleration",
        action="store_true",
        help="Use R*a_imu + g*zW as target. Default assumes IMU stores R^T(a + g*zW).",
    )
    parser.add_argument(
        "--speed-threshold",
        type=float,
        default=1.0,
        help="Fit only samples with sqrt(vx_body^2 + vy_body^2) above this value (default: %(default)s).",
    )
    parser.add_argument(
        "--smooth-eps",
        type=float,
        default=0.0,
        help="Smooth |v| as sqrt(v^2 + eps^2). eps=0 reproduces |v| (default: %(default)s).",
    )
    parser.add_argument(
        "--model",
        choices=["full", "diagonal", "cubic_xy", "linearkh", "linear_kh"],
        default="full",
        help="Drag basis: full nonlinear, diagonal linear (R*diag(d)*R^T*v), "
             "cubic_xy model: [-dx1*vx-dx3*vx^3, -dy1*vy-dy3*vy^3, -dz*vz], "
             "or linear+kh model: [-kdx*vx, -kdy*vy, -kdz*vz + kh*(vx^2+vy^2)].",
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=GRAVITY,
        help="Gravity magnitude in m/s^2 used during identification (default: %(default)s).",
    )
    parser.add_argument(
        "--force-key",
        default="act_force_z",
        help="MAT key for body z force, for example act_force_z or applied_force_z (default: %(default)s).",
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=0.0,
        help="Discard samples before this relative time in seconds before fitting and validation plots.",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="Optional final relative time in seconds for fitting and validation plots.",
    )
    parser.add_argument(
        "--estimate-imu-bias",
        action="store_true",
        help="Estimate and subtract constant body-frame IMU acceleration bias from low-speed samples.",
    )
    parser.add_argument(
        "--imu-bias",
        type=float,
        nargs=3,
        default=None,
        metavar=("BX", "BY", "BZ"),
        help="Fixed body-frame IMU acceleration bias to subtract before fitting.",
    )
    parser.add_argument(
        "--bias-speed-threshold",
        type=float,
        default=0.5,
        help="Maximum body horizontal speed used for automatic IMU bias estimation.",
    )
    parser.add_argument(
        "--bias-vertical-speed-threshold",
        type=float,
        default=0.5,
        help="Maximum absolute body vertical speed used for automatic IMU bias estimation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mat_file = Path(args.mat_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    signals = load_signals(mat_file, args.stride, args.max_samples, args.force_key, args.start_time, args.end_time)
    imu_is_specific_force = not args.imu_is_kinematic_acceleration
    if args.estimate_imu_bias and args.imu_bias is not None:
        raise ValueError("Use either --estimate-imu-bias or --imu-bias, not both.")
    if args.estimate_imu_bias:
        imu_bias_body, bias_mask = estimate_imu_bias_body(
            signals,
            args.mass,
            imu_is_specific_force,
            args.gravity,
            args.bias_speed_threshold,
            args.bias_vertical_speed_threshold,
        )
        apply_imu_bias(signals, imu_bias_body, bias_mask)
    elif args.imu_bias is not None:
        apply_imu_bias(signals, np.asarray(args.imu_bias, dtype=float))
    design, rhs, _ = build_regression(
        signals,
        args.mass,
        imu_is_specific_force,
        args.speed_threshold,
        args.smooth_eps,
        args.gravity,
        model_type=args.model,
    )
    params, stats = solve_drag_ipopt(design, rhs)
    model = compute_model(
        signals,
        params,
        args.mass,
        imu_is_specific_force,
        args.speed_threshold,
        args.smooth_eps,
        args.gravity,
        model_type=args.model,
    )

    save_results(
        output_dir,
        params,
        stats,
        model,
        signals,
        args.mass,
        args.speed_threshold,
        args.smooth_eps,
        args.gravity,
        model_type=args.model,
    )
    plot_results(output_dir, signals, model)

    print("Identified mass-normalized drag parameters:")
    names = model_param_names(args.model)
    for name, value in zip(names, params):
        print(f"  {name} = {value:.8g}")
    imu_bias_body = np.asarray(signals.get("imu_bias_body", np.zeros(3)), dtype=float).reshape(3)
    print("IMU acceleration bias subtracted [body m/s^2]:")
    print(f"  bx = {imu_bias_body[0]:.8g}")
    print(f"  by = {imu_bias_body[1]:.8g}")
    print(f"  bz = {imu_bias_body[2]:.8g}")
    print(f"Force key: {args.force_key}")
    print(f"Used {np.count_nonzero(model['fit_sample_mask'])} / {signals['t'].shape[0]} samples")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
