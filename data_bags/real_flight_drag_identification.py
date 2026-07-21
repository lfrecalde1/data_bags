import argparse
import json
from pathlib import Path

import casadi as ca
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import savemat

try:
    from data_bags.real_flight_bag_plots import msg_time_s, resolve_mcap_path
except ImportError:
    from real_flight_bag_plots import msg_time_s, resolve_mcap_path


DEFAULT_BAG = "/home/fer/payload_transportation_ws/drag_model_data_correct_mass_01"
DEFAULT_KF = 2.063751543951938e-06
DEFAULT_MASS = 0.85
GRAVITY = 9.81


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


def read_mcap_signals(mcap_path: Path, topics: dict[str, str]) -> dict:
    try:
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
    except ImportError as exc:
        raise ImportError(
            "This reader needs Python packages `mcap` and `mcap-ros2-support`. "
            "Install them with: python3 -m pip install --user mcap mcap-ros2-support"
        ) from exc

    wanted_topics = tuple(topics.values())
    data = {
        "odom_time": [],
        "v_world": [],
        "quat_wxyz": [],
        "imu_time": [],
        "imu_linear_acc_body": [],
        "motor_time": [],
        "motor_omega": [],
        "trpy_time": [],
        "trpy_thrust": [],
    }
    counts = {topic: 0 for topic in wanted_topics}

    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for schema, channel, message, decoded in reader.iter_decoded_messages(topics=wanted_topics):
            log_time = message.log_time
            del schema, message
            topic = channel.topic
            counts[topic] += 1
            t = msg_time_s(decoded, log_time)

            if topic == topics["odom"]:
                vel = decoded.twist.twist.linear
                quat = decoded.pose.pose.orientation
                data["odom_time"].append(t)
                data["v_world"].append([vel.x, vel.y, vel.z])
                data["quat_wxyz"].append([quat.w, quat.x, quat.y, quat.z])
            elif topic == topics["imu"]:
                acc = decoded.linear_acceleration
                data["imu_time"].append(t)
                data["imu_linear_acc_body"].append([acc.x, acc.y, acc.z])
            elif topic == topics["betaflight"]:
                motor = np.asarray(getattr(decoded, "motor"), dtype=float).reshape(-1)
                if motor.size >= 4:
                    data["motor_time"].append(t)
                    data["motor_omega"].append(motor[:4])
            elif topic == topics["trpy"]:
                data["trpy_time"].append(t)
                data["trpy_thrust"].append(getattr(decoded, "thrust"))

    for key in data:
        data[key] = np.asarray(data[key], dtype=float)
    data["topic_counts"] = counts
    return data


def interp_columns(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    y_src = np.asarray(y_src, dtype=float)
    if y_src.ndim == 1:
        return np.interp(t_dst, t_src, y_src)
    cols = [np.interp(t_dst, t_src, y_src[:, i]) for i in range(y_src.shape[1])]
    return np.column_stack(cols)


def synchronize_to_imu(
    raw: dict,
    kf: float,
    stride: int,
    max_samples: int | None,
    start_time: float,
    end_time: float | None,
) -> dict:
    required = ("odom_time", "imu_time", "motor_time", "v_world", "quat_wxyz", "imu_linear_acc_body", "motor_omega")
    for key in required:
        if raw[key].size == 0:
            raise ValueError(f"No data found for `{key}`.")

    t0 = max(raw["odom_time"][0], raw["imu_time"][0], raw["motor_time"][0])
    t1 = min(raw["odom_time"][-1], raw["imu_time"][-1], raw["motor_time"][-1])
    if t1 <= t0:
        raise ValueError("No overlapping time interval between odom, IMU, and motor topics.")

    relative_imu_time = raw["imu_time"] - t0
    mask = (raw["imu_time"] >= t0) & (raw["imu_time"] <= t1) & (relative_imu_time >= start_time)
    if end_time is not None:
        mask &= relative_imu_time <= end_time
    idx = np.flatnonzero(mask)
    idx = idx[:: max(stride, 1)]
    if max_samples is not None and idx.size > max_samples:
        pick = np.linspace(0, idx.size - 1, max_samples).round().astype(int)
        idx = idx[pick]

    t_abs = raw["imu_time"][idx]
    v_world = interp_columns(raw["odom_time"], raw["v_world"], t_abs)
    quat_wxyz = interp_columns(raw["odom_time"], raw["quat_wxyz"], t_abs)
    quat_wxyz /= np.maximum(np.linalg.norm(quat_wxyz, axis=1, keepdims=True), 1.0e-12)
    motor_omega = interp_columns(raw["motor_time"], raw["motor_omega"], t_abs)
    force_z = kf * np.sum(motor_omega * motor_omega, axis=1)
    imu_linear_acc_body = raw["imu_linear_acc_body"][idx]

    return {
        "t": t_abs - t_abs[0],
        "absolute_time": t_abs,
        "start_time": start_time,
        "end_time": np.nan if end_time is None else end_time,
        "v_world": v_world.T,
        "quat_wxyz": quat_wxyz.T,
        "imu_linear_acc_body": imu_linear_acc_body.T,
        "motor_omega": motor_omega.T,
        "force_z": force_z,
        "kf": kf,
        "topic_counts": raw["topic_counts"],
        "imu_bias_body": np.zeros(3),
    }


def estimate_imu_bias_body(
    signals: dict,
    mass: float,
    imu_is_specific_force: bool,
    horizontal_speed_threshold: float,
    vertical_speed_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    v_world = signals["v_world"]
    quat_wxyz = signals["quat_wxyz"]
    imu_linear_acc_body = signals["imu_linear_acc_body"]
    force_z = signals["force_z"]

    v_body = np.zeros_like(v_world)
    residual_body = imu_linear_acc_body.copy()
    for i in range(v_world.shape[1]):
        R = quat_to_rot_wxyz(quat_wxyz[:, i])
        v_body[:, i] = R.T @ v_world[:, i]
        if not imu_is_specific_force:
            residual_body[:, i] += R.T @ np.array([0.0, 0.0, GRAVITY])
    residual_body[2, :] -= force_z / mass

    low_speed_mask = (
        (np.linalg.norm(v_body[:2, :], axis=0) <= horizontal_speed_threshold)
        & (np.abs(v_body[2, :]) <= vertical_speed_threshold)
    )
    if not np.any(low_speed_mask):
        raise ValueError(
            "No samples available for IMU bias estimation. "
            "Try increasing --bias-speed-threshold or --bias-vertical-speed-threshold."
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
) -> tuple[np.ndarray, np.ndarray, dict]:
    v_world = signals["v_world"]
    quat_wxyz = signals["quat_wxyz"]
    imu_linear_acc_body = signals["imu_linear_acc_body"]
    force_z = signals["force_z"]

    n = v_world.shape[1]
    v_body = np.zeros((3, n))
    imu_linear_acc_world = np.zeros((3, n))
    measured_drag_world = np.zeros((3, n))
    thrust_acc_world = np.zeros((3, n))
    design_all = np.zeros((3 * n, 7))
    rhs_all = np.zeros(3 * n)
    gravity_world = np.array([0.0, 0.0, GRAVITY])

    for i in range(n):
        R = quat_to_rot_wxyz(quat_wxyz[:, i])
        v_body[:, i] = R.T @ v_world[:, i]
        imu_linear_acc_world[:, i] = R @ imu_linear_acc_body[:, i]
        target_world = imu_linear_acc_world[:, i]
        if not imu_is_specific_force:
            target_world = target_world + gravity_world

        thrust_acc_world[:, i] = (force_z[i] / mass) * R[:, 2]
        measured_drag_world[:, i] = target_world - thrust_acc_world[:, i]

        vx, vy, vz = v_body[:, i]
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

        rows = slice(3 * i, 3 * i + 3)
        design_all[rows, :] = design_i
        rhs_all[rows] = measured_drag_world[:, i]

    horizontal_speed_body = np.linalg.norm(v_body[:2, :], axis=0)
    sample_mask = horizontal_speed_body >= speed_threshold
    if not np.any(sample_mask):
        raise ValueError(f"No samples satisfy body horizontal speed >= {speed_threshold} m/s.")

    row_mask = np.repeat(sample_mask, 3)
    return design_all[row_mask, :], rhs_all[row_mask], {
        "design_all": design_all,
        "rhs_all": rhs_all,
        "sample_mask": sample_mask,
        "v_body": v_body,
        "imu_linear_acc_world": imu_linear_acc_world,
        "thrust_acc_world": thrust_acc_world,
        "measured_drag_world": measured_drag_world,
        "horizontal_speed_body": horizontal_speed_body,
    }


def solve_drag_ipopt(design: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, dict]:
    p = ca.MX.sym("p", 7)
    residual = ca.DM(design) @ p - ca.DM(rhs)
    objective = ca.sumsqr(residual) / design.shape[0]
    solver = ca.nlpsol(
        "solver",
        "ipopt",
        {"x": p, "f": objective},
        {"ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": False},
    )
    sol = solver(
        x0=np.array([0.1, 0.01, 0.1, 0.01, 0.1, 0.01, 0.01]),
        lbx=np.zeros(7),
        ubx=np.ones(7) * 100.0,
    )
    return np.array(sol["x"]).reshape(-1), solver.stats()


def evaluate_model(signals: dict, extra: dict, params: np.ndarray, smooth_eps: float) -> dict:
    n = signals["t"].shape[0]
    predicted_world = (extra["design_all"] @ params).reshape(n, 3).T
    residual_world = predicted_world - extra["measured_drag_world"]
    kx1, kx2, ky1, ky2, kz1, kz2, kh = params
    vx, vy, vz = extra["v_body"]
    sx = np.sqrt(vx * vx + smooth_eps * smooth_eps)
    sy = np.sqrt(vy * vy + smooth_eps * smooth_eps)
    sz = np.sqrt(vz * vz + smooth_eps * smooth_eps)
    predicted_body = np.vstack(
        (
            -kx1 * vx - kx2 * vx * sx,
            -ky1 * vy - ky2 * vy * sy,
            -kz1 * vz - kz2 * vz * sz + kh * (vx * vx + vy * vy),
        )
    )
    fit_residual = residual_world[:, extra["sample_mask"]]
    return {
        "predicted_drag_world": predicted_world,
        "predicted_drag_body": predicted_body,
        "residual_world": residual_world,
        "fit_residual_world": fit_residual,
    }


def rmse_norm(residual: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=0))))


def save_results(
    output_dir: Path,
    signals: dict,
    extra: dict,
    model: dict,
    params: np.ndarray,
    stats: dict,
    mass: float,
    smooth_eps: float,
    speed_threshold: float,
    imu_is_specific_force: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ("kx1", "kx2", "ky1", "ky2", "kz1", "kz2", "kh")
    imu_bias_body = np.asarray(signals.get("imu_bias_body", np.zeros(3)), dtype=float).reshape(3)
    result = {name: float(value) for name, value in zip(names, params)}
    result.update(
        {
            "mass": float(mass),
            "kf": float(signals["kf"]),
            "smooth_eps": float(smooth_eps),
            "speed_threshold_mps": float(speed_threshold),
            "start_time_s": float(signals.get("start_time", 0.0)),
            "end_time_s": None
            if np.isnan(float(signals.get("end_time", np.nan)))
            else float(signals.get("end_time", np.nan)),
            "imu_is_specific_force": bool(imu_is_specific_force),
            "imu_bias_body_x": float(imu_bias_body[0]),
            "imu_bias_body_y": float(imu_bias_body[1]),
            "imu_bias_body_z": float(imu_bias_body[2]),
            "samples_total": int(signals["t"].size),
            "samples_used": int(np.count_nonzero(extra["sample_mask"])),
            "ipopt_return_status": stats.get("return_status", ""),
            "rmse_world_norm": rmse_norm(model["residual_world"]),
            "fit_rmse_world_norm": rmse_norm(model["fit_residual_world"]),
        }
    )
    for topic, count in signals["topic_counts"].items():
        result[f"count_{topic}"] = int(count)

    with (output_dir / "real_flight_drag_identification.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    savemat(
        output_dir / "real_flight_drag_identification.mat",
        {
            "params": params.reshape(-1, 1),
            "param_names": np.array(names, dtype=object),
            "time": signals["t"],
            "absolute_time": signals["absolute_time"],
            "v_world": signals["v_world"],
            "v_body": extra["v_body"],
            "quat_wxyz": signals["quat_wxyz"],
            "motor_omega": signals["motor_omega"],
            "force_z": signals["force_z"].reshape(1, -1),
            "start_time": np.array([[signals.get("start_time", 0.0)]], dtype=float),
            "end_time": np.array([[signals.get("end_time", np.nan)]], dtype=float),
            "imu_bias_body": imu_bias_body.reshape(3, 1),
            "imu_linear_acc_body_raw": signals.get("imu_linear_acc_body_raw", signals["imu_linear_acc_body"]),
            "imu_linear_acc_body_corrected": signals["imu_linear_acc_body"],
            "imu_bias_sample_mask": signals.get(
                "imu_bias_sample_mask",
                np.zeros(signals["t"].shape[0], dtype=np.uint8),
            ).astype(np.uint8).reshape(1, -1),
            "imu_linear_acc_body": signals["imu_linear_acc_body"],
            "imu_linear_acc_world": extra["imu_linear_acc_world"],
            "thrust_acc_world": extra["thrust_acc_world"],
            "measured_drag_world": extra["measured_drag_world"],
            "predicted_drag_world": model["predicted_drag_world"],
            "predicted_drag_body": model["predicted_drag_body"],
            "residual_world": model["residual_world"],
            "fit_sample_mask": extra["sample_mask"].astype(np.uint8).reshape(1, -1),
            "horizontal_speed_body": extra["horizontal_speed_body"].reshape(1, -1),
        },
    )


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=180)
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def plot_results(output_dir: Path, signals: dict, extra: dict, model: dict) -> None:
    t = signals["t"]
    labels = ("x", "y", "z")
    fit_mask = extra["sample_mask"]
    measured_drag_body = np.zeros_like(extra["measured_drag_world"])
    for i in range(t.size):
        R = quat_to_rot_wxyz(signals["quat_wxyz"][:, i])
        measured_drag_body[:, i] = R.T @ extra["measured_drag_world"][:, i]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t, extra["measured_drag_world"][i, :], label=f"measured {label}")
        axes[i].plot(t, model["predicted_drag_world"][i, :], "--", label=f"model {label}")
        axes[i].scatter(t[fit_mask], extra["measured_drag_world"][i, fit_mask], s=2, alpha=0.25, label="fit samples")
        axes[i].set_ylabel("drag accel [m/s^2]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, output_dir, "drag_world_measured_vs_model")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t, measured_drag_body[i, :], label=f"measured body {label}")
        axes[i].plot(t, model["predicted_drag_body"][i, :], "--", label=f"model body {label}")
        axes[i].scatter(t[fit_mask], measured_drag_body[i, fit_mask], s=2, alpha=0.25, label="fit samples")
        axes[i].set_ylabel("drag accel [m/s^2]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, output_dir, "drag_body_measured_vs_model")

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
        axes[i].plot(t, extra["v_body"][i, :], label=f"v_body {label}")
        axes[i].set_ylabel("velocity [m/s]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    axes[-1].set_xlabel("time [s]")
    save_figure(fig, output_dir, "body_frame_velocity")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(t, signals["force_z"], label="kf sum omega^2")
    axes[0].set_ylabel("force z [N]")
    axes[0].legend(loc="best")
    axes[0].grid(True)
    axes[1].plot(t, extra["horizontal_speed_body"], label="body horizontal speed")
    axes[1].scatter(t[fit_mask], extra["horizontal_speed_body"][fit_mask], s=2, alpha=0.35, label="fit samples")
    axes[1].set_ylabel("speed [m/s]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(loc="best")
    axes[1].grid(True)
    save_figure(fig, output_dir, "force_and_fit_window")

    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    for i, label in enumerate(labels):
        axes[i].scatter(extra["v_body"][i, :], measured_drag_body[i, :], s=2, alpha=0.12, label=f"measured {label}")
        axes[i].scatter(
            extra["v_body"][i, fit_mask],
            model["predicted_drag_body"][i, fit_mask],
            s=2,
            alpha=0.35,
            label=f"model fit {label}",
        )
        axes[i].set_xlabel(f"v_body {label} [m/s]")
        axes[i].set_ylabel(f"drag body {label} [m/s^2]")
        axes[i].legend(loc="best")
        axes[i].grid(True)
    save_figure(fig, output_dir, "drag_body_velocity_vs_drag")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Identify a body-frame drag model from a real-flight MCAP bag.")
    parser.add_argument("--bag-path", default=DEFAULT_BAG, help="Bag directory or .mcap file.")
    parser.add_argument("--robot-name", default="eagle8", help="Robot namespace used for default topics.")
    parser.add_argument("--odom-topic", default=None, help="Override odometry topic.")
    parser.add_argument("--imu-topic", default=None, help="Override IMU topic.")
    parser.add_argument("--trpy-topic", default=None, help="Override TRPY command topic.")
    parser.add_argument("--betaflight-topic", default=None, help="Override BetaFlightStates topic.")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS, help="Quadrotor mass in kg.")
    parser.add_argument("--kf", type=float, default=DEFAULT_KF, help="Thrust coefficient in N/(rad/s)^2.")
    parser.add_argument("--smooth-eps", type=float, default=0.05, help="Smooth absolute-value epsilon.")
    parser.add_argument("--speed-threshold", type=float, default=1.0, help="Minimum body horizontal speed for fitting.")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth IMU sample.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional maximum uniformly selected samples.")
    parser.add_argument("--start-time", type=float, default=0.0, help="Discard samples before this relative time in seconds.")
    parser.add_argument("--end-time", type=float, default=None, help="Optional final relative time in seconds.")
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
    parser.add_argument(
        "--imu-is-kinematic-acceleration",
        action="store_true",
        help="Use R*a_imu + g*zW as target. Default assumes IMU reports specific force R^T(a + g*zW).",
    )
    parser.add_argument("--output-dir", default=None, help="Directory where results and plots are saved.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ns = "/" + args.robot_name.strip("/")
    topics = {
        "odom": args.odom_topic or f"{ns}/odom",
        "imu": args.imu_topic or f"{ns}/imu",
        "trpy": args.trpy_topic or f"{ns}/trpy_cmd",
        "betaflight": args.betaflight_topic or f"{ns}/betaflight",
    }

    mcap_path = resolve_mcap_path(args.bag_path)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path.cwd() / f"{mcap_path.parent.name}_drag_identification"
    )

    raw = read_mcap_signals(mcap_path, topics)
    signals = synchronize_to_imu(raw, args.kf, args.stride, args.max_samples, args.start_time, args.end_time)
    imu_is_specific_force = not args.imu_is_kinematic_acceleration
    if args.estimate_imu_bias and args.imu_bias is not None:
        raise ValueError("Use either --estimate-imu-bias or --imu-bias, not both.")
    if args.estimate_imu_bias:
        imu_bias_body, bias_mask = estimate_imu_bias_body(
            signals,
            args.mass,
            imu_is_specific_force,
            args.bias_speed_threshold,
            args.bias_vertical_speed_threshold,
        )
        apply_imu_bias(signals, imu_bias_body, bias_mask)
    elif args.imu_bias is not None:
        apply_imu_bias(signals, np.asarray(args.imu_bias, dtype=float))
    design, rhs, extra = build_regression(
        signals,
        mass=args.mass,
        imu_is_specific_force=imu_is_specific_force,
        speed_threshold=args.speed_threshold,
        smooth_eps=args.smooth_eps,
    )
    params, stats = solve_drag_ipopt(design, rhs)
    model = evaluate_model(signals, extra, params, args.smooth_eps)
    save_results(output_dir, signals, extra, model, params, stats, args.mass, args.smooth_eps, args.speed_threshold, imu_is_specific_force)
    plot_results(output_dir, signals, extra, model)

    names = ("kx1", "kx2", "ky1", "ky2", "kz1", "kz2", "kh")
    print(f"Read {mcap_path}")
    for topic, count in signals["topic_counts"].items():
        print(f"  {topic}: {count} messages")
    print("Identified real-flight mass-normalized drag parameters:")
    for name, value in zip(names, params):
        print(f"  {name} = {value:.8g}")
    imu_bias_body = np.asarray(signals.get("imu_bias_body", np.zeros(3)), dtype=float).reshape(3)
    print("IMU acceleration bias subtracted [body m/s^2]:")
    print(f"  bx = {imu_bias_body[0]:.8g}")
    print(f"  by = {imu_bias_body[1]:.8g}")
    print(f"  bz = {imu_bias_body[2]:.8g}")
    print(f"Used {np.count_nonzero(extra['sample_mask'])} / {signals['t'].size} synchronized samples")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
