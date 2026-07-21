import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import savemat


DEFAULT_BAG = "/home/fer/payload_transportation_ws/drag_model_data_correct_mass_01"


def resolve_mcap_path(bag_path: str) -> Path:
    path = Path(bag_path).expanduser().resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Bag path does not exist: {path}")

    mcap_files = sorted(path.glob("*.mcap"))
    if not mcap_files:
        raise FileNotFoundError(f"No .mcap file found in bag directory: {path}")
    if len(mcap_files) > 1:
        preferred = path / f"{path.name}_0.mcap"
        if preferred.exists():
            return preferred
    return mcap_files[0]


def msg_time_s(message, log_time_ns: int) -> float:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is not None and nanosec is not None and (sec != 0 or nanosec != 0):
        return float(sec) + float(nanosec) * 1.0e-9
    return float(log_time_ns) * 1.0e-9


def as_relative_time(values: list[float]) -> np.ndarray:
    t = np.asarray(values, dtype=float)
    if t.size:
        t = t - t[0]
    return t


def read_real_flight_mcap(
    mcap_path: Path,
    odom_topic: str,
    imu_topic: str,
    trpy_topic: str,
    betaflight_topic: str,
    onboard_topic: str,
) -> dict:
    try:
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
    except ImportError as exc:
        raise ImportError(
            "This reader needs Python packages `mcap` and `mcap-ros2-support`. "
            "Install them with: python3 -m pip install --user mcap mcap-ros2-support"
        ) from exc

    topics = (odom_topic, imu_topic, trpy_topic, betaflight_topic, onboard_topic)
    data = {
        "motor_time": [],
        "motor_omega": [],
        "imu_time": [],
        "imu_linear_acc": [],
        "odom_time": [],
        "odom_state": [],
        "odom_quaternion": [],
        "velocity_norm": [],
        "trpy_time": [],
        "trpy_thrust": [],
        "onboard_time": [],
        "onboard_thrust_desired": [],
    }
    counts = {topic: 0 for topic in topics}

    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for schema, channel, message, decoded in reader.iter_decoded_messages(topics=topics):
            log_time = message.log_time
            del schema, message
            topic = channel.topic
            counts[topic] += 1
            t = msg_time_s(decoded, log_time)

            if topic == betaflight_topic:
                motor = np.asarray(getattr(decoded, "motor"), dtype=float).reshape(-1)
                if motor.size >= 4:
                    data["motor_time"].append(t)
                    data["motor_omega"].append(motor[:4])
            elif topic == imu_topic:
                acc = decoded.linear_acceleration
                data["imu_time"].append(t)
                data["imu_linear_acc"].append([acc.x, acc.y, acc.z])
            elif topic == odom_topic:
                pos = decoded.pose.pose.position
                quat = decoded.pose.pose.orientation
                vel = decoded.twist.twist.linear
                omega = decoded.twist.twist.angular
                data["odom_time"].append(t)
                data["odom_state"].append(
                    [
                        pos.x,
                        pos.y,
                        pos.z,
                        vel.x,
                        vel.y,
                        vel.z,
                        quat.w,
                        quat.x,
                        quat.y,
                        quat.z,
                        omega.x,
                        omega.y,
                        omega.z,
                    ]
                )
                data["odom_quaternion"].append([quat.w, quat.x, quat.y, quat.z])
                data["velocity_norm"].append(np.linalg.norm([vel.x, vel.y, vel.z]))
            elif topic == trpy_topic:
                data["trpy_time"].append(t)
                data["trpy_thrust"].append(getattr(decoded, "thrust"))
            elif topic == onboard_topic:
                data["onboard_time"].append(t)
                data["onboard_thrust_desired"].append(getattr(decoded, "thrust_desired"))

    for key in ("motor_time", "imu_time", "odom_time", "trpy_time", "onboard_time"):
        data[key] = as_relative_time(data[key])
    for key in (
        "motor_omega",
        "imu_linear_acc",
        "odom_state",
        "odom_quaternion",
        "velocity_norm",
        "trpy_thrust",
        "onboard_thrust_desired",
    ):
        data[key] = np.asarray(data[key], dtype=float)

    data["topic_counts"] = counts
    return data


def nearest_indices(source_time: np.ndarray, query_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if source_time.size == 0 or query_time.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    idx_right = np.searchsorted(source_time, query_time, side="left")
    idx_right = np.clip(idx_right, 0, source_time.size - 1)
    idx_left = np.clip(idx_right - 1, 0, source_time.size - 1)

    right_err = np.abs(source_time[idx_right] - query_time)
    left_err = np.abs(source_time[idx_left] - query_time)
    use_left = left_err <= right_err
    idx = np.where(use_left, idx_left, idx_right)
    err = np.abs(source_time[idx] - query_time)
    return idx, err


def interp_columns(time: np.ndarray, values: np.ndarray, query_time: np.ndarray) -> np.ndarray:
    if values.ndim == 1:
        return np.interp(query_time, time, values).reshape(-1, 1)
    cols = [np.interp(query_time, time, values[:, i]) for i in range(values.shape[1])]
    return np.column_stack(cols)


def build_identification_data(
    data: dict,
    sync_tolerance: float,
    command_delay: float,
    force_source: str,
) -> dict:
    odom_time = data["odom_time"]
    imu_time = data["imu_time"]
    if force_source == "onboard":
        command_time = data["onboard_time"]
        command_force = data["onboard_force_z_body"]
    elif force_source == "trpy":
        command_time = data["trpy_time"]
        command_force = data["trpy_thrust"]
    else:
        raise ValueError(f"Unknown force source: {force_source}")

    if odom_time.size == 0 or imu_time.size == 0 or command_time.size == 0:
        return {}

    imu_idx, imu_err = nearest_indices(imu_time, odom_time)
    # Positive delay means the command is applied later, so command samples at
    # t - delay are interpolated onto the state/IMU time t.
    command_query_time = odom_time - command_delay
    _, command_err = nearest_indices(command_time, command_query_time)
    valid = (
        (imu_err <= sync_tolerance)
        & (command_err <= sync_tolerance)
        & (odom_time >= imu_time[0])
        & (odom_time <= imu_time[-1])
        & (command_query_time >= command_time[0])
        & (command_query_time <= command_time[-1])
    )
    if not np.any(valid):
        return {}

    x = data["odom_state"][valid, :].T
    imu_linear_acc = interp_columns(imu_time, data["imu_linear_acc"], odom_time[valid]).T
    force_z_body = np.interp(command_query_time[valid], command_time, command_force).reshape(1, -1)
    timestamps = odom_time[valid]

    return {
        "x": x,
        "imu_linear_acc": imu_linear_acc,
        "F": force_z_body,
        "force_z_body": force_z_body,
        f"{force_source}_force_z_body": force_z_body,
        "timestamps": timestamps,
        "sync_valid_mask": valid.astype(np.uint8).reshape(1, -1),
        "sync_imu_error": imu_err[valid].reshape(1, -1),
        "sync_command_error": command_err[valid].reshape(1, -1),
        "command_delay": np.array([[command_delay]], dtype=float),
        "force_source": np.array([force_source], dtype=object),
        "sync_tolerance": np.array([[sync_tolerance]], dtype=float),
    }


def save_outputs(
    data: dict,
    output_dir: Path,
    sync_tolerance: float,
    command_delay: float,
    mass: float,
    force_source: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    onboard_force_z_body = -mass * data["onboard_thrust_desired"]
    data["onboard_force_z_body"] = onboard_force_z_body

    savemat(
        output_dir / "real_flight_summary.mat",
        {
            "motor_time": data["motor_time"],
            "motor_omega": data["motor_omega"].T,
            "imu_time": data["imu_time"],
            "imu_linear_acc": data["imu_linear_acc"].T,
            "odom_time": data["odom_time"],
            "x": data["odom_state"].T,
            "odom_quaternion": data["odom_quaternion"].T,
            "velocity_norm": data["velocity_norm"].reshape(1, -1),
            "trpy_time": data["trpy_time"],
            "trpy_thrust": data["trpy_thrust"].reshape(1, -1),
            "onboard_time": data["onboard_time"],
            "onboard_thrust_desired": data["onboard_thrust_desired"].reshape(1, -1),
            "onboard_force_z_body": onboard_force_z_body.reshape(1, -1),
            "mass": np.array([[mass]], dtype=float),
        },
    )
    identification_data = build_identification_data(data, sync_tolerance, command_delay, force_source)
    if identification_data:
        savemat(output_dir / "real_flight_identification.mat", identification_data)

    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=False)

    if data["motor_omega"].size:
        for i in range(4):
            axes[0].plot(data["motor_time"], data["motor_omega"][:, i], label=f"motor {i}")
    axes[0].set_ylabel("motor omega [rad/s]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    labels = ("x", "y", "z")
    if data["imu_linear_acc"].size:
        for i, label in enumerate(labels):
            axes[1].plot(data["imu_time"], data["imu_linear_acc"][:, i], label=f"a {label}")
    axes[1].set_ylabel("linear acc [m/s^2]")
    axes[1].legend(loc="best")
    axes[1].grid(True)

    qlabels = ("w", "x", "y", "z")
    if data["odom_quaternion"].size:
        for i, label in enumerate(qlabels):
            axes[2].plot(data["odom_time"], data["odom_quaternion"][:, i], label=f"q {label}")
    axes[2].set_ylabel("odom quaternion")
    axes[2].legend(loc="best")
    axes[2].grid(True)

    if data["velocity_norm"].size:
        axes[3].plot(data["odom_time"], data["velocity_norm"], label="||v||")
    axes[3].set_ylabel("velocity norm [m/s]")
    axes[3].legend(loc="best")
    axes[3].grid(True)

    if data["trpy_thrust"].size:
        axes[4].plot(data["trpy_time"], data["trpy_thrust"], label="trpy thrust")
    axes[4].set_ylabel("thrust")
    axes[4].set_xlabel("time [s]")
    axes[4].legend(loc="best")
    axes[4].grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "real_flight_summary.png", dpi=180)
    fig.savefig(output_dir / "real_flight_summary.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    if data["onboard_thrust_desired"].size:
        axes[0].plot(data["onboard_time"], data["onboard_thrust_desired"], label="onboard thrust_desired")
    axes[0].set_ylabel("thrust_desired [N/kg]")
    axes[0].legend(loc="best")
    axes[0].grid(True)

    if onboard_force_z_body.size:
        axes[1].plot(data["onboard_time"], onboard_force_z_body, label="-mass * thrust_desired")
    if data["trpy_thrust"].size:
        axes[1].plot(data["trpy_time"], data["trpy_thrust"], "--", label="trpy_cmd.thrust")
    axes[1].set_ylabel("body z force [N]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(loc="best")
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "onboard_thrust_force_signal.png", dpi=180)
    fig.savefig(output_dir / "onboard_thrust_force_signal.pdf")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot real-flight MCAP bag signals for drag-model inspection.")
    parser.add_argument("--bag-path", default=DEFAULT_BAG, help="Bag directory or .mcap file.")
    parser.add_argument("--robot-name", default="eagle8", help="Robot namespace used for default topics.")
    parser.add_argument("--odom-topic", default=None, help="Override odometry topic.")
    parser.add_argument("--imu-topic", default=None, help="Override IMU topic.")
    parser.add_argument("--trpy-topic", default=None, help="Override TRPY command topic.")
    parser.add_argument("--betaflight-topic", default=None, help="Override BetaFlightStates topic.")
    parser.add_argument("--onboard-topic", default=None, help="Override onboard low-level control topic.")
    parser.add_argument("--mass", type=float, default=1.24, help="Quadrotor mass used to convert thrust_desired to force.")
    parser.add_argument("--output-dir", default=None, help="Directory where plots and .mat data are saved.")
    parser.add_argument(
        "--sync-tolerance",
        type=float,
        default=0.01,
        help="Maximum nearest-neighbor time gap in seconds allowed before interpolating signals.",
    )
    parser.add_argument(
        "--trpy-delay",
        type=float,
        default=0.0,
        help="Deprecated alias for --command-delay.",
    )
    parser.add_argument(
        "--command-delay",
        type=float,
        default=None,
        help="Delay in seconds from selected force command to measured vehicle response; positive applies command at t-delay.",
    )
    parser.add_argument(
        "--force-source",
        choices=("onboard", "trpy"),
        default="onboard",
        help="Force signal used in real_flight_identification.mat (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ns = "/" + args.robot_name.strip("/")
    odom_topic = args.odom_topic or f"{ns}/odom"
    imu_topic = args.imu_topic or f"{ns}/imu"
    trpy_topic = args.trpy_topic or f"{ns}/trpy_cmd"
    betaflight_topic = args.betaflight_topic or f"{ns}/betaflight"
    onboard_topic = args.onboard_topic or f"{ns}/onboard"

    mcap_path = resolve_mcap_path(args.bag_path)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path.cwd() / f"{mcap_path.parent.name}_real_flight_plots"
    )

    command_delay = args.command_delay if args.command_delay is not None else args.trpy_delay
    data = read_real_flight_mcap(mcap_path, odom_topic, imu_topic, trpy_topic, betaflight_topic, onboard_topic)
    save_outputs(data, output_dir, args.sync_tolerance, command_delay, args.mass, args.force_source)

    print(f"Read {mcap_path}")
    for topic, count in data["topic_counts"].items():
        print(f"  {topic}: {count} messages")
    print(f"Saved plots and MAT data to {output_dir}")
    identification_mat = output_dir / "real_flight_identification.mat"
    if identification_mat.exists():
        print(f"Saved synchronized identification MAT to {identification_mat}")
    print(f"Saved onboard thrust/force plot to {output_dir / 'onboard_thrust_force_signal.png'}")


if __name__ == "__main__":
    main()
