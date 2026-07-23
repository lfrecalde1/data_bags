#!/usr/bin/env python3
"""Identify drag model using onboard thrust command directly from a real-flight MCAP bag."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from data_bags.identification.identify_drag_model import (
        build_regression,
        compute_model,
        estimate_imu_bias_body,
        apply_imu_bias,
        GRAVITY,
        save_results,
        plot_results,
        solve_drag_ipopt,
    )
except Exception:
    from identify_drag_model import (
        build_regression,
        compute_model,
        estimate_imu_bias_body,
        apply_imu_bias,
        GRAVITY,
        save_results,
        plot_results,
        solve_drag_ipopt,
    )


DEFAULT_BAG = "/home/fer/payload_transportation_ws/drag_model_data_correct_mass_01"
DEFAULT_MASS = 0.85


def msg_time_s(message, log_time_ns: int) -> float:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is not None and nanosec is not None and (sec != 0 or nanosec != 0):
        return float(sec) + float(nanosec) * 1.0e-9
    return float(log_time_ns) * 1.0e-9


def read_mcap_signals(
    mcap_path: Path,
    odom_topic: str,
    imu_topic: str,
    onboard_topic: str,
) -> tuple[dict, dict]:
    try:
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
    except ImportError as exc:
        raise ImportError(
            "This script needs `mcap` and `mcap-ros2-support` installed. "
            "Install with: python3 -m pip install --user mcap mcap-ros2-support"
        ) from exc

    data = {
        "odom_time": [],
        "odom_v_world": [],
        "odom_quat_wxyz": [],
        "imu_time": [],
        "imu_linear_acc_body": [],
        "onboard_time": [],
        "onboard_thrust_desired": [],
    }
    wanted_topics = (odom_topic, imu_topic, onboard_topic)
    topic_counts = {topic: 0 for topic in wanted_topics}

    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for schema, channel, message, decoded in reader.iter_decoded_messages(topics=wanted_topics):
            del schema
            topic = channel.topic
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
            t = msg_time_s(decoded, message.log_time)

            if topic == odom_topic:
                vel = decoded.twist.twist.linear
                quat = decoded.pose.pose.orientation
                data["odom_time"].append(t)
                data["odom_v_world"].append([vel.x, vel.y, vel.z])
                data["odom_quat_wxyz"].append([quat.w, quat.x, quat.y, quat.z])
            elif topic == imu_topic:
                acc = decoded.linear_acceleration
                data["imu_time"].append(t)
                data["imu_linear_acc_body"].append([acc.x, acc.y, acc.z])
            elif topic == onboard_topic:
                data["onboard_time"].append(t)
                data["onboard_thrust_desired"].append(getattr(decoded, "thrust_desired"))

    for key in data:
        data[key] = np.asarray(data[key], dtype=float)
    return data, topic_counts


def interp_columns(time_src: np.ndarray, values_src: np.ndarray, time_dst: np.ndarray) -> np.ndarray:
    if values_src.size == 0:
        return np.empty((time_dst.size, 0))
    if values_src.ndim == 1:
        return np.interp(time_dst, time_src, values_src).reshape(-1, 1)
    return np.column_stack([np.interp(time_dst, time_src, values_src[:, i]) for i in range(values_src.shape[1])])


def build_signals(
    raw: dict,
    mass: float,
    stride: int,
    max_samples: int | None,
    start_time: float,
    end_time: float | None,
) -> dict:
    required = ("odom_time", "imu_time", "onboard_time", "odom_v_world", "odom_quat_wxyz", "imu_linear_acc_body")
    for key in required:
        if raw[key].size == 0:
            raise ValueError(f"No data found for `{key}` in bag.")

    t0 = max(raw["odom_time"][0], raw["imu_time"][0], raw["onboard_time"][0])
    t1 = min(raw["odom_time"][-1], raw["imu_time"][-1], raw["onboard_time"][-1])
    if t1 <= t0:
        raise ValueError("No overlapping time interval between odom, IMU, and onboard topics.")

    imu_t = raw["imu_time"]
    mask = (imu_t >= t0) & (imu_t <= t1)
    rel_time = imu_t - t0
    mask &= rel_time >= start_time
    if end_time is not None:
        mask &= rel_time <= end_time

    idx = np.flatnonzero(mask)[:: max(stride, 1)]
    if idx.size == 0:
        raise ValueError("No samples remain after time filtering.")
    if max_samples is not None and idx.shape[0] > max_samples:
        pick = np.linspace(0, idx.shape[0] - 1, max_samples).round().astype(int)
        idx = idx[pick]

    t = rel_time[idx]
    time_dst = imu_t[idx]

    v_world = interp_columns(raw["odom_time"], raw["odom_v_world"], time_dst).T
    quat_wxyz = interp_columns(raw["odom_time"], raw["odom_quat_wxyz"], time_dst)
    quat_norm = np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    quat_norm = np.where(quat_norm < 1e-12, 1.0, quat_norm)
    quat_wxyz = quat_wxyz / quat_norm

    imu_linear_acc_body = interp_columns(raw["imu_time"], raw["imu_linear_acc_body"], time_dst).T
    onboard_thrust_desired = np.interp(time_dst, raw["onboard_time"], raw["onboard_thrust_desired"])
    force_z = -mass * onboard_thrust_desired

    rotations = np.stack([_quat_to_rot_wxyz(q) for q in quat_wxyz], axis=0)

    return {
        "t": t,
        "v_world": v_world,
        "quat_wxyz": quat_wxyz,
        "imu_linear_acc_body": imu_linear_acc_body,
        "imu_linear_acc_body_raw": imu_linear_acc_body.copy(),
        "act_force_z": force_z,
        "force_key": "onboard_force_z_body",
        "rotations": rotations,
        "start_time": start_time,
        "end_time": np.nan if end_time is None else end_time,
        "imu_bias_body": np.zeros(3),
        "timestamps": time_dst,
        "onboard_time": time_dst,
        "onboard_thrust_desired": onboard_thrust_desired,
    }


def _quat_to_rot_wxyz(q: np.ndarray) -> np.ndarray:
    try:
        from data_bags.identification.identify_drag_model import quat_to_rot_wxyz

        return quat_to_rot_wxyz(q)
    except Exception:
        # Allow running this file directly from repo checkout without package import installed.
        script_dir = Path(__file__).resolve().parent
        parent_dir = script_dir.parent
        if str(parent_dir) not in sys.path:
            sys.path.append(str(parent_dir))
        from identify_drag_model import quat_to_rot_wxyz  # type: ignore

        return quat_to_rot_wxyz(q)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify drag model from real-flight bag using onboard thrust_desired as body force input."
    )
    parser.add_argument("--bag-path", default=DEFAULT_BAG, help="Bag directory or .mcap file.")
    parser.add_argument("--robot-name", default="eagle8", help="Robot namespace (default: %(default)s).")
    parser.add_argument("--odom-topic", default=None, help="Override odometry topic.")
    parser.add_argument("--imu-topic", default=None, help="Override IMU topic.")
    parser.add_argument("--onboard-topic", default=None, help="Override onboard telemetry topic.")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS, help="Vehicle mass in kg.")
    parser.add_argument("--gravity", type=float, default=GRAVITY, help="Gravity magnitude [m/s^2].")
    parser.add_argument("--smooth-eps", type=float, default=0.05, help="Smooth absolute-value epsilon.")
    parser.add_argument(
        "--speed-threshold",
        type=float,
        default=1.0,
        help="Minimum body horizontal speed [m/s] used for fitting.",
    )
    parser.add_argument("--model", choices=["diagonal", "full", "linearkh", "linear_kh"], default="linearkh")
    parser.add_argument("--start-time", type=float, default=30.0, help="Discard samples before this relative time [s].")
    parser.add_argument("--end-time", type=float, default=None, help="Optional final relative time [s].")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth synchronized sample.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional max uniform samples after filtering.")
    parser.add_argument("--estimate-imu-bias", action="store_true", help="Estimate constant IMU bias from low-speed hover.")
    parser.add_argument("--imu-bias", type=float, nargs=3, default=None, metavar=("BX", "BY", "BZ"))
    parser.add_argument("--bias-speed-threshold", type=float, default=0.5)
    parser.add_argument("--bias-vertical-speed-threshold", type=float, default=0.5)
    parser.add_argument(
        "--imu-is-kinematic-acceleration",
        action="store_true",
        help="Use kinematic target: R*a_imu + g. Default assumes IMU specific-force convention.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where results and plots are saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ns = "/" + args.robot_name.strip("/")
    odom_topic = args.odom_topic or f"{ns}/odom"
    imu_topic = args.imu_topic or f"{ns}/imu"
    onboard_topic = args.onboard_topic or f"{ns}/onboard"
    # keep backward compatibility if user passes a bag directory
    path = Path(args.bag_path).expanduser().resolve()
    if path.is_dir():
        mcap_files = sorted(path.glob("*.mcap"))
        if not mcap_files:
            raise FileNotFoundError(f"No .mcap found in {path}")
        mcap_path = mcap_files[0]
    else:
        mcap_path = path

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path.cwd() / f"{mcap_path.stem}_onboard_drag_identification"
    )

    raw, topic_counts = read_mcap_signals(mcap_path, odom_topic, imu_topic, onboard_topic)
    signals = build_signals(
        raw=raw,
        mass=args.mass,
        stride=args.stride,
        max_samples=args.max_samples,
        start_time=args.start_time,
        end_time=args.end_time,
    )
    signals["topic_counts"] = topic_counts

    imu_is_specific_force = not args.imu_is_kinematic_acceleration
    if args.estimate_imu_bias and args.imu_bias is not None:
        raise ValueError("Use either --estimate-imu-bias or --imu-bias, not both.")

    if args.estimate_imu_bias:
        imu_bias_body, bias_mask = estimate_imu_bias_body(
            signals=signals,
            mass=args.mass,
            imu_is_specific_force=imu_is_specific_force,
            gravity=args.gravity,
            horizontal_speed_threshold=args.bias_speed_threshold,
            vertical_speed_threshold=args.bias_vertical_speed_threshold,
        )
        apply_imu_bias(signals, imu_bias_body, bias_mask)
    elif args.imu_bias is not None:
        apply_imu_bias(signals, np.asarray(args.imu_bias, dtype=float))

    design, rhs, extra = build_regression(
        signals=signals,
        mass=args.mass,
        imu_is_specific_force=imu_is_specific_force,
        speed_threshold=args.speed_threshold,
        smooth_eps=args.smooth_eps,
        gravity=args.gravity,
        model_type=args.model,
    )
    params, stats = solve_drag_ipopt(design, rhs)
    model = compute_model(
        signals=signals,
        params=params,
        mass=args.mass,
        imu_is_specific_force=imu_is_specific_force,
        speed_threshold=args.speed_threshold,
        smooth_eps=args.smooth_eps,
        gravity=args.gravity,
        model_type=args.model,
    )

    save_results(
        output_dir=output_dir,
        params=params,
        stats=stats,
        model=model,
        signals=signals,
        mass=args.mass,
        speed_threshold=args.speed_threshold,
        smooth_eps=args.smooth_eps,
        gravity=args.gravity,
        model_type=args.model,
    )
    plot_results(output_dir=output_dir, signals=signals, model=model)

    print(f"Read {mcap_path}")
    for topic, count in topic_counts.items():
        print(f"  {topic}: {count} messages")
    model_name = "linearkh" if args.model in ("linearkh", "linear_kh") else args.model
    print(f"Identified drag with model '{model_name}':")
    names = ("kdx", "kdy", "kdz", "kh") if model_name == "linearkh" else ("kx1", "kx2", "ky1", "ky2", "kz1", "kz2", "kh")
    if model_name == "diagonal":
        names = ("d1", "d2", "d3")
    for name, value in zip(names, params):
        print(f"  {name}: {value:.8g}")
    print(f"Saved identification results to {output_dir}")


if __name__ == "__main__":
    main()
