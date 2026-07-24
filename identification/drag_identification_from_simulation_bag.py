#!/usr/bin/env python3
"""Estimate drag model from a simulation rosbag2 SQL/MCAP input.

This script reads odom, imu, and AcroActuatorTelemetry (act_motor_omega),
computes motor thrust as:
  force_z = kf * sum(omega_i^2),
and runs the same CasADi/IPOPT identification used by identify_drag_model.py.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros_logs")

import numpy as np
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import AcroActuatorTelemetry
from sensor_msgs.msg import Imu

try:
    from data_bags.identification.identify_drag_model import (
        GRAVITY,
        build_regression,
        compute_model,
        model_param_names,
        estimate_imu_bias_body,
        apply_imu_bias,
        quat_to_rot_wxyz,
        save_results,
        plot_results,
        solve_drag_ipopt,
    )
except Exception:
    from identify_drag_model import (
        GRAVITY,
        build_regression,
        compute_model,
        model_param_names,
        estimate_imu_bias_body,
        apply_imu_bias,
        quat_to_rot_wxyz,
        save_results,
        plot_results,
        solve_drag_ipopt,
    )


DEFAULT_BAG = "/home/fer/payload_transportation_ws/nmpc_no_drag_model"
DEFAULT_KF = 2.063751543951938e-06
DEFAULT_MASS = 1.24


def read_simulation_bag(
    bag_path: Path,
    topics: dict[str, str],
) -> dict[str, np.ndarray]:
    storage_options = StorageOptions(uri=str(bag_path), storage_id="sqlite3")
    converter_options = ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader = SequentialReader()
    reader.open(storage_options, converter_options)

    selected = set(topics.values())
    data: dict[str, list] = {
        "odom_time": [],
        "v_world": [],
        "quat_wxyz": [],
        "imu_time": [],
        "imu_linear_acc_body": [],
        "motor_time": [],
        "act_motor_omega": [],
    }
    topic_counts = {k: 0 for k in selected}

    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic not in selected:
            continue

        topic_counts[topic] += 1
        if topic == topics["odom"]:
            msg = deserialize_message(raw, Odometry)
            vel = msg.twist.twist.linear
            quat = msg.pose.pose.orientation
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1.0e-9
            data["odom_time"].append(t)
            data["v_world"].append([vel.x, vel.y, vel.z])
            data["quat_wxyz"].append([quat.w, quat.x, quat.y, quat.z])
        elif topic == topics["imu"]:
            msg = deserialize_message(raw, Imu)
            acc = msg.linear_acceleration
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1.0e-9
            data["imu_time"].append(t)
            data["imu_linear_acc_body"].append([acc.x, acc.y, acc.z])
        elif topic == topics["actuator"]:
            msg = deserialize_message(raw, AcroActuatorTelemetry)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1.0e-9
            omega = np.asarray(msg.act_motor_omega, dtype=float).reshape(-1)
            if omega.size >= 4:
                data["motor_time"].append(t)
                data["act_motor_omega"].append(omega[:4])

    for key in data:
        data[key] = np.asarray(data[key], dtype=float)

    data["topic_counts"] = topic_counts
    return data


def interp_columns(time_src: np.ndarray, values_src: np.ndarray, time_dst: np.ndarray) -> np.ndarray:
    if values_src.size == 0:
        return np.empty((time_dst.size, 0))
    if values_src.ndim == 1:
        return np.interp(time_dst, time_src, values_src).reshape(-1, 1)
    return np.column_stack([np.interp(time_dst, time_src, values_src[:, i]) for i in range(values_src.shape[1])])


def build_signals_from_bag(
    raw: dict[str, np.ndarray],
    kf: float,
    stride: int,
    max_samples: int | None,
    start_time: float,
    end_time: float | None,
) -> dict[str, np.ndarray]:
    required = ("odom_time", "imu_time", "motor_time", "v_world", "quat_wxyz", "imu_linear_acc_body", "act_motor_omega")
    for key in required:
        if raw[key].size == 0:
            raise ValueError(f"No data found for `{key}` in bag.")

    t0 = max(raw["odom_time"][0], raw["imu_time"][0], raw["motor_time"][0])
    t1 = min(raw["odom_time"][-1], raw["imu_time"][-1], raw["motor_time"][-1])
    if t1 <= t0:
        raise ValueError("No overlapping data interval for odom/imu/motor topics.")

    time = raw["imu_time"]
    mask = (time >= t0) & (time <= t1)
    rel_time = time - t0
    mask &= rel_time >= start_time
    if end_time is not None:
        mask &= rel_time <= end_time

    idx = np.flatnonzero(mask)[:: max(1, stride)]
    if idx.size == 0:
        raise ValueError("No samples survive filtering and time window selection.")
    if max_samples is not None and idx.size > max_samples:
        pick = np.linspace(0, idx.size - 1, max_samples).round().astype(int)
        idx = idx[pick]

    t = rel_time[idx]
    time_dst = time[idx]
    v_world = interp_columns(raw["odom_time"], raw["v_world"], time_dst).T
    quat_wxyz = interp_columns(raw["odom_time"], raw["quat_wxyz"], time_dst)
    quat_norm = np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    quat_norm = np.where(quat_norm < 1e-12, 1.0, quat_norm)
    quat_wxyz = quat_wxyz / quat_norm
    motor_omega = interp_columns(raw["motor_time"], raw["act_motor_omega"], time_dst)
    force_z = kf * np.sum(motor_omega * motor_omega, axis=1)
    imu_linear_acc_body = raw["imu_linear_acc_body"][idx]

    rotations = np.stack([quat_to_rot_wxyz(q) for q in quat_wxyz], axis=0)

    return {
        "t": t,
        "v_world": v_world,
        "quat_wxyz": quat_wxyz.T,
        "imu_linear_acc_body": imu_linear_acc_body.T,
        "imu_linear_acc_body_raw": imu_linear_acc_body.T.copy(),
        "act_force_z": force_z,
        "force_key": "act_force_z",
        "rotations": rotations,
        "start_time": start_time,
        "end_time": np.nan if end_time is None else end_time,
        "imu_bias_body": np.zeros(3),
        "timestamp": time_dst,
        "topic_counts": raw.get("topic_counts", {}),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Identify drag from a simulation bag using actuator motor omega.")
    parser.add_argument("--bag-path", default=DEFAULT_BAG, help="Path to ROS2 bag folder (e.g. nmpc_no_drag_model).")
    parser.add_argument("--robot-name", default="eagle11", help="Robot namespace used for default topics.")
    parser.add_argument("--odom-topic", default=None, help="Override odom topic.")
    parser.add_argument("--imu-topic", default=None, help="Override IMU topic.")
    parser.add_argument("--actuator-topic", default=None, help="Override actuator_wrench topic.")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS, help="Quadrotor mass in kg.")
    parser.add_argument("--kf", type=float, default=DEFAULT_KF, help="Motor thrust coefficient N/(rad/s)^2.")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth sample after synchronization.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional uniform max samples after stride.")
    parser.add_argument("--start-time", type=float, default=0.0, help="Discard samples before this relative time [s].")
    parser.add_argument("--end-time", type=float, default=None, help="Discard samples after this relative time [s].")
    parser.add_argument(
        "--speed-threshold",
        type=float,
        default=1.0,
        help="Fit only samples with sqrt(vx^2 + vy^2) above this value [m/s].",
    )
    parser.add_argument(
        "--smooth-eps",
        type=float,
        default=0.05,
        help="Smooth absolute velocity term sqrt(v^2+eps^2).",
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=GRAVITY,
        help="Gravity magnitude for identification [m/s^2].",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where results and plots are stored (default: <bag>_nmpc_drag_identification).",
    )
    parser.add_argument(
        "--estimate-imu-bias",
        action="store_true",
        help="Estimate and subtract constant IMU body-frame bias using low-speed hover-like samples.",
    )
    parser.add_argument(
        "--imu-bias",
        type=float,
        nargs=3,
        default=None,
        metavar=("BX", "BY", "BZ"),
        help="Fixed IMU body-frame bias to subtract [m/s^2].",
    )
    parser.add_argument(
        "--bias-speed-threshold",
        type=float,
        default=0.5,
        help="Max body xy speed for bias estimation.",
    )
    parser.add_argument(
        "--bias-vertical-speed-threshold",
        type=float,
        default=0.5,
        help="Max body |vz| for bias estimation.",
    )
    parser.add_argument(
        "--imu-is-kinematic-acceleration",
        action="store_true",
        help="Use kinematic target in world frame: R*a_imu + g*zW. Default assumes specific-force convention.",
    )
    parser.add_argument(
        "--model",
        choices=["full", "diagonal", "cubic_xy", "linearkh", "linear_kh"],
        default="full",
        help="Drag basis: full nonlinear, diagonal linear (R*diag(d)*R^T*v), "
             "cubic_xy model: [-dx1*vx-dx3*vx^3, -dy1*vy-dy3*vy^3, -dz*vz], "
             "or linear+kh model: [-kdx*vx, -kdy*vy, -kdz*vz + kh*(vx^2+vy^2)].",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ns = "/" + args.robot_name.strip("/")
    topics = {
        "odom": args.odom_topic or f"{ns}/odom",
        "imu": args.imu_topic or f"{ns}/imu",
        "actuator": args.actuator_topic or f"{ns}/actuator_wrench",
    }
    bag_path = Path(args.bag_path).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else bag_path.parent / f"{bag_path.name}_nmpc_drag_identification"
    )

    raw = read_simulation_bag(bag_path, topics)
    signals = build_signals_from_bag(
        raw=raw,
        kf=args.kf,
        stride=args.stride,
        max_samples=args.max_samples,
        start_time=args.start_time,
        end_time=args.end_time,
    )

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

    design, rhs, _ = build_regression(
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

    signals["timestamps"] = signals["timestamp"] - signals["timestamp"][0]
    signals["start_time"] = float(start_time := args.start_time)
    signals["end_time"] = np.nan if args.end_time is None else float(args.end_time)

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
    plot_results(output_dir, signals, model)

    names = model_param_names(args.model)
    print(f"Read bag: {bag_path}")
    topic_counts = signals.get("topic_counts", {})
    for topic, count in topic_counts.items():
        print(f"  {topic}: {count} messages")
    print("Identified drag parameters from nmpc_no_drag_model:")
    for name, value in zip(names, params):
        print(f"  {name} = {value:.8g}")
    imu_bias_body = np.asarray(signals.get("imu_bias_body", np.zeros(3)), dtype=float).reshape(3)
    print("IMU acceleration bias removed [body m/s^2]:")
    print(f"  bx = {imu_bias_body[0]:.8g}")
    print(f"  by = {imu_bias_body[1]:.8g}")
    print(f"  bz = {imu_bias_body[2]:.8g}")
    print(f"Used {np.count_nonzero(model['fit_sample_mask'])} / {signals['t'].shape[0]} synchronized samples")
    print(f"Mass: {args.mass:.6g} kg")
    print(f"kf: {args.kf:.12g}")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
