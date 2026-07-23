#!/usr/bin/env python3
"""Identify drag from Betaflight motor rad/s using the same drag models."""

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
DEFAULT_KF = 2.063751543951938e-06
DEFAULT_MASS = 0.85


def msg_time_s(message, log_time_ns: int) -> float:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is not None and nanosec is not None and (sec != 0 or nanosec != 0):
        return float(sec) + float(nanosec) * 1.0e-9
    return float(log_time_ns) * 1.0e-9


def _quat_to_rot_wxyz(q: np.ndarray) -> np.ndarray:
    try:
        from data_bags.identification.identify_drag_model import quat_to_rot_wxyz

        return quat_to_rot_wxyz(q)
    except Exception:
        script_dir = Path(__file__).resolve().parent
        parent_dir = script_dir.parent
        if str(parent_dir) not in sys.path:
            sys.path.append(str(parent_dir))
        from identify_drag_model import quat_to_rot_wxyz  # type: ignore

        return quat_to_rot_wxyz(q)


def read_mcap_signals(mcap_path: Path, odom_topic: str, imu_topic: str, betaflight_topic: str) -> tuple[dict, dict]:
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
        "motor_time": [],
        "motor_omega": [],
    }
    wanted_topics = (odom_topic, imu_topic, betaflight_topic)
    topic_counts = {topic: 0 for topic in wanted_topics}

    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for schema, channel, message, decoded in reader.iter_decoded_messages(topics=wanted_topics):
            del schema
            topic = channel.topic
            topic_counts[topic] += 1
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
            elif topic == betaflight_topic:
                omega = np.asarray(getattr(decoded, "motor"), dtype=float).reshape(-1)
                if omega.size >= 4:
                    data["motor_time"].append(t)
                    data["motor_omega"].append(omega[:4])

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
    kf: float,
    stride: int,
    max_samples: int | None,
    start_time: float,
    end_time: float | None,
) -> dict:
    required = ("odom_time", "imu_time", "motor_time", "odom_v_world", "odom_quat_wxyz", "imu_linear_acc_body", "motor_omega")
    for key in required:
        if raw[key].size == 0:
            raise ValueError(f"No data found for `{key}` in bag.")

    t0 = max(raw["odom_time"][0], raw["imu_time"][0], raw["motor_time"][0])
    t1 = min(raw["odom_time"][-1], raw["imu_time"][-1], raw["motor_time"][-1])
    if t1 <= t0:
        raise ValueError("No overlapping time interval for odom/imu/motor topics.")

    imu_t = raw["imu_time"]
    mask = (imu_t >= t0) & (imu_t <= t1)
    rel_time = imu_t - t0
    mask &= rel_time >= start_time
    if end_time is not None:
        mask &= rel_time <= end_time

    idx = np.flatnonzero(mask)[:: max(stride, 1)]
    if idx.size == 0:
        raise ValueError("No samples remain after time filtering.")
    if max_samples is not None and idx.size > max_samples:
        pick = np.linspace(0, idx.size - 1, max_samples).round().astype(int)
        idx = idx[pick]

    t = rel_time[idx]
    time_dst = imu_t[idx]

    v_world = interp_columns(raw["odom_time"], raw["odom_v_world"], time_dst).T
    quat_wxyz = interp_columns(raw["odom_time"], raw["odom_quat_wxyz"], time_dst)
    quat_norm = np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    quat_norm = np.where(quat_norm < 1e-12, 1.0, quat_norm)
    quat_wxyz = quat_wxyz / quat_norm

    imu_linear_acc_body = interp_columns(raw["imu_time"], raw["imu_linear_acc_body"], time_dst).T
    motor_omega = interp_columns(raw["motor_time"], raw["motor_omega"], time_dst)
    force_z = kf * np.sum(motor_omega * motor_omega, axis=1)

    rotations = np.stack([_quat_to_rot_wxyz(q) for q in quat_wxyz], axis=0)

    return {
        "t": t,
        "v_world": v_world,
        "quat_wxyz": quat_wxyz.T,
        "imu_linear_acc_body": imu_linear_acc_body,
        "imu_linear_acc_body_raw": imu_linear_acc_body.copy(),
        "act_force_z": force_z,
        "force_key": "act_force_z",
        "rotations": rotations,
        "start_time": start_time,
        "end_time": np.nan if end_time is None else end_time,
        "imu_bias_body": np.zeros(3),
        "timestamps": time_dst,
        "motor_omega": motor_omega,
        "motor_time": time_dst,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Identify drag from real-flight MCAP using Betaflight motor rad/s.")
    parser.add_argument("--bag-path", default=DEFAULT_BAG, help="Bag directory or .mcap file.")
    parser.add_argument("--robot-name", default="eagle8", help="Robot namespace (default: eagle8).")
    parser.add_argument("--odom-topic", default=None, help="Override odometry topic.")
    parser.add_argument("--imu-topic", default=None, help="Override IMU topic.")
    parser.add_argument("--betaflight-topic", default=None, help="Override Betaflight topic.")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS, help="Vehicle mass in kg.")
    parser.add_argument("--kf", type=float, default=DEFAULT_KF, help="Motor thrust coefficient [N/(rad/s)^2].")
    parser.add_argument("--gravity", type=float, default=GRAVITY, help="Gravity magnitude [m/s^2].")
    parser.add_argument("--model", choices=["diagonal", "full", "linearkh", "linear_kh"], default="linearkh")
    parser.add_argument(
        "--speed-threshold",
        type=float,
        default=1.0,
        help="Fit only samples with horizontal body speed >= this [m/s].",
    )
    parser.add_argument("--start-time", type=float, default=30.0, help="Discard samples before this relative time [s].")
    parser.add_argument("--end-time", type=float, default=None, help="Optional final relative time [s].")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth sample after sync.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional max uniform samples after filtering.")
    parser.add_argument("--smooth-eps", type=float, default=0.05, help="Smooth absolute-value epsilon.")
    parser.add_argument("--estimate-imu-bias", action="store_true", help="Estimate constant IMU bias from low-speed samples.")
    parser.add_argument("--imu-bias", type=float, nargs=3, default=None, metavar=("BX", "BY", "BZ"))
    parser.add_argument("--bias-speed-threshold", type=float, default=0.5)
    parser.add_argument("--bias-vertical-speed-threshold", type=float, default=0.5)
    parser.add_argument(
        "--imu-is-kinematic-acceleration",
        action="store_true",
        help="Use kinematic target in world frame: R*a_imu + g. Default assumes specific-force convention.",
    )
    parser.add_argument("--output-dir", default=None, help="Directory to write results/plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ns = "/" + args.robot_name.strip("/")
    odom_topic = args.odom_topic or f"{ns}/odom"
    imu_topic = args.imu_topic or f"{ns}/imu"
    betaflight_topic = args.betaflight_topic or f"{ns}/betaflight"

    bag_path = Path(args.bag_path).expanduser().resolve()
    if bag_path.is_dir():
        mcap_files = sorted(bag_path.glob("*.mcap"))
        if not mcap_files:
            raise FileNotFoundError(f"No .mcap found in {bag_path}")
        mcap_path = mcap_files[0]
    else:
        mcap_path = bag_path

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path.cwd() / f"{mcap_path.stem}_betaflight_drag_identification"
    )

    raw, topic_counts = read_mcap_signals(mcap_path, odom_topic, imu_topic, betaflight_topic)
    signals = build_signals(
        raw=raw,
        kf=args.kf,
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
    signals["timestamps"] = signals["timestamps"] - signals["timestamps"][0]
    signals["start_time"] = float(args.start_time)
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
    plot_results(output_dir=output_dir, signals=signals, model=model)

    model_name = "linearkh" if args.model in ("linearkh", "linear_kh") else args.model
    print(f"Read {mcap_path}")
    for topic, count in topic_counts.items():
        print(f"  {topic}: {count} messages")
    names = ("d1", "d2", "d3") if model_name == "diagonal" else ("kdx", "kdy", "kdz", "kh") if model_name == "linearkh" else ("kx1", "kx2", "ky1", "ky2", "kz1", "kz2", "kh")
    if model_name == "full":
        names = ("kx1", "kx2", "ky1", "ky2", "kz1", "kz2", "kh")
    print(f"Identified drag with model '{model_name}':")
    for name, value in zip(names, params):
        print(f"  {name} = {value:.8g}")
    imu_bias_body = np.asarray(signals.get("imu_bias_body", np.zeros(3)), dtype=float).reshape(3)
    print(f"IMU bias removed [body m/s^2]: bx={imu_bias_body[0]:.8g}, by={imu_bias_body[1]:.8g}, bz={imu_bias_body[2]:.8g}")
    print(f"Mass: {args.mass:.6g} kg")
    print(f"kf: {args.kf:.12g}")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
