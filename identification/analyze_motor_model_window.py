#!/usr/bin/env python3
"""Analyze the motor_model bag around a selected time window.

This script focuses on the acro simulation signals:

  - /<robot>/trpy_cmd
  - /<robot>/actuator_wrench
  - /<robot>/odom
  - /<robot>/imu

The default window is 180-205 s relative to the first message timestamp in the
bag. It saves plots and a text summary that highlight command dropouts,
actuator saturation, torque tracking, and high-speed flight.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros_logs")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import AcroActuatorTelemetry, TRPYCommand
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import Imu


WS_DIR = Path("/home/fer/payload_transportation_ws")
DEFAULT_BAG = WS_DIR / "motor_model"
DEFAULT_OUTPUT = WS_DIR / "src" / "data_bags" / "identification" / "motor_model_analysis"


@dataclass
class Series:
    time: list[float]
    values: list[np.ndarray]

    def append(self, time: float, values: np.ndarray) -> None:
        self.time.append(time)
        self.values.append(values.astype(float))

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.time:
            return np.asarray([]), np.empty((0, 0))
        return np.asarray(self.time), np.vstack(self.values)


def vec3(x: float, y: float, z: float) -> np.ndarray:
    return np.asarray((x, y, z), dtype=float)


def topic_map(robot: str) -> dict[str, str]:
    ns = "/" + robot.strip("/")
    return {
        "trpy": f"{ns}/trpy_cmd",
        "actuator": f"{ns}/actuator_wrench",
        "odom": f"{ns}/odom",
        "imu": f"{ns}/imu",
    }


def read_window(args: argparse.Namespace) -> dict[str, Series]:
    topics = topic_map(args.robot)
    selected = set(topics.values())
    storage_options = StorageOptions(uri=str(args.bag), storage_id="sqlite3")
    converter_options = ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader = SequentialReader()
    reader.open(storage_options, converter_options)

    first_stamp_ns: int | None = None
    data = {
        "trpy_wd": Series([], []),
        "trpy_torque": Series([], []),
        "trpy_thrust": Series([], []),
        "desired_wrench": Series([], []),
        "ctrl_wrench": Series([], []),
        "act_wrench": Series([], []),
        "applied_wrench": Series([], []),
        "ctrl_omega": Series([], []),
        "act_omega": Series([], []),
        "applied_motor_thrust": Series([], []),
        "odom_vel": Series([], []),
        "imu_omega": Series([], []),
    }

    while reader.has_next():
        topic, raw, stamp_ns = reader.read_next()
        if first_stamp_ns is None:
            first_stamp_ns = stamp_ns
        t = (stamp_ns - first_stamp_ns) * 1e-9
        if t < args.start:
            continue
        if t > args.end:
            break
        if topic not in selected:
            continue

        if topic == topics["trpy"]:
            msg = deserialize_message(raw, TRPYCommand)
            data["trpy_wd"].append(t, vec3(msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z))
            data["trpy_torque"].append(t, vec3(msg.torque.x, msg.torque.y, msg.torque.z))
            data["trpy_thrust"].append(t, np.asarray((msg.thrust,), dtype=float))
        elif topic == topics["actuator"]:
            msg = deserialize_message(raw, AcroActuatorTelemetry)
            data["desired_wrench"].append(
                t,
                np.asarray(
                    (
                        msg.desired_force_z,
                        msg.desired_torque.x,
                        msg.desired_torque.y,
                        msg.desired_torque.z,
                    ),
                    dtype=float,
                ),
            )
            data["ctrl_wrench"].append(
                t,
                np.asarray((msg.ctrl_force_z, msg.ctrl_torque.x, msg.ctrl_torque.y, msg.ctrl_torque.z), dtype=float),
            )
            data["act_wrench"].append(
                t,
                np.asarray((msg.act_force_z, msg.act_torque.x, msg.act_torque.y, msg.act_torque.z), dtype=float),
            )
            data["applied_wrench"].append(
                t,
                np.asarray(
                    (
                        msg.applied_force_z,
                        msg.applied_torque.x,
                        msg.applied_torque.y,
                        msg.applied_torque.z,
                    ),
                    dtype=float,
                ),
            )
            if hasattr(msg, "ctrl_motor_omega"):
                data["ctrl_omega"].append(t, np.asarray(msg.ctrl_motor_omega, dtype=float))
                data["act_omega"].append(t, np.asarray(msg.act_motor_omega, dtype=float))
                data["applied_motor_thrust"].append(t, np.asarray(msg.applied_motor_thrust, dtype=float))
        elif topic == topics["odom"]:
            msg = deserialize_message(raw, Odometry)
            data["odom_vel"].append(
                t,
                vec3(
                    msg.twist.twist.linear.x,
                    msg.twist.twist.linear.y,
                    msg.twist.twist.linear.z,
                ),
            )
        elif topic == topics["imu"]:
            msg = deserialize_message(raw, Imu)
            data["imu_omega"].append(
                t,
                vec3(
                    msg.angular_velocity.x,
                    msg.angular_velocity.y,
                    msg.angular_velocity.z,
                ),
            )

    return data


def interpolate_to(time_src: np.ndarray, values_src: np.ndarray, time_dst: np.ndarray) -> np.ndarray:
    if time_src.size == 0 or time_dst.size == 0:
        return np.empty((time_dst.size, 0))
    return np.column_stack([np.interp(time_dst, time_src, values_src[:, i]) for i in range(values_src.shape[1])])


def save_csv(output_dir: Path, data: dict[str, Series]) -> None:
    t, wd = data["trpy_wd"].arrays()
    _, torque = data["trpy_torque"].arrays()
    _, thrust = data["trpy_thrust"].arrays()
    ta, desired = data["desired_wrench"].arrays()
    _, ctrl = data["ctrl_wrench"].arrays()
    _, act = data["act_wrench"].arrays()
    _, applied = data["applied_wrench"].arrays()
    _, odom_vel = data["odom_vel"].arrays()
    _, imu_omega = data["imu_omega"].arrays()
    _, ctrl_omega = data["ctrl_omega"].arrays()
    _, act_omega = data["act_omega"].arrays()

    desired_i = interpolate_to(ta, desired, t)
    ctrl_i = interpolate_to(ta, ctrl, t)
    act_i = interpolate_to(ta, act, t)
    applied_i = interpolate_to(ta, applied, t)
    odom_vel_i = interpolate_to(*data["odom_vel"].arrays(), t)
    imu_omega_i = interpolate_to(*data["imu_omega"].arrays(), t)
    ctrl_omega_i = interpolate_to(*data["ctrl_omega"].arrays(), t)
    act_omega_i = interpolate_to(*data["act_omega"].arrays(), t)

    header = [
        "time",
        "wd_x",
        "wd_y",
        "wd_z",
        "trpy_torque_x",
        "trpy_torque_y",
        "trpy_torque_z",
        "trpy_thrust",
        "desired_fz",
        "desired_tx",
        "desired_ty",
        "desired_tz",
        "ctrl_fz",
        "ctrl_tx",
        "ctrl_ty",
        "ctrl_tz",
        "act_fz",
        "act_tx",
        "act_ty",
        "act_tz",
        "applied_fz",
        "applied_tx",
        "applied_ty",
        "applied_tz",
        "vx",
        "vy",
        "vz",
        "imu_wx",
        "imu_wy",
        "imu_wz",
    ]
    header += [f"ctrl_motor_omega_{i}" for i in range(1, ctrl_omega_i.shape[1] + 1)]
    header += [f"act_motor_omega_{i}" for i in range(1, act_omega_i.shape[1] + 1)]

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "motor_model_window.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i, ti in enumerate(t):
            row = [ti]
            for arr in (wd, torque, thrust, desired_i, ctrl_i, act_i, applied_i, odom_vel_i, imu_omega_i):
                row.extend(arr[i].tolist())
            row.extend(ctrl_omega_i[i].tolist())
            row.extend(act_omega_i[i].tolist())
            writer.writerow(row)


def plot_window(output_dir: Path, data: dict[str, Series]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = ("x", "y", "z")

    t_wd, wd = data["trpy_wd"].arrays()
    _, torque = data["trpy_torque"].arrays()
    _, thrust = data["trpy_thrust"].arrays()
    t_act, desired = data["desired_wrench"].arrays()
    _, ctrl = data["ctrl_wrench"].arrays()
    _, act = data["act_wrench"].arrays()
    _, applied = data["applied_wrench"].arrays()
    t_vel, vel = data["odom_vel"].arrays()
    t_imu, imu_omega = data["imu_omega"].arrays()
    t_ctrl_omega, ctrl_omega = data["ctrl_omega"].arrays()
    _, act_omega = data["act_omega"].arrays()

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t_wd, wd[:, i], label=f"trpy wd_{label}")
        axes[i].plot(t_imu, imu_omega[:, i], "--", linewidth=0.9, label=f"imu omega_{label}")
        axes[i].set_ylabel(f"omega {label} [rad/s]")
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("bag relative time [s]")
    fig.suptitle("Desired angular velocity vs measured angular velocity")
    fig.tight_layout()
    fig.savefig(output_dir / "angular_velocity_window.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    wrench_labels = ("Fz", "Tx", "Ty", "Tz")
    for i, label in enumerate(wrench_labels):
        axes[i].plot(t_act, desired[:, i], label=f"desired {label}")
        axes[i].plot(t_act, ctrl[:, i], "--", linewidth=0.9, label=f"ctrl {label}")
        axes[i].plot(t_act, act[:, i], "-.", linewidth=0.9, label=f"act {label}")
        axes[i].plot(t_act, applied[:, i], ":", linewidth=1.1, label=f"applied {label}")
        axes[i].set_ylabel(label)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc="upper right", fontsize=7, ncol=4)
    axes[-1].set_xlabel("bag relative time [s]")
    fig.suptitle("Acro actuator wrench telemetry")
    fig.tight_layout()
    fig.savefig(output_dir / "actuator_wrench_window.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, label in enumerate(labels):
        axes[i].plot(t_wd, torque[:, i], label=f"trpy torque_{label}")
        axes[i].plot(t_act, desired[:, i + 1], "--", linewidth=0.9, label=f"desired torque_{label}")
        axes[i].plot(t_act, applied[:, i + 1], ":", linewidth=1.1, label=f"applied torque_{label}")
        axes[i].axhline(0.3, color="k", linewidth=0.8, alpha=0.4)
        axes[i].axhline(-0.3, color="k", linewidth=0.8, alpha=0.4)
        axes[i].set_ylabel(f"T{label} [N*m]")
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("bag relative time [s]")
    fig.suptitle("Torque command and applied torque")
    fig.tight_layout()
    fig.savefig(output_dir / "torque_window.png", dpi=160)
    plt.close(fig)

    if ctrl_omega.size:
        fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        for i, axis in enumerate(axes):
            axis.plot(t_ctrl_omega, ctrl_omega[:, i], label=f"ctrl omega {i + 1}")
            axis.plot(t_ctrl_omega, act_omega[:, i], "--", linewidth=0.9, label=f"act omega {i + 1}")
            axis.axhline(4000.0, color="k", linewidth=0.8, alpha=0.4, label="4000 limit" if i == 0 else None)
            axis.set_ylabel("rad/s")
            axis.grid(True, alpha=0.3)
            axis.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("bag relative time [s]")
        fig.suptitle("Rotor speed commands and actuator states")
        fig.tight_layout()
        fig.savefig(output_dir / "motor_omega_window.png", dpi=160)
        plt.close(fig)

    speed = np.linalg.norm(vel, axis=1)
    wd_norm = np.linalg.norm(wd, axis=1)
    torque_norm = np.linalg.norm(torque, axis=1)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(t_vel, speed, label="speed norm")
    axes[0].set_ylabel("|v| [m/s]")
    axes[1].plot(t_wd, wd_norm, label="|wd|")
    axes[1].set_ylabel("|wd| [rad/s]")
    axes[2].plot(t_wd, torque_norm, label="|trpy torque|")
    axes[2].axhline(0.3, color="k", linewidth=0.8, alpha=0.4)
    axes[2].set_ylabel("|torque| [N*m]")
    axes[3].plot(t_wd, thrust[:, 0], label="trpy thrust")
    axes[3].set_ylabel("thrust [N]")
    axes[3].set_xlabel("bag relative time [s]")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(loc="upper right", fontsize=8)
    fig.suptitle("Speed, desired angular velocity, torque, thrust")
    fig.tight_layout()
    fig.savefig(output_dir / "speed_command_summary_window.png", dpi=160)
    plt.close(fig)


def write_summary(output_dir: Path, args: argparse.Namespace, data: dict[str, Series]) -> None:
    t_wd, wd = data["trpy_wd"].arrays()
    _, torque = data["trpy_torque"].arrays()
    t_act, desired = data["desired_wrench"].arrays()
    _, ctrl = data["ctrl_wrench"].arrays()
    _, applied = data["applied_wrench"].arrays()
    t_vel, vel = data["odom_vel"].arrays()
    _, ctrl_omega = data["ctrl_omega"].arrays()
    _, act_omega = data["act_omega"].arrays()

    speed_i = np.linalg.norm(interpolate_to(t_vel, vel, t_wd), axis=1)
    wd_norm = np.linalg.norm(wd, axis=1)
    torque_abs_max = np.max(np.abs(torque), axis=1)
    torque_norm = np.linalg.norm(torque, axis=1)
    zero_wd = wd_norm < args.zero_wd_threshold
    high_torque = torque_abs_max > args.torque_threshold
    high_speed = speed_i > args.speed_threshold
    suspect = zero_wd & high_torque & high_speed

    dt_cmd = np.diff(t_wd) if t_wd.size > 1 else np.asarray([])
    max_gap = float(np.max(dt_cmd)) if dt_cmd.size else float("nan")
    p99_gap = float(np.percentile(dt_cmd, 99.0)) if dt_cmd.size else float("nan")

    ctrl_i = interpolate_to(t_act, ctrl, t_wd)
    desired_i = interpolate_to(t_act, desired, t_wd)
    applied_i = interpolate_to(t_act, applied, t_wd)

    lines = [
        "motor_model bag analysis",
        f"bag: {args.bag}",
        f"robot: {args.robot}",
        f"window: {args.start:.3f} to {args.end:.3f} s, relative to first bag message",
        "",
        "sample counts:",
        f"  trpy_cmd: {t_wd.size}",
        f"  actuator_wrench: {t_act.size}",
        f"  odom: {t_vel.size}",
        "",
        "command timing:",
        f"  trpy_cmd max dt: {max_gap:.6f} s",
        f"  trpy_cmd p99 dt: {p99_gap:.6f} s",
        "",
        "ranges in selected window:",
        f"  speed norm min/max: {np.min(speed_i):.6g} / {np.max(speed_i):.6g} m/s",
        f"  |wd| min/max: {np.min(wd_norm):.6g} / {np.max(wd_norm):.6g} rad/s",
        f"  max abs trpy torque component min/max: {np.min(torque_abs_max):.6g} / {np.max(torque_abs_max):.6g} N*m",
        f"  trpy torque norm min/max: {np.min(torque_norm):.6g} / {np.max(torque_norm):.6g} N*m",
        "",
        "suspect condition:",
        f"  |wd| < {args.zero_wd_threshold:g}, max(|torque_i|) > {args.torque_threshold:g}, |v| > {args.speed_threshold:g}",
        f"  samples: {int(np.sum(suspect))} / {t_wd.size}",
    ]

    if np.any(suspect):
        times = t_wd[suspect]
        lines += [
            f"  first suspect time: {times[0]:.6f} s",
            f"  last suspect time: {times[-1]:.6f} s",
            f"  suspect speed min/max: {np.min(speed_i[suspect]):.6g} / {np.max(speed_i[suspect]):.6g} m/s",
            f"  suspect torque max component min/max: {np.min(torque_abs_max[suspect]):.6g} / {np.max(torque_abs_max[suspect]):.6g} N*m",
        ]

    lines += [
        "",
        "wrench tracking, actuator telemetry interpolated to trpy_cmd times:",
        f"  max abs desired - ctrl [Fz Tx Ty Tz]: {np.array2string(np.max(np.abs(desired_i - ctrl_i), axis=0), precision=6)}",
        f"  max abs desired - applied [Fz Tx Ty Tz]: {np.array2string(np.max(np.abs(desired_i - applied_i), axis=0), precision=6)}",
        f"  max abs ctrl - applied [Fz Tx Ty Tz]: {np.array2string(np.max(np.abs(ctrl_i - applied_i), axis=0), precision=6)}",
    ]

    if ctrl_omega.size:
        omega_limit = args.omega_limit
        ctrl_sat = np.any(ctrl_omega >= omega_limit - args.omega_margin, axis=1)
        act_sat = np.any(act_omega >= omega_limit - args.omega_margin, axis=1)
        lines += [
            "",
            "rotor speed saturation:",
            f"  omega limit used for check: {omega_limit:.6g} rad/s",
            f"  ctrl omega max per motor: {np.array2string(np.max(ctrl_omega, axis=0), precision=6)}",
            f"  act omega max per motor: {np.array2string(np.max(act_omega, axis=0), precision=6)}",
            f"  samples with any ctrl omega near limit: {int(np.sum(ctrl_sat))} / {ctrl_omega.shape[0]}",
            f"  samples with any act omega near limit: {int(np.sum(act_sat))} / {act_omega.shape[0]}",
        ]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, default=DEFAULT_BAG)
    parser.add_argument("--robot", default="eagle11")
    parser.add_argument("--start", type=float, default=180.0)
    parser.add_argument("--end", type=float, default=205.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--torque-threshold", type=float, default=0.3)
    parser.add_argument("--speed-threshold", type=float, default=3.0)
    parser.add_argument("--zero-wd-threshold", type=float, default=1e-3)
    parser.add_argument("--omega-limit", type=float, default=4000.0)
    parser.add_argument("--omega-margin", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    data = read_window(args)
    save_csv(args.output_dir, data)
    plot_window(args.output_dir, data)
    write_summary(args.output_dir, args, data)
    rclpy.shutdown()
    print(f"Saved motor_model window analysis to: {args.output_dir}")
    print(f"Summary: {args.output_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
