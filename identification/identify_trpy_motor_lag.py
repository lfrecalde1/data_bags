#!/usr/bin/env python3
"""Identify TRPY-to-motor dynamics from a ROS 2 bag.

The controller publishes collective thrust in ``TRPYCommand.thrust`` while the
simulator publishes actual rotor angular velocity in
``BetaFlightStates.motor``.  This script reconstructs collective thrust as

    T_beta = kf * sum(omega_i**2)

and fits the frequency response

    T_beta(s) / T_cmd(s) = K exp(-L s) / (1 + tau s).

Two collective fits are reported:

* a free first-order-plus-dead-time (FOPDT) fit; and
* a no-explicit-delay fit whose single time constant can be used directly by
  ``quadrotor_drag_controller``.

When ``AcroActuatorTelemetry`` is present, the script also fits each rotor from
the allocated motor-speed command to the BetaFlight motor-speed measurement.
This separates the physical motor pole from ROS and controller scheduling.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros_logs")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from quadrotor_msgs.msg import (
    AcroActuatorTelemetry,
    BetaFlightStates,
    TRPYCommand,
)
from rclpy.serialization import deserialize_message
from scipy.optimize import least_squares
from scipy.signal import coherence, csd, lfilter, welch


DEFAULT_KF = 2.063751543951938e-6


@dataclass(frozen=True)
class BagSignals:
    trpy_bag_ns: np.ndarray
    trpy_header_ns: np.ndarray
    trpy_thrust: np.ndarray
    beta_bag_ns: np.ndarray
    beta_header_ns: np.ndarray
    beta_motor_omega: np.ndarray
    actuator_bag_ns: np.ndarray
    actuator_header_ns: np.ndarray
    actuator_desired_force: np.ndarray
    actuator_ctrl_force: np.ndarray
    actuator_act_force: np.ndarray
    actuator_ctrl_motor_omega: np.ndarray
    actuator_act_motor_omega: np.ndarray


@dataclass(frozen=True)
class ResampledPair:
    time: np.ndarray
    input: np.ndarray
    output: np.ndarray
    rate_hz: float


def stamp_to_ns(stamp: object) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def read_bag(bag_path: Path, robot_name: str, storage_id: str) -> BagSignals:
    namespace = "/" + robot_name.strip("/")
    trpy_topic = f"{namespace}/trpy_cmd"
    beta_topic = f"{namespace}/betaflight"
    actuator_topic = f"{namespace}/actuator_wrench"

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    reader.set_filter(
        rosbag2_py.StorageFilter(
            topics=[trpy_topic, beta_topic, actuator_topic],
        )
    )

    trpy_bag_ns: list[int] = []
    trpy_header_ns: list[int] = []
    trpy_thrust: list[float] = []
    beta_bag_ns: list[int] = []
    beta_header_ns: list[int] = []
    beta_motor_omega: list[np.ndarray] = []
    actuator_bag_ns: list[int] = []
    actuator_header_ns: list[int] = []
    actuator_desired_force: list[float] = []
    actuator_ctrl_force: list[float] = []
    actuator_act_force: list[float] = []
    actuator_ctrl_motor_omega: list[np.ndarray] = []
    actuator_act_motor_omega: list[np.ndarray] = []

    while reader.has_next():
        topic, raw_message, bag_stamp_ns = reader.read_next()
        if topic == trpy_topic:
            message = deserialize_message(raw_message, TRPYCommand)
            trpy_bag_ns.append(bag_stamp_ns)
            trpy_header_ns.append(stamp_to_ns(message.header.stamp))
            trpy_thrust.append(float(message.thrust))
        elif topic == beta_topic:
            message = deserialize_message(raw_message, BetaFlightStates)
            beta_bag_ns.append(bag_stamp_ns)
            beta_header_ns.append(stamp_to_ns(message.header.stamp))
            beta_motor_omega.append(np.asarray(message.motor, dtype=float))
        elif topic == actuator_topic:
            message = deserialize_message(raw_message, AcroActuatorTelemetry)
            actuator_bag_ns.append(bag_stamp_ns)
            actuator_header_ns.append(stamp_to_ns(message.header.stamp))
            actuator_desired_force.append(float(message.desired_force_z))
            actuator_ctrl_force.append(float(message.ctrl_force_z))
            actuator_act_force.append(float(message.act_force_z))
            actuator_ctrl_motor_omega.append(
                np.asarray(message.ctrl_motor_omega, dtype=float)
            )
            actuator_act_motor_omega.append(
                np.asarray(message.act_motor_omega, dtype=float)
            )

    if not trpy_thrust:
        raise RuntimeError(f"No messages found on {trpy_topic}")
    if not beta_motor_omega:
        raise RuntimeError(f"No messages found on {beta_topic}")

    def vector_array(rows: list[np.ndarray]) -> np.ndarray:
        if not rows:
            return np.empty((0, 4), dtype=float)
        result = np.vstack(rows).astype(float)
        if result.shape[1] != 4:
            raise RuntimeError("Expected exactly four motor values per message")
        return result

    return BagSignals(
        trpy_bag_ns=np.asarray(trpy_bag_ns, dtype=np.int64),
        trpy_header_ns=np.asarray(trpy_header_ns, dtype=np.int64),
        trpy_thrust=np.asarray(trpy_thrust, dtype=float),
        beta_bag_ns=np.asarray(beta_bag_ns, dtype=np.int64),
        beta_header_ns=np.asarray(beta_header_ns, dtype=np.int64),
        beta_motor_omega=vector_array(beta_motor_omega),
        actuator_bag_ns=np.asarray(actuator_bag_ns, dtype=np.int64),
        actuator_header_ns=np.asarray(actuator_header_ns, dtype=np.int64),
        actuator_desired_force=np.asarray(actuator_desired_force, dtype=float),
        actuator_ctrl_force=np.asarray(actuator_ctrl_force, dtype=float),
        actuator_act_force=np.asarray(actuator_act_force, dtype=float),
        actuator_ctrl_motor_omega=vector_array(actuator_ctrl_motor_omega),
        actuator_act_motor_omega=vector_array(actuator_act_motor_omega),
    )


def relative_seconds(stamps_ns: np.ndarray, origin_ns: int) -> np.ndarray:
    return (stamps_ns - np.int64(origin_ns)).astype(float) * 1.0e-9


def sorted_unique(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time, kind="stable")
    time_sorted = time[order]
    values_sorted = values[order]
    unique_time, reverse_indices = np.unique(time_sorted[::-1], return_index=True)
    last_indices = time_sorted.size - 1 - reverse_indices
    chronological = np.argsort(unique_time)
    return unique_time[chronological], values_sorted[last_indices[chronological]]


def resample_pair(
    input_time: np.ndarray,
    input_values: np.ndarray,
    output_time: np.ndarray,
    output_values: np.ndarray,
    rate_hz: float,
    start_time: float | None,
    end_time: float | None,
) -> ResampledPair:
    input_time, input_values = sorted_unique(input_time, input_values)
    output_time, output_values = sorted_unique(output_time, output_values)
    start = max(float(input_time[0]), float(output_time[0]))
    stop = min(float(input_time[-1]), float(output_time[-1]))
    if start_time is not None:
        start = max(start, float(start_time))
    if end_time is not None:
        stop = min(stop, float(end_time))
    if stop - start < 10.0:
        raise RuntimeError("The selected common input/output window is shorter than 10 s")

    time = np.arange(start, stop, 1.0 / rate_hz, dtype=float)
    input_interp = np.interp(time, input_time, input_values)
    output_interp = np.interp(time, output_time, output_values)
    finite = np.isfinite(input_interp) & np.isfinite(output_interp)
    if not np.all(finite):
        time = time[finite]
        input_interp = input_interp[finite]
        output_interp = output_interp[finite]
    return ResampledPair(time, input_interp, output_interp, rate_hz)


def choose_nperseg(sample_count: int, requested: int) -> int:
    upper = min(requested, sample_count // 2)
    if upper < 256:
        raise RuntimeError("Not enough samples for frequency-domain identification")
    return 2 ** int(np.floor(np.log2(upper)))


def frequency_data(
    pair: ResampledPair,
    minimum_frequency: float,
    maximum_frequency: float,
    minimum_coherence: float,
    psd_floor_db: float,
    requested_nperseg: int,
) -> dict[str, np.ndarray | int]:
    nperseg = choose_nperseg(pair.time.size, requested_nperseg)
    noverlap = nperseg // 2
    frequency, cross_spectrum = csd(
        pair.input,
        pair.output,
        fs=pair.rate_hz,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
    )
    _, input_psd = welch(
        pair.input,
        fs=pair.rate_hz,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
    )
    _, coherence_values = coherence(
        pair.input,
        pair.output,
        fs=pair.rate_hz,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
    )
    transfer = cross_spectrum / np.maximum(input_psd, np.finfo(float).tiny)
    relative_psd_db = 10.0 * np.log10(
        input_psd / max(float(np.max(input_psd)), np.finfo(float).tiny)
        + np.finfo(float).tiny
    )
    selected = (
        (frequency >= minimum_frequency)
        & (frequency <= maximum_frequency)
        & (coherence_values >= minimum_coherence)
        & (relative_psd_db >= psd_floor_db)
        & np.isfinite(transfer)
    )
    if np.count_nonzero(selected) < 8:
        raise RuntimeError(
            "Fewer than eight informative frequency bins remain; widen the "
            "frequency/PSD limits or record a richer excitation"
        )
    return {
        "frequency": frequency,
        "transfer": transfer,
        "coherence": coherence_values,
        "input_psd": input_psd,
        "relative_psd_db": relative_psd_db,
        "selected": selected,
        "nperseg": nperseg,
    }


def fopdt_response(
    frequency: np.ndarray,
    gain: float,
    time_constant: float,
    delay: float,
) -> np.ndarray:
    angular_frequency = 2.0 * np.pi * frequency
    return gain * np.exp(-1j * angular_frequency * delay) / (
        1.0 + 1j * angular_frequency * time_constant
    )


def fit_frequency_response(
    data: dict[str, np.ndarray | int],
    fixed_delay: float | None,
    maximum_time_constant: float,
    maximum_delay: float,
) -> dict[str, float | int]:
    selected = np.asarray(data["selected"], dtype=bool)
    frequency = np.asarray(data["frequency"], dtype=float)[selected]
    measured = np.asarray(data["transfer"], dtype=complex)[selected]
    coherence_values = np.asarray(data["coherence"], dtype=float)[selected]
    input_psd = np.asarray(data["input_psd"], dtype=float)[selected]
    weights = np.sqrt(coherence_values) * np.sqrt(input_psd / np.max(input_psd))

    def complex_residual(parameters: np.ndarray) -> np.ndarray:
        if fixed_delay is None:
            gain, time_constant, delay = parameters
        else:
            gain, time_constant = parameters
            delay = fixed_delay
        modeled = fopdt_response(frequency, gain, time_constant, delay)
        residual = weights * (modeled - measured)
        return np.concatenate((residual.real, residual.imag))

    initial_time_constants = (0.01, 0.025, 0.05, 0.1)
    initial_delays = (0.0, 0.01, 0.02, 0.05)
    best_result = None
    for initial_tau in initial_time_constants:
        if fixed_delay is None:
            starts = ([1.0, initial_tau, delay] for delay in initial_delays)
            lower = np.asarray((0.5, 0.001, 0.0), dtype=float)
            upper = np.asarray((1.5, maximum_time_constant, maximum_delay), dtype=float)
        else:
            starts = ([1.0, initial_tau],)
            lower = np.asarray((0.5, 0.001), dtype=float)
            upper = np.asarray((1.5, maximum_time_constant), dtype=float)

        for start in starts:
            result = least_squares(
                complex_residual,
                x0=np.asarray(start, dtype=float),
                bounds=(lower, upper),
                max_nfev=1000,
                xtol=1.0e-12,
                ftol=1.0e-12,
                gtol=1.0e-12,
            )
            if best_result is None or result.cost < best_result.cost:
                best_result = result

    if best_result is None:
        raise RuntimeError("FOPDT optimizer did not run")
    if fixed_delay is None:
        gain, time_constant, delay = best_result.x
    else:
        gain, time_constant = best_result.x
        delay = fixed_delay
    residual = complex_residual(best_result.x)
    return {
        "gain": float(gain),
        "time_constant_s": float(time_constant),
        "delay_s": float(delay),
        "effective_low_frequency_lag_s": float(time_constant + delay),
        "weighted_complex_rmse": float(np.sqrt(np.mean(residual * residual))),
        "selected_frequency_bins": int(frequency.size),
        "minimum_selected_frequency_hz": float(np.min(frequency)),
        "maximum_selected_frequency_hz": float(np.max(frequency)),
        "mean_selected_coherence": float(np.mean(coherence_values)),
    }


def simulate_time_response(pair: ResampledPair, fit: dict[str, float | int]) -> tuple[np.ndarray, float, float]:
    gain = float(fit["gain"])
    time_constant = float(fit["time_constant_s"])
    delay = float(fit["delay_s"])
    delayed_input = np.interp(
        pair.time - delay,
        pair.time,
        pair.input,
        left=float(pair.input[0]),
    )
    offset = float(np.mean(pair.output) - gain * np.mean(delayed_input))
    target = gain * delayed_input + offset
    step = 1.0 / pair.rate_hz
    pole = float(np.exp(-step / time_constant))
    initial_condition = [pair.output[0] - (1.0 - pole) * target[0]]
    predicted, _ = lfilter(
        [1.0 - pole],
        [1.0, -pole],
        target,
        zi=initial_condition,
    )
    evaluation = pair.time >= pair.time[0] + 1.0
    rmse = float(
        np.sqrt(np.mean((predicted[evaluation] - pair.output[evaluation]) ** 2))
    )
    return predicted, offset, rmse


def consistency_metrics(signals: BagSignals, kf: float) -> dict[str, float]:
    if signals.actuator_header_ns.size == 0:
        return {}
    origin_ns = min(
        int(signals.beta_header_ns[0]),
        int(signals.actuator_header_ns[0]),
    )
    beta_time = relative_seconds(signals.beta_header_ns, origin_ns)
    actuator_time = relative_seconds(signals.actuator_header_ns, origin_ns)
    beta_motor_at_actuator = np.column_stack(
        [
            np.interp(
                actuator_time,
                beta_time,
                signals.beta_motor_omega[:, motor],
            )
            for motor in range(4)
        ]
    )
    motor_error = beta_motor_at_actuator - signals.actuator_act_motor_omega
    beta_force = kf * np.sum(beta_motor_at_actuator**2, axis=1)
    force_error = beta_force - signals.actuator_act_force
    allocation_error = (
        signals.actuator_ctrl_force - signals.actuator_desired_force
    )
    return {
        "betaflight_vs_actuator_motor_omega_rmse_rad_s": float(
            np.sqrt(np.mean(motor_error**2))
        ),
        "betaflight_vs_actuator_motor_omega_max_abs_rad_s": float(
            np.max(np.abs(motor_error))
        ),
        "betaflight_force_vs_actuator_force_rmse_n": float(
            np.sqrt(np.mean(force_error**2))
        ),
        "betaflight_force_vs_actuator_force_max_abs_n": float(
            np.max(np.abs(force_error))
        ),
        "desired_vs_allocated_force_rmse_n": float(
            np.sqrt(np.mean(allocation_error**2))
        ),
        "desired_vs_allocated_force_max_abs_n": float(
            np.max(np.abs(allocation_error))
        ),
        "allocated_force_difference_fraction_over_0p05_n": float(
            np.mean(np.abs(allocation_error) > 0.05)
        ),
    }


def plot_collective(
    output_dir: Path,
    pair: ResampledPair,
    frequency: dict[str, np.ndarray | int],
    free_fit: dict[str, float | int],
    lumped_fit: dict[str, float | int],
    lumped_prediction: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    relative_time = pair.time - pair.time[0]
    derivative_energy = np.convolve(
        np.diff(pair.input, prepend=pair.input[0]) ** 2,
        np.ones(max(1, int(5.0 * pair.rate_hz))),
        mode="same",
    )
    center = int(np.argmax(derivative_energy))
    half_window = int(5.0 * pair.rate_hz)
    zoom = slice(max(0, center - half_window), min(pair.time.size, center + half_window))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(relative_time, pair.input, label="TRPY thrust command", linewidth=0.8)
    axes[0].plot(relative_time, pair.output, label="BetaFlight motor thrust", linewidth=0.8)
    axes[0].set_xlabel("bag-relative time [s]")
    axes[0].set_ylabel("collective thrust [N]")
    axes[0].grid(True)
    axes[0].legend(loc="best")

    axes[1].plot(relative_time[zoom], pair.input[zoom], label="TRPY thrust command")
    axes[1].plot(relative_time[zoom], pair.output[zoom], label="BetaFlight motor thrust")
    axes[1].plot(
        relative_time[zoom],
        lumped_prediction[zoom],
        "--",
        label="identified lumped first-order response",
    )
    axes[1].set_xlabel("bag-relative time [s]")
    axes[1].set_ylabel("collective thrust [N]")
    axes[1].grid(True)
    axes[1].legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "trpy_to_betaflight_collective.png", dpi=180)
    plt.close(fig)

    all_frequency = np.asarray(frequency["frequency"], dtype=float)
    measured = np.asarray(frequency["transfer"], dtype=complex)
    coherence_values = np.asarray(frequency["coherence"], dtype=float)
    selected = np.asarray(frequency["selected"], dtype=bool)
    fitted_free = fopdt_response(
        all_frequency,
        float(free_fit["gain"]),
        float(free_fit["time_constant_s"]),
        float(free_fit["delay_s"]),
    )
    fitted_lumped = fopdt_response(
        all_frequency,
        float(lumped_fit["gain"]),
        float(lumped_fit["time_constant_s"]),
        0.0,
    )
    plot_limit = 1.2 * float(np.max(all_frequency[selected]))
    plot_mask = (all_frequency > 0.0) & (all_frequency <= plot_limit)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].semilogx(all_frequency[plot_mask], np.abs(measured[plot_mask]), label="measured")
    axes[0].semilogx(all_frequency[plot_mask], np.abs(fitted_free[plot_mask]), "--", label="FOPDT")
    axes[0].semilogx(
        all_frequency[plot_mask],
        np.abs(fitted_lumped[plot_mask]),
        ":",
        label="lumped first order",
    )
    axes[0].scatter(all_frequency[selected], np.abs(measured[selected]), s=8, label="fit bins")
    axes[0].set_ylabel("magnitude")
    axes[0].grid(True, which="both")
    axes[0].legend(loc="best")

    axes[1].semilogx(
        all_frequency[plot_mask],
        np.angle(measured[plot_mask]),
        label="measured",
    )
    axes[1].semilogx(
        all_frequency[plot_mask],
        np.angle(fitted_free[plot_mask]),
        "--",
        label="FOPDT",
    )
    axes[1].semilogx(
        all_frequency[plot_mask],
        np.angle(fitted_lumped[plot_mask]),
        ":",
        label="lumped first order",
    )
    axes[1].set_ylabel("phase [rad]")
    axes[1].grid(True, which="both")
    axes[1].legend(loc="best")

    axes[2].semilogx(all_frequency[plot_mask], coherence_values[plot_mask])
    axes[2].set_xlabel("frequency [Hz]")
    axes[2].set_ylabel("coherence")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(True, which="both")
    fig.tight_layout()
    fig.savefig(output_dir / "trpy_to_betaflight_frequency_fit.png", dpi=180)
    plt.close(fig)


def plot_motor_summary(output_dir: Path, motor_fits: list[dict[str, float | int]]) -> None:
    if not motor_fits:
        return
    motor = np.arange(1, len(motor_fits) + 1)
    tau_ms = 1000.0 * np.asarray([fit["time_constant_s"] for fit in motor_fits])
    delay_ms = 1000.0 * np.asarray([fit["delay_s"] for fit in motor_fits])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(motor - 0.18, tau_ms, width=0.36, label="motor pole")
    ax.bar(motor + 0.18, delay_ms, width=0.36, label="fitted delay")
    ax.set_xticks(motor)
    ax.set_xlabel("motor")
    ax.set_ylabel("identified time [ms]")
    ax.grid(True, axis="y")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "per_motor_lag_fit.png", dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag-path", required=True, type=Path)
    parser.add_argument("--robot-name", default="eagle11")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("src/data_bags/results/trpy_motor_lag"),
    )
    parser.add_argument("--storage-id", default="", help="Empty selects storage automatically")
    parser.add_argument("--kf", type=float, default=DEFAULT_KF)
    parser.add_argument("--rate-hz", type=float, default=240.0)
    parser.add_argument("--start-time", type=float, default=None)
    parser.add_argument("--end-time", type=float, default=None)
    parser.add_argument("--minimum-frequency", type=float, default=0.05)
    parser.add_argument("--collective-maximum-frequency", type=float, default=4.0)
    parser.add_argument("--motor-maximum-frequency", type=float, default=20.0)
    parser.add_argument("--minimum-coherence", type=float, default=0.90)
    parser.add_argument("--psd-floor-db", type=float, default=-50.0)
    parser.add_argument("--nperseg", type=int, default=8192)
    parser.add_argument("--maximum-time-constant", type=float, default=0.2)
    parser.add_argument("--maximum-delay", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.kf <= 0.0 or args.rate_hz <= 0.0:
        raise ValueError("--kf and --rate-hz must be positive")
    bag_path = args.bag_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    signals = read_bag(bag_path, args.robot_name, args.storage_id)
    bag_origin_ns = min(int(signals.trpy_bag_ns[0]), int(signals.beta_bag_ns[0]))
    trpy_bag_time = relative_seconds(signals.trpy_bag_ns, bag_origin_ns)
    beta_bag_time = relative_seconds(signals.beta_bag_ns, bag_origin_ns)
    beta_force = args.kf * np.sum(signals.beta_motor_omega**2, axis=1)
    collective_pair = resample_pair(
        trpy_bag_time,
        signals.trpy_thrust,
        beta_bag_time,
        beta_force,
        args.rate_hz,
        args.start_time,
        args.end_time,
    )
    collective_frequency = frequency_data(
        collective_pair,
        args.minimum_frequency,
        args.collective_maximum_frequency,
        args.minimum_coherence,
        args.psd_floor_db,
        args.nperseg,
    )
    collective_fopdt = fit_frequency_response(
        collective_frequency,
        fixed_delay=None,
        maximum_time_constant=args.maximum_time_constant,
        maximum_delay=args.maximum_delay,
    )
    collective_lumped = fit_frequency_response(
        collective_frequency,
        fixed_delay=0.0,
        maximum_time_constant=args.maximum_time_constant,
        maximum_delay=args.maximum_delay,
    )
    lumped_prediction, lumped_offset, lumped_time_rmse = simulate_time_response(
        collective_pair,
        collective_lumped,
    )
    collective_lumped["steady_offset_n"] = lumped_offset
    collective_lumped["time_domain_rmse_n"] = lumped_time_rmse

    received_command_fopdt: dict[str, float | int] = {}
    received_command_lumped: dict[str, float | int] = {}
    motor_fits: list[dict[str, float | int]] = []
    if signals.actuator_header_ns.size:
        sim_origin_ns = min(
            int(signals.beta_header_ns[0]),
            int(signals.actuator_header_ns[0]),
        )
        beta_sim_time = relative_seconds(signals.beta_header_ns, sim_origin_ns)
        actuator_sim_time = relative_seconds(
            signals.actuator_header_ns,
            sim_origin_ns,
        )
        received_pair = resample_pair(
            actuator_sim_time,
            signals.actuator_desired_force,
            beta_sim_time,
            beta_force,
            args.rate_hz,
            args.start_time,
            args.end_time,
        )
        received_frequency = frequency_data(
            received_pair,
            args.minimum_frequency,
            args.collective_maximum_frequency,
            args.minimum_coherence,
            args.psd_floor_db,
            args.nperseg,
        )
        received_command_fopdt = fit_frequency_response(
            received_frequency,
            fixed_delay=None,
            maximum_time_constant=args.maximum_time_constant,
            maximum_delay=args.maximum_delay,
        )
        received_command_lumped = fit_frequency_response(
            received_frequency,
            fixed_delay=0.0,
            maximum_time_constant=args.maximum_time_constant,
            maximum_delay=args.maximum_delay,
        )

        for motor in range(4):
            motor_pair = resample_pair(
                actuator_sim_time,
                signals.actuator_ctrl_motor_omega[:, motor],
                beta_sim_time,
                signals.beta_motor_omega[:, motor],
                args.rate_hz,
                args.start_time,
                args.end_time,
            )
            motor_frequency = frequency_data(
                motor_pair,
                args.minimum_frequency,
                args.motor_maximum_frequency,
                args.minimum_coherence,
                args.psd_floor_db,
                args.nperseg,
            )
            motor_fit = fit_frequency_response(
                motor_frequency,
                fixed_delay=None,
                maximum_time_constant=args.maximum_time_constant,
                maximum_delay=args.maximum_delay,
            )
            motor_fit["motor"] = motor + 1
            motor_fits.append(motor_fit)

    motor_summary: dict[str, float] = {}
    if motor_fits:
        motor_tau = np.asarray(
            [fit["time_constant_s"] for fit in motor_fits],
            dtype=float,
        )
        motor_delay = np.asarray(
            [fit["delay_s"] for fit in motor_fits],
            dtype=float,
        )
        motor_summary = {
            "mean_time_constant_s": float(np.mean(motor_tau)),
            "std_time_constant_s": float(np.std(motor_tau)),
            "mean_delay_s": float(np.mean(motor_delay)),
            "std_delay_s": float(np.std(motor_delay)),
            "mean_effective_low_frequency_lag_s": float(
                np.mean(motor_tau + motor_delay)
            ),
        }

    trpy_header_delta = np.diff(signals.trpy_header_ns).astype(float) * 1.0e-9
    beta_header_delta = np.diff(signals.beta_header_ns).astype(float) * 1.0e-9
    header_time_bases_match = bool(
        signals.trpy_header_ns.size
        and signals.beta_header_ns.size
        and abs(
            float(signals.trpy_header_ns[0] - signals.beta_header_ns[0])
            * 1.0e-9
        )
        < 10.0
    )
    results = {
        "bag_path": str(bag_path),
        "robot_name": args.robot_name,
        "kf_n_per_rad_s_squared": float(args.kf),
        "time_basis": {
            "collective_fit": "rosbag record timestamps",
            "telemetry_and_motor_fits": "message header simulation timestamps",
            "trpy_and_betaflight_header_time_bases_match": header_time_bases_match,
            "trpy_median_header_period_s": float(np.median(trpy_header_delta)),
            "betaflight_median_header_period_s": float(np.median(beta_header_delta)),
        },
        "samples": {
            "trpy": int(signals.trpy_thrust.size),
            "betaflight": int(signals.beta_motor_omega.shape[0]),
            "actuator_telemetry": int(signals.actuator_desired_force.size),
            "collective_resampled": int(collective_pair.time.size),
        },
        "collective_trpy_to_betaflight": {
            "free_fopdt": collective_fopdt,
            "lumped_first_order": collective_lumped,
        },
        "collective_received_trpy_to_betaflight": {
            "free_fopdt": received_command_fopdt,
            "lumped_first_order": received_command_lumped,
        },
        "per_motor_ctrl_to_betaflight": motor_fits,
        "per_motor_summary": motor_summary,
        "telemetry_consistency": consistency_metrics(signals, args.kf),
        "recommended_controller_thrust_time_constant_s": float(
            collective_lumped["time_constant_s"]
        ),
        "interpretation": (
            "Use the lumped no-explicit-delay time constant in the current "
            "controller. Treat free tau and delay separately only when the "
            "input has enough high-frequency excitation to identify both."
        ),
    }

    results_path = output_dir / "lag_identification_results.json"
    with results_path.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)

    plot_collective(
        output_dir,
        collective_pair,
        collective_frequency,
        collective_fopdt,
        collective_lumped,
        lumped_prediction,
    )
    plot_motor_summary(output_dir, motor_fits)

    print(f"Read {bag_path}")
    print(
        "Collective free FOPDT: "
        f"tau={1000.0 * float(collective_fopdt['time_constant_s']):.3f} ms, "
        f"delay={1000.0 * float(collective_fopdt['delay_s']):.3f} ms, "
        f"K={float(collective_fopdt['gain']):.6f}"
    )
    print(
        "Controller lumped first order: "
        f"tau={1000.0 * float(collective_lumped['time_constant_s']):.3f} ms, "
        f"K={float(collective_lumped['gain']):.6f}"
    )
    if motor_summary:
        print(
            "Per-motor mean: "
            f"tau={1000.0 * motor_summary['mean_time_constant_s']:.3f} ms, "
            f"delay={1000.0 * motor_summary['mean_delay_s']:.3f} ms"
        )
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
