#!/usr/bin/env python3
"""Run both onboard and Betaflight drag estimations with IMU bias estimation and compare."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ONBOARD_SCRIPT = ROOT / "identification" / "drag_identification_from_onboard.py"
BETAFLIGHT_SCRIPT = ROOT / "identification" / "drag_identification_from_betaflight.py"
COMPARE_SCRIPT = ROOT / "identification" / "compare_onboard_vs_betaflight_drag.py"


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    result = subprocess.run(cmd, check=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run onboard and Betaflight-based drag identification with IMU bias estimation."
    )
    parser.add_argument("--bag-path", required=True, help="Bag directory or .mcap file.")
    parser.add_argument("--robot-name", default="eagle8")
    parser.add_argument("--mass", type=float, default=0.85)
    parser.add_argument("--kf", type=float, default=2.063751543951938e-06, help="Used by Betaflight identification.")
    parser.add_argument(
        "--model",
        default="linear_kh",
        choices=["diagonal", "cubic_xy", "full", "linearkh", "linear_kh"],
    )
    parser.add_argument("--start-time", type=float, default=30.0)
    parser.add_argument("--end-time", type=float, default=None)
    parser.add_argument("--speed-threshold", type=float, default=1.0)
    parser.add_argument("--smooth-eps", type=float, default=0.05)
    parser.add_argument("--gravity", type=float, default=9.8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--bias-speed-threshold", type=float, default=0.8)
    parser.add_argument("--bias-vertical-speed-threshold", type=float, default=0.8)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "real_flight_drag_identification" / "drag_model_data_correct_mass_01_bias_with_onboard_betaflight"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    onboard_out = output_dir / "onboard_bias"
    betaflight_out = output_dir / "betaflight_bias"
    compare_out = output_dir / "comparison"

    common_args = [
        f"--bag-path={args.bag_path}",
        f"--robot-name={args.robot_name}",
        f"--mass={args.mass}",
        f"--model={args.model}",
        f"--start-time={args.start_time}",
        f"--gravity={args.gravity}",
        f"--speed-threshold={args.speed_threshold}",
        f"--smooth-eps={args.smooth_eps}",
        f"--stride={args.stride}",
        f"--max-samples={args.max_samples}",
        f"--estimate-imu-bias",
        f"--bias-speed-threshold={args.bias_speed_threshold}",
        f"--bias-vertical-speed-threshold={args.bias_vertical_speed_threshold}",
    ]
    if args.end_time is not None:
        common_args.append(f"--end-time={args.end_time}")

    # Onboard command (force from thrust_desired)
    onboard_cmd = [
        sys.executable,
        str(ONBOARD_SCRIPT),
        *common_args,
        f"--output-dir={onboard_out}",
    ]
    _run(onboard_cmd)

    # Betaflight command (force from radial speed + kf)
    betaflight_cmd = [
        sys.executable,
        str(BETAFLIGHT_SCRIPT),
        *common_args,
        f"--kf={args.kf}",
        f"--output-dir={betaflight_out}",
    ]
    _run(betaflight_cmd)

    # Compare JSON results and generate RMSE comparison plots
    compare_cmd = [
        sys.executable,
        str(COMPARE_SCRIPT),
        f"--onboard-result={onboard_out / 'drag_identification_results.json'}",
        f"--betaflight-result={betaflight_out / 'drag_identification_results.json'}",
        f"--output-dir={compare_out}",
    ]
    _run(compare_cmd)

    print(f"\nDone. Outputs:")
    print(f"  onboard  : {onboard_out}")
    print(f"  betaflight: {betaflight_out}")
    print(f"  comparison: {compare_out}")


if __name__ == "__main__":
    main()
