# Quadrotor drag identification from ROS 2 bags

This package estimates a mass-normalized aerodynamic drag model from synchronized
odometry, IMU, and thrust data. It supports:

- simulation bags with motor angular velocity in `AcroActuatorTelemetry`;
- real-world MCAP bags with onboard commanded thrust;
- real-world MCAP bags with Betaflight motor angular velocity; and
- a real-world comparison run using both thrust sources.

Run the Python files directly from the workspace root. The installed `ros2 run`
entry points should not be relied on until the package layout is corrected.

## 1. Set up the environment

From the workspace root:

```bash
cd /home/fer/PHD_RESEARCH/payload_transportation_ws_kilted
source /opt/ros/kilted/setup.bash
source install/setup.bash
```

The ROS environment must contain `rosbag2_py`, the standard ROS message packages,
and `quadrotor_msgs`. The Python dependencies are:

```bash
python3 -m pip install numpy scipy matplotlib casadi mcap mcap-ros2-support
```

`mcap` and `mcap-ros2-support` are required by the real-world readers. The
simulation reader uses `rosbag2_py` instead.

## 2. What must be in a bag

Inspect every bag before fitting:

```bash
ros2 bag info /absolute/path/to/bag
```

The topic names below are generated from `--robot-name`. Use the topic override
arguments when a recording uses different names.

### Simulation bag

| Default topic | Required message | Data used |
| --- | --- | --- |
| `/<robot>/odom` | `nav_msgs/msg/Odometry` | world-frame velocity and attitude |
| `/<robot>/imu` | `sensor_msgs/msg/Imu` | body-frame linear acceleration |
| `/<robot>/actuator_wrench` | `quadrotor_msgs/msg/AcroActuatorTelemetry` | `act_motor_omega` |

The simulation reader computes total thrust as:

```text
T = kf * sum(omega_i^2)
```

Therefore `omega_i` must be in rad/s and `kf` must be in `N/(rad/s)^2`.

### Real-world bag

Both real-world methods require:

| Default topic | Required message | Data used |
| --- | --- | --- |
| `/<robot>/odom` | `nav_msgs/msg/Odometry` | world-frame velocity and attitude |
| `/<robot>/imu` | `sensor_msgs/msg/Imu` | body-frame linear acceleration |

Choose one or both thrust sources:

| Method | Default topic | Required message/field | Force reconstruction |
| --- | --- | --- | --- |
| Onboard | `/<robot>/onboard` | `quadrotor_msgs/msg/BetaFlightOnboardControl.thrust_desired` | `T = -mass * thrust_desired` |
| Betaflight | `/<robot>/betaflight` | `quadrotor_msgs/msg/BetaFlightStates.motor[0:4]` in rad/s | `T = kf * sum(omega_i^2)` |

The combined real-world runner requires all four topics: odometry, IMU, onboard,
and Betaflight. Use an individual reader if the bag contains only one thrust
source.

## 3. Simulation bags

### Storage-format note

The current simulation reader explicitly opens bags as SQLite3 in
`drag_identification_from_simulation_bag.py`:

```python
StorageOptions(uri=str(bag_path), storage_id="sqlite3")
```

This works for SQLite3 bags. For an MCAP bag, including
`drag_identification_01`, change that line to use ROS storage auto-detection:

```python
StorageOptions(uri=str(bag_path), storage_id="")
```

An explicit `storage_id="mcap"` also works for MCAP, but the empty value supports
both formats. If this is not changed, the reader will report that it cannot open
the MCAP bag with the SQLite3 plugin.

### Run `drag_identification_01`

The bag in this workspace contains the default `eagle11` simulation topics. The
following command fits the full model over the complete recording:

```bash
python3 src/data_bags/identification/drag_identification_from_simulation_bag.py \
  --bag-path /home/fer/PHD_RESEARCH/payload_transportation_ws_kilted/drag_identification_01 \
  --robot-name eagle11 \
  --mass 1.24 \
  --kf 2.063751543951938e-06 \
  --model full \
  --start-time 0.0 \
  --speed-threshold 1.0 \
  --smooth-eps 0.05 \
  --gravity 9.81 \
  --estimate-imu-bias \
  --bias-speed-threshold 0.8 \
  --bias-vertical-speed-threshold 0.8 \
  --output-dir src/data_bags/results/drag_identification_01/full
```

The mass and `kf` above are experiment parameters, not universal constants.
Replace them if the simulated vehicle configuration differs.

For a quick trial, add `--max-samples 5000`. For the final estimate, omit that
option or use enough samples to preserve the entire velocity range. Sampling is
performed before the speed mask, so a small sample cap can remove useful
high-speed data.

For custom simulation topic names, add for example:

```bash
  --odom-topic /vehicle/odom \
  --imu-topic /vehicle/imu \
  --actuator-topic /vehicle/actuator_wrench
```

### Identify TRPY-to-motor lag

Use `identify_trpy_motor_lag.py` to identify the actuator dynamics seen by a
controller that publishes collective thrust and receives BetaFlight motor
speed. The script reconstructs

```text
T_beta = kf * sum(omega_i^2)
```

and fits both a free first-order-plus-dead-time model and a lumped first-order
model with no explicit delay. The latter matches the model used by
`quadrotor_drag_controller`.

```bash
python3 src/data_bags/identification/identify_trpy_motor_lag.py \
  --bag-path /home/fer/PHD_RESEARCH/payload_transportation_ws_kilted/drag_identification_01 \
  --robot-name eagle11 \
  --kf 2.063751543951938e-06 \
  --output-dir src/data_bags/results/drag_identification_01/lag
```

For `drag_identification_01`, the fit gives:

| Model | Gain | Pole | Delay | Pole + delay |
| --- | ---: | ---: | ---: | ---: |
| TRPY to BetaFlight, free FOPDT | 1.00055 | 24.79 ms | 1.72 ms | 26.51 ms |
| TRPY to BetaFlight, controller-compatible | 1.00106 | 26.52 ms | fixed to 0 | 26.52 ms |
| Mean of four allocated motor-speed fits | approximately 1 | 24.88 ms | 2.20 ms | 27.08 ms |

The direct TRPY/BetaFlight fit uses rosbag record timestamps because these two
message headers use different time bases in this recording. Per-motor fits use
the common simulation timestamps in BetaFlight and actuator telemetry. The
identified 26.52 ms lumped value is the appropriate starting point for the
current controller's `thrust_time_constant` parameter.

Although the actuator XML requests an 18 ms delay, that delay is not present as
a separate end-to-end dead time in this bag. Do not add 18 ms to the identified
pole without first verifying the response in a dedicated step or multisine
recording.

## 4. Real-world bags

Use data collected in calm air when possible. Wind makes the fitted drag depend
on air-relative velocity, while this implementation uses odometry velocity.
Payload motion, cable tension, contact, and other unmodeled forces can also be
absorbed into the estimated drag coefficients.

Use the measured all-up flight mass. For the Betaflight method, use a thrust
coefficient calibrated for the real motors, propellers, battery condition, and
the motor-speed units recorded in the bag. A simulation `kf` should not be copied
to real data unless those conventions and calibrations match.

### A. Compare onboard and Betaflight thrust

Use this when the bag has both `/<robot>/onboard` and `/<robot>/betaflight`:

```bash
python3 src/data_bags/identification/run_drag_identification_with_bias.py \
  --bag-path /absolute/path/to/real_flight_bag \
  --robot-name eagle8 \
  --mass 0.85 \
  --kf 2.063751543951938e-06 \
  --model linear_kh \
  --start-time 0.0 \
  --speed-threshold 1.0 \
  --smooth-eps 0.05 \
  --gravity 9.81 \
  --max-samples 5000 \
  --bias-speed-threshold 0.8 \
  --bias-vertical-speed-threshold 0.8 \
  --output-dir src/data_bags/results/real_flight_both_sources
```

This runner always enables IMU-bias estimation and creates:

```text
real_flight_both_sources/
├── onboard_bias/
├── betaflight_bias/
└── comparison/
```

It assumes the default topic names and does not expose topic overrides. If the
bag uses custom topic names, run the two readers separately.

### B. Onboard thrust only

```bash
python3 src/data_bags/identification/drag_identification_from_onboard.py \
  --bag-path /absolute/path/to/real_flight_bag \
  --robot-name eagle8 \
  --mass 0.85 \
  --model linear_kh \
  --start-time 0.0 \
  --speed-threshold 1.0 \
  --gravity 9.81 \
  --estimate-imu-bias \
  --bias-speed-threshold 0.8 \
  --bias-vertical-speed-threshold 0.8 \
  --output-dir src/data_bags/results/real_flight_onboard
```

Available overrides are `--odom-topic`, `--imu-topic`, and `--onboard-topic`.

### C. Betaflight motor speed only

```bash
python3 src/data_bags/identification/drag_identification_from_betaflight.py \
  --bag-path /absolute/path/to/real_flight_bag \
  --robot-name eagle8 \
  --mass 0.85 \
  --kf 2.063751543951938e-06 \
  --model linear_kh \
  --start-time 0.0 \
  --speed-threshold 1.0 \
  --gravity 9.81 \
  --estimate-imu-bias \
  --bias-speed-threshold 0.8 \
  --bias-vertical-speed-threshold 0.8 \
  --output-dir src/data_bags/results/real_flight_betaflight
```

Available overrides are `--odom-topic`, `--imu-topic`, and
`--betaflight-topic`.

The real-world readers accept either a direct `.mcap` file or a directory. When
a directory is supplied, the first `.mcap` file in it is selected.

## 5. IMU convention and bias

By default, the scripts assume `sensor_msgs/Imu.linear_acceleration` is
accelerometer specific force, which is the normal convention. In this mode, the
measured mass-normalized drag is reconstructed as:

```text
a_drag_world = R_world_body * a_imu_body
               - (T / mass) * R_world_body * e_z
```

Do not add `--imu-is-kinematic-acceleration` for a normal physical IMU. Use it
only if the recorded field is already true kinematic acceleration; in that mode
the solver adds gravity before subtracting thrust.

Bias options are:

- `--estimate-imu-bias`: estimate a constant body-frame bias from low-speed
  samples;
- `--imu-bias BX BY BZ`: subtract a known fixed bias in `m/s^2`; or
- neither option: use the IMU values unchanged.

Bias estimation happens after `--start-time` and `--end-time` are applied. Make
sure that interval contains steady hover or other low-speed data. If no bias
samples are found, increase `--bias-speed-threshold` and
`--bias-vertical-speed-threshold`, or select an interval containing hover.

## 6. Drag models

All expressions below are body-frame drag accelerations, not forces in newtons.
The velocity components are also in the body frame.

### `diagonal`

```text
[-d1*vx, -d2*vy, -d3*vz]
```

This is the simplest model and is useful as a baseline.

### `linear_kh` or `linearkh`

```text
[-kdx*vx, -kdy*vy, -kdz*vz + kh*(vx^2 + vy^2)]
```

Use this when the coefficients must match the current linear drag parameter
layout used by the NMPC code.

### `cubic_xy`

```text
[-dx1*vx - dx3*vx^3,
 -dy1*vy - dy3*vy^3,
 -dz*vz]
```

This captures stronger horizontal drag at high speed without an absolute-value
term.

### `full`

```text
[-kx1*vx - kx2*vx*sqrt(vx^2 + eps^2),
 -ky1*vy - ky2*vy*sqrt(vy^2 + eps^2),
 -kz1*vz - kz2*vz*sqrt(vz^2 + eps^2) + kh*(vx^2 + vy^2)]
```

This is the most expressive available model and is a good choice when a bag has
broad excitation across the velocity range. `--smooth-eps` controls the smooth
approximation around zero velocity.

Linear coefficients have units of `1/s`, quadratic coefficients and `kh` have
units of `1/m`, and cubic coefficients have units of `s/m^2`.

## 7. Selecting data for a fit

- Use `--start-time` and `--end-time` to remove takeoff, landing, impacts,
  contacts, and known estimator transients.
- `--speed-threshold` is a lower threshold on horizontal body speed. It is not a
  maximum-speed filter.
- Use `--stride N` to keep every Nth synchronized sample.
- Use `--max-samples N` for fast iterations. The retained samples are selected
  uniformly after synchronization but before the speed threshold is applied.
- Record motion in both positive and negative body-x/body-y directions and, when
  vertical terms matter, excite body-z velocity as well.
- Avoid fitting a high-order model when the data does not excite all of its
  terms. More parameters do not compensate for a narrow speed range.

## 8. Outputs and validation

Each individual run writes:

- `drag_identification_results.json`: parameters, mass, sample counts, bias,
  solver status, and full/fit RMSE;
- `drag_identification_results.mat`: synchronized signals and model arrays;
- `drag_world_measured_vs_model.{png,pdf}`;
- `drag_model_residuals.{png,pdf}`;
- `body_frame_velocity.{png,pdf}`;
- `drag_body_velocity_vs_drag.{png,pdf}`; and
- `fit_sample_speed_window.{png,pdf}`.

Before using the coefficients, check:

1. `ipopt_return_status` is `Solve_Succeeded`.
2. `samples_used` is large enough and the speed-window plot covers the intended
   flight envelope.
3. The measured and modeled drag have the same trend in all axes.
4. Residuals do not show a strong velocity-dependent pattern.
5. No coefficient is unexpectedly pinned at the solver bounds (`0` or `100`).
6. Around hover, reconstructed thrust is physically consistent with `mass * g`.
7. The chosen model also performs well on a separate validation bag. Compare
   `fit_rmse_world_norm`, but do not choose a model using RMSE alone.

## 9. Using the result in the controller

The fitted values are accelerations per velocity term. Copy only coefficients
whose model definition matches the controller implementation. The current NMPC
path is structured around the `linear_kh` parameter names (`kdx`, `kdy`, `kdz`,
`kh`); a `full` or `cubic_xy` result cannot be pasted into it without changing
the controller model and regenerating the Acados solver.

Also verify the controller's use of every parameter before deployment. In the
current NMPC implementation, `kh` is read from the parameter set but is not
applied in the drag expression, so changing it alone will not alter the
controller dynamics.

## 10. Common failures

- `No samples satisfy body horizontal speed ...`: lower
  `--speed-threshold` or select a segment with faster motion.
- `No samples available for IMU bias estimation`: include hover in the selected
  interval or relax the two bias thresholds.
- Zero messages for a required topic: check `ros2 bag info`, `--robot-name`, and
  the topic override arguments.
- MCAP opened with the SQLite3 plugin: apply the storage auto-detection change
  in the simulation section.
- `ModuleNotFoundError: mcap` or `mcap_ros2`: install `mcap` and
  `mcap-ros2-support` in the same Python environment used to launch the scripts.
- Deserialization errors for `quadrotor_msgs`: source
  `/opt/ros/kilted/setup.bash` and this workspace's `install/setup.bash` before
  running the reader.
