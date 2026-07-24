# data_bags

## Drag estimation workflows

### 1) Real-flight bag (onboard + Betaflight, IMU bias estimation)

```bash
python3 src/data_bags/identification/run_drag_identification_with_bias.py \
  --bag-path /home/fer/payload_transportation_ws/drag_model_data_correct_mass_01 \
  --robot-name eagle8 \
  --mass 0.85 \
  --kf 2.063751543951938e-06 \
  --start-time 30 \
  --speed-threshold 1.0 \
  --smooth-eps 0.05 \
  --gravity 9.8 \
  --max-samples 5000 \
  --bias-speed-threshold 0.8 \
  --bias-vertical-speed-threshold 0.8 \
  --output-dir /home/fer/payload_transportation_ws/src/data_bags/real_flight_data_identification
```

This runs both:
- onboard (`thrust_desired`) method
- Betaflight (`actuator act_motor_omega`) method
- IMU bias estimation
- RMSE comparison and saved plots in the output directory

Output files are written to:
- `.../real_flight_data_identification/onboard_bias/drag_identification_results.json`
- `.../real_flight_data_identification/betaflight_bias/drag_identification_results.json`
- `.../real_flight_data_identification/comparison/`

Each results JSON now stores the field `mass_kg`.

### 2) Simulation bag (`nmpc_no_drag_model`)

```bash
python3 src/data_bags/identification/drag_identification_from_simulation_bag.py \
  --bag-path /home/fer/payload_transportation_ws/nmpc_no_drag_model \
  --robot-name eagle11 \
  --mass 1.24 \
  --kf 2.063751543951938e-06 \
  --model linearkh \
  --start-time 0.0 \
  --speed-threshold 1.0 \
  --smooth-eps 0.05 \
  --gravity 9.8 \
  --estimate-imu-bias \
  --bias-speed-threshold 0.8 \
  --bias-vertical-speed-threshold 0.8 \
  --max-samples 5000 \
  --output-dir /home/fer/payload_transportation_ws/src/data_bags/nmpc_no_drag_model_drag_identification
```

You can use the same IMU-bias flags as needed for your dataset.

### Drag model options

Use `--model diagonal` for the purely linear model:

```text
[-d1*vx, -d2*vy, -d3*vz]
```

Use `--model linear_kh` for the linear model with the body-z horizontal-speed term:

```text
[-kdx*vx, -kdy*vy, -kdz*vz + kh*(vx^2 + vy^2)]
```

Use `--model cubic_xy` for the smooth polynomial model without `abs` or `sqrt`:

```text
[-dx1*vx - dx3*vx^3, -dy1*vy - dy3*vy^3, -dz*vz]
```
