% Simple plot script for bag-exported MAT data
clc, clear all, close all

mat_file = 'experiment_3_betaflight_stable.mat';
if ~isfile(mat_file)
    [f, p] = uigetfile('*.mat', 'Select MAT file');
    if isequal(f, 0)
        error('No MAT file selected.');
    end
    mat_file = fullfile(p, f);
end

d = load(mat_file);

if isfield(d, 'timestamps')
    t = d.timestamps(:);
else
    t = (1:size(d.rpm, 2))';
end


%% Section to extrac the data
motors_rad_s = d.rpm;
mass = 0.85;
acceleration = d.imu_linear_acc;
force_body_frame = mass*acceleration;
thrust = d.F;

x0 = [0.1;0.1;0.1;0.1];
[x_opt_vec] = estimate_motors_parameters(force_body_frame(3, :), motors_rad_s, x0);

%% Validation
N = size(thrust,2);
ct1 = x_opt_vec(1);
ct2 = x_opt_vec(2);
ct3 = x_opt_vec(3);
ct4 = x_opt_vec(4);

for k = 1:1: N
    rad_seg = motors_rad_s(:, k);
    force_estimation(k) = ct1*rad_seg(1)*rad_seg(1) + ct2*rad_seg(2)*rad_seg(2) + ct3*rad_seg(3)*rad_seg(3) + ct4*rad_seg(4)*rad_seg(4);
end

figure('Name', 'RPM and IMU', 'Color', 'w');
subplot(3,1,1);
plot(t, d.rpm(1,:), t, d.rpm(2,:), t, d.rpm(3,:), t, d.rpm(4,:), 'LineWidth', 1.2);
grid on;
title('Motor RPM');
xlabel('Time [s]');
ylabel('RPM');
legend('m1','m2','m3','m4');

subplot(3,1,2);
plot(t, force_body_frame(1,:), t, force_body_frame(2,:), t, force_body_frame(3,:), 'LineWidth', 1.2);
grid on;
hold on
plot(t, thrust, 'LineWidth', 1.2);
plot(t, force_estimation, 'LineWidth', 1.2);
title('IMU Linear Acceleration');
xlabel('Time [s]');
ylabel('m/s^2');
legend('ax','ay','az');

subplot(3,1,3);
plot(t, d.imu_angular_velocity(1,:), t, d.imu_angular_velocity(2,:), t, d.imu_angular_velocity(3,:), 'LineWidth', 1.2);
grid on;
title('IMU Angular Velocity');
xlabel('Time [s]');
ylabel('rad/s');
legend('wx','wy','wz');
