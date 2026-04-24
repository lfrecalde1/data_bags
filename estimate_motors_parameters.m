function [x_opt_vec]= estimate_motors_parameters(force_cmd, motors_rpm, x0)

addpath('/home/fer/casadi-3.6.7-linux64-matlab2018b');
import casadi.*;

%% Convert to double precision if not already
force_cmd = double(force_cmd);


motors_rpm = double(motors_rpm);

N = size(force_cmd,2);
assert(size(motors_rpm,2) == N, 'pts1 and pts2 must have the same number of points.');

%% Decision variable
x = SX.sym('ct', 4, 1);

ct1 = x(1);
ct2 = x(2);
ct3 = x(3);
ct4 = x(4);


%% Build the sum-of-squared-reprojection-errors cost
cost = 0;
for i = 1:N
    rad_seg =  motors_rpm(:, i);
    force_estimation = ct1*rad_seg(1)*rad_seg(1) + ct2*rad_seg(2)*rad_seg(2) + ct3*rad_seg(3)*rad_seg(3) + ct4*rad_seg(4)*rad_seg(4);
      
    forces_torques_estimation = force_estimation;
    forces_torques_real = force_cmd(i);
    I = 1;
    error = forces_torques_real - forces_torques_estimation;
    cost = cost + error'*I*error;
end

%% Define the NLP (no constraints g(x) in this basic example)
nlp = struct('x', x, 'f', cost);

%% IPOPT solver options (you can tune these as needed)
opts = struct;
opts.print_time = 0;
opts.ipopt.print_level = 3;  % 0..12. Higher -> more verbose

%% Create the CasADi solver using 'ipopt'
solver = nlpsol('solver', 'ipopt', nlp, opts);

x0 = reshape(x0, 4, 1);

%% Solve
sol = solver('x0', x0);

%% Extract the solution
x_opt_vec = full(sol.x);  % Convert CasADi object to a numeric array
end