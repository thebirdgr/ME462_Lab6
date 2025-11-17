%% Dorado / Franklin MPC example implemented as a QP in MATLAB
clear; clc;

% -------------------------------------------------------
% System from Franklin et al. (same as your MPC toolbox setup)
% -------------------------------------------------------
A = [ 0.9607, 0.0196,  0.1776;
     -0.0098, 0.9999, -0.0009;
      0     , 0     ,  0.8187];

B = [ 0.0185, 0.1974;
     -0.0001, 0.1390;
      0.1813, 0     ];

C = eye(3);        % not explicitly needed in QP
Ts = 0.2;

n = size(A,1);     % number of states (3)
m = size(B,2);     % number of inputs (2)

% -------------------------------------------------------
% Horizons and cost weights – match Dorado/Python setup
% -------------------------------------------------------
% Np = 5;            % shorter horizon
Np = 10;           % prediction horizon (same as MPC toolbox code) default
% Np = 20;           % Longer Horizon


% Q = diag([0.25, 1, 0]);   % state penalty default
R = [0.04, 0    ;
     0   , 0.01];
% Q = diag([2, 1, 0]);    % heavier HP weight
% R = 0.5 * R;            % cheaper control
Q = diag([0.5, 0.5, 0]); % smaller state weights
R = 2 * R;               % more penalty on inputs

P = zeros(3);                     % terminal weight (can also tune separately)

% -------------------------------------------------------
% Constraints – same as your MIPM / toolbox example
% -------------------------------------------------------
% Input constraints
Fu = [ 1,  0;
      -1,  0;
       0,  1;
       0, -1];
fu = [ 5;
       5;
      10;
      10];

% State constraints (on HP, SP)
Fx = [ 1,  0, 0;
      -1,  0, 0;
       0,  1, 0;
       0, -1, 0];
fx = [50;
       0;
      25;
       0];

% -------------------------------------------------------
% Build prediction matrices Sx, Su:
%   X = Sx*x0 + Su*U
%   X = [x(1); x(2); ...; x(Np)]  stacked
%   U = [u(0); u(1); ...; u(Np-1)] stacked
% -------------------------------------------------------
Sx = zeros(Np*n, n);
Su = zeros(Np*n, Np*m);

for i = 1:Np
    % x(i) contribution from x0
    Sx((i-1)*n+1:i*n, :) = A^i;
    
    for j = 1:i
        % Contribution of u(j-1) to x(i): A^(i-j)*B*u(j-1)
        row_idx = (i-1)*n + (1:n);
        col_idx = (j-1)*m + (1:m);
        Su(row_idx, col_idx) = A^(i-j) * B;
    end
end

% -------------------------------------------------------
% Quadratic cost:
%   J = sum x_k^T Q x_k + u_k^T R u_k + x_Np^T P x_Np
%   => 0.5*U'HU + f'U   in quadprog form
% -------------------------------------------------------
Qbar = blkdiag(kron(eye(Np-1), Q), P);  % (Np*n x Np*n)
Rbar = kron(eye(Np), R);                % (Np*m x Np*m)

H = 2 * (Su' * Qbar * Su + Rbar);

% -------------------------------------------------------
% Constraints in terms of U:
%
% Inputs: Fu * u_k <= fu   for each k
% => (I ⊗ Fu) * U <= (1 ⊗ fu)
% States: Fx * x_k <= fx for k=1..Np
% with x_k from X = Sx*x0 + Su*U
% => (I⊗Fx)*Su*U <= (1⊗fx) - (I⊗Fx)*Sx*x0
% -------------------------------------------------------
A_u = kron(eye(Np), Fu);   % input constraints across horizon
b_u = repmat(fu, Np, 1);

A_x_big = kron(eye(Np), Fx);
FxSu    = A_x_big * Su;
FxSx    = A_x_big * Sx;
b_x_base = repmat(fx, Np, 1);

% Full inequality matrix (Aineq*U <= bineq) will be built per step

%% Receding-horizon simulation

Tstop = 30;                  % [s] (same as your toolbox sim)
Tf    = round(Tstop / Ts);   % number of steps

x = [20; 20; 20];            % initial state (same as your MIPM)
x_hist = zeros(n, Tf+1);
u_hist = zeros(m, Tf);
x_hist(:,1) = x;

% Warm start: initial guess for U is zeros
U_prev = zeros(Np*m, 1);

opts = optimoptions('quadprog', ...
    'Algorithm', 'interior-point-convex', ...
    'Display', 'off');

for k = 1:Tf
    % Cost linear term f depends on current x0
    f = 2 * (Su' * Qbar * (Sx * x));
    
    % State-related constraint RHS
    b_x = b_x_base - FxSx * x;
    
    Aineq = [A_u; FxSu];
    bineq = [b_u; b_x];
    
    % Solve the QP
    [U_opt, ~, exitflag] = quadprog(H, f, Aineq, bineq, [], [], [], [], U_prev, opts);
    if exitflag <= 0
        warning('quadprog failed at step %d, using previous U.', k);
        U_opt = U_prev;
    end
    
    u = U_opt(1:m);      % first input to apply
    x = A*x + B*u;       % propagate system
    
    x_hist(:,k+1) = x;
    u_hist(:,k)   = u;
    
    % Warm start for next iteration: shift sequence
    U_shifted = [U_opt(m+1:end); U_opt(end-m+1:end)];
    U_prev = U_shifted;
end

% -------------------------------------------------------
% Plot (for comparison with Dorado/MIPM or toolbox MPC)
% -------------------------------------------------------
t = 0:Ts:Tf*Ts;

figure;
subplot(2,1,1);
plot(t, x_hist(1,:), 'LineWidth', 1.5); hold on;
plot(t, x_hist(2,:), 'LineWidth', 1.5);
plot(t, x_hist(3,:), 'LineWidth', 1.5);
grid on;
xlabel('Time [s]');
ylabel('States');
legend('HP','SP','AP');
title('Smoother Control State trajectories (MATLAB QP MPC)');

subplot(2,1,2);
stairs(t(1:end-1), u_hist(1,:), 'LineWidth', 1.5); hold on;
stairs(t(1:end-1), u_hist(2,:), 'LineWidth', 1.5);
grid on;
xlabel('Time [s]');
ylabel('Inputs');
legend('AV','SV');
title('Smoother Control Control inputs (MATLAB QP MPC, warm-started)');
