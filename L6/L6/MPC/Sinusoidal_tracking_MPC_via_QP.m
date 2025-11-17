%% Sinusoidal tracking MPC via QP (same system as Dorado)
clear; clc;

% ---------- System ----------
A = [ 0.9607, 0.0196,  0.1776;
     -0.0098, 0.9999, -0.0009;
      0     , 0     ,  0.8187];

B = [ 0.0185, 0.1974;
     -0.0001, 0.1390;
      0.1813, 0     ];

Ts = 0.2;
n  = size(A,1);
m  = size(B,2);

% ---------- Horizons & weights (start with your Dorado values) ----------
Np = 10;                         % prediction horizon (tunable)
Q  = diag([0.25, 1, 0]);         % state weights
R  = [0.04, 0    ;
       0   , 0.01];
P  = Q;                          % terminal weight

% ---------- Constraints ----------
Fu = [ 1,  0;
      -1,  0;
       0,  1;
       0, -1];
fu = [5; 5; 10; 10];

Fx = [ 1,  0, 0;
      -1,  0, 0;
       0,  1, 0;
       0, -1, 0];
fx = [50; 0; 25; 0];

% ---------- Prediction matrices Sx, Su ----------
Sx = zeros(Np*n, n);
Su = zeros(Np*n, Np*m);

for i = 1:Np
    Sx((i-1)*n+1:i*n, :) = A^i;
    for j = 1:i
        row_idx = (i-1)*n + (1:n);
        col_idx = (j-1)*m + (1:m);
        Su(row_idx, col_idx) = A^(i-j)*B;
    end
end

Qbar = blkdiag(kron(eye(Np-1), Q), P);
Rbar = kron(eye(Np), R);
H    = 2*(Su'*Qbar*Su + Rbar);          % constant across time

% Input constraints across horizon
A_u = kron(eye(Np), Fu);
b_u = repmat(fu, Np, 1);

% State constraints across horizon
A_x_big = kron(eye(Np), Fx);
FxSu    = A_x_big * Su;
FxSx    = A_x_big * Sx;
b_x_base = repmat(fx, Np, 1);

% ---------- Sinusoidal reference (track HP only) ----------
A_ref = 15;          % amplitude of HP reference [tunable]
omega = 0.1;        % rad/s [tunable]

% ---------- Simulation settings ----------
Tstop = 40;                  % total time [s]
Tf    = round(Tstop / Ts);   % number of steps

x = [20; 20; 20];            % initial state
x_hist = zeros(n, Tf+1);
u_hist = zeros(m, Tf);
x_hist(:,1) = x;

U_prev = zeros(Np*m, 1);     % warm start

opts = optimoptions('quadprog', ...
    'Algorithm','interior-point-convex', ...
    'Display','off');

for k = 1:Tf
    t_k = (k-1)*Ts;

    % ----- build time-varying reference over horizon -----
    Rvec = zeros(Np*n,1);
    for i = 1:Np
        t_i = t_k + i*Ts;
        r_i = [A_ref * sin(omega*t_i);  % HP tracks sinusoid
               0;                       % SP → 0
               0];                      % AP → 0
        Rvec((i-1)*n+1:i*n) = r_i;
    end

    % cost term = (X - R)^T Qbar (X - R)
    % with X = Sx*x + Su*U
    v = Sx*x - Rvec;          % deviation with U = 0
    f = 2*(Su'*Qbar*v);       % linear term for quadprog

    % constraints for current x
    b_x   = b_x_base - FxSx*x;
    Aineq = [A_u; FxSu];
    bineq = [b_u; b_x];

    % ----- solve QP with warm start -----
    [U_opt, ~, exitflag] = quadprog(H, f, Aineq, bineq, [], [], [], [], U_prev, opts);
    if exitflag <= 0
        warning('quadprog failed at step %d; using previous U.', k);
        U_opt = U_prev;
    end

    u = U_opt(1:m);
    x = A*x + B*u;

    x_hist(:,k+1) = x;
    u_hist(:,k)   = u;

    % warm start for next step: shift horizon
    U_prev = [U_opt(m+1:end); U_opt(end-m+1:end)];
end

%% Plot: HP vs sinusoidal ref + inputs
t = 0:Ts:Tf*Ts;
HP_ref = A_ref * sin(omega*t);

figure;
subplot(2,1,1);
plot(t, x_hist(1,:), 'LineWidth',1.5); hold on;
plot(t, HP_ref, '--', 'LineWidth',1.2);
grid on;
xlabel('Time [s]');
ylabel('HP');
legend('HP (actual)','HP (reference)');
title('Sinusoidal tracking with constrained MPC');

subplot(2,1,2);
stairs(t(1:end-1), u_hist(1,:), 'LineWidth',1.5); hold on;
stairs(t(1:end-1), u_hist(2,:), 'LineWidth',1.5);
grid on;
xlabel('Time [s]');
ylabel('Inputs');
legend('AV','SV');
title('Inputs during sinusoidal tracking');
