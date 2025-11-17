%% Single-shot QP MPC to match Dorado/MIPM (validation)
clear; clc;

% ---------- System ----------
A = [ 0.9607, 0.0196,  0.1776;
     -0.0098, 0.9999, -0.0009;
      0     , 0     ,  0.8187];

B = [ 0.0185, 0.1974;
     -0.0001, 0.1390;
      0.1813, 0     ];

n = size(A,1);
m = size(B,2);

T  = 20;          % horizon = Dorado T
Np = T;

x0 = [20; 20; 20];

% ---------- Weights (same as Dorado) ----------
Q = diag([0.25, 1, 0]);
R = [0.04, 0    ;
     0   , 0.01];
P = Q;            % terminal

% ---------- Constraints (same as your Python) ----------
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

% ---------- Build Sx, Su ----------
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

% ---------- Cost: 0.5*U'HU + f'U ----------
Qbar = blkdiag(kron(eye(Np-1), Q), P);
Rbar = kron(eye(Np), R);

H = 2*(Su'*Qbar*Su + Rbar);
f = 2*(Su'*Qbar*Sx*x0);   % depends on x0

% ---------- Inequality constraints ----------
A_u = kron(eye(Np), Fu);
b_u = repmat(fu, Np, 1);

A_x_big = kron(eye(Np), Fx);
FxSu    = A_x_big * Su;
FxSx    = A_x_big * Sx;
b_x     = repmat(fx, Np, 1) - FxSx*x0;

Aineq = [A_u; FxSu];
bineq = [b_u; b_x];

% ---------- Solve the QP once (open-loop) ----------
opts = optimoptions('quadprog',['Algor' ...
    'ithm'],'interior-point-convex','Display','off');
[U_opt, ~, exitflag] = quadprog(H, f, Aineq, bineq, [], [], [], [], [], opts);
if exitflag <= 0
    error('quadprog failed');
end

% Predicted state trajectory
X_pred_vec = Sx*x0 + Su*U_opt;          % (Np*n x 1)
X_pred = reshape(X_pred_vec, n, Np)';   % Np x n  (x1...xT)

% For convenience: stack U as Np x m as well
U_pred = reshape(U_opt, m, Np)';        % Np x m
