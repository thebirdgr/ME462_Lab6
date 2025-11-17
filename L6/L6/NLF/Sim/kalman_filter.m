% Convert to state space
sysc = ss(A, B, C, D);

sysd = c2d(sysc, Ts, 'zoh');

[Ad,Bd,Cd,Dd] = ssdata(sysd);

Qd = diag([0, Q*Ts]);
Rd = R;  P0 = diag([0.1,0.1]);
 