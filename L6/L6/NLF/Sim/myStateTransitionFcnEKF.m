function xk1 = myStateTransitionFcnEKF(xk, uk)
% x = [theta; omega], u = torque
dt = 0.01;  g = 9.81;  L = 0.5;  m = 1.0;  b = 0.05;
th = xk(1); w = xk(2);
% pendulum dynamics: theta_dot = w
% omega_dot = -(g/L)sin(th) - (b/(m L^2)) w + (1/(m L^2)) u
dw = -(g/L)*sin(th) - (b/(m*L^2))*w + (1/(m*L^2))*uk;
xk1 = xk + dt*[w; dw];     % forward Euler
end