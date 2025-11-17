load dorado_results.mat   % gives X, U, x0, T

% X: T x n, U: T x m, x0: n x 1

k = 0:T;  % time index

figure;
subplot(2,1,1);
plot(k, [x0(1); X(:,1)], 'b-o', 'LineWidth',1.5); hold on;
plot(k, [x0(1); X_pred(:,1)], 'b--', 'LineWidth',1.5);

plot(k, [x0(2); X(:,2)], 'r-o', 'LineWidth',1.5);
plot(k, [x0(2); X_pred(:,2)], 'r--', 'LineWidth',1.5);

plot(k, [x0(3); X(:,3)], 'g-o', 'LineWidth',1.5);
plot(k, [x0(3); X_pred(:,3)], 'g--', 'LineWidth',1.5);

grid on;
xlabel('Time step k');
ylabel('State');
legend('Dorado x_0','MATLAB x_0', ...
       'Dorado x_1','MATLAB x_1', ...
       'Dorado x_2','MATLAB x_2', ...
       'Location','Best');
title('State trajectories: Dorado vs MATLAB QP');

subplot(2,1,2);
stairs(0:T-1, U(:,1), 'b-o', 'LineWidth',1.5); hold on;
stairs(0:T-1, U_pred(:,1), 'b--', 'LineWidth',1.5);

stairs(0:T-1, U(:,2), 'r-o', 'LineWidth',1.5);
stairs(0:T-1, U_pred(:,2), 'r--', 'LineWidth',1.5);

grid on;
xlabel('Time step k');
ylabel('Input');
legend('Dorado u_0','MATLAB u_0', ...
       'Dorado u_1','MATLAB u_1', ...
       'Location','Best');
title('Input trajectories: Dorado vs MATLAB QP');
