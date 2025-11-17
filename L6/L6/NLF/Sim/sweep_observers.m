function results = sweep_observers()
    % Model name
    model = 'Extended_Kalman_Filter_Simulink_Example_students';
    load_system(model);

    % --- Define sweep values (edit these) ---
    sigma_v_list = [0.01 0.05 0.10];   % measurement noise std
    sigma_w_list = [0    1e-4 1e-3];   % process noise std

    k = 0;
    results = struct([]);

    for iv = 1:numel(sigma_v_list)
        for iw = 1:numel(sigma_w_list)
            k = k + 1;

            % Push parameters into base workspace (used by the model)
            assignin('base','sigma_v', sigma_v_list(iv));
            assignin('base','sigma_w', sigma_w_list(iw));

            % Run simulation
            simOut = sim(model, ...
                'ReturnWorkspaceOutputs','on');   % so we get logsout

            % ---- Extract logged signals ----
            L = simOut.logsout;

            theta_true = L.get('Actual_theta').Values;          % adjust names if needed
            theta_KF   = L.get('Estimated_theta_KF').Values;
            theta_EKF  = L.get('Estimated_theta_EKF').Values;
            theta_UKF  = L.get('Estimated_theta_UEKF').Values;

            % Make sure time vectors line up (they usually do)
            t = theta_true.Time;
            x_true = theta_true.Data;
            x_KF   = theta_KF.Data;
            x_EKF  = theta_EKF.Data;
            x_UKF  = theta_UKF.Data;

            % ---- Compute errors / RMSE ----
            e_KF   = x_true - x_KF;
            e_EKF  = x_true - x_EKF;
            e_UKF  = x_true - x_UKF;

            RMSE_KF  = sqrt(mean(e_KF.^2));
            RMSE_EKF = sqrt(mean(e_EKF.^2));
            RMSE_UKF = sqrt(mean(e_UKF.^2));

            % Store in results struct
            results(k).sigma_v = sigma_v_list(iv);
            results(k).sigma_w = sigma_w_list(iw);
            results(k).RMSE_KF  = RMSE_KF;
            results(k).RMSE_EKF = RMSE_EKF;
            results(k).RMSE_UKF = RMSE_UKF;

            % Optional quick plot for this experiment
            figure(1); clf;
            plot(t, x_true, '-', ...
                 t, x_KF,   '--', ...
                 t, x_EKF,  '-.', ...
                 t, x_UKF,  ':');
            xlabel('time [s]');
            ylabel('\theta [rad]');
            legend('True','KF','EKF','UKF');
            title(sprintf('\\sigma_v=%.3g, \\sigma_w=%.3g', ...
                  sigma_v_list(iv), sigma_w_list(iw)));
            drawnow;
        end
    end

    % Convert to table & (optionally) save to CSV for your report
    T = struct2table(results);
    disp(T);
    writetable(T,'observer_sweep_results.csv');
end
