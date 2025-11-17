function experimental_params(Results, outdir)
% Collect metrics robustly from parsim Results and then save/plot.
  if nargin < 2 || isempty(outdir)
    outdir = fullfile(pwd,'observer_results');
  end
  if ~exist(outdir,'dir'); mkdir(outdir); end

  rows = table();
  for r = 1:numel(Results)
    M = [];
    % 1) property
    if isprop(Results(r),'postMetrics')
      try, M = Results(r).postMetrics; catch, M = []; end
    end
    % 2) store
    if isempty(M)
      try, M = Results(r).get('postMetrics'); catch, M = []; end
    end
    % 3) placeholder
    if isempty(M)
      tagstr = "(missing)";
      try, tagstr = Results(r).SimulationMetadata.UserString; end
      M = struct('tag', char(string(tagstr)), ...
        'rmse_KF', NaN, 'rmse_EKF', NaN, 'rmse_UKF', NaN, ...
        'settle_KF', NaN, 'settle_EKF', NaN, 'settle_UKF', NaN, ...
        'peak_KF', NaN, 'peak_EKF', NaN, 'peak_UKF', NaN, ...
        'sigma_v', NaN, 'sigma_w', NaN, 'iQ', NaN, 'iR', NaN, 'seed', NaN, ...
        'atten_KF', NaN, 'atten_EKF', NaN, 'atten_UKF', NaN, ...
        'error', 'postMetrics not found');
    end
    rows = [rows; struct2table(M)]; %#ok<AGROW>
  end

  writetable(rows, fullfile(outdir,'summary.csv'));
  try
    plot_rmse(rows, outdir);
  catch ME
    warning('plot_rmse failed: %s', ME.message);
  end
  disp('Done. See observer_results/summary.csv and figures.');
end
