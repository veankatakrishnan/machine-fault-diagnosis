    %% ===============================
%  Normalize Entire CWRU Dataset
%  Using Saved mu, sigma (z-score)
%  ===============================
clc; clear; close all;
format long g;

% === Load scaling and label mapping ===
load('anfis_mapping_and_scaling.mat', 'mu', 'sigma', 'labelNames');

% === Load the original dataset ===
data = readtable("E:\CWRU Dataset\0_load_48kHz_selected_features_matlab.csv");

% Extract feature matrix (8 features)
X = table2array(data(:, 1:8));

% === Apply z-score normalization ===
X_norm = (X - mu) ./ (sigma + eps);

% === Create a new table with normalized features ===
normData = array2table(X_norm, ...
    'VariableNames', data.Properties.VariableNames(1:8));

% Append the original labels for reference
normData.fault = data.fault;

% === Save to a new CSV and MAT file ===
out_csv = "E:\CWRU Dataset\normalized_0_load_48kHz_features.csv";
out_mat = "E:\CWRU Dataset\normalized_0_load_48kHz_features.mat";

writetable(normData, out_csv);
save(out_mat, 'normData', 'X_norm');

fprintf('\n✅ Normalized dataset saved successfully!\n');
fprintf('CSV file: %s\n', out_csv);
fprintf('MAT file: %s\n', out_mat);

% === Display sample preview ===
disp('--- Preview of normalized dataset (first 5 rows) ---');
disp(normData(1:5, :));
