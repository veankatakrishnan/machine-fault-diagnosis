format long g


%% Load scaling + label mapping
load('anfis_mapping_and_scaling.mat','mu','sigma','labelNames');
fis = readfis('final_anfis_r0.50_84.33accload0.fis');

% Step 1: Extract the exact row (no manual typing!)
data = readtable("E:\CWRU Dataset\0_load_48kHz_selected_features_matlab.csv");
irow = 95;  % <-- the same sample you used in training/testing
raw_input = table2array(data(irow, 1:8));

% Step 2: Normalize using saved z-score
norm_input = (raw_input - mu) ./ (sigma + eps);

% Step 3: Predict
score = evalfis(fis, norm_input);
rounded_idx = max(min(round(score), numel(labelNames)), 1);
predicted_label = labelNames{rounded_idx};

% Step 4: Print
fprintf('\nExpected Label: %s\n', string(data.fault(irow)));
fprintf('Predicted Label: %s\n', predicted_label);
fprintf('ANFIS Score: %.6f -> Rounded Index: %d\n', score, rounded_idx);

fprintf('\nNormalized input:\n');
disp(norm_input);
