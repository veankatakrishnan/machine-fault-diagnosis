% Load the same dataset to get class labels
data = readtable("E:\CWRU Dataset\0_load_48kHz_selected_features_matlab.csv");
[~, faultNames] = grp2idx(data.fault);  % this gives the mapping between numeric IDs and labels

% ---- Evaluate single input ----
input_sample = [0.654009230769231  -0.546572307692308  0.0357399510216346 ...
                0.12182295349746  0.126943108705725  0.156388112071305 ...
                5.35247705467467  5.15198688166154];  % your test input

output_val = evalfis(trained_fis, input_sample);

% Round and clamp to valid class range
output_idx = round(output_val);
output_idx = max(min(output_idx, numel(faultNames)), 1);

% Map numeric to string label
predicted_label = faultNames{output_idx};

fprintf('Predicted Fault Class: %s (Numeric Output = %.3f)\n', predicted_label, output_val);
