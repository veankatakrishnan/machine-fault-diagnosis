%% 1_debug_and_save_mapping_scaling.m
clear; close all; clc;

% 1) files - edit if different
csvFile = "E:\CWRU Dataset\0_load_48kHz_selected_features_matlab.csv";
fisFile = "final_anfis_r0.50_84.33accload0.fis"; % <-- replace with your exact .fis name
outMatFile = "anfis_mapping_and_scaling.mat";

% 2) load training CSV used to build the FIS
data = readtable(csvFile);

% 3) label mapping used by grp2idx (this must match training)
[labIdx, labelNames] = grp2idx(data.fault);
fprintf('Label order (index -> label):\n');
for k=1:numel(labelNames), fprintf(' %2d -> %s\n', k, labelNames{k}); end

% 4) load FIS
fis = readfis(fisFile);

% 5) get X and Y exactly as used in training
X_raw = table2array(data(:,1:8));
Y_raw = labIdx;  % grp2idx result earlier

% 6) Determine which scaling was used in training:
%    If you used normalize(X), use z-score stats; if rescale(...), use min/max.
%    We'll compute both so you can pick the correct one.
mu = mean(X_raw,1);
sigma = std(X_raw,0,1);
xmin = min(X_raw,[],1);
xmax = max(X_raw,[],1);

fprintf('\nScaling stats (first row shown):\n');
fprintf(' mu: %s\n', mat2str(mu,6));
fprintf('sigma: %s\n', mat2str(sigma,6));
fprintf(' xmin: %s\n', mat2str(xmin,6));
fprintf(' xmax: %s\n', mat2str(xmax,6));

% 7) reproducible test split (same method you used)
cv = cvpartition(Y_raw,'HoldOut',0.2);
X_test_raw = X_raw(test(cv), :);
Y_test = Y_raw(test(cv));

% 8) normalized versions (two methods)
X_test_z = (X_test_raw - mu) ./ (sigma + eps);   % normalize(X) equivalent
X_test_r = (X_test_raw - xmin) ./ (xmax - xmin + eps);  % rescale [0,1]

% 9) evaluate fis on normalized input you think was used. Try both:
Y_scores_z = evalfis(fis, X_test_z);
Y_scores_r = evalfis(fis, X_test_r);

Y_pred_z = round(Y_scores_z); Y_pred_z = max(min(Y_pred_z,numel(labelNames)),1);
Y_pred_r = round(Y_scores_r); Y_pred_r = max(min(Y_pred_r,numel(labelNames)),1);

acc_z = mean(Y_pred_z == Y_test)*100;
acc_r = mean(Y_pred_r == Y_test)*100;

fprintf('\nAccuracy using z-score inputs: %.2f%%\n', acc_z);
fprintf('Accuracy using minmax [0,1] inputs: %.2f%%\n', acc_r);

% 10) show first 20 rows comparison (true vs both preds)
T = table(Y_test(1:20), Y_pred_z(1:20), Y_pred_r(1:20), Y_scores_z(1:20), Y_scores_r(1:20), ...
    'VariableNames', {'Y_true','Ypred_z','Ypred_r','score_z','score_r'});
T.LabelTrue = labelNames(Y_test(1:20));
T.LabelPred_z = labelNames(Y_pred_z(1:20));
T.LabelPred_r = labelNames(Y_pred_r(1:20));
disp(T);

% 11) Save canonical mapping/scalers for Simulink use
save(outMatFile,'labelNames','mu','sigma','xmin','xmax');
fprintf('\nSaved mapping/scalers to %s\n', outMatFile);
