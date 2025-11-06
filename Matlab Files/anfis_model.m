%% =========================
%  Final ANFIS Training (r = 0.5)
%  Based on 8 Selected Features - CWRU Bearing Dataset
%  =========================
clear; clc; close all;

%% --- Load Dataset ---
data = readtable("E:\CWRU Dataset\3_load_48kHz_selected_features_matlab.csv");

X = table2array(data(:, 1:8));          % 8 selected features
Y = grp2idx(data.fault);                % Convert string labels → numeric

% Normalize features (recommended for ANFIS)
X = normalize(X);

% Split into train/test (80/20)
cv = cvpartition(Y, 'HoldOut', 0.2);
X_train = X(training(cv), :);
Y_train = Y(training(cv), :);
X_test  = X(test(cv), :);
Y_test  = Y(test(cv), :);

fprintf("Train size: %d  |  Test size: %d\n", size(X_train,1), size(X_test,1));

trainData = [X_train, Y_train];
testData  = [X_test,  Y_test];

%% --- Generate Initial FIS (radius = 0.5) ---
radius = 0.5;
fprintf("\nGenerating initial FIS using Subtractive Clustering (r = %.2f)...\n", radius);
init_fis = genfis2(X_train, Y_train, radius);

% Force all input MFs to be gbellmf
for i = 1:length(init_fis.input)
    for j = 1:length(init_fis.input(i).mf)
        init_fis.input(i).mf(j).type = 'gbellmf';
    end
end

%% --- Train ANFIS ---
epoch_n = 600;
disp('Training ANFIS...');

[trained_fis, trainError, stepSize, chkFIS, chkError] = ...
    anfis(trainData, init_fis, [epoch_n, 0, 0.01, 0.9, 1.1], [], testData);

disp('Training complete.');

%% --- Evaluate on Test Data ---
Y_pred = evalfis(trained_fis, X_test);
Y_pred_round = round(Y_pred);
Y_pred_round = max(min(Y_pred_round, max(Y_test)), min(Y_test));

% Accuracy
acc = sum(Y_pred_round == Y_test) / numel(Y_test) * 100;
fprintf('\n✅ Final ANFIS Test Accuracy (r=0.5): %.2f %%\n', acc);

%% --- Learning Curve Plot ---
figure;
plot(trainError, 'b', 'LineWidth', 1.5); hold on;
plot(chkError, 'r', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('RMSE');
legend('Training','Checking');
title(sprintf('ANFIS Learning Curve (r = %.2f)', radius));
grid on;

%% --- Confusion Matrix ---
figure;
confusionchart(Y_test, Y_pred_round, ...
    'Title', sprintf('Confusion Matrix - ANFIS (r=%.2f)', radius), ...
    'RowSummary','row-normalized', 'ColumnSummary','column-normalized');

%% --- Save Final Model ---
saveFISName = sprintf('final_anfis_r%.2f_%.2faccload3.fis', radius, acc);
writeFIS(trained_fis, saveFISName);
fprintf('\n🎯 Final trained ANFIS model saved as: %s\n', saveFISName);
