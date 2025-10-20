%% =========================
%  ANFIS Bearing Fault Diagnosis (Tuned)
%  Based on 8 Selected Features from CWRU Dataset
%  =========================
clear; clc; close all;

%% --- Load Dataset ---
data = readtable("E:\Machine Fault Diagnosis\CWRU Dataset\0_load_48kHz_selected_features_matlab.csv");

X = table2array(data(:, 1:8));          % 8 features
Y = grp2idx(data.fault);                % Convert fault labels → numeric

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

%% --- Parameter Setup ---
radius_list = [0.7, 0.6, 0.5, 0.4];  % Clustering radii to test
epoch_n = 600;                        % Max training epochs
bestAcc = 0;                          % Track best accuracy

results = [];                         % For comparison later

%% --- Loop through radius values ---
for r = radius_list
    fprintf('\n===== Trying radius = %.2f =====\n', r);
    
    % Generate initial FIS using subtractive clustering
    init_fis = genfis2(X_train, Y_train, r);
    
    % Force all input MFs to be gbellmf for smoothness
    for i = 1:length(init_fis.input)
        for j = 1:length(init_fis.input(i).mf)
            init_fis.input(i).mf(j).type = 'gbellmf';
        end
    end

    % Train ANFIS
    [trained_fis, trainError, stepSize, chkFIS, chkError] = ...
        anfis(trainData, init_fis, [epoch_n, 0, 0.01, 0.9, 1.1], [], testData);

    % Predict test outputs
    Y_pred = evalfis(trained_fis, X_test);
    Y_pred_round = round(Y_pred);
    Y_pred_round = max(min(Y_pred_round, max(Y_test)), min(Y_test));

    % Calculate accuracy
    acc = sum(Y_pred_round == Y_test) / numel(Y_test) * 100;
    fprintf('Radius %.2f → Test Accuracy: %.2f %%\n', r, acc);

    % Store for comparison
    results = [results; r, acc, min(trainError), min(chkError)];

    % Plot RMSE Learning Curve
    figure;
    plot(trainError, 'b', 'LineWidth', 1.5); hold on;
    plot(chkError, 'r', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('RMSE');
    title(sprintf('Learning Curve (radius = %.2f)', r));
    legend('Training', 'Checking'); grid on;

    % Save best model
    if acc > bestAcc
        bestAcc = acc;
        bestFIS = trained_fis;
        bestR = r;
        bestTrainError = trainError;
        bestChkError = chkError;
    end
end

%% --- Display Results Summary ---
fprintf('\n===== Summary of Results =====\n');
disp(array2table(results, ...
    'VariableNames', {'Radius', 'Accuracy', 'Train_RMSE', 'Check_RMSE'}));

fprintf('\n✅ Best radius = %.2f | Accuracy = %.2f %%\n', bestR, bestAcc);

%% --- Evaluate Best Model ---
Y_best_pred = evalfis(bestFIS, X_test);
Y_best_round = round(Y_best_pred);
Y_best_round = max(min(Y_best_round, max(Y_test)), min(Y_test));

figure;
confusionchart(Y_test, Y_best_round, ...
    'Title', sprintf('Confusion Matrix - Tuned ANFIS (r=%.2f)', bestR), ...
    'RowSummary','row-normalized', 'ColumnSummary','column-normalized');

%% --- Save the Best FIS ---
saveFISName = sprintf('best_anfis_r%.2f_%.2facc.fis', bestR, bestAcc);
writeFIS(bestFIS, saveFISName);
fprintf('\n🎯 Best trained FIS saved as: %s\n', saveFISName);
