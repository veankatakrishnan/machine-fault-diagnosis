% train_ann_from_csv.m
clear; clc; close all;

% ========== Load Data ========== %
data = readtable("E:\CWRU Dataset\0_load_48kHz_selected_features_matlab.csv");

% ========== Features & Labels ========== %
X = table2array(data(:, 1:8));

if iscell(data.fault) || isstring(data.fault) || iscategorical(data.fault)
    [Y, faultNames] = grp2idx(data.fault);
else
    Y = table2array(data(:, 9));
    faultNames = unique(data.fault);
end

% Ensure Y starts from 1
Y = Y - min(Y) + 1;

fprintf('Loaded %d samples with %d features.\n', size(X,1), size(X,2));

% Normalize features
X = normalize(X);

% ========== Split into Train/Test ========== %
cv = cvpartition(Y, 'HoldOut', 0.2);
X_train = X(training(cv), :);
Y_train = Y(training(cv), :);
X_test  = X(test(cv), :);
Y_test  = Y(test(cv), :);

fprintf('Training samples: %d, Test samples: %d\n', size(X_train,1), size(X_test,1));

% ========== ANN Definition ========== %
hiddenNeurons = 15;                  % slightly higher capacity
net = patternnet(hiddenNeurons, 'trainlm');
net.performFcn = 'crossentropy';
net.trainParam.epochs = 300;         % moderate epochs
net.trainParam.goal = 1e-3;
net.trainParam.max_fail = 10;        % slightly more patience
net.trainParam.showWindow = true;
net.divideParam.trainRatio = 0.7;    % 70% of train split
net.divideParam.valRatio = 0.15;     % 15% validation
net.divideParam.testRatio = 0.15;    % 15% test

% Add mild noise to improve generalization
noise_level = 0.6;
X_train_noisy = X_train + noise_level * randn(size(X_train));

% One-hot encode targets
T_train = full(ind2vec(Y_train'));

% ========== Train ANN ========== %
net = train(net, X_train_noisy', T_train);

% ========== Test ANN ========== %
Y_pred = vec2ind(net(X_test'));
acc = sum(Y_pred' == Y_test) / numel(Y_test);
fprintf('\n🎯 Final ANN Test Accuracy: %.2f %%\n', acc * 100);

% ========== Confusion Matrix ========== %
predictedFaults = faultNames(Y_pred);
actualFaults    = faultNames(Y_test);

figure;
cm = confusionchart(actualFaults, predictedFaults, ...
    'Title', 'Confusion Matrix - ANN (3 Load Features)', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');
cm.XLabel = 'Predicted Fault';
cm.YLabel = 'Actual Fault';
cm.FontSize = 9;
cm.FontName = 'Arial';
cm.GridVisible = 'on';

disp('Confusion matrix displayed successfully with fault labels.');

% ========== Save Model ========== %
save('final_ann_load_0.mat', 'net', 'acc');
disp('Trained ANN model saved as final_ann_load_0.mat');
