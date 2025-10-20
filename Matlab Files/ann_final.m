% train_ann_from_csv.m
clear; clc; close all;

% ========== Load Data ========== %
data = readtable("E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_selected_features_matlab.csv");   
% Convert 'fault' string labels to numeric indices

% ========== Feature & La
X = table2array(data(:, 1:8));  % features

if iscell(data.fault) || isstring(data.fault) || iscategorical(data.fault)
    [Y, faultNames] = grp2idx(data.fault);  % returns numeric Y and label names
else
    Y = table2array(data(:, 9));
    faultNames = unique(data.fault);
end

% Ensure Y starts from 1
if min(Y) == 0
    Y = Y + 1;
else
    Y = Y - min(Y) + 1;
end


% Ensure Y starts from 1
if min(Y) == 0
    Y = Y + 1;
else
    Y = Y - min(Y) + 1;
end

fprintf('Loaded %d samples with %d features.\n', size(X,1), size(X,2));

% Optional normalization (recommended)
X = normalize(X);

% ========== Split into Train/Test ========== %
cv = cvpartition(Y, 'HoldOut', 0.2);
X_train = X(training(cv), :);
Y_train = Y(training(cv), :);
X_test  = X(test(cv), :);
Y_test  = Y(test(cv), :);

fprintf('Training samples: %d, Test samples: %d\n', size(X_train,1), size(X_test,1));

% ========== ANN Definition ========== %
hiddenNeurons = 20;  % Adjust between 15–30 if needed
net = patternnet(hiddenNeurons, 'trainlm');
net.performFcn = 'crossentropy';
net.trainParam.epochs = 300;
net.trainParam.goal = 1e-3;
net.trainParam.max_fail = 6;
net.trainParam.showWindow = true;

% Convert target labels to one-hot encoding
T_train = full(ind2vec(Y_train'));

% ========== Train ANN ========== %
net = train(net, X_train', T_train);

% ========== Test ANN ========== %
Y_pred = vec2ind(net(X_test'));
acc = sum(Y_pred' == Y_test) / numel(Y_test);
fprintf('\nFinal ANN Test Accuracy: %.2f %%\n', acc * 100);

% Convert numeric predictions back to original fault labels
predictedFaults = faultNames(Y_pred);
actualFaults    = faultNames(Y_test);

% Display first few predictions for verification
disp(table(actualFaults(1:10), predictedFaults(1:10), ...
    'VariableNames', {'Actual', 'Predicted'}));
% ---------- Confusion Matrix with fault names (version-safe) ----------

% Convert numeric predictions back to string fault names
predictedFaults = faultNames(Y_pred);
actualFaults    = faultNames(Y_test);

% Create the labeled confusion matrix
figure;
cm = confusionchart(actualFaults, predictedFaults, ...
    'Title', 'Confusion Matrix - ANN (8 Selected Features)', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

% Label formatting
cm.XLabel = 'Predicted Fault';
cm.YLabel = 'Actual Fault';
cm.FontSize = 9;
cm.FontName = 'Arial';
cm.GridVisible = 'on';

% Assign readable display labels (safe for newer MATLAB versions)
try
    cm.XDisplayLabels = string(faultNames);
    cm.YDisplayLabels = string(faultNames);
catch
    warning('Display labels skipped — older MATLAB version detected.');
end

disp('Confusion matrix displayed successfully with fault labels.');


% ========== Save Trained Model ========== %
save('final_ann_load_3.mat', 'net', 'acc');
disp('Trained ANN model saved as final_ann_load_3.mat');
