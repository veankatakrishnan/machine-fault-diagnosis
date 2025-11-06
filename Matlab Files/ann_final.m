% ============================
%  train_ann_from_csv.m
%  Train and Visualize ANN Model
% ============================

clear; clc; close all;

%% --- Load Dataset ---
data = readtable("E:\CWRU Dataset\3_load_48kHz_selected_features_matlab.csv");

% Extract features and labels
X = table2array(data(:, 1:8));  % 8 features

if iscell(data.fault) || isstring(data.fault) || iscategorical(data.fault)
    [Y, faultNames] = grp2idx(data.fault);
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

fprintf('Loaded %d samples with %d features.\n', size(X,1), size(X,2));

X = normalize(X);
%% --- Split into Train/Test ---
cv = cvpartition(Y, 'HoldOut', 0.2);
X_train = X(training(cv), :);
Y_train = Y(training(cv), :);
X_test  = X(test(cv), :);
Y_test  = Y(test(cv), :);

fprintf('Training samples: %d, Test samples: %d\n', size(X_train,1), size(X_test,1));

%% --- Define ANN ---
hiddenNeurons = 20;  % Try 10–30 for deeper structure
net = patternnet(hiddenNeurons, 'trainlm');
net.performFcn = 'crossentropy';
net.trainParam.epochs = 300;
net.trainParam.goal = 1e-3;
net.trainParam.max_fail = 6;
net.trainParam.showWindow = true;

% Convert Y to one-hot encoding
T_train = full(ind2vec(Y_train'));

%% --- Train ANN ---
net = train(net, X_train', T_train);

%% --- Test ANN ---
Y_pred = vec2ind(net(X_test'));
acc = sum(Y_pred' == Y_test) / numel(Y_test);
fprintf('\n✅ Final ANN Test Accuracy: %.2f %%\n', acc * 100);

%% --- Display Some Predictions ---
predictedFaults = faultNames(Y_pred);
actualFaults    = faultNames(Y_test);
disp(table(actualFaults(1:10), predictedFaults(1:10), ...
    'VariableNames', {'Actual', 'Predicted'}));

%% --- Confusion Matrix ---
figure;
cm = confusionchart(actualFaults, predictedFaults, ...
    'Title', 'Confusion Matrix - ANN (8 Selected Features)', ...
    'RowSummary', 'row-normalized', 'ColumnSummary', 'column-normalized');
cm.XLabel = 'Predicted Fault';
cm.YLabel = 'Actual Fault';
cm.FontSize = 9;
cm.FontName = 'Arial';
cm.GridVisible = 'on';

try
    cm.XDisplayLabels = string(faultNames);
    cm.YDisplayLabels = string(faultNames);
catch
    warning('Display labels skipped — older MATLAB version detected.');
end

%% --- Save Trained Model ---
save('final_ann_load_3.mat', 'net', 'acc', 'faultNames');
disp('Trained ANN model saved as final_ann_load_3.mat');

%% --- Visualize ANN Structure ---
view(net);  % Opens MATLAB's Neural Network Toolbox GUI viewer

% Optional — Custom static visualization
visualizeANNStructure(net, length(faultNames));

% ========== Helper Function for Visualization ==========
function visualizeANNStructure(net, numOutputs)
    figure('Color',[0.95 0.95 0.95],'Name','ANN Model Structure');
    hold on;

    % Layer setup
    numInputs = net.inputs{1}.size;
    numHidden = net.layers{1}.size;

    x_pos = [0.1, 0.5, 0.9]; % input, hidden, output x-positions
    y_space = 1.0;

    % Input layer nodes
    for i = 1:numInputs
        plot_node(x_pos(1), -i*y_space, 'c');
        text(x_pos(1)-0.03, -i*y_space, sprintf('x%d', i), ...
             'FontWeight','bold','HorizontalAlignment','right');
    end

    % Hidden layer nodes
    for j = 1:numHidden
        plot_node(x_pos(2), -j*y_space, 'b');
        % Connect to input layer
        for i = 1:numInputs
            line([x_pos(1) x_pos(2)], [-i*y_space -j*y_space], 'Color',[0.3 0.3 0.3]);
        end
    end

    % Output layer nodes
    for k = 1:numOutputs
        plot_node(x_pos(3), -k*y_space, 'r');
        % Connect hidden → output
        for j = 1:numHidden
            line([x_pos(2) x_pos(3)], [-j*y_space -k*y_space], 'Color',[0.3 0.3 0.3]);
        end
    end

    % Labels
    text(x_pos(3)+0.05, -y_space, 'Outputs', 'FontWeight','bold');
    text(0.5, 0.5, sprintf('Artificial Neural Network Structure\n%d Inputs → %d Hidden → %d Outputs', ...
         numInputs, numHidden, numOutputs), ...
         'HorizontalAlignment','center','FontWeight','bold','FontSize',10);
    axis off; 
end

function plot_node(x, y, color)
    plot(x, y, 'o', 'MarkerEdgeColor','k','MarkerFaceColor',color,'MarkerSize',10);
end
