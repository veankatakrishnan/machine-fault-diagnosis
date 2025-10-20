clear; clc; close all;

%% --- Load Dataset ---
data = readtable("E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_selected_features_matlab.csv");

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
radius = 0.4;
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
fprintf('\n✅ Final ANFIS Test Accuracy: %.2f %%\n', acc);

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
saveFISName = sprintf('final_anfis_r%.2f_3.fis', radius);
writeFIS(trained_fis, saveFISName);
fprintf('\n🎯 Final trained ANFIS model saved as: %s\n', saveFISName);


function plotAnfisStructure(fis)
    % Assumes fis is a Sugeno-type ANFIS model (from genfis2/anfis)

    nInputs = numel(fis.input);
    mfCounts = arrayfun(@(x) numel(x.mf), fis.input);
    totalMFs = sum(mfCounts);
    nRules = numel(fis.rule);
    

    figure('Color', [0.95 0.95 0.95], 'Name', 'ANFIS Model Structure');
    hold on;

    % Layer positions
    x_pos = linspace(0.1, 0.9, 6);  % input, inputmf, rule, outputmf, output
    y_max = max([nInputs, totalMFs, nRules]);
    y_spacing = 1.2;

    % 1. Input layer
    for i = 1:nInputs
        plot_node(x_pos(1), -i * y_spacing, 'k');
        text(x_pos(1)-0.03, -i*y_spacing, sprintf('x%d', i), 'FontWeight','bold','HorizontalAlignment','right');
    end

    % 2. Input MF layer
    mf_idx = 1;
    mf_pos = [];
    for i = 1:nInputs
        for j = 1:mfCounts(i)
            y = -mf_idx * y_spacing;
            plot_node(x_pos(2), y, 'w');
            mf_pos = [mf_pos; x_pos(2), y];
            line([x_pos(1), x_pos(2)], [-i*y_spacing, y], 'Color','k');
            mf_idx = mf_idx + 1;
        end
    end

    % 3. Rule layer
    rule_pos = [];
    for i = 1:nRules
        y = -i * y_spacing;
        plot_node(x_pos(3), y, 'b');  % blue = and
        rule_pos = [rule_pos; x_pos(3), y];
        % Connect from random subset of MFs (not exact mapping)
        r = ceil(linspace(1, size(mf_pos,1), nInputs));
        for j = r
            line([mf_pos(j,1), x_pos(3)], [mf_pos(j,2), y], 'Color','k');
        end
    end

    % 4. Output MF layer (optional visualization)
    for i = 1:nRules
        y = -i * y_spacing;
        plot_node(x_pos(4), y, 'w');
        line([x_pos(3), x_pos(4)], [y, y], 'Color','k');
    end

    % 5. Output node
    plot_node(x_pos(5), -1.5*y_spacing, 'k');
    for i = 1:nRules
        line([x_pos(4), x_pos(5)], [-i*y_spacing, -1.5*y_spacing], 'Color','k');
    end
    text(x_pos(5)+0.02, -1.5*y_spacing, 'Output', 'FontWeight','bold');

    % Labels
    layerLabels = {'Input','InputMF','Rule','OutputMF','Output'};
    for i = 1:length(layerLabels)
        text(x_pos(i), 0.5*y_spacing, layerLabels{i}, 'HorizontalAlignment','center','FontWeight','bold');
    end

    axis off;
    title(sprintf('ANFIS Structure: %d Inputs, %d MFs, %d Rules', nInputs, totalMFs, nRules));
end

function plot_node(x, y, color)
    plot(x, y, 'o', 'MarkerEdgeColor','k', 'MarkerFaceColor', color, 'MarkerSize', 8);
end

plotAnfisStructure(trained_fis);
