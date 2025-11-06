%% one_vs_all_anfis_single_load.m
% One-vs-All ANFIS with automatic radius tuning (single load)
clear; clc; close all;

% -------- USER CONFIG --------
csvFile = "E:\CWRU Dataset\3_load_48kHz_selected_features_matlab.csv"; 
featureCols = 1:8;      % columns containing features
labelColName = 'fault'; % column name for label
radii = [0.3 0.35 0.4 0.45 0.5]; % radii to try per class
coarseEpochs = 300;     % initial training epochs for each candidate FIS
fineEpochs = 600;       % fine-tune epochs for selected best FIS
anfisOptionsInit = [coarseEpochs, 0, 0.01, 0.9, 1.1];  % [epoch, display, tol, ss, ss_inc]
anfisOptionsFine = [fineEpochs, 0, 0.001, 0.8, 1.05];
saveFolder = fullfile(pwd,'anfis_one_vs_all_models'); %#ok<*NASGU>
if ~exist(saveFolder,'dir'), mkdir(saveFolder); end

% Train/validation/test split
trainRatio = 0.7;
valRatio   = 0.15;   % used as checking in anfis training
testRatio  = 0.15;

% random seed for reproducibility
rng(0);

% -------- LOAD & PREPARE DATA --------
T = readtable(csvFile);
Xall = table2array(T(:, featureCols));
Ylabels = T.(labelColName);
[Ynum, labelNames] = grp2idx(Ylabels);  % numeric class labels 1..C
classNames = labelNames;
nClasses = numel(classNames);

% Rescale inputs to [0,1] (recommended for fuzzy MFs)
Xall = rescale(Xall, 0, 1);

% Split dataset (stratified)
cv = cvpartition(Ynum,'Holdout',testRatio);
X_temp = Xall(training(cv),:);
Y_temp = Ynum(training(cv));
X_test = Xall(test(cv),:);
Y_test = Ynum(test(cv));

% further split temp into train + check (for anfis checking)
cv2 = cvpartition(Y_temp,'HoldOut',valRatio/(trainRatio+valRatio)); % compute relative holdout
X_train = X_temp(training(cv2),:);
Y_train = Y_temp(training(cv2));
X_check = X_temp(test(cv2),:);
Y_check = Y_temp(test(cv2));

fprintf('Samples: train=%d, check=%d, test=%d | classes=%d\n', size(X_train,1), size(X_check,1), size(X_test,1), nClasses);

% container to hold final trained FIS models and metadata
trainedFIS = cell(nClasses,1);
bestRadius = zeros(nClasses,1);
bestValAcc = zeros(nClasses,1);
trainingHistory = cell(nClasses,1);

% -------- ONE-VS-ALL: train one FIS per class with radius search --------
for c = 1:nClasses
    fprintf('\n=== Training ANFIS for class %d: %s ===\n', c, classNames{c});
    % prepare binary targets for this class (1 = this class, 0 = others)
    Ytr_bin = double(Y_train == c);
    Ych_bin = double(Y_check == c);
    
    bestAcc_c = -inf;
    bestFIS_c = [];
    bestTrainErr = [];
    bestChkErr = [];
    bestInitInfo = struct();
    
    % grid search over radii
    for r = radii
        % genfis2 with subtractive clustering
        try
            init_fis = genfis2(X_train, Ytr_bin, r);
        catch ME
            warning('genfis2 failed for radius %.2f: %s', r, ME.message);
            continue;
        end
        
        % pad input ranges to avoid extrapolation warnings
        for i = 1:length(init_fis.input)
            rngi = init_fis.input(i).range;
            pad = 0.05 * (rngi(2)-rngi(1));
            init_fis.input(i).range = [rngi(1)-pad, rngi(2)+pad];
            % set MF type to gbellmf (if not already)
            for m=1:numel(init_fis.input(i).mf)
                init_fis.input(i).mf(m).type = 'gbellmf';
            end
        end
        
        % build combined train/check matrices for anfis (binary targets last col)
        trainData_bin = [X_train, Ytr_bin];
        checkData_bin = [X_check,  Ych_bin];
        
        % coarse training
        try
            [fis_temp, trainError, ~, chkFIS, chkError] = anfis(trainData_bin, init_fis, anfisOptionsInit, [], checkData_bin);
        catch ME
            warning('ANFIS training failed r=%.2f: %s', r, ME.message);
            continue;
        end
        
        % evaluate on check set: compute continuous outputs and threshold at 0.5
        ychk_pred = evalfis(fis_temp, X_check);
        ychk_pred_class = double(ychk_pred >= 0.5);
        valAcc = mean(ychk_pred_class == Ych_bin) * 100;
        fprintf('  radius=%.3f -> valAcc=%.2f%% (rules=%d)\n', r, valAcc, numel(fis_temp.rule));
        
        if valAcc > bestAcc_c
            bestAcc_c = valAcc;
            bestFIS_c = fis_temp;
            bestTrainErr = trainError;
            bestChkErr = chkError;
            bestInitInfo.radius = r;
        end
    end
    
    if isempty(bestFIS_c)
        error('No FIS could be trained for class %d', c);
    end
    
    % Fine-tune the selected best FIS for this class
    fprintf('  -> Best radius for class %s = %.3f (valAcc=%.2f%%). Fine-tuning...\n', classNames{c}, bestInitInfo.radius, bestAcc_c);
    trainData_bin = [X_train, double(Y_train==c)];
    checkData_bin = [X_check,  double(Y_check==c)];
    try
        [fis_fine, trainErrF, ~, chkFISf, chkErrF] = anfis(trainData_bin, bestFIS_c, anfisOptionsFine, [], checkData_bin);
    catch ME
        warning('Fine-tuning failed for class %d: %s. Using coarse model.', c, ME.message);
        fis_fine = bestFIS_c;
        trainErrF = bestTrainErr;
        chkErrF = bestChkErr;
    end
    
    % evaluate validation accuracy after fine-tune
    ychk_pred_f = evalfis(fis_fine, X_check);
    ychk_pred_class_f = double(ychk_pred_f >= 0.5);
    valAcc_f = mean(ychk_pred_class_f == double(Y_check==c)) * 100;
    fprintf('  -> After fine-tune valAcc=%.2f%%\n', valAcc_f);
    
    % store
    trainedFIS{c} = fis_fine;
    bestRadius(c) = bestInitInfo.radius;
    bestValAcc(c) = valAcc_f;
    trainingHistory{c}.trainErr_coarse = bestTrainErr;
    trainingHistory{c}.chkErr_coarse = bestChkErr;
    trainingHistory{c}.trainErr_fine = trainErrF;
    trainingHistory{c}.chkErr_fine = chkErrF;
    
    % save FIS to disk
    fname = fullfile(saveFolder, sprintf('anfis_class_%d_%s_r%.2f.fis', c, classNames{c}, bestInitInfo.radius));
    writeFIS(fis_fine, fname);
    fprintf('  Saved FIS to %s\n', fname);
end

% -------- EVALUATE COMBINED SYSTEM ON TEST SET --------
Ntest = size(X_test,1);
scoreMat = zeros(Ntest, nClasses);

for c = 1:nClasses
    % continuous output of class-c ANFIS (higher -> more confident)
    y_cont = evalfis(trainedFIS{c}, X_test);
    % rescale each class score vector to [0,1] to make them comparable
    y_scaled = (y_cont - min(y_cont)) ./ (max(y_cont)-min(y_cont) + eps);
    scoreMat(:,c) = y_scaled;
end

% predicted class = argmax over class scores
[~, y_pred_test] = max(scoreMat, [], 2);

% final metrics
overallAcc = mean(y_pred_test == Y_test) * 100;
cm = confusionmat(Y_test, y_pred_test);
[prec, rec, f1] = perclass_metrics(cm);
macroP = mean(prec); macroR = mean(rec); macroF1 = mean(f1);

fprintf('\n=== FINAL RESULTS ===\n');
fprintf('Overall test accuracy: %.2f %%\n', overallAcc);
fprintf('Macro-Precision: %.3f | Macro-Recall: %.3f | Macro-F1: %.3f\n', macroP, macroR, macroF1);

% display table per-class
Tmetrics = table(classNames(:), bestRadius, bestValAcc, prec, rec, f1, 'VariableNames', ...
    {'Class','BestRadius','ValAcc_pct','Precision','Recall','F1'});
disp(Tmetrics);

% confusion chart
figure;
confusionchart(cm, classNames, 'RowSummary','row-normalized','ColumnSummary','column-normalized');
title(sprintf('One-vs-All ANFIS Confusion Matrix (Test) — Acc %.2f%%', overallAcc));

% optional: plot per-class learning curves (coarse + fine)
figure('Name','Per-class learning curves');
for c = 1:nClasses
    subplot(ceil(nClasses/3),3,c); hold on;
    if ~isempty(trainingHistory{c}.trainErr_coarse)
        plot(trainingHistory{c}.trainErr_coarse, 'LineWidth', 1);
    end
    if ~isempty(trainingHistory{c}.trainErr_fine)
        plot(trainingHistory{c}.trainErr_fine, '--', 'LineWidth', 1);
    end
    xlabel('Epoch'); ylabel('RMSE');
    title(sprintf('Class %d: %s', c, classNames{c}));
    legend({'train coarse','train fine'}, 'Location','best');
    grid on;
end
sgtitle('Per-class training learning curves');

% save summary
writetable(Tmetrics, fullfile(saveFolder,'one_vs_all_anfis_metrics.csv'));
fprintf('Saved per-class metrics to %s\n', fullfile(saveFolder,'one_vs_all_anfis_metrics.csv'));

%% ===== Helper function =====
function [prec, rec, f1] = perclass_metrics(cm)
    TP = diag(cm);
    FP = sum(cm,1)' - TP;
    FN = sum(cm,2) - TP;
    prec = TP ./ (TP + FP + eps);
    rec  = TP ./ (TP + FN + eps);
    f1   = 2 .* (prec .* rec) ./ (prec + rec + eps);
end
