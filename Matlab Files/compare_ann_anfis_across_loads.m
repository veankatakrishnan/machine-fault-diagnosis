%% compare_ann_anfis_across_loads.m
% Compare ANN vs ANFIS across loads 0-3: metrics, plots, McNemar test.
clear; close all; clc;
set(0, 'DefaultAxesFontSize', 14);   % Controls axes labels, ticks
set(0, 'DefaultTextFontSize', 14);   % Controls titles, legends, etc.
set(0, 'DefaultLegendFontSize', 13); % Optional: legends slightly smaller


%% ---- CONFIG: set your file names/paths here ----
baseFolder = "E:\CWRU Dataset";
% CSVs with selected 8 features and 'fault' column for each load
csvFiles = { fullfile(baseFolder,"0_load_48kHz_selected_features_matlab.csv"), ...
             fullfile(baseFolder,"1_load_48kHz_selected_features_matlab.csv"), ...
             fullfile(baseFolder,"2_load_48kHz_selected_features_matlab.csv"), ...
             fullfile(baseFolder,"3_load_48kHz_selected_features_matlab.csv") };

% ANN model filenames per load (MAT-file with variable 'net')
annFiles = { fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_ann_load_0.mat"), ...
             fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_ann_load_1.mat"), ...
             fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_ann_load_2.mat"), ...
             fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_ann_load_3.mat") };

% ANFIS model filenames per load (.fis)
anfisFiles = { fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.50_84.33accload0.fis"), ...
               fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.50_73.54accload1.fis"), ...
               fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.50_60.00accload2.fis"), ...
               fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.50_40.48accload3.fis") };

nLoads = numel(csvFiles);

%% ---- Main loop per load ----
summary = table();
all_results = cell(nLoads,1);

for li = 1:nLoads
    fprintf('\n==== Load %d ====\n', li-1);
    % load CSV
    T = readtable(csvFiles{li});
    X = table2array(T(:,1:8));
    Y_labels = T.fault;
    [Y, labelNames] = grp2idx(Y_labels); % ensure numeric mapping
    
    % normalize same way as models used
    Xs = normalize(X);
    
    % split 80/20 for evaluation (same structure for both)
    cv = cvpartition(Y,'HoldOut',0.2);
    testIdx = test(cv);
    X_test = Xs(testIdx,:);
    Y_test = Y(testIdx);
    
    % --- ANN predictions ---
    annFile = annFiles{li};
    if exist(annFile,'file')
        S = load(annFile);
        if isfield(S,'net')
            net = S.net;
        else
            vars = fieldnames(S);
            net = S.(vars{1});
        end
        y_ann_pred = vec2ind(net(X_test'))';
    else
        error('ANN file missing: %s', annFile);
    end
    
    % --- ANFIS predictions ---
    anfisFile = anfisFiles{li};
    if exist(anfisFile,'file')
        fis = readfis(anfisFile);
        y_anfis_cont = evalfis(fis, X_test);
        y_anfis_pred = round(y_anfis_cont);
        y_anfis_pred = max(min(y_anfis_pred, max(Y)), min(Y));
    else
        error('ANFIS file missing: %s', anfisFile);
    end
    
    % --- Metrics ---
    overall_acc_ann = mean(y_ann_pred == Y_test) * 100;
    overall_acc_anfis = mean(y_anfis_pred == Y_test) * 100;
    
    classes = sort(unique(Y)); 
    cm_ann = confusionmat(Y_test, y_ann_pred, 'Order', classes);
    cm_anfis = confusionmat(Y_test, y_anfis_pred, 'Order', classes);
    
    [prec_ann, rec_ann, f1_ann] = perclass_metrics(cm_ann);
    [prec_anfis, rec_anfis, f1_anfis] = perclass_metrics(cm_anfis);
    
    macroF1_ann = mean(f1_ann);
    macroF1_anfis = mean(f1_anfis);
    macroP_ann = mean(prec_ann); macroP_anfis = mean(prec_anfis);
    macroR_ann = mean(rec_ann);  macroR_anfis = mean(rec_anfis);
    
    k_ann = cohens_kappa(cm_ann);
    k_anfis = cohens_kappa(cm_anfis);
    
    [p_m, chi2_m, b, c] = mcnemar_test(Y_test, y_ann_pred, y_anfis_pred);
    
    summary = [summary; table(li-1, overall_acc_ann, overall_acc_anfis, ...
        macroP_ann, macroP_anfis, macroR_ann, macroR_anfis, macroF1_ann, macroF1_anfis, ...
        k_ann, k_anfis, p_m, b, c, ...
        'VariableNames', {'Load','Acc_ANN','Acc_ANFIS','MacroP_ANN','MacroP_ANFIS', ...
        'MacroR_ANN','MacroR_ANFIS','MacroF1_ANN','MacroF1_ANFIS','Kappa_ANN','Kappa_ANFIS', ...
        'McNemar_p','McNemar_b','McNemar_c'})];
    
    all_results{li}.Y_test = Y_test;
    all_results{li}.y_ann = y_ann_pred;
    all_results{li}.y_anfis = y_anfis_pred;
    all_results{li}.cm_ann = cm_ann;
    all_results{li}.cm_anfis = cm_anfis;
    all_results{li}.labelNames = labelNames;
    
    fprintf('Load %d — ANN acc: %.2f%% | ANFIS acc: %.2f%% | McNemar p=%.4f (b=%d c=%d)\n', ...
        li-1, overall_acc_ann, overall_acc_anfis, p_m, b, c);
end

%% ---- Print summary table ----
disp('------ Summary per Load (rows = load 0..3) ------')
disp(summary)

%% ---- Bar chart ----
figure; hold on;
acc_ann = summary.Acc_ANN;
acc_anfis = summary.Acc_ANFIS;
loads = summary.Load;
bar([acc_ann acc_anfis]);
xticks(1:nLoads); xticklabels(string(loads'));
legend('ANN','ANFIS','Location','best');
ylabel('Accuracy (%)'); title('ANN vs ANFIS Accuracies per Load');
grid on;

%% ---- Confusion charts ----
for li = 1:nLoads
    figure('Name',sprintf('Load %d confusion matrices', li-1),'NumberTitle','off');
    subplot(1,2,1);
    confusionchart(all_results{li}.cm_ann, all_results{li}.labelNames, 'RowSummary','row-normalized');
    title(sprintf('ANN - Load %d', li-1));
    subplot(1,2,2);
    confusionchart(all_results{li}.cm_anfis, all_results{li}.labelNames, 'RowSummary','row-normalized');
    title(sprintf('ANFIS - Load %d', li-1));
end

%% ---- Save summary ----
writetable(summary, fullfile('ann_vs_anfis_summary_per_load.csv'));
disp('Saved summary table to ann_vs_anfis_summary_per_load.csv');

%% ===== Helper functions (must be at end) =====
function [prec, rec, f1] = perclass_metrics(cm)
    TP = diag(cm);
    FP = sum(cm,1)' - TP;
    FN = sum(cm,2) - TP;
    prec = TP ./ (TP + FP + eps);
    rec  = TP ./ (TP + FN + eps);
    f1   = 2.*(prec.*rec)./(prec+rec+eps);
end

function [p, chi2, b, c] = mcnemar_test(y_true, y_ann_pred, y_anfis_pred)
    ann_correct = (y_ann_pred == y_true);
    anfis_correct = (y_anfis_pred == y_true);
    b = sum(ann_correct & ~anfis_correct);
    c = sum(~ann_correct & anfis_correct);
    chi2 = (abs(b-c)-1)^2 / (b+c + eps);
    p = 1 - chi2cdf(chi2,1);
end

function k = cohens_kappa(cm)
    N = sum(cm(:));
    po = sum(diag(cm))/N;
    pi = sum(sum(cm,2).*sum(cm,1))/ (N^2);
    k = (po - pi)/(1 - pi + eps);
end

figure;
plot(summary.Load, summary.Acc_ANN, '-o', 'LineWidth', 2); hold on;
plot(summary.Load, summary.Acc_ANFIS, '-s', 'LineWidth', 2);
xlabel('Load Condition'); ylabel('Accuracy (%)');
legend('ANN','ANFIS','Location','best');
title('Accuracy Trend of ANN vs ANFIS Across Load Conditions');
grid on;

%% ---- ROC Curve Comparison: Macro-Averaged ANN vs ANFIS ----
disp('Computing overall ROC curves (macro-averaged)...');

all_true = [];
all_score_ann = [];
all_score_anfis = [];

% Collect data & scores across loads
for li = 1:nLoads
    % Load per-load dataset and get test split (same as earlier)
    T = readtable(csvFiles{li});
    X = table2array(T(:,1:8));
    Y_labels = T.fault;
    [Y, ~] = grp2idx(Y_labels);
    X = normalize(X);

    cv = cvpartition(Y,'HoldOut',0.2);
    testIdx = test(cv);
    X_test = X(testIdx,:);
    Y_test = Y(testIdx);

    % ---- ANN soft scores (network outputs) ----
    S = load(annFiles{li});
    if isfield(S,'net'), net = S.net; else vars = fieldnames(S); net = S.(vars{1}); end
    Y_scores_ann = net(X_test');        % numClasses x N
    Y_scores_ann = Y_scores_ann';       % N x numClasses

    % ---- ANFIS continuous outputs ----
    fis = readfis(anfisFiles{li});
    Y_scores_anfis_raw = evalfis(fis, X_test);  % N x 1 continuous scalar

    % Debug: show raw ANFIS output range (per-load)
    fprintf('Load %d: ANFIS raw output min=%.6g max=%.6g (N=%d)\n', li-1, min(Y_scores_anfis_raw), max(Y_scores_anfis_raw), numel(Y_scores_anfis_raw));

    % If ANFIS outputs are nearly constant, rescale but be extra careful:
    if abs(max(Y_scores_anfis_raw) - min(Y_scores_anfis_raw)) < 1e-6
        % add tiny jitter so later steps won't collapse
        Y_scores_anfis_raw = Y_scores_anfis_raw + 1e-6 * randn(size(Y_scores_anfis_raw));
        fprintf('  (near-constant outputs detected — added small jitter)\n');
    end

    % Map ANFIS scalar outputs to soft per-class scores:
    nC = size(Y_scores_ann,2); % number of classes from ANN shape
    % First rescale ANFIS outputs to [1, nC]
    Y_scores_anfis_rescaled = rescale(Y_scores_anfis_raw, 1, nC);

    % Create soft probabilities using Gaussian kernel around each integer class center
    sigma = 0.6; % smoothing parameter, tune between 0.2..1.0 if needed
    Y_scores_anfis_soft = zeros(numel(Y_scores_anfis_rescaled), nC);
    for c = 1:nC
        Y_scores_anfis_soft(:,c) = exp(-0.5 * ((Y_scores_anfis_rescaled - c).^2) / (sigma^2));
    end
    Y_scores_anfis_soft = Y_scores_anfis_soft ./ (sum(Y_scores_anfis_soft,2) + eps);

    % Append to global arrays
    all_true = [all_true; Y_test];
    all_score_ann = [all_score_ann; Y_scores_ann];
    all_score_anfis = [all_score_anfis; Y_scores_anfis_soft];
end

% Convert true labels to one-hot (N x numClasses)
nClasses = size(all_score_ann,2);
trueMat = full(ind2vec(all_true'))';  % N x numClasses

% Prepare interpolation grid
xi = linspace(0,1,200);

% Function to compute macro-averaged TPR over xi grid robustly
compute_macro = @(scores) deal(...
    mean(arrayfun(@(c) safe_interpolate_roc(trueMat(:,c), scores(:,c), xi), 1:nClasses, 'UniformOutput', false), 2) ...
);

% Compute ANN macro TPR
tpr_ann_cells = arrayfun(@(c) safe_interpolate_roc(trueMat(:,c), all_score_ann(:,c), xi), 1:nClasses, 'UniformOutput', false);
tpr_ann_mat = cell2mat(tpr_ann_cells');   % nClasses x length(xi)
macro_tpr_ann = mean(tpr_ann_mat,1);
macro_fpr_ann = xi;

% Compute ANFIS macro TPR
tpr_anfis_cells = arrayfun(@(c) safe_interpolate_roc(trueMat(:,c), all_score_anfis(:,c), xi), 1:nClasses, 'UniformOutput', false);
tpr_anfis_mat = cell2mat(tpr_anfis_cells');
macro_tpr_anfis = mean(tpr_anfis_mat,1);
macro_fpr_anfis = xi;

% Compute AUC via trapezoid
auc_ann = trapz(macro_fpr_ann, macro_tpr_ann);
auc_anfis = trapz(macro_fpr_anfis, macro_tpr_anfis);

% Plot ROC curves
figure;
plot(macro_fpr_ann, macro_tpr_ann, 'b-', 'LineWidth', 2); hold on;
plot(macro_fpr_anfis, macro_tpr_anfis, 'r--', 'LineWidth', 2);
plot([0 1],[0 1],'k:','LineWidth',1);
xlabel('False Positive Rate','FontSize',24);
ylabel('True Positive Rate','FontSize',24);
title(sprintf('Macro-Averaged ROC Curves —  ANN AUC = %.3f | ANFIS AUC = %.3f', auc_ann, auc_anfis));
legend('ANN','ANFIS','Random Guess','Location','southeast');
grid on;

% --- Save ROC data optionally
save('roc_macro_allloads.mat','macro_fpr_ann','macro_tpr_ann','macro_fpr_anfis','macro_tpr_anfis','auc_ann','auc_anfis');

%% ===== helper local function (placed inline) =====
function tpr_interp = safe_interpolate_roc(y_true_binary, score_vec, xi)
    % Inputs:
    %   y_true_binary - N x 1 binary (0/1) for one class
    %   score_vec - N x 1 continuous score for that class
    %   xi - 1 x M grid for interpolation of FPR
    %
    % Output tpr_interp - 1 x M interpolated TPR values aligned to xi
    try
        [fpr_c, tpr_c, ~] = perfcurve(y_true_binary, score_vec, 1);
    catch
        % in case perfcurve throws (rare), return zeros
        tpr_interp = zeros(size(xi));
        return;
    end

    % If not enough unique fpr points, return zeros line (no ROC info)
    if isempty(fpr_c) || numel(unique(fpr_c)) < 2
        tpr_interp = zeros(size(xi));
        return;
    end

    % Remove duplicates and interpolate safely
    [fpr_u, ia] = unique(fpr_c, 'stable');
    tpr_u = tpr_c(ia);

    % If still degenerate, return zeros
    if numel(fpr_u) < 2
        tpr_interp = zeros(size(xi));
        return;
    end

    % Interpolate TPR over xi (extrapolation permitted)
    tpr_interp = interp1(fpr_u, tpr_u, xi, 'linear', 'extrap');

    % Clip to [0,1]
    tpr_interp = min(max(tpr_interp, 0), 1);
end
