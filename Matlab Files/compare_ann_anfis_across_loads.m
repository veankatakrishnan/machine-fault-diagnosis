%% compare_ann_anfis_across_loads.m
% Compare ANN vs ANFIS across loads 0-3: metrics, plots, McNemar test.
clear; close all; clc;

%% ---- CONFIG: set your file names/paths here ----
baseFolder = "E:\Machine Fault Diagnosis\CWRU Dataset"; % adjust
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
anfisFiles = { fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.40_0.fis"), ...
               fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.40_1.fis"), ...
               fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.40_2.fis"), ...
               fullfile("E:\Machine Fault Diagnosis\Matlab Files\final_anfis_r0.40_3.fis") };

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
writetable(summary, fullfile(baseFolder,'ann_vs_anfis_summary_per_load.csv'));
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
