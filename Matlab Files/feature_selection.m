% ==========================================================
%  feature_extraction_basic8_matlab.m
%  MATLAB equivalent of your Kaggle-style basic 8-feature extractor
%
%  -> Reads preprocessed CSV (DE_data, FE_data, fault)
%  -> Extracts 8 basic time-domain features from DE channel
%  -> Saves to *_Features_basic8_matlab.csv
%
%  Author: Venakta Krishnan Team
% ==========================================================

clear; clc; close all;

%% ---------------- PARAMETERS ---------------- %%
FS = 48000;               % Sampling frequency
WINDOW_SIZE = 4096;       % Segment size
STRIDE = 4096;            % Step size

%% ---------------- INPUT ---------------- %%
CSV_FILE = "E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_matlab.csv";
OUT_CSV  = "E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_selected_features_matlab.csv";

fprintf("Loading %s ...\n", CSV_FILE);
data = readtable(CSV_FILE);

fault_labels = unique(data.fault);
fprintf("Found %d fault categories\n", numel(fault_labels));

all_rows = {};

%% ---------------- MAIN LOOP ---------------- %%
for f = 1:numel(fault_labels)
    label = fault_labels{f};
    subset = data(strcmp(data.fault, label), :);
    DE = subset.DE_data;
    FE = subset.FE_data;
    n = min(length(DE), length(FE));
    DE = DE(1:n);
    FE = FE(1:n);

    fprintf("Processing fault: %s (samples: %d)\n", label, n);

    for start_idx = 1:STRIDE:(n - WINDOW_SIZE + 1)
        de_win = DE(start_idx:start_idx + WINDOW_SIZE - 1);
        % We only extract from DE (since your Kaggle version uses DE_data)

        feats = extract_basic_features(de_win);

        % Store as row
        row_data = struct2cell(feats)';
        row_data{end+1} = label;
        row_data{end+1} = start_idx;

        all_rows{end+1,1} = row_data;
    end
end

%% ---------------- SAVE SECTION ---------------- %%
fprintf("Saving %s ...\n", OUT_CSV);

% Column names (from your Python version)
colNames = {'max','min','mean','sd','rms','skewness','kurtosis','crest','fault','start_idx'};

% Ensure consistency in column count
nCols = numel(colNames);
for i = 1:numel(all_rows)
    row = all_rows{i};
    if numel(row) < nCols
        row(end+1:nCols) = {NaN};
    elseif numel(row) > nCols
        row = row(1:nCols);
    end
    all_rows{i} = row;
end

T = cell2table(vertcat(all_rows{:}), 'VariableNames', colNames);
writetable(T, OUT_CSV);
fprintf("✅ Saved features: %s (%d rows, %d cols)\n", OUT_CSV, height(T), width(T));

%% ---------------- FUNCTION DEFINITIONS ---------------- %%
function feats = extract_basic_features(x)
    x = x(:);
    feats.max = max(x);
    feats.min = min(x);
    feats.mean = mean(x);
    feats.sd = std(x);
    feats.rms = sqrt(mean(x.^2));
    
    % --- Skewness & Kurtosis (same as scipy.stats) ---
    n = numel(x);
    m3 = mean((x - mean(x)).^3);
    m2 = mean((x - mean(x)).^2);
    feats.skewness = m3 / (m2^(3/2) + eps);
    
    m4 = mean((x - mean(x)).^4);
    feats.kurtosis = m4 / (m2^2 + eps); % fisher=False (adds 3 in scipy)
    
    feats.crest = max(abs(x)) / (feats.rms + eps);
end
