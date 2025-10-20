% ==========================================================
%  feature_extraction_matlab.m
%  MATLAB equivalent of Python feature extraction script
%  For CWRU Bearing Dataset (any load: 0,1,2,3)
%
%  -> Reads preprocessed CSV (DE_data, FE_data, fault)
%  -> Extracts 10 features each for DE and FE
%  -> Saves to *_Features_matlab.csv
%
%  Author: Venakta Krishnan Team
% ==========================================================

clear; clc; close all;

%% ---------------- PARAMETERS ---------------- %%
FS = 48000;               % Sampling frequency
WINDOW_SIZE = 2048;       % Segment window
STRIDE = 2048;            % Step size
WAVELET = 'db4';          % Daubechies 4 wavelet
WAVELET_LEVELS = 2;       % Wavelet decomposition levels

%% ---------------- INPUT ---------------- %%
CSV_FILE = "E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_matlab.csv";
OUT_CSV  = "E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_Features_matlab.csv";

fprintf("Loading %s ...\n", CSV_FILE);
data = readtable(CSV_FILE);

fault_labels = unique(data.fault);
fprintf("Found %d fault categories\n", numel(fault_labels));

all_rows = {}; % cell array to collect feature rows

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
        fe_win = FE(start_idx:start_idx + WINDOW_SIZE - 1);

        feats_de = extract_features(de_win, FS, WAVELET, WAVELET_LEVELS);
        feats_fe = extract_features(fe_win, FS, WAVELET, WAVELET_LEVELS);

        % Merge features into a row
        feat_names = fieldnames(feats_de);
        row_data = [];
        for k = 1:numel(feat_names)
            row_data(end+1) = feats_de.(feat_names{k});
        end
        for k = 1:numel(feat_names)
            row_data(end+1) = feats_fe.(feat_names{k});
        end

        % Add fault label
        row_data = num2cell(row_data);
        row_data{end+1} = label;

        % Append to global list
        all_rows{end+1,1} = row_data;
    end
end

%% ---------------- SAVE SECTION (robust version) ---------------- %%
fprintf("Saving %s ...\n", OUT_CSV);

% Get base feature names from dummy signal
dummy = randn(2048,1);
tmp = extract_features(dummy, FS, WAVELET, WAVELET_LEVELS);
base_feats = fieldnames(tmp);
all_names = [ strcat('DE_', base_feats);
              strcat('FE_', base_feats);
              {'fault'} ];

nCols = numel(all_names);

% Normalize all rows to same length
for i = 1:numel(all_rows)
    row = all_rows{i};
    if numel(row) < nCols
        row(end+1:nCols) = {NaN};
    elseif numel(row) > nCols
        row = row(1:nCols);
    end
    all_rows{i} = row;
end

% Convert cell array of rows to table
T = cell2table(vertcat(all_rows{:}), 'VariableNames', all_names);

% Write CSV
writetable(T, OUT_CSV);
fprintf("✅ Saved features: %s (%d rows, %d cols)\n", OUT_CSV, height(T), width(T));

%% ---------------- FUNCTION DEFINITIONS ---------------- %%
function feats = extract_features(x, fs, wavelet, lvl)
    % DC removal
    x = x - mean(x);

    % --- Time-domain features ---
    feats.RMS = rms(x);
    feats.Kurtosis = kurtosis(x);
    feats.CrestFactor = max(abs(x)) / (feats.RMS + eps);
    feats.Peak2Peak = peak2peak(x);
    feats.MAV = mean(abs(x));

    % --- Frequency-domain features ---
    [Pxx, f] = pwelch(x, [], [], [], fs);
    Pxx = Pxx + eps;
    Pxx_norm = Pxx / sum(Pxx);
    feats.SpectralCentroid = sum(f .* Pxx_norm);
    feats.SpectralEntropy  = -sum(Pxx_norm .* log(Pxx_norm));
    feats.DominantFreqMag  = max(Pxx);

    % --- Envelope RMS ---
    env = abs(hilbert(x));
    feats.EnvelopeRMS = rms(env);

    % --- Wavelet energy (D1 level) ---
    try
        [C,L] = wavedec(x, lvl, wavelet);
        D1 = detcoef(C,L,1);
        feats.WaveletEnergy_D1 = sum(D1.^2);
    catch
        feats.WaveletEnergy_D1 = NaN; % fallback for small windows
    end
end
