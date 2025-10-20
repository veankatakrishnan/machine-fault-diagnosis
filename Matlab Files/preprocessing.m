% prep_data_matlab.m
% MATLAB equivalent of the Python preprocessing script you provided.
% - Walks a directory of .mat files
% - Extracts DE (drive end) and FE (fan end) channels if present
% - Truncates to common length, fills missing FE with NaN
% - Builds a table and writes CSV

clear; close all; clc;

% ---------- USER PARAMETERS ----------
dataFolder = "E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48k";  
outCSV     = "E:\Machine Fault Diagnosis\CWRU Dataset\3_load_48kHz_matlab.csv";
% -------------------------------------

% create empty containers
DE_all = {};
FE_all = {};
fault_all = {};

fileList = dir(fullfile(dataFolder, '*.mat'));
if isempty(fileList)
    error("No .mat files found in %s. Check the folder path.", dataFolder)
end

fprintf("Found %d .mat files in %s\n", numel(fileList), dataFolder);

for k = 1:numel(fileList)
    fname = fileList(k).name;
    fpath = fullfile(fileList(k).folder, fname);
    fprintf("Reading: %s\n", fpath);
    
    S = load(fpath);                  % load .mat into struct S
    keys = fieldnames(S);             % get field names
    % remove MATLAB meta fields if present (not usually necessary, but safe)
    keys = keys(~startsWith(keys,'__'));
    
    DE_data = [];
    FE_data = [];
    
    % Try to find any field containing 'DE' or 'FE' (case-sensitive)
    for i = 1:numel(keys)
        key = keys{i};
        if contains(key, 'DE')
            tmp = S.(key);
            DE_data = tmp(:); % column vector
        elseif contains(key, 'FE')
            tmp = S.(key);
            FE_data = tmp(:);
        end
    end
    
    % If DE not found, skip file (DE mandatory)
    if isempty(DE_data)
        fprintf("  Skipping %s: DE channel not found\n", fname);
        continue;
    end
    
    % If FE missing, fill with NaNs same length as DE
    if isempty(FE_data)
        FE_data = nan(size(DE_data));
    end
    
    % If lengths differ, truncate to minimum length
    minlen = min(numel(DE_data), numel(FE_data));
    DE_data = DE_data(1:minlen);
    FE_data = FE_data(1:minlen);
    
    % Fault label (filename without extension)
    [~, nameNoExt, ~] = fileparts(fname);
    fault_label = repmat({nameNoExt}, minlen, 1);
    
    % Append to containers
    DE_all = [DE_all; num2cell(DE_data)];
    FE_all = [FE_all; num2cell(FE_data)];
    fault_all = [fault_all; fault_label];
    
    % Optional: show unique faults encountered so far (first 10 shown)
    if mod(k,5)==0 || k==numel(fileList)
        uniqueFaults = unique(fault_all);
        fprintf("  Unique faults so far: %s\n", strjoin(uniqueFaults', ', '));
    end
end

% Convert cell arrays to arrays where possible
DE_col = cell2mat(DE_all);
FE_col = cell2mat(FE_all);
fault_col = fault_all; % cell array of strings

% Build table and write CSV
T = table(DE_col, FE_col, fault_col, 'VariableNames', {'DE_data','FE_data','fault'});
writetable(T, outCSV);

fprintf("Saved CSV: %s (rows = %d)\n", outCSV, height(T));
