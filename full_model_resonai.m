function resonai_demo()
% RESONAI_DEMO
% Reference MATLAB implementation for:
% "ResonAI: A Framework of kinematic Resonance learning in human motion
%  recognition applied to sports training"
%
% - Multimodal inputs: Depth, Skeleton, Inertial
% - Feature extraction via STFT (time–frequency)
% - Simple fusion + MLP classifier
% - Kinematic Resonance Learning: spectral alignment loss
%
% This code is a clean, shareable template. 
% You must replace the data-loading part with your own UTD-MHAD loader.

    rng(0);  % reproducibility

    % ---------------------------------------------------------------
    % Hyperparameters
    % ---------------------------------------------------------------
    numClasses       = 27;
    nFFT             = 128;   % STFT size
    hopLength        = 32;
    maxFreqBins      = 32;    % limit number of freq bins (for feature size)
    maxTimeBins      = 32;    % limit number of time bins
    lambdaResonance  = 0.3;   % weight for resonance loss
    numEpochs        = 10;
    minibatchSize    = 8;
    learnRate        = 1e-3;

    % ---------------------------------------------------------------
    % Load or construct dataset
    % ---------------------------------------------------------------
    % In practice: load UTD-MHAD multimodal data here.
    % We assume N samples. For each sample i:
    %   depthSeq{i}    : [H x W x T]  (depth frames)
    %   skeletonSeq{i} : [T x J x 3]  (3D joints)
    %   inertialSeq{i} : [T x 6]      (ax,ay,az,gx,gy,gz)
    %   labels(i)      : class index in 1..numClasses
    %
    % >>> TODO: replace this synthetic data with real data loader <<<

    N         = 50;   % synthetic number of samples (replace with real)
    Tdepth    = 64;   H = 32; W = 32;
    Tskeleton = 64;   J = 20;
    Tinert    = 64;

    depthSeq    = cell(N,1);
    skeletonSeq = cell(N,1);
    inertialSeq = cell(N,1);
    labels      = zeros(N,1);

    for i = 1:N
        depthSeq{i}    = rand(H, W, Tdepth, 'single');              % fake depth
        skeletonSeq{i} = rand(Tskeleton, J, 3, 'single');           % fake skeleton
        inertialSeq{i} = rand(Tinert, 6, 'single');                 % fake inertial
        labels(i)      = randi(numClasses);                         % fake label
    end

    % ---------------------------------------------------------------
    % Feature extraction: STFT per modality + flatten
    % ---------------------------------------------------------------
    fprintf('Extracting STFT-based features...\n');

    featureList   = cell(N,1);
    humanSpecList = cell(N,1);

    for i = 1:N
        % Depth: simple average over spatial dims -> 1D signal over time
        d = depthSeq{i};  % [H x W x T]
        d1d = squeeze(mean(mean(d,1,'omitnan'),2,'omitnan'));  % [Tdepth x 1]
        d1d = d1d(:)';  % row

        % Skeleton: use one representative scalar per frame (e.g., mean joint speed)
        s = skeletonSeq{i}; % [T x J x 3]
        sVel = diff(s,1,1);                     % [T-1 x J x 3]
        sSpeed = sqrt(sum(sVel.^2,3));         % [T-1 x J]
        s1d = mean(sSpeed,2);                  % [T-1 x 1]
        s1d = s1d(:)';

        % Inertial: combine 6 channels by magnitude
        imu = inertialSeq{i};  % [T x 6]
        imuMag = sqrt(sum(imu.^2,2));  % [T x 1]
        imu1d = imuMag(:)';

        % Compute STFT for each 1D signal
        S_depth  = compute_stft_mag(d1d, nFFT, hopLength);
        S_skel   = compute_stft_mag(s1d,  nFFT, hopLength);
        S_inert  = compute_stft_mag(imu1d, nFFT, hopLength);

        % Resize to fixed (maxFreqBins x maxTimeBins)
        S_depth_r = resize_spectrogram(S_depth, maxFreqBins, maxTimeBins);
        S_skel_r  = resize_spectrogram(S_skel,  maxFreqBins, maxTimeBins);
        S_inert_r = resize_spectrogram(S_inert, maxFreqBins, maxTimeBins);

        % Flatten each spectrogram
        f_depth = S_depth_r(:);
        f_skel  = S_skel_r(:);
        f_inert = S_inert_r(:);

        % Concatenate features from three modalities
        feat = [f_depth; f_skel; f_inert];             % feature vector
        featureList{i} = feat;

        % Human reference spectrum for resonance: 
        % weighted sum of skeleton + inertial STFT magnitudes
        alpha_s = 0.5; alpha_i = 0.5;
        H_spec  = alpha_s * S_skel_r + alpha_i * S_inert_r;
        humanSpecList{i} = H_spec(:);
    end

    % Stack features and human spectra into matrices (features x N)
    X      = cell2mat(featureList')';    % [N x D]
    Hspec  = cell2mat(humanSpecList')';  % [N x Dspec]
    Y      = categorical(labels);

    numFeatures   = size(X,2);
    numSpecFeats  = size(Hspec,2);

    % ---------------------------------------------------------------
    % Build network: simple MLP with an embedding layer + classifier
    % ---------------------------------------------------------------
    fprintf('Building dlnetwork...\n');

    layers = [
        featureInputLayer(numFeatures, "Name","input", "Normalization","none")
        fullyConnectedLayer(256, "Name","fc1")
        reluLayer("Name","relu1")
        fullyConnectedLayer(128, "Name","embed")   % this is our latent Z
        reluLayer("Name","relu_embed")
        fullyConnectedLayer(numClasses, "Name","fc_out")
    ];

    lgraph = layerGraph(layers);
    dlnet  = dlnetwork(lgraph);

    % ---------------------------------------------------------------
    % Custom training loop with resonance loss
    % ---------------------------------------------------------------
    trailingAvg = [];
    trailingAvgSq = [];

    numIterationsPerEpoch = ceil(N / minibatchSize);

    fprintf('Start training...\n');

    for epoch = 1:numEpochs
        idx = randperm(N);
        X   = X(idx,:);
        Hspec = Hspec(idx,:);
        Y   = Y(idx);

        epochLoss = 0;

        for it = 1:numIterationsPerEpoch
            idxStart = (it-1)*minibatchSize + 1;
            idxEnd   = min(it*minibatchSize, N);
            mbIdx    = idxStart:idxEnd;

            Xb     = X(mbIdx,:);
            Hb     = Hspec(mbIdx,:);
            Yb_cat = Y(mbIdx);

            dlX = dlarray(single(Xb'),'CB');   % [D x B]
            dlH = dlarray(single(Hb'),'CB');   % [Dspec x B]

            % Forward & backward
            [gradients, lossValue] = dlfeval(@modelGradients, dlnet, dlX, dlH, Yb_cat, lambdaResonance);
            epochLoss = epochLoss + double(gather(extractdata(lossValue)))*numel(mbIdx);

            % Adam update
            [dlnet, trailingAvg, trailingAvgSq] = adamupdate(dlnet, gradients, ...
                trailingAvg, trailingAvgSq, it + (epoch-1)*numIterationsPerEpoch, ...
                learnRate);

        end

        epochLoss = epochLoss / N;
        fprintf('Epoch %d/%d - Loss: %.4f\n', epoch, numEpochs, epochLoss);
    end

    fprintf('Training finished.\n');

    % ---------------------------------------------------------------
    % Simple evaluation (accuracy on training set as a check)
    % ---------------------------------------------------------------
    dlXall = dlarray(single(X'),'CB');
    dlZ    = forward(dlnet, dlXall, "Outputs","fc_out");
    probs  = softmax(dlZ, "DataFormat","CB");
    [~, predIdx] = max(extractdata(probs), [], 1);
    predIdx = squeeze(predIdx);
    acc = mean(predIdx(:) == labels(:)');
    fprintf('Approx. training-set accuracy (on synthetic data): %.2f%%\n', 100*acc);

end


% ===================================================================
% Helper: compute STFT magnitude
% ===================================================================
function S_mag = compute_stft_mag(x, nFFT, hopLength)
% x: row vector, 1 x T  (or T x 1)
    x = x(:).';   % ensure row
    win = hamming(nFFT, "periodic");
    [S, ~, ~] = stft(x, "Window",win, "OverlapLength", nFFT-hopLength, ...
        "FFTLength", nFFT);
    S_mag = abs(S);  % [F x T_spec]
end


% ===================================================================
% Helper: resize spectrogram to fixed size (F x T)
% ===================================================================
function S_out = resize_spectrogram(S_in, maxF, maxT)
    [F, T] = size(S_in);

    % Crop or pad frequency dimension
    if F >= maxF
        S_f = S_in(1:maxF, :);
    else
        S_f = zeros(maxF, T, 'like', S_in);
        S_f(1:F,:) = S_in;
    end

    % Crop or pad time dimension
    if T >= maxT
        S_out = S_f(:, 1:maxT);
    else
        S_out = zeros(maxF, maxT, 'like', S_in);
        S_out(:,1:T) = S_f;
    end

    % Optional: log-scale
    S_out = log1p(S_out);
end


% ===================================================================
# Model gradients with resonance loss
% ===================================================================
function [gradients, lossTotal] = modelGradients(dlnet, dlX, dlH, Y, lambdaRes)
% Forward pass through network
% dlX : [D x B]
% dlH : [Dspec x B]
% Y   : categorical labels, 1 x B (normal MATLAB array)

    % Forward to logits
    dlZ_embed = forward(dlnet, dlX, "Outputs","embed");       % [128 x B]
    dlLogits  = forward(dlnet, dlX, "Outputs","fc_out");      % [C x B]

    % Classification loss (cross entropy)
    probs = softmax(dlLogits, "DataFormat","CB");  % [C x B]
    Y_onehot = onehotencode(Y, 1);                % [C x B]
    dlY = dlarray(single(Y_onehot), "CB");

    ceLoss = crossentropy(probs, dlY, "DataFormat","CB");

    % Resonance loss: 1 - mean cosine similarity between model embedding
    % and human spectrum features
    % (for simplicity, we compute directly in feature space, not STFT of Z)
    dlZ_flat = dlZ_embed;  % [Demb x B]
    dlH_flat = dlH;        % [Dspec x B] (we can reduce dims by projection, but keep as is for template)

    % To match dims, project H to embedding dim if needed
    if size(dlH_flat,1) ~= size(dlZ_flat,1)
        % simple linear projection (fixed random matrix for template)
        persistent Wproj;
        if isempty(Wproj)
            Wproj = dlarray(randn(size(dlZ_flat,1), size(dlH_flat,1), 'single')*0.01, "CB");
        end
        dlH_proj = Wproj * dlH_flat;
    else
        dlH_proj = dlH_flat;
    end

    % Normalize
    dlZ_norm = dlZ_flat ./ (sqrt(sum(dlZ_flat.^2,1)) + 1e-8);
    dlH_norm = dlH_proj ./ (sqrt(sum(dlH_proj.^2,1)) + 1e-8);

    cosSim = sum(dlZ_norm .* dlH_norm, 1);       % [1 x B]
    resLoss = 1 - mean(cosSim);

    % Total loss
    lossTotal = ceLoss + lambdaRes * resLoss;

    % Compute gradients
    gradients = dlgradient(lossTotal, dlnet.Learnables);
end
