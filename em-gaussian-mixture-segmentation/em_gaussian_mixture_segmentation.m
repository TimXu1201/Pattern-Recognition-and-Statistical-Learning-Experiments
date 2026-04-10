%% Initialize
clear; clc; close all;

%% Load training samples and compute priors
load('TrainingSamplesDCT_8_new.mat');  

FG = TrainsampleDCT_FG;   
BG = TrainsampleDCT_BG;   

N_fg = size(FG, 1);
N_bg = size(BG, 1);

prior_FG = N_fg / (N_fg + N_bg);   % ML prior for cheetah
prior_BG = 1 - prior_FG;           % ML prior for grass

%% Zig-zag index
zz_index = load_zigzag_pattern('Zig-Zag Pattern.txt');  

feature_order = zz_index;
%% Dimension set
dims = [1 2 4 8 16 24 32 40 48 56 64];
nDims = numel(dims);

%% Precompute DCT features for all 8x8 blocks in the image 
img  = im2double(imread('cheetah.bmp'));
mask = imread('cheetah_mask.bmp');        % 255 for cheetah, 0 for grass
mask = mask > 0;                          % logical 1/0

[H, W] = size(img);
nBlocks = (H - 7) * (W - 7);

X_img = zeros(nBlocks, 64);               % DCT features per block
Y_img = zeros(nBlocks, 1);                % 1 = cheetah, 0 = grass

k = 0;
for i = 1:(H - 7)
    for j = 1:(W - 7)
        k = k + 1;

        block = img(i:i+7, j:j+7);
        dct_block = dct2(block);

        % take 64 coefficients in zig-zag order
        x = dct_block(zz_index);
        X_img(k, :) = x(:)';

        Y_img(k) = mask(i+4, j+4);
    end
end

%% C = 8, 5 random initializations 
C_fixed = 8;       % number of mixture components
nInit   = 5;       % 5 random initializations per class

pe_a = zeros(nDims, nInit, nInit);

% fix random seeds so that "initialization #k" is consistent across dimensions
rng(0); seeds_fg = randi(1e6, 1, nInit);
rng(1); seeds_bg = randi(1e6, 1, nInit);

for dIdx = 1:nDims
    d = dims(dIdx);
    feat_idx = feature_order(1:d);

    X_fg = FG(:, feat_idx);
    X_bg = BG(:, feat_idx);
    X_te = X_img(:, feat_idx);

    % train 5 FG and 5 BG models with C = 8
    models_fg = cell(1, nInit);
    models_bg = cell(1, nInit);

    for kfg = 1:nInit
        rng(seeds_fg(kfg));  % different random initialization
        models_fg{kfg} = gmm_em_diag(X_fg, C_fixed, 100, 1e-4);
    end

    for kbg = 1:nInit
        rng(seeds_bg(kbg));
        models_bg{kbg} = gmm_em_diag(X_bg, C_fixed, 100, 1e-4);
    end

    % evaluate all 25 classifier pairs
    for kfg = 1:nInit
        for kbg = 1:nInit
            logp_fg = log_gmm_pdf(X_te, models_fg{kfg}) + log(prior_FG);
            logp_bg = log_gmm_pdf(X_te, models_bg{kbg}) + log(prior_BG);

            y_hat = logp_fg > logp_bg;     
            pe_a(dIdx, kfg, kbg) = mean(y_hat ~= Y_img);
        end
    end
end

% plot 5 separate figures, each with 5 (FG,BG) pairs 
for kfg = 1:nInit
    figure; hold on;

    for kbg = 1:nInit
        curve = pe_a(:, kfg, kbg);   
        plot(dims, curve, '-o', ...
            'DisplayName', sprintf('(Cheetah %d, Grass %d)', kfg, kbg));
    end

    xlabel('Number of Dimensions');
    ylabel('Probability of Error');
    title(sprintf('Cheetah init %d, Grass inits 1–%d', kfg, nInit));
    grid on;
    legend('Location', 'best');
end



%% varying C 
C_list = [1 2 4 8 16 32];
nC = numel(C_list);

pe_b = zeros(nDims, nC);

for dIdx = 1:nDims
    d = dims(dIdx);
    feat_idx = feature_order(1:d);

    X_fg = FG(:, feat_idx);
    X_bg = BG(:, feat_idx);
    X_te = X_img(:, feat_idx);

    for ci = 1:nC
        C = C_list(ci);

        model_fg = gmm_em_diag(X_fg, C, 100, 1e-4);
        model_bg = gmm_em_diag(X_bg, C, 100, 1e-4);

        logp_fg = log_gmm_pdf(X_te, model_fg) + log(prior_FG);
        logp_bg = log_gmm_pdf(X_te, model_bg) + log(prior_BG);

        y_hat = logp_fg > logp_bg;
        pe_b(dIdx, ci) = mean(y_hat ~= Y_img);
    end
end

% plot curves for different C
figure; hold on;
for ci = 1:nC
    plot(dims, pe_b(:, ci), '-o', 'DisplayName', sprintf('C = %d', C_list(ci)));
end
xlabel('Number of Dimensions');
ylabel('Probability of Error');
title('Effect of Number of Mixture Components');
legend('show');
grid on;

%% Local functions 
function zz_index = load_zigzag_pattern(fname)

A = dlmread(fname);   
A = A + 1;            % MATLAB style

zz_index = zeros(64, 1);
for row = 1:8
    for col = 1:8
        r = A(row, col);                      
        zz_index(r) = sub2ind([8 8], row, col);
    end
end

end


function model = gmm_em_diag(X, C, maxIter, tol)
% Fit a Gaussian Mixture Model with diagonal covariance using EM.
% X: N x D data matrix
% C: number of mixture components

[N, D] = size(X);

% random initialization 

% 1) random means: pick C random samples
rand_idx = randperm(N, C);
mu = X(rand_idx, :);               % C x D

% 2) diagonal variances: data variance with random scaling
base_var = var(X, 1);              
Sigma = repmat(base_var, C, 1);    
Sigma = Sigma .* (0.5 + rand(C, 1));   % random scale between 0.5 and 1.5
Sigma = Sigma + 1e-6;              % avoid zeros

% 3) random mixture weights that sum to 1
pi_k = rand(1, C);
pi_k = pi_k / sum(pi_k);           

loglik_prev = -inf;

for iter = 1:maxIter
    % E-step
    log_rho = zeros(N, C);
    for c = 1:C
        log_rho(:, c) = log(pi_k(c)) + log_gauss_diag(X, mu(c,:), Sigma(c,:));
    end
    log_norm = logsumexp(log_rho, 2);   
    gamma = exp(log_rho - log_norm);    % represent hij

    Nk = sum(gamma, 1);                

    % M-step
    pi_k = Nk / N;                      

    mu = (gamma' * X) ./ Nk';          

    for c = 1:C
        xc = X - mu(c, :);              
        Sigma(c, :) = sum(gamma(:, c) .* (xc.^2), 1) / Nk(c);
    end
    Sigma = Sigma + 1e-6;        % variance floor

    % log-likelihood 
    loglik = sum(log_norm);

    if iter > 1 && abs(loglik - loglik_prev) < tol * abs(loglik_prev)
        break;
    end
    loglik_prev = loglik;
end

model.pi    = pi_k;
model.mu    = mu;
model.Sigma = Sigma;
end


function logp = log_gauss_diag(X, mu, sigma)
[N, D] = size(X);
mu    = mu(:)';         
sigma = sigma(:)';

xc = X - mu;            
log_det = sum(log(sigma));
quad = sum((xc.^2) ./ sigma, 2);   

logp = -0.5 * (D*log(2*pi) + log_det + quad);
end

function logp = log_gmm_pdf(X, model)

C = numel(model.pi);
N = size(X, 1);

log_comp = zeros(N, C);
for c = 1:C
    log_comp(:, c) = log(model.pi(c)) + ...
        log_gauss_diag(X, model.mu(c,:), model.Sigma(c,:));
end

logp = logsumexp(log_comp, 2);     
end

function s = logsumexp(A, dim)    % numerically stable log-sum-exp.


if nargin < 2
    dim = 1;
end
amax = max(A, [], dim);
s = amax + log(sum(exp(A - amax), dim));
end
