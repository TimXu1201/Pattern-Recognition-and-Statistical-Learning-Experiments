clear; clc; close all; rng(0);

alpha_list = load_alpha('Alpha.mat');
priors(1)   = load_priors('Prior_1.mat');   % Strategy 1
priors(2)   = load_priors('Prior_2.mat');   % Strategy 2
subsets     = load_subsets('TrainingSamplesDCT_subsets_8.mat');
[img, mask] = load_cheetah();
Z           = load_zigzag();

% Loop: strategy × dataset
for sid = 1:2
    P = priors(sid);
    for did = 1:4
        D = pick_subset(subsets, did);                  
        [PE_pred, PE_map, PE_ml] = run_three_methods_on_dataset(D, P, alpha_list, img, mask, Z);
        plot_three_curves(alpha_list, PE_pred, PE_map, PE_ml, sid, did);
    end
end

%% Local functions 
function [PE_pred, PE_map, PE_ml] = run_three_methods_on_dataset(D, P, alpha_list, img, mask, Z)
    % ML (horizontal line) 
    ML   = fit_ml(D);
    PE_ml  = classify_full_image(img, mask, Z, ML.mu_FG, ML.Sigma_FG, ML.pi_FG, ML.mu_BG, ML.Sigma_BG, ML.pi_BG);

    % Predictive & MAP
    PE_pred = zeros(size(alpha_list));
    PE_map  = zeros(size(alpha_list));
    for k = 1:numel(alpha_list)
        a = alpha_list(k);
        BAY = fit_bayes(D, P, a);
        % Predictive: N(μ1, Σ+Σ1)
        PE_pred(k) = classify_full_image(img, mask, Z, BAY.mu1_FG, BAY.Sigma_FG + BAY.Sigma1_FG, BAY.pi_FG, ...
                                                     BAY.mu1_BG, BAY.Sigma_BG + BAY.Sigma1_BG, BAY.pi_BG);
        % MAP: plug-in μ_MAP=μ1, keep Σ
        PE_map(k)  = classify_full_image(img, mask, Z, BAY.mu1_FG, BAY.Sigma_FG, BAY.pi_FG, ...
                                                     BAY.mu1_BG, BAY.Sigma_BG, BAY.pi_BG);
    end
end

function ML = fit_ml(D)
    [mu_FG, Sigma_FG] = sample_stats(D.FG);
    [mu_BG, Sigma_BG] = sample_stats(D.BG);
    nFG = size(D.FG,1); nBG = size(D.BG,1); nAll = nFG+nBG;
    ML.mu_FG = mu_FG; ML.Sigma_FG = Sigma_FG; ML.pi_FG = nFG/nAll;
    ML.mu_BG = mu_BG; ML.Sigma_BG = Sigma_BG; ML.pi_BG = nBG/nAll;
end

function BAY = fit_bayes(D, P, alpha)
    Sigma0 = alpha * diag(P.w(:));              % Σ0 = α·diag(w)
    [~, Sigma_FG] = sample_stats(D.FG);         % class-conditional Σ (pretend known)
    [~, Sigma_BG] = sample_stats(D.BG);
    nFG = size(D.FG,1); nBG = size(D.BG,1); nAll = nFG+nBG;
    BAY.pi_FG = nFG/nAll; BAY.pi_BG = nBG/nAll;
    [mu1_FG, Sigma1_FG] = posterior_mu(D.FG, P.mu0_FG, Sigma0, Sigma_FG);
    [mu1_BG, Sigma1_BG] = posterior_mu(D.BG, P.mu0_BG, Sigma0, Sigma_BG);
    BAY.mu1_FG = mu1_FG;  BAY.Sigma1_FG = Sigma1_FG;  BAY.Sigma_FG = Sigma_FG;
    BAY.mu1_BG = mu1_BG;  BAY.Sigma1_BG = Sigma1_BG;  BAY.Sigma_BG = Sigma_BG;
end

function [mu1, Sigma1] = posterior_mu(X, mu0, Sigma0, Sigma)
    [n,~] = size(X); s = sum(X,1)';
    A = inv_pd(Sigma0) + n * inv_pd(Sigma);
    Sigma1 = inv_pd(A);
    mu1 = Sigma1 * (inv_pd(Sigma0)*mu0(:) + inv_pd(Sigma)*s);
end

function PE = classify_full_image(img, mask, Z, mu_FG, Sigma_FG, pi_FG, mu_BG, Sigma_BG, pi_BG)

persistent FEAT GT KEY H8 W8
[H,W] = size(img);
KEY_NOW = [H, W, sum(img(:), 'double')];

% Build features once per image (and cache)
if isempty(KEY) || any(KEY ~= KEY_NOW)
    [FEAT, GT, H8, W8] = build_features_if_needed(img, mask, Z);
    KEY = KEY_NOW;
end

X = FEAT;                  % 64×N
N = size(X,2); d = size(X,1);

% Prepare Gaussian constants exactly like loggauss
G_FG = make_gauss(mu_FG, Sigma_FG);
G_BG = make_gauss(mu_BG, Sigma_BG);

% Batch quadratic form: sum( diff .* (Q*diff) , 1 )
% Use bsxfun for compatibility
DFG    = bsxfun(@minus, X, G_FG.mu);           % 64×N
quadFG = sum( DFG .* (G_FG.Q * DFG), 1 );
logpFG = -0.5 * ( quadFG + G_FG.logdet + d*log(2*pi) ) + log(pi_FG);

DBG    = bsxfun(@minus, X, G_BG.mu);
quadBG = sum( DBG .* (G_BG.Q * DBG), 1 );
logpBG = -0.5 * ( quadBG + G_BG.logdet + d*log(2*pi) ) + log(pi_BG);

pred = reshape( logpFG > logpBG, H8, W8 );     % decision map (H-7 × W-7)
PE   = nnz( pred ~= GT ) / numel(GT);         % overall error = wrong/total
end

function [Xzz, GT, H8, W8] = build_features_if_needed(img, mask, Z)
% Return 64×N features for all sliding 8×8 windows (stride 1), no toolbox.
[H,W] = size(img); H8 = H-7; W8 = W-7;

% custom im2col (sliding 8×8)
N = H8 * W8;
cols = zeros(64, N);
k = 1;
for rr = 1:8
    for cc = 1:8
        patch = img(rr:rr+H8-1, cc:cc+W8-1);
        cols(k, :) = reshape(patch, 1, []);
        k = k + 1;
    end
end

% one-shot DCT via kron(C,C)  (equal to C*B*C' per block)
C  = dctmtx8();
T  = kron(C, C);          % 64×64
Xd = T * cols;            % 64×N

% zig-zag reordering
p   = Z(:);               % 64×1 permutation (1..64)
Xzz = Xd(p, :);           % 64×N

% ground-truth on valid region
GT  = logical(mask(1:H8, 1:W8));
end


function plot_three_curves(alpha_list, PE_pred, PE_map, PE_ml, sid, did)


LINE_W   = 1.8;
MS       = 6;            
SAVE_FIG = true;          
OUTDIR   = 'figs';        
DPI      = 400;           

f = figure('Name',sprintf('Strategy %d — D%d',sid,did), ...
           'Color','w','Units','pixels','Position',[100 100 720 540]);
ax = axes('Parent',f); hold(ax,'on'); grid(ax,'on'); ax.XScale = 'log';

k = max(1, floor(numel(alpha_list)/10));
idx = 1:k:numel(alpha_list);

p1 = semilogx(alpha_list, PE_pred, '-o', 'LineWidth',LINE_W, ...
              'MarkerIndices',idx, 'MarkerSize',MS);
p2 = semilogx(alpha_list, PE_map , '-s', 'LineWidth',LINE_W, ...
              'MarkerIndices',idx, 'MarkerSize',MS);
yline(PE_ml,'--','LineWidth',LINE_W,'Color',[.3 .3 .3]);

legend({'Predictive','MAP','ML'},'Location','southwest','Box','off');

xlabel('\alpha (log scale)');
ylabel('Probability of Error (PE)');
ytickformat('%.4f');  


yall = [PE_pred(:); PE_map(:); PE_ml];
pad  = max(1e-4, 0.03*range(yall));      % 3% padding
if pad==0, pad = 1e-4; end
ylim([min(yall)-pad, max(yall)+pad]);

ax.Position = [0.12 0.14 0.84 0.78];   
grid minor

% export
if SAVE_FIG
    if ~exist(OUTDIR,'dir'), mkdir(OUTDIR); end
    fn_png = fullfile(OUTDIR, sprintf('S%d_D%d.png', sid, did));
    exportgraphics(f, fn_png, 'Resolution', DPI);           
    fprintf('[saved] %s\n', fn_png);
    end
end


function [img, mask] = load_cheetah()
    img  = im2double(imread('cheetah.bmp')); if size(img,3)>1, img = rgb2gray(img); end
    mask = imread('cheetah_mask.bmp'); mask = mask>0;
end

function Z = load_zigzag()
    if exist('Zig-Zag Pattern.mat','file')
        S = load('Zig-Zag Pattern.mat'); fn = fieldnames(S); Z = S.(fn{1});
    else
        raw = readmatrix('Zig-Zag Pattern.txt','FileType','text'); v = raw(:); v = v(~isnan(v));
        if numel(v)~=64, error('Zig-Zag text must contain 64 numbers'); end
        Z = reshape(round(v),[8,8]); if min(Z(:))==0, Z = Z+1; end
    end
    if ~all(sort(Z(:))' == 1:64), warning('Zig-Zag should be a permutation of 1..64'); end
end

function x = zigzag64(X, Z)
    x = zeros(64,1); x(Z(:)) = X(:);
end

function [mu, Sigma] = sample_stats(X)
    mu = mean(X,1)'; Xc = X - mu.'; Sigma = (Xc.'*Xc)/max(1,size(X,1)-1);
    Sigma = Sigma + 1e-3*eye(size(Sigma));
end

function invA = inv_pd(A)
    R = chol(A,'lower'); Y = R \ eye(size(A)); invA = R' \ Y;
end

function G = make_gauss(mu, Sigma)
    mu = mu(:); R = chol(Sigma,'lower'); Q = R' \ (R \ eye(size(Sigma)));
    G.mu = mu; G.Q = Q; G.logdet = 2*sum(log(diag(R))); G.d = numel(mu);
end

function val = loggauss(x, G)
    x = x(:); diff = x - G.mu; val = -0.5*(diff.'*G.Q*diff) - 0.5*(G.logdet + G.d*log(2*pi));
end

function X = safe_dct2_8(B)
    if exist('dct2','file'); X = dct2(B); else; C = dctmtx8(); X = C*B*C'; end
end

function C = dctmtx8()
    C = zeros(8); C(1,:) = sqrt(1/8);
    for k = 2:8
        for n = 0:7
            C(k,n+1) = sqrt(2/8)*cos((pi*(2*n+1)*(k-1))/(2*8));
        end
    end
end

function subsets = load_subsets(fname)
    S = load(fname); subsets = struct([]);
    for d = 1:4
        FG = pick_field(S, {'FG','Cheeta','Cheetah','FGD'}, d);
        BG = pick_field(S, {'BG','Grass','BGD'}, d);
        subsets(d).FG = FG; subsets(d).BG = BG;
    end
end

function M = pick_field(S, keys, d)
    Dx = sprintf('D%d', d); fn = fieldnames(S);
    for i=1:numel(fn)
        name = fn{i};
        if contains(name, Dx,'IgnoreCase',true)
            for k=1:numel(keys)
                if contains(name, keys{k},'IgnoreCase',true)
                    M = S.(name); return;
                end
            end
        end
    end
    for k=1:numel(keys)
        if isfield(S, keys{k})
            val = S.(keys{k}); if iscell(val) && numel(val)>=d, M = val{d}; return; end
        end
    end
    error('Could not locate subset for %s in provided .mat file', Dx);
end

function P = load_priors(fname)
    S = load(fname);
    P.mu0_FG = pick_name(S, {'mu0_FG','mu0FG','mu_FG','muFG','mu0_cheetah'});
    P.mu0_BG = pick_name(S, {'mu0_BG','mu0BG','mu_BG','muBG','mu0_grass'});
    P.w      = pick_name(S, {'w','W','weights','weight'});
    P.mu0_FG = P.mu0_FG(:); P.mu0_BG = P.mu0_BG(:); P.w = P.w(:);
end

function alpha = load_alpha(fname)
    S = load(fname); alpha = pick_name(S, {'Alpha'}); alpha = alpha(:)';
end

function v = pick_name(S, cand)
    for i=1:numel(cand)
        if isfield(S, cand{i}), v = S.(cand{i}); return; end
    end
    fn = fieldnames(S); v = S.(fn{1});
end

function D = pick_subset(subsets, idx)
    D = subsets(idx);
end
