%% calculate the prior probabilities based on ci/n

data = load('TrainingSamplesDCT_8_new.mat');
FG = data.TrainsampleDCT_FG;   % cheetah
BG = data.TrainsampleDCT_BG;   % grass 


N_fg = size(FG, 1);
N_bg = size(BG, 1);
N_total = N_fg + N_bg;

% P(Y=cheetah) and P(Y=grass)
P_cheetah = N_fg / N_total;
P_grass   = N_bg / N_total;


fprintf('P(Y=cheetah) = %.4f\n', P_cheetah);
fprintf('P(Y=grass)   = %.4f\n', P_grass);


%% MLE

mu_FG = mean(FG, 1);             % 1×64 row vector (mean of cheetah class)
mu_BG = mean(BG, 1);             % 1×64 row vector (mean of grass class)

diff_FG = FG - mu_FG;            % 250×64
diff_BG = BG - mu_BG;            % 1053×64

% 64×64 Covariance matrix
Sigma_FG = (diff_FG' * diff_FG) / N_fg;  
Sigma_BG = (diff_BG' * diff_BG) / N_bg;  

%% the plots of marginal densities for the two classes 

num_points  = 200;
page_size   = 16;
subplot_rc  = [4,4];
fig_size_px = [1200, 800];
dpi         = 300;

LEG_AREA = [0.68 0.95 0.35 0.015];   

clear start_k
for k = 1:64

    if mod(k-1, page_size) == 0
        fig = figure('Units','pixels','Position',[100,100,fig_size_px]);
        start_k = k;
    end

    % parameters for k demension
    mu_k_fg = mu_FG(k);   mu_k_bg = mu_BG(k);
    var_k_fg = Sigma_FG(k,k);  var_k_bg = Sigma_BG(k,k);

    % x-axis range
    allk  = [FG(:,k); BG(:,k)];
    xmin  = min(allk);  xmax = max(allk);
    if xmin == xmax
        sigma_fg = sqrt(var_k_fg);  sigma_bg = sqrt(var_k_bg);
        s = max([sigma_fg, sigma_bg, 1e-6]);         % in case it's 0
        xmin = min(mu_k_fg, mu_k_bg) - 4*s;
        xmax = max(mu_k_fg, mu_k_bg) + 4*s;
    end
    xs = linspace(xmin, xmax, num_points);

    % pmf of 1D Gassuian
    vfg = max(var_k_fg, eps);  vbg = max(var_k_bg, eps);
    pfg = 1./sqrt(2*pi*vfg) .* exp(-(xs - mu_k_fg).^2 ./ (2*vfg));
    pbg = 1./sqrt(2*pi*vbg) .* exp(-(xs - mu_k_bg).^2 ./ (2*vbg));

    % subplot
    idx = mod(k-1, page_size) + 1;
    ax = subplot(subplot_rc(1), subplot_rc(2), idx);
    plot(ax, xs, pfg, 'r-', 'LineWidth', 1); hold(ax,'on');
    plot(ax, xs, pbg, 'b--','LineWidth', 1);
    title(ax, sprintf('Feature %d', k), 'Interpreter','none');
    grid(ax,'on');

    
    if idx == page_size || k == 64
        sgtitle(sprintf('Marginal Gaussian Densities (Features %d–%d)', start_k, k));

       
        axLegend = axes(fig, 'Units','normalized', 'Position', LEG_AREA, 'Visible','off'); 
        hold(axLegend,'on');
        
        p1 = plot(axLegend, NaN, NaN, 'r-', 'LineWidth', 1.2);
        p2 = plot(axLegend, NaN, NaN, 'b--','LineWidth', 1.2);
        lgd = legend(axLegend, [p1 p2], {'cheetah (FG)','grass (BG)'}, ...
                     'Orientation','horizontal', 'Box','off', 'Location','northwest');
        set(lgd,'FontSize',10);
        axis(axLegend,'off');

        exportgraphics(fig, sprintf('MarginalDensity_%02d-%02d.png', start_k, k), 'Resolution', dpi);
    end
end

%% pick the best8 and the worst8 based on obervation

best8  = [1 11 12 22 29 30 37 58];
worst8 = [3 4 14 16 41 42 62 64];

plot_set_export(best8,  sprintf('Best 8 Features: %s',  mat2str(best8)),  'Best8.png',  ...
                FG, BG, mu_FG, mu_BG, Sigma_FG, Sigma_BG, num_points, dpi);
plot_set_export(worst8, sprintf('Worst 8 Features: %s', mat2str(worst8)), 'Worst8.png', ...
                FG, BG, mu_FG, mu_BG, Sigma_FG, Sigma_BG, num_points, dpi);


%% classification based on 64D and best-8D 

% scan zig-zag
zigPath = 'Zig-Zag Pattern.txt';     
zig0 = dlmread(zigPath);              
ZIG  = zig0 + 1;                      

testImgPath = 'cheetah.bmp';          
I = im2double(imread(testImgPath));
if size(I,3)>1, I = rgb2gray(I); end
[H, W] = size(I);

logPriorRatio = log(P_cheetah) - log(P_grass);

S = best8;                        
d  = numel(S);

% 8D parameters
mu_FG_8    = mu_FG(S);
mu_BG_8    = mu_BG(S);
Sigma_FG_8 = Sigma_FG(S,S);
Sigma_BG_8 = Sigma_BG(S,S);
lam_FG = 1e-6 * trace(Sigma_FG_8) / d;
lam_BG = 1e-6 * trace(Sigma_BG_8) / d;
Sigma_FG_8 = Sigma_FG_8 + lam_FG * eye(d);
Sigma_BG_8 = Sigma_BG_8 + lam_BG * eye(d);
[Ufg,~] = chol(Sigma_FG_8);  logdet_FG = 2*sum(log(diag(Ufg)));
[Ubg,~] = chol(Sigma_BG_8);  logdet_BG = 2*sum(log(diag(Ubg)));
Inv_FG = inv(Sigma_FG_8);
Inv_BG = inv(Sigma_BG_8);

% sliding windows
Mask = zeros(H,W);
for ii = 1:(H-7)
    for jj = 1:(W-7)
        B = I(ii:ii+7, jj:jj+7);
        D = dct2(B);
        v64 = zeros(64,1);
        v64(ZIG(:)) = D(:);
        xS = v64(S).';
        
        dFG = xS - mu_FG_8;
        dBG = xS - mu_BG_8;
        Qfg = dFG * Inv_FG * dFG.';
        Qbg = dBG * Inv_BG * dBG.';
        
        g = -0.5*(Qfg - Qbg + (logdet_FG - logdet_BG)) + logPriorRatio;
        Mask(ii+7, jj+7) = (g > 0);
    end
end


% 64D parameters
mu_FG_64    = mu_FG;                 
mu_BG_64    = mu_BG;                 
Sigma_FG_64 = Sigma_FG;              
Sigma_BG_64 = Sigma_BG;

d64 = 64;
lambda64_FG = 1e-6 * trace(Sigma_FG_64) / d64;
lambda64_BG = 1e-6 * trace(Sigma_BG_64) / d64;
Sigma_FG_64 = Sigma_FG_64 + lambda64_FG * eye(d64);
Sigma_BG_64 = Sigma_BG_64 + lambda64_BG * eye(d64);

% compute the inverse matrix and log|Σ|
[Ufg64,~]     = chol(Sigma_FG_64);  logdet_FG_64 = 2*sum(log(diag(Ufg64)));
[Ubg64,~]     = chol(Sigma_BG_64);  logdet_BG_64 = 2*sum(log(diag(Ubg64)));
Inv_FG_64     = inv(Sigma_FG_64);
Inv_BG_64     = inv(Sigma_BG_64);


Mask64 = zeros(H, W);
for i = 1:(H-7)
    for j = 1:(W-7)
        B = I(i:i+7, j:j+7);           
        D = dct2(B);                   
        vec64 = zeros(64,1);
        vec64(ZIG(:)) = D(:);          
        x64 = vec64.';                 

        % log-likelihood 
        dFG = x64 - mu_FG_64;          
        dBG = x64 - mu_BG_64;
        Qfg = dFG * Inv_FG_64 * dFG.'; 
        Qbg = dBG * Inv_BG_64 * dBG.'; 
        g64 = -0.5*(Qfg - Qbg + (logdet_FG_64 - logdet_BG_64)) + logPriorRatio;

        Mask64(i+7, j+7) = (g64 > 0);  
    end
end


%  best-8D  mask
fig8 = figure('Units','pixels','Position',[100 100 800 600]);
imagesc(Mask);                  
colormap(gray(255));
caxis([0 1]);                    
axis image off;
title('Classification Mask (best 8 features)');

out8_vis = 'Mask_best-8D.png';
if exist(out8_vis,'file'); delete(out8_vis); end
exportgraphics(fig8, out8_vis, 'Resolution', 200);

% 64-D mask
fig64 = figure('Units','pixels','Position',[150 120 800 600]);
imagesc(Mask64);
colormap(gray(255));
caxis([0 1]);
axis image off;
title('Classification Mask (64-D full)');

out64_vis = 'Mask_64D.png';
if exist(out64_vis,'file'); delete(out64_vis); end
exportgraphics(fig64, out64_vis, 'Resolution', 200);

%% calculation of the probability of error

GT = imread('cheetah_mask.bmp');
if size(GT,3) > 1, GT = rgb2gray(GT); end
GT = im2double(GT) > 0.8;              % 1=cheetah, 0=grass

rows = 8:H;  cols = 8:W;              
E8   = (Mask(rows,cols)   ~= GT(rows,cols));
E64  = (Mask64(rows,cols) ~= GT(rows,cols));
perr8  = nnz(E8)  / numel(E8);
perr64 = nnz(E64) / numel(E64);

fprintf('Probability of error (full 64-D)      : %.4f\n',  perr64);
fprintf('Probability of error (best 8 features): %.4f\n',  perr8);


%% plot function

function plot_set_export(idx, ttl, outname, FG, BG, mu_FG, mu_BG, Sigma_FG, Sigma_BG, num_points, dpi)

    fig = figure('Units','pixels','Position',[100,100,1200,650]);
    for i = 1:8
        k = idx(i);

        mu_k_fg = mu_FG(k);   mu_k_bg = mu_BG(k);
        var_k_fg = Sigma_FG(k,k);  var_k_bg = Sigma_BG(k,k);

        % x range
        allk  = [FG(:,k); BG(:,k)];
        xmin  = min(allk);  xmax = max(allk);
        if xmin == xmax
            s = max([sqrt(var_k_fg), sqrt(var_k_bg), 1e-6]);
            xmin = min(mu_k_fg, mu_k_bg) - 4*s;
            xmax = max(mu_k_fg, mu_k_bg) + 4*s;
        end
        xs = linspace(xmin, xmax, num_points);

        % pdf
        vfg = max(var_k_fg, eps);  vbg = max(var_k_bg, eps);
        pfg = 1./sqrt(2*pi*vfg) .* exp(-(xs - mu_k_fg).^2 ./ (2*vfg));
        pbg = 1./sqrt(2*pi*vbg) .* exp(-(xs - mu_k_bg).^2 ./ (2*vbg));

        % subplot
        ax = subplot(2,4,i);
        plot(ax, xs, pfg, 'r-', 'LineWidth', 1); hold(ax,'on');
        plot(ax, xs, pbg, 'b--','LineWidth', 1);
        title(ax, sprintf('Feature %d', k), 'Interpreter','none');
        grid(ax,'on');
    end

    sgtitle(ttl);
    axLegend = axes(fig, 'Units','normalized', 'Position', [0.65 0.94 0.38 0.03], 'Visible','off'); 
    hold(axLegend,'on');
    p1 = plot(axLegend, NaN, NaN, 'r-', 'LineWidth', 1.2);
    p2 = plot(axLegend, NaN, NaN, 'b--','LineWidth', 1.2);
    lgd = legend(axLegend, [p1 p2], {'cheetah (FG)','grass (BG)'}, ...
                 'Orientation','horizontal', 'Box','off', 'Location','northwest');
    set(lgd,'FontSize',10);
    axis(axLegend,'off');


    if exist(outname,'file'); delete(outname); end   
    exportgraphics(fig, outname, 'Resolution', dpi); 
end
