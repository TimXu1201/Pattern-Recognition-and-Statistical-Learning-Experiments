%% initialization
clear; 
close all;
clc;

%% estimate priors
DATA = load('TrainingSamplesDCT_8.mat');
FG = DATA.TrainsampleDCT_FG;
BG = DATA.TrainsampleDCT_BG;

nFG = size(FG,1);
nBG = size(BG,1);
pFG = nFG / (nFG + nBG);
pBG = nBG / (nFG + nBG);
fprintf('Priors: nFG=%d, nBG=%d, P(FG)=%.4f, P(BG)=%.4f\n', nFG, nBG, pFG, pBG);

%% compute P(X|Y) histograms
histFG = zeros(1,64);
histBG = zeros(1,64);

for i=1:nFG
    v = FG(i,:);
    [~, indexs] = sort(abs(v),'descend');
    x = indexs(2);
    histFG(x) = histFG(x) + 1;
end
for i=1:nBG
    v = BG(i,:);
    [~, indexs] = sort(abs(v),'descend');
    x = indexs(2);
    histBG(x) = histBG(x) + 1;
end

px_given_FG = histFG / nFG;
px_given_BG = histBG / nBG;

figure;
subplot(2,1,1); bar(1:64, px_given_FG); title('P(X|Y=cheetah)'); xlabel('index'); ylabel('prob');
subplot(2,1,2); bar(1:64, px_given_BG); title('P(X|Y=grass)'); xlabel('index'); ylabel('prob');

%% zig-zag index generation
Z = load('Zig-Zag Pattern.txt');

Z = Z + 1;  % per your instruction

zig_index = zeros(64,1);
for k=1:64
    [r,c] = find(Z==k);
    zig_index(k) = sub2ind([8 8], r, c);
end

%% load image and ground truth 
img = im2double(imread('cheetah.bmp')); % convert to range [0,1]
[H,W] = size(img);

mask = im2double(imread('cheetah_mask.bmp'));
mask_binary = mask > 0.8;  % pixel-level GT: 1 = cheetah

%% sliding windows (stride=1), assign to center pixel
nRows = H - 7;
nCols = W - 7;
pred_pixel = zeros(H, W); % will store 0/1 assigned at centers (others remain 0)
validMask = false(H, W);  % mark pixels that got assigned (centers)

fprintf('Processing %d x %d sliding windows ...\n', nRows, nCols);
for i = 1:nRows
    for j = 1:nCols
        block = img(i:i+7, j:j+7);
        D = dct2(block);
        vec = D(zig_index);
        [~, indexs] = sort(abs(vec), 'descend');
        x = indexs(2);  % feature X
        scoreFG = px_given_FG(x) * pFG;
        scoreBG = px_given_BG(x) * pBG;
        if scoreFG > scoreBG
            y = 1;
        else
            y = 0;
        end
        ci = i + 3; cj = j + 3;   % center pixel of this 8x8 window
        pred_pixel(ci, cj) = y;
        validMask(ci, cj) = true;
    end
end

% visualize predicted center-pixel mask
figure; imagesc(pred_pixel); colormap(gray(255)); axis image off;
title('Predicted pixels');

%% compute pixel-level error only over valid pixels
valid_count = sum(validMask(:));

% compute error only on centers (where validMask == true)
diff_mat = (pred_pixel ~= mask_binary) & validMask;
num_errors = sum(diff_mat(:));
prob_error_pixel = num_errors / valid_count;

fprintf('Pixel-level (centers) results: valid_pixels=%d, errors=%d, P(e)=%.4f\n', valid_count, num_errors, prob_error_pixel);




