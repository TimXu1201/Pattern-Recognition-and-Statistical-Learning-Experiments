data=load('TrainingSamplesDCT_8.mat');
bg=data.TrainsampleDCT_BG;
fg=data.TrainsampleDCT_FG;

n_bg=size(bg,1);
n_fg=size(fg,1);
n_total=n_bg+n_fg;

p_cheetah=n_fg/n_total;
p_grass=n_bg/n_total;


fprintf('n_bg=%d,n_fg=%d,n_total=%d\n',n_bg,n_fg,n_total);
fprintf('p_cheetah=%4.4f,p_grass=%4.4f',p_cheetah,p_grass);

[~, idx_fg_sorted] = sort(abs(fg), 2, 'descend');
second_idx_fg = idx_fg_sorted(:, 2);

[~, idx_bg_sorted] = sort(abs(bg), 2, 'descend');
second_idx_bg = idx_bg_sorted(:, 2);

% --- 绘制直方图 ---
num_bins = 64; % 一共有64个可能位置
edges = 0.5:1:64.5; % bin边界，确保每个整数都有独立的bin

hist_fg = histcounts(second_idx_fg, edges, 'Normalization', 'probability');
hist_bg = histcounts(second_idx_bg, edges, 'Normalization', 'probability');

figure;
bar(1:num_bins, [hist_fg; hist_bg]');
legend('P(X|cheetah)', 'P(X|grass)');
xlabel('DCT coefficient index (1–64)');
ylabel('Probability');
title('Distribution of the 2nd largest DCT coefficient index');