clear; clc;

% تنظیمات
T = 100;  % طول هدف برای هم‌ترازسازی زمانی
root = '.';  % پوشه فعلی؛ در صورت نیاز تغییر بده
tag = 'a1_s3_t4';  % نمونه برای پردازش

% مسیر فایل‌ها
f_skel = fullfile(root, [tag '_skeleton.mat']);
f_iner = fullfile(root, [tag '_inertial.mat']);
f_depth = fullfile(root, [tag '_depth.mat']);

% --- بارگذاری داده‌ها ---
S = load(f_skel);   d_skel = S.d_skel;   % [J x 3 x F]
I = load(f_iner);   d_iner = I.d_iner;   % [N x 6]
D = load(f_depth);  d_depth = D.d_depth;  % [H x W x F]

% =========================
% 1) هم‌ترازسازی زمانی به طول T
% =========================
% اسکلت: [J x 3 x F] -> [T x J x 3]
Skel = resample_skeleton_to_T(d_skel, T);

% اینرسی: [N x 6] -> [T x 6]
Iner = resample_inertial_to_T(d_iner, T);

% عمق: [H x W x F] -> [H x W x T] (فقط برای محاسبه‌ی آماره‌های ساده)
Depth = resample_depth_to_T(d_depth, T);

% =========================
% 2) پیش‌پردازش
% =========================
% اسکلت: حذف ترنسلیشن + اسکیل بدنی فریم‌به‌فریم
Skel_cs = center_scale_skeleton(Skel);   % [T x J x 3]

% اینرسی: z-score هر کانال
Iner_z = zscore(Iner);                   % [T x 6]

% =========================
% 3) استخراج ویژگی‌ها (ثابت‌بعد per-trial)
% =========================
feat_skel = extract_features_skeleton(Skel_cs);  % 1 x Ds
feat_iner = extract_features_inertial(Iner_z);   % 1 x Di
feat_depth = extract_features_depth(Depth);      % 1 x Dd

% فیوژن ساده
X = [feat_skel, feat_iner, feat_depth];  % 1 x (Ds+Di+Dd)

% برچسب‌ها/فراداده‌ی همین نمونه
Y = 1;   % action id = 1 از a1
SUBJ = 3;   % s1
TRIAL = 4;   % t2
feat_info = struct('T', T, ...
                   'Ds', numel(feat_skel), ...
                   'Di', numel(feat_iner), ...
                   'Dd', numel(feat_depth), ...
                   'joints', size(Skel_cs, 2));

% ذخیرهٔ خروجی
save([tag '_ready.mat'], 'X', 'Y', 'SUBJ', 'TRIAL', 'feat_info');
disp([tag '_ready.mat saved.']);

%% ============ توابع کمکی ============

function SkelT = resample_skeleton_to_T(d_skel, T)
% d_skel: [J x 3 x F]  ← UTD-MHAD
[J, C, F] = size(d_skel);    % C=3
t0 = linspace(0, 1, F);
tT = linspace(0, 1, T);
SkelT = zeros(T, J, C);
for j = 1:J
    for c = 1:C
        SkelT(:, j, c) = interp1(t0, squeeze(d_skel(j, c, :)), tT, 'linear');
    end
end
end

function InerT = resample_inertial_to_T(d_iner, T)
% d_iner: [N x 6]
N = size(d_iner, 1);
t0 = linspace(0, 1, N);
tT = linspace(0, 1, T);
InerT = zeros(T, size(d_iner, 2));
for c = 1:size(d_iner, 2)
    InerT(:, c) = interp1(t0, d_iner(:, c), tT, 'linear');
end
end

function DepthT = resample_depth_to_T(d_depth, T)
% d_depth: [H x W x F]
[H, W, F] = size(d_depth);
t0 = linspace(0, 1, F);
tT = linspace(0, 1, T);
DepthT = zeros(H, W, T, 'like', d_depth);
for k = 1:T
    % اندیس فریم نزدیک
    f = tT(k) * (F - 1) + 1;
    f0 = floor(f); f1 = min(F, f0 + 1);
    alpha = f - f0;
    DepthT(:, :, k) = (1 - alpha) * d_depth(:, :, f0) + alpha * d_depth(:, :, f1);
end
end

function Skel_cs = center_scale_skeleton(Skel)
% Skel: [T x J x 3]
% مرکزسازی نسبت به مفصل 1 (SpineBase فرضی) و اسکیل با فاصلهٔ شانه‌ها (9 و 13)
[T, J, ~] = size(Skel);
Skel_cs = zeros(size(Skel));
% fallback اگر شانه‌ها نبودند: فاصلهٔ 1 تا 3 (SpineBase تا Neck)
for t = 1:T
    P = squeeze(Skel(t, :, :));   % [J x 3]
    root = P(1, :);              % مفصل 1 را رفرنس می‌گیریم
    P = P - root;               % مرکزسازی
    scale = NaN;
    if J >= 13
        if all(~isnan(P(9, :))) && all(~isnan(P(13, :)))
            scale = norm(P(9, :) - P(13, :));  % شانه راست و چپ
        end
    end
    if isnan(scale) || scale <= 1e-6
        if J >= 3
            scale = norm(P(1, :) - P(3, :));   % SpineBase تا Neck
        else
            scale = 1.0;
        end
    end
    Skel_cs(t, :, :) = P / max(scale, 1e-6);
end
end

function f = extract_features_skeleton(Skel_cs)
% Skel_cs: [T x J x 3] (مرکز/اسکیل شده)
[T, J, ~] = size(Skel_cs);
% به بردار زمانی تبدیل کنیم: [T x (J*3)]
X = reshape(Skel_cs, [T, J * 3]);

% مشتقات زمانی (سرعت و شتاب)
V = diff_pad(X);       % [T x D]
A = diff_pad(V);       % [T x D]

% آماره‌های زمانی روی هر بُعد، سپس میانگین‌گیری روی ابعاد برای فشردگی
stat = @(M) [mean(M, 1), std(M, 0, 1), min(M, [], 1), max(M, [], 1), rms(M), sqrt(sum(M.^2, 1) / size(M, 1))];
s_pos = stat(X);
s_vel = stat(V);
s_acc = stat(A);

% برای جلوگیری از انفجار بُعد، به جای نگه‌داشتن همهٔ ابعادِ مشترک،
% میانگین‌گیری across-dims می‌کنیم:
pool = @(v) [mean(v), std(v), max(v), min(v)];
f = [pool(s_pos), pool(s_vel), pool(s_acc)];   % 1 x Ds (کوچک و ثابت‌بعد)
end

function f = extract_features_inertial(Iner_z)
% Iner_z: [T x 6]
X = Iner_z;  % z-score شده
% ویژگی‌های زمانی برای هر کانال
m = mean(X, 1);
sd = std(X, 0, 1);
mn = min(X, [], 1);
mx = max(X, [], 1);
r = rms(X);
en = sum(X.^2, 1) / size(X, 1);

% نرخ عبور از صفر (Zero-crossing)
zcr = sum(abs(diff(sign(X), 1, 1)) > 0, 1) / (size(X, 1) - 1);

% تجمیع (concatenate برای هر 6 کانال)
f = [m, sd, mn, mx, r, en, zcr];   % 1 x (7*6) = 42 ویژگی
end

function f = extract_features_depth(Depth)
% Depth: [H x W x T]
[H, W, T] = size(Depth);

% انرژی حرکت عمق (فریم‌به‌فریم)
ME = zeros(T, 1);
for t = 2:T
    d = abs(Depth(:, :, t) - Depth(:, :, t - 1));
    ME(t) = sum(d(:)) / (H * W);   % میانگین مطلق اختلاف
end

% میانگین عمق هر فریم
MU = zeros(T, 1);
SD = zeros(T, 1);
for t = 1:T
    fr = Depth(:, :, t);
    MU(t) = mean(fr(:));
    SD(t) = std(fr(:));
end

% خلاصه‌سازی زمانی به بردار ثابت‌بعد
stat = @(x) [mean(x), std(x), min(x), max(x), rms(x)];
f = [stat(ME), stat(MU), stat(SD)];   % 1 x (5*3) = 15 ویژگی
end

function Y = diff_pad(X)
% تفاضل مرتبه 1 با حفظ طول (پدینگ صفر در ابتدا)
Y = [zeros(1, size(X, 2)); diff(X, 1, 1)];
end
