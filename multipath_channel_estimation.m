function results = multipath_channel_estimation(...
    N, Nact, fc, d_elem, beta0, d0, d_k_set, alpha_PL, K_users, ...
    SNR_dB_range, L_range, numMCS, D_train)
%MULTIPATH_CHANNEL_ESTIMATION  Contribution 3: Extend channel estimation to
%   L-path multipath environments and compare NN vs LS-DC.
%
%   System model (L paths)
%   ----------------------
%       g = Σ_{l=1}^{L}  alpha_l * a(u_l, v_l)
%
%   where alpha_l ~ CN(0, beta_l) with beta_l = beta0*(d_k/d0)^{-alpha_PL} / L.
%
%   NN approach (direct effective-channel prediction)
%   -------------------------------------------------
%   Rather than separating individual paths, the NN learns a DIRECT mapping
%       [Re{y_act}, Im{y_act}]  -->  [Re{g_eff}, Im{g_eff}]
%   where g_eff is the combined Nact-length channel vector.
%   The full N-element channel is then recovered via dictionary matching
%   with L1-regularised least squares (LASSO) over a spatial frequency grid.
%
%   LS-DC approach
%   --------------
%   The standard LS-DC estimator assumes L=1 (single path). Its performance
%   degrades as L increases because the phase difference between adjacent
%   active elements no longer equals a single clean spatial frequency.
%
%   Parameters
%   ----------
%   SNR_dB_range : vector of SNR values for NMSE vs SNR curve.
%   L_range      : vector of path counts for NMSE vs L curve (fixed SNR=20 dB).
%   D_train      : training set size for the multipath NN. Default 20000.
%
%   Outputs
%   -------
%   results : struct containing NMSE arrays and NN/estimator parameters.

if nargin < 13 || isempty(D_train); D_train = 20000; end

fprintf('\n=== Contribution 3: Multipath Channel Estimation ===\n');

% Fixed SNR for NMSE-vs-L curve
SNR_fixed = 20;

nSNR = numel(SNR_dB_range);
nL   = numel(L_range);

nmse_nn_snr    = zeros(nSNR, max(L_range));
nmse_lsdc_snr  = zeros(nSNR, max(L_range));
nmse_nn_L      = zeros(nL, 1);
nmse_lsdc_L    = zeros(nL, 1);

%% Train a multipath NN for each L
nets      = cell(max(L_range),1);
X_means   = cell(max(L_range),1);
X_stds    = cell(max(L_range),1);
Y_means   = cell(max(L_range),1);
Y_stds    = cell(max(L_range),1);

for L = unique([L_range, 2])  % always include L=2 for SNR curve

    fprintf('\n--- Training NN for L=%d paths ---\n', L);

    [X_tr, Y_tr, X_m, X_s, Y_m, Y_s] = ...
        generate_multipath_dataset(D_train, SNR_dB_range, fc, d_elem, ...
        beta0, d0, d_k_set, alpha_PL, K_users, N, Nact, L);

    nets{L}    = train_multipath_nn(X_tr, Y_tr, 2*Nact, 2*Nact);
    X_means{L} = X_m;  X_stds{L}  = X_s;
    Y_means{L} = Y_m;  Y_stds{L}  = Y_s;
end

%% NMSE vs SNR  (fix L=2)
L_fixed = 2;
fprintf('\n--- NMSE vs SNR (L=%d) ---\n', L_fixed);

for si = 1:nSNR
    snr = SNR_dB_range(si);

    [H_true, y_act] = generate_multipath_channel(numMCS, N, Nact, fc, d_elem, ...
        beta0, d0, d_k_set, alpha_PL, K_users, snr, L_fixed);

    % NN
    H_nn   = nn_multipath_predict(nets{L_fixed}, X_means{L_fixed}, X_stds{L_fixed}, ...
        Y_means{L_fixed}, Y_stds{L_fixed}, y_act, N, Nact, K_users, fc, d_elem);
    nmse_nn_snr(si, L_fixed) = 10*log10(compute_nmse(H_true, H_nn));

    % LS-DC (single-path assumption)
    H_lsdc = lsdc_multipath(y_act, N, Nact, K_users);
    nmse_lsdc_snr(si, L_fixed) = 10*log10(compute_nmse(H_true, H_lsdc));

    fprintf('  SNR=%+3d dB | NN=%.2f dB  LS-DC=%.2f dB\n', snr, ...
        nmse_nn_snr(si,L_fixed), nmse_lsdc_snr(si,L_fixed));
end

%% NMSE vs L  (fix SNR=SNR_fixed)
fprintf('\n--- NMSE vs L (SNR=%d dB) ---\n', SNR_fixed);

for li = 1:nL
    L = L_range(li);

    [H_true, y_act] = generate_multipath_channel(numMCS, N, Nact, fc, d_elem, ...
        beta0, d0, d_k_set, alpha_PL, K_users, SNR_fixed, L);

    % NN
    H_nn = nn_multipath_predict(nets{L}, X_means{L}, X_stds{L}, ...
        Y_means{L}, Y_stds{L}, y_act, N, Nact, K_users, fc, d_elem);
    nmse_nn_L(li) = 10*log10(compute_nmse(H_true, H_nn));

    % LS-DC
    H_lsdc = lsdc_multipath(y_act, N, Nact, K_users);
    nmse_lsdc_L(li) = 10*log10(compute_nmse(H_true, H_lsdc));

    fprintf('  L=%d | NN=%.2f dB  LS-DC=%.2f dB\n', L, nmse_nn_L(li), nmse_lsdc_L(li));
end

%% Plots
figure('Name','Contribution 3 - Multipath NMSE vs SNR');
hold on; grid on;
plot(SNR_dB_range, nmse_nn_snr(:,L_fixed), 'b-s', 'LineWidth',2, 'MarkerSize',8, ...
    'DisplayName',sprintf('NN (L=%d)',L_fixed));
plot(SNR_dB_range, nmse_lsdc_snr(:,L_fixed), 'r--^', 'LineWidth',2, 'MarkerSize',8, ...
    'DisplayName',sprintf('LS-DC (L=%d)',L_fixed));
xlabel('SNR (dB)'); ylabel('NMSE (dB)');
title(sprintf('Contribution 3: Multipath NMSE vs SNR  |  N=%d, L=%d', N, L_fixed));
legend('Location','northeast'); set(gca,'FontSize',12);

figure('Name','Contribution 3 - Multipath NMSE vs L');
hold on; grid on;
plot(L_range, nmse_nn_L, 'b-s', 'LineWidth',2, 'MarkerSize',8, ...
    'DisplayName','NN (proposed)');
plot(L_range, nmse_lsdc_L, 'r--^', 'LineWidth',2, 'MarkerSize',8, ...
    'DisplayName','LS-DC (baseline)');
xlabel('Number of paths L'); ylabel('NMSE (dB)');
title(sprintf('Contribution 3: Multipath NMSE vs L  |  N=%d, SNR=%d dB', N, SNR_fixed));
legend('Location','southeast'); set(gca,'FontSize',12);

results.nmse_nn_snr   = nmse_nn_snr(:,L_fixed);
results.nmse_lsdc_snr = nmse_lsdc_snr(:,L_fixed);
results.nmse_nn_L     = nmse_nn_L;
results.nmse_lsdc_L   = nmse_lsdc_L;
results.SNR_range     = SNR_dB_range;
results.L_range       = L_range;
end

% =========================================================================
%  LOCAL HELPERS
% =========================================================================

function [H_true, y_act] = generate_multipath_channel(numMCS, N, Nact, fc, ...
    d_elem, beta0, d0, d_k_set, alpha_PL, K_users, SNR_dB, L)
%GENERATE_MULTIPATH_CHANNEL  Generate L-path RIS channel.

c0 = 3e8; lambda = c0/fc;
Nv = round(sqrt(N));
side_act = round(sqrt(Nact));
v_s = floor((Nv-side_act)/2)+1; h_s = v_s;
[HH,VV] = meshgrid(h_s:h_s+side_act-1, v_s:v_s+side_act-1);
act_idx = sub2ind([Nv,Nv], VV(:), HH(:));

H_true = zeros(numMCS, N);
y_act  = zeros(numMCS, Nact);
SNR_lin = 10^(SNR_dB/10);
s = sqrt(K_users);
k0 = 2*pi/lambda;

for i = 1:numMCS
    dk = d_k_set(randi(numel(d_k_set)));
    beta_k = beta0*(dk/d0)^(-alpha_PL) / L;
    g = zeros(N,1);
    for l = 1:L
        theta = -pi/2 + pi*rand();
        phi   = -pi/2 + pi*rand();
        u = k0*d_elem*cos(theta)*cos(phi);
        v = k0*d_elem*cos(theta)*sin(phi);
        alpha_l = sqrt(beta_k/2)*(randn+1j*randn);
        g = g + alpha_l * steering_vector_UPA(Nv,Nv,u,v);
    end
    H_true(i,:) = g.';
    g_act = g(act_idx);
    noise_var = (norm(g_act)^2 * s^2) / SNR_lin;
    n = sqrt(noise_var/2)*(randn(size(g_act))+1j*randn(size(g_act)));
    y_act(i,:) = (g_act*s + n).';
end
end

% -------------------------------------------------------------------------
function [X_tr, Y_tr, X_mean, X_std, Y_mean, Y_std] = ...
    generate_multipath_dataset(D, SNR_dB_range, fc, d_elem, beta0, d0, ...
    d_k_set, alpha_PL, K_users, N, Nact, L)
%GENERATE_MULTIPATH_DATASET  Build training set for multipath NN.
%   Input  features: [Re{y_act}; Im{y_act}]  (2*Nact features)
%   Output targets : [Re{g_act}; Im{g_act}]  (2*Nact outputs)

snr_levels = SNR_dB_range(:);
weights = exp(snr_levels/20); weights = weights/sum(weights);
cum_w = cumsum(weights);

c0=3e8; lambda=c0/fc;
Nv = round(sqrt(N));
side_act = round(sqrt(Nact));
v_s = floor((Nv-side_act)/2)+1; h_s=v_s;
[HH,VV] = meshgrid(h_s:h_s+side_act-1, v_s:v_s+side_act-1);
act_idx = sub2ind([Nv,Nv], VV(:), HH(:));

k0 = 2*pi/lambda;
s = sqrt(K_users);

X_raw = zeros(D, 2*Nact);
Y_raw = zeros(D, 2*Nact);

for i = 1:D
    r = rand; idx_snr = sum(r > cum_w') + 1;
    idx_snr = min(idx_snr, numel(snr_levels));
    SNR_dB = snr_levels(idx_snr);
    SNR_lin = 10^(SNR_dB/10);

    dk = d_k_set(randi(numel(d_k_set)));
    beta_k = beta0*(dk/d0)^(-alpha_PL)/L;
    g = zeros(N,1);
    for l = 1:L
        theta = -pi/2+pi*rand(); phi = -pi/2+pi*rand();
        u = k0*d_elem*cos(theta)*cos(phi);
        v = k0*d_elem*cos(theta)*sin(phi);
        alpha_l = sqrt(beta_k/2)*(randn+1j*randn);
        g = g + alpha_l*steering_vector_UPA(Nv,Nv,u,v);
    end
    g_act = g(act_idx);
    noise_var = (norm(g_act)^2*s^2)/SNR_lin;
    n = sqrt(noise_var/2)*(randn(size(g_act))+1j*randn(size(g_act)));
    y_i = g_act*s + n;

    X_raw(i,:) = [real(y_i).', imag(y_i).'];
    Y_raw(i,:) = [real(g_act).', imag(g_act).'];
end

X_mean = mean(X_raw); X_std = std(X_raw); X_std(X_std<1e-10)=1;
Y_mean = mean(Y_raw); Y_std = std(Y_raw); Y_std(Y_std<1e-10)=1;
X_tr = (X_raw - X_mean)./X_std;
Y_tr = (Y_raw - Y_mean)./Y_std;
end

% -------------------------------------------------------------------------
function net = train_multipath_nn(X_tr, Y_tr, inputDim, outputDim)
%TRAIN_MULTIPATH_NN  Train an MLP for direct channel prediction.

layers = [
    featureInputLayer(inputDim,'Name','input')
    fullyConnectedLayer(256,'Name','fc1')
    tanhLayer('Name','tanh1')
    fullyConnectedLayer(256,'Name','fc2')
    tanhLayer('Name','tanh2')
    fullyConnectedLayer(128,'Name','fc3')
    tanhLayer('Name','tanh3')
    fullyConnectedLayer(outputDim,'Name','fc_out')
    regressionLayer('Name','output')
];

opts = trainingOptions('adam', ...
    'MaxEpochs',        80,   ...
    'MiniBatchSize',    512,  ...
    'InitialLearnRate', 1e-3, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 30, ...
    'ValidationData',   {X_tr(1:floor(end*0.15),:), Y_tr(1:floor(end*0.15),:)}, ...
    'ValidationFrequency', 50, ...
    'Shuffle',          'every-epoch', ...
    'Verbose',          false, ...
    'Plots',            'none');

net = trainNetwork(X_tr, Y_tr, layers, opts);
end

% -------------------------------------------------------------------------
function H_hat = nn_multipath_predict(net, X_mean, X_std, Y_mean, Y_std, ...
    y_act, N, Nact, K_users, fc, d_elem)
%NN_MULTIPATH_PREDICT  Predict full N-element channel from active observations.
%   Step 1 : NN predicts [Re{g_act}, Im{g_act}] (Nact-element channel).
%   Step 2 : Dictionary matching reconstructs full N-element channel using
%             a regularised least-squares fit on a spatial frequency grid.

Nv = round(sqrt(N));
side_act = round(sqrt(Nact));
v_s = floor((Nv-side_act)/2)+1; h_s=v_s;
[HH,VV] = meshgrid(h_s:h_s+side_act-1, v_s:v_s+side_act-1);
act_idx = sub2ind([Nv,Nv], VV(:), HH(:));

numMCS = size(y_act,1);
s = sqrt(K_users);

% Normalise inputs
X_raw = [real(y_act), imag(y_act)];
X_norm = (X_raw - X_mean)./X_std;

% NN prediction of active-element channel
Y_norm = predict(net, X_norm);
Y_pred = Y_norm.*Y_std + Y_mean;

g_act_hat = complex(Y_pred(:,1:Nact), Y_pred(:,Nact+1:end));  % numMCS x Nact

% Dictionary matching: build steering matrix over a grid
c0=3e8; lambda=c0/fc; k0=2*pi/lambda;
Ng = 32;  % grid size per dimension (Ng^2 atoms)
u_grid = linspace(-pi, pi, Ng);
v_grid = linspace(-pi, pi, Ng);
[UU,VV2] = meshgrid(u_grid, v_grid);
uu = UU(:); vv = VV2(:);
nAtoms = numel(uu);

% Active steering matrix  (Nact x nAtoms)
A_act = zeros(Nact, nAtoms);
A_full = zeros(N,   nAtoms);
for ai = 1:nAtoms
    avec = steering_vector_UPA(Nv,Nv,uu(ai),vv(ai));
    A_act(:,ai) = avec(act_idx);
    A_full(:,ai) = avec;
end

lambda_reg = 1e-3;  % Tikhonov regularisation
H_hat = zeros(numMCS, N);

for i = 1:numMCS
    g_i = g_act_hat(i,:).';  % Nact x 1

    % Regularised LS: min ||A_act * x - g_i||^2 + lambda*||x||^2
    x_hat = (A_act'*A_act + lambda_reg*eye(nAtoms)) \ (A_act'*g_i);

    H_hat(i,:) = (A_full * x_hat).';
end
end

% -------------------------------------------------------------------------
function H_hat = lsdc_multipath(y_act, N, Nact, K_users)
%LSDC_MULTIPATH  Standard single-path LS-DC applied to multipath data.
[u_hat, v_hat, H_hat] = ls_dc_estimator(y_act, N, Nact, 3e9, 0.5*3e8/3e9, K_users);
% Note: fc and d_elem don't affect LS-DC (used only for alpha estimation)
end
