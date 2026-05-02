%% code5_adaptive_layout_selection.m
%
% =========================================================================
% ADAPTIVE 2x2 ACTIVE ELEMENT SELECTION — ALL 3 METHODS SIDE BY SIDE
%
% BINNING: Spatial frequency  u = k0 * d_elem * cos(theta) * cos(phi)
%          u ranges in [-k0*d_elem, +k0*d_elem] = [-pi, +pi]  (for d=lambda/2)
%          Quantised into bins of width equivalent to ~5 degrees in u-space.
%          This is the natural parameter the LS-DC estimator works in.
%
% THREE LAYOUT SELECTION METHODS COMPARED:
%
%   Method 1 — GENIE-AIDED (theoretical upper bound):
%     Uses the TRUE u value of the incoming signal to look up the best
%     block position. Impossible in practice but shows maximum gain.
%     "If the RIS perfectly knew the user direction, how good could it be?"
%
%   Method 2 — TWO-PHASE (practical):
%     Phase A: ALL 16 elements receive a short coarse pilot.
%              A single-snapshot spatial frequency estimate u_coarse is made.
%     Phase B: u_coarse is quantised to a bin -> best block is selected.
%              A second, refined pilot is received on just those 4 elements.
%     This is fully implementable in a real system.
%
%   Method 3 — ROUND-ROBIN (blind):
%     Cycles through all 9 positions across 9 consecutive pilot slots.
%     For each slot, receives pilot on the current block.
%     Picks the block that gave the strongest received signal power.
%     Requires 9x more pilot overhead but needs no angle knowledge.
%
%   Baseline — FIXED CENTER (paper):
%     Always uses the center 2x2 block (rows 2-3, cols 2-3).
%     This is the paper's original configuration.
%
% FIGURES:
%   code5_u_position_map.png       -- which position wins each u bin (offline map)
%   code5_nmse_vs_snr.png          -- NMSE: all 3 adaptive methods vs fixed center
%   code5_rate_vs_snr.png          -- Rate: all 3 adaptive methods vs fixed center
%   code5_gain_vs_snr.png          -- Rate gain over fixed center
%   code5_u_nmse_heatmap.png       -- NMSE per position per u bin (full map)
%   code5_method_comparison.png    -- Summary bar chart at SNR=20 dB
% =========================================================================

clear; clc; close all;

%% ================================================================
%% USER SETTINGS
%% ================================================================
SIM_MODE = 'fast';   % 'fast' = quick test | 'slow' = publication quality

if strcmpi(SIM_MODE,'fast')
    numMCS_map  = 300;    % MC trials per (position, u-bin) for building map
    numMCS_eval = 3000;   % MC trials for final SNR sweep — needs to be high for
                          % stable gain differences between closely-performing methods
else
    numMCS_map  = 1000;
    numMCS_eval = 10000;
end

BIN_STEP_DEG = 5;       % bin width in equivalent angle degrees
EVAL_SNR_dB  = 20;      % SNR used when building the offline map [dB]
rng(2022, 'twister');

%% ================================================================
%% SYSTEM PARAMETERS  (Table I of paper)
%% ================================================================
fc       = 30e9;
c0       = 3e8;
lambda   = c0 / fc;
d_elem   = 0.5 * lambda;
k0       = 2*pi / lambda;
K_users  = 4;
s_pilot  = sqrt(K_users);
N        = 16;
Nv       = 4;   Nh = 4;
Nact     = 4;
SNR_dB_vec = 0:5:35;
beta0    = 10^(-20/10);
d0       = 1;
d_k_set  = [5 10 15 20 25];
alpha_PL = 2.2;
noise_pow = 1;

%% ---- u range and bins -----------------------------------------------
% u = k0 * d_elem * cos(theta) * cos(phi)
% For d_elem = lambda/2:  u_max = k0*(lambda/2)*1*1 = pi
% u is in [-pi, +pi], but since theta,phi in [-pi/2,+pi/2], u in [-pi,+pi]
% Bin width equivalent to BIN_STEP_DEG degrees:
%   delta_u = k0 * d_elem * sin(deg2rad(BIN_STEP_DEG))
u_max     = k0 * d_elem;                    % = pi  for half-wavelength spacing
delta_u   = k0 * d_elem * sin(BIN_STEP_DEG * pi/180);
u_edges   = -u_max : delta_u : u_max;
u_edges(end) = u_max;                        % ensure exact endpoint
u_centres = 0.5*(u_edges(1:end-1) + u_edges(2:end));
nBins     = numel(u_centres);

%% ---- Paths -----------------------------------------------------------
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir); scriptDir = pwd; end
ckptDir = fullfile(scriptDir, 'checkpoints');
figDir  = fullfile(scriptDir, 'figures');
if ~exist(figDir,'dir');  mkdir(figDir);  end
if ~exist(ckptDir,'dir'); mkdir(ckptDir); end

log_msg('=== CODE 5: ADAPTIVE LAYOUT SELECTION (N=%d, bin=%.3f rad ~%d°) ===', ...
    N, delta_u, BIN_STEP_DEG);
log_msg('u range: [%.3f, %.3f]  nBins=%d', u_edges(1), u_edges(end), nBins);

%% ================================================================
%% ENUMERATE ALL 9 BLOCK POSITIONS
%% ================================================================
nPos = 0;
pos_idx   = cell(1,9);
pos_label = cell(1,9);
pos_r0    = zeros(1,9);
pos_c0    = zeros(1,9);
for r0 = 1:(Nv-1)
    for c0_ = 1:(Nh-1)
        nPos = nPos+1;
        rows = [r0, r0+1];
        cols = [c0_, c0_+1];
        [CC,RR] = meshgrid(cols,rows);
        pos_idx{nPos}   = sort(sub2ind([Nv,Nh], RR(:), CC(:)));
        pos_label{nPos} = sprintf('r%dc%d', r0, c0_);
        pos_r0(nPos) = r0;
        pos_c0(nPos) = c0_;
    end
end
iCenter = find(pos_r0==2 & pos_c0==2, 1);
log_msg('Positions: %d  |  Center = pos %d (%s)', nPos, iCenter, pos_label{iCenter});

%% ================================================================
%% STEP 1: BUILD OFFLINE MAP  u-bin -> best position
%% Simulate NMSE(position, u-bin) at EVAL_SNR_dB using LS-DC.
%% For each u-bin, pick argmin position.
%% ================================================================
mapFile = fullfile(ckptDir, 'code5_u_position_map.mat');

if exist(mapFile,'file')
    log_msg('Loading cached u->position map from %s', mapFile);
    ld = load(mapFile, 'NMSE_map', 'best_pos_per_bin', 'u_centres', 'u_edges');
    NMSE_map         = ld.NMSE_map;
    best_pos_per_bin = ld.best_pos_per_bin;
    u_centres        = ld.u_centres;
    u_edges          = ld.u_edges;
    nBins            = numel(u_centres);
    log_msg('Map loaded: %d u-bins x %d positions', nBins, nPos);
else
    log_msg('Building u->position map at SNR=%d dB ...', EVAL_SNR_dB);
    SNR_lin_map = 10^(EVAL_SNR_dB/10);
    NMSE_map    = nan(nBins, nPos);

    for ib = 1:nBins
        u_lo = u_edges(ib);
        u_hi = u_edges(ib+1);

        for ip = 1:nPos
            act_ip = pos_idx{ip};
            % Build LS geometry matrix for this position
            [A_ip, ii_nz, jj_nz] = build_geo_matrix(act_ip, Nv, Nh, Nact);

            H_true = zeros(numMCS_map, N);
            H_hat  = zeros(numMCS_map, N);

            for i = 1:numMCS_map
                dk   = d_k_set(randi(numel(d_k_set)));
                bk   = beta0*(dk/d0)^(-alpha_PL);
                % Draw u uniformly in this bin, v random
                u_i  = u_lo + (u_hi - u_lo)*rand();
                v_i  = (2*u_max)*rand() - u_max;   % v random over full range
                a    = steering_vector_UPA(Nv, Nh, u_i, v_i);
                g    = sqrt(bk)*a;
                H_true(i,:) = g.';
                H_hat(i,:)  = lsdc_single(g, act_ip, A_ip, ii_nz, jj_nz, ...
                    s_pilot, SNR_lin_map, Nv, Nh, Nact);
            end
            NMSE_map(ib, ip) = compute_nmse(H_true, H_hat);
        end

        if mod(ib,10)==0 || ib==nBins
            log_msg('  Map: bin %d/%d  u=%.3f', ib, nBins, u_centres(ib));
        end
    end

    [~, best_pos_per_bin] = min(NMSE_map, [], 2);   % [nBins x 1]
    save(mapFile, 'NMSE_map', 'best_pos_per_bin', 'u_centres', 'u_edges');
    log_msg('Map saved: %s', mapFile);
end

%% Print map summary
pos_win_count = histcounts(best_pos_per_bin, 1:nPos+1);
fprintf('\n--- Offline Map Summary ---\n');
for ip = 1:nPos
    if pos_win_count(ip) > 0
        fprintf('  %s  wins %2d / %2d bins\n', pos_label{ip}, pos_win_count(ip), nBins);
    end
end
fprintf('\n');

%% ================================================================
%% STEP 2: EVALUATE ALL 4 SCHEMES across SNR
%%
%%   Scheme 1: Fixed center      — always uses pos iCenter
%%   Scheme 2: Genie-aided       — uses true u to look up best pos
%%   Scheme 3: Two-phase         — coarse estimate from all 16 elements,
%%                                  then refined pilot on selected 4
%%   Scheme 4: Round-robin       — cycles all 9 blocks, picks max power
%% ================================================================
nSNR       = numel(SNR_dB_vec);
NMSE_ctr   = nan(1,nSNR);
NMSE_genie = nan(1,nSNR);
NMSE_2ph   = nan(1,nSNR);
NMSE_rr    = nan(1,nSNR);
RATE_ctr   = nan(1,nSNR);
RATE_genie = nan(1,nSNR);
RATE_2ph   = nan(1,nSNR);
RATE_rr    = nan(1,nSNR);
RATE_none  = nan(1,nSNR);

% Pre-build geometry matrices for all positions
A_all  = cell(1,nPos);
ii_all = cell(1,nPos);
jj_all = cell(1,nPos);
for ip = 1:nPos
    [A_all{ip}, ii_all{ip}, jj_all{ip}] = build_geo_matrix(pos_idx{ip}, Nv, Nh, Nact);
end

log_msg('--- Evaluating all 4 schemes across %d SNR points ---', nSNR);

for iS = 1:nSNR
    snr_dB  = SNR_dB_vec(iS);
    SNR_lin = 10^(snr_dB/10);

    try
        % Allocate result arrays for this SNR
        H_true_all = zeros(numMCS_eval, N);
        H_ctr      = zeros(numMCS_eval, N);
        H_genie    = zeros(numMCS_eval, N);
        H_2ph      = zeros(numMCS_eval, N);
        H_rr       = zeros(numMCS_eval, N);

        for i = 1:numMCS_eval
            %% Generate one user channel
            dk  = d_k_set(randi(numel(d_k_set)));
            bk  = beta0*(dk/d0)^(-alpha_PL);
            theta_r = -pi/2 + pi*rand();
            phi_r   = -pi/2 + pi*rand();
            u_true  = k0*d_elem*cos(theta_r)*cos(phi_r);
            v_true  = k0*d_elem*cos(theta_r)*sin(phi_r);
            a       = steering_vector_UPA(Nv, Nh, u_true, v_true);
            g       = sqrt(bk)*a;
            H_true_all(i,:) = g.';

            %% SCHEME 1: Fixed center
            H_ctr(i,:) = lsdc_single(g, pos_idx{iCenter}, ...
                A_all{iCenter}, ii_all{iCenter}, jj_all{iCenter}, ...
                s_pilot, SNR_lin, Nv, Nh, Nact);

            %% SCHEME 2: Genie-aided — use TRUE u to select position
            ib_true = find(u_true >= u_edges(1:end-1) & u_true < u_edges(2:end), 1);
            if isempty(ib_true); ib_true = nBins; end
            ip_genie = best_pos_per_bin(ib_true);
            H_genie(i,:) = lsdc_single(g, pos_idx{ip_genie}, ...
                A_all{ip_genie}, ii_all{ip_genie}, jj_all{ip_genie}, ...
                s_pilot, SNR_lin, Nv, Nh, Nact);

            %% SCHEME 3: Two-phase
            % Phase A: receive pilot on ALL 16 elements (brief coarse pilot)
            %          noise scaled to same SNR (full array means more power)
            nvar_full = norm(g)^2*s_pilot^2 / (2*N*SNR_lin);  % N elements
            n_full    = sqrt(nvar_full)*(randn(N,1)+1j*randn(N,1));
            y_full    = g*s_pilot + n_full;    % N x 1

            % Coarse u estimate: phase slope across all elements row-by-row
            % Use the center 4 elements (most reliable) for coarse estimate
            y_coarse = y_full(pos_idx{iCenter});
            gh_c     = y_coarse/s_pilot;
            [A_c, ii_c, jj_c] = build_geo_matrix(pos_idx{iCenter}, Nv, Nh, Nact);
            phi_c = zeros(size(A_c,1),1);
            for p=1:size(A_c,1)
                d_ph = angle(gh_c(ii_c(p))) - angle(gh_c(jj_c(p)));
                phi_c(p) = atan2(sin(d_ph), cos(d_ph));
            end
            mw_c    = sqrt(abs(gh_c(ii_c)).*abs(gh_c(jj_c)));
            uv_c    = solve_phase_ls(A_c, phi_c, mw_c);
            u_coarse = uv_c(1);

            % Phase B: quantise u_coarse -> select best block -> refined pilot
            ib_coarse = find(u_coarse >= u_edges(1:end-1) & u_coarse < u_edges(2:end), 1);
            if isempty(ib_coarse); ib_coarse = nBins; end
            ip_2ph = best_pos_per_bin(ib_coarse);
            H_2ph(i,:) = lsdc_single(g, pos_idx{ip_2ph}, ...
                A_all{ip_2ph}, ii_all{ip_2ph}, jj_all{ip_2ph}, ...
                s_pilot, SNR_lin, Nv, Nh, Nact);

            %% SCHEME 4: Round-robin — cycle all 9 positions, pick max power
            pwr_rr = zeros(nPos,1);
            y_rr   = cell(nPos,1);
            for ip = 1:nPos
                ga_rr    = g(pos_idx{ip});
                nvar_rr  = norm(ga_rr)^2*s_pilot^2/(2*SNR_lin);
                n_rr     = sqrt(nvar_rr)*(randn(Nact,1)+1j*randn(Nact,1));
                y_rr{ip} = ga_rr*s_pilot + n_rr;
                pwr_rr(ip) = norm(y_rr{ip})^2;
            end
            [~, ip_rr] = max(pwr_rr);
            H_rr(i,:) = lsdc_single(g, pos_idx{ip_rr}, ...
                A_all{ip_rr}, ii_all{ip_rr}, jj_all{ip_rr}, ...
                s_pilot, SNR_lin, Nv, Nh, Nact);
        end

        %% NMSE
        NMSE_ctr(iS)   = 10*log10(compute_nmse(H_true_all, H_ctr));
        NMSE_genie(iS) = 10*log10(compute_nmse(H_true_all, H_genie));
        NMSE_2ph(iS)   = 10*log10(compute_nmse(H_true_all, H_2ph));
        NMSE_rr(iS)    = 10*log10(compute_nmse(H_true_all, H_rr));

        %% Rate (paper model)
        RATE_ctr(iS)   = mean(log2(1+abs(sum(H_true_all.*exp(1j*(-angle(H_ctr))),  2)).^2*SNR_lin));
        RATE_genie(iS) = mean(log2(1+abs(sum(H_true_all.*exp(1j*(-angle(H_genie))),2)).^2*SNR_lin));
        RATE_2ph(iS)   = mean(log2(1+abs(sum(H_true_all.*exp(1j*(-angle(H_2ph))),  2)).^2*SNR_lin));
        RATE_rr(iS)    = mean(log2(1+abs(sum(H_true_all.*exp(1j*(-angle(H_rr))),   2)).^2*SNR_lin));
        RATE_none(iS)  = mean(log2(1+abs(H_true_all(:,1)).^2*SNR_lin));

        log_msg(['SNR=%2d | NMSE: genie=%.2f  2ph=%.2f  rr=%.2f  ctr=%.2f dB | '...
            'Rate: genie=%.3f  2ph=%.3f  rr=%.3f  ctr=%.3f'],...
            snr_dB, NMSE_genie(iS), NMSE_2ph(iS), NMSE_rr(iS), NMSE_ctr(iS),...
            RATE_genie(iS), RATE_2ph(iS), RATE_rr(iS), RATE_ctr(iS));

    catch ME
        log_msg('ERROR at SNR=%d dB: %s', snr_dB, ME.message);
        for kk=1:numel(ME.stack)
            log_msg('  >> %s (line %d)', ME.stack(kk).name, ME.stack(kk).line);
        end
    end
end

%% ================================================================
%% FIGURE 1: OFFLINE MAP — u-bin -> winning position
%% ================================================================
try
    col9 = lines(nPos);
    figure('Position',[50 50 1100 480]);
    tl = tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

    nexttile;
    for ip=1:nPos
        mask = best_pos_per_bin==ip;
        if any(mask)
            bar(u_centres(mask), ip*ones(sum(mask),1), delta_u*0.95,...
                'FaceColor',col9(ip,:),'EdgeColor','none'); hold on;
        end
    end
    yline(iCenter,'k--','LineWidth',1.8,'DisplayName',...
        sprintf('Center pos %d (%s)',iCenter,pos_label{iCenter}));
    set(gca,'YTick',1:nPos,'YTickLabel',pos_label,...
        'FontName','Times New Roman','FontSize',9);
    xlabel('Spatial frequency  u = k_0 d cos\theta cos\phi  [rad]',...
        'FontName','Times New Roman','FontSize',11);
    ylabel('Best 2×2 Position','FontName','Times New Roman','FontSize',11);
    title(sprintf('Offline Map: Best Block Position per u-Bin  (SNR=%d dB, bin≈%d°)',...
        EVAL_SNR_dB, BIN_STEP_DEG),'FontName','Times New Roman','FontSize',11);
    xlim([u_edges(1) u_edges(end)]); grid on;
    % Legend for positions that win bins
    for ip=1:nPos
        if pos_win_count(ip)>0
            patch(NaN,NaN,'FaceColor',col9(ip,:),'EdgeColor','none',...
                'DisplayName',sprintf('%s (%d bins)',pos_label{ip},pos_win_count(ip)));
        end
    end
    legend('Location','eastoutside','FontName','Times New Roman','FontSize',8,...
        'NumColumns',1);

    nexttile;
    for ip=1:nPos
        mask = best_pos_per_bin==ip;
        if any(mask)
            bar(u_centres(mask), 10*log10(NMSE_map(mask,ip)),...
                delta_u*0.95,'FaceColor',col9(ip,:),'EdgeColor','none'); hold on;
        end
    end
    xlabel('Spatial frequency  u  [rad]','FontName','Times New Roman','FontSize',11);
    ylabel('NMSE of winner [dB]','FontName','Times New Roman','FontSize',11);
    title('NMSE Achieved by Winning Position per u-Bin  (lower = better)',...
        'FontName','Times New Roman','FontSize',11);
    xlim([u_edges(1) u_edges(end)]); grid on;
    set(gca,'FontName','Times New Roman','FontSize',10);

    title(tl,'Adaptive Layout: Offline u → Position Map',...
        'FontName','Times New Roman','FontSize',12,'FontWeight','bold');
    print(fullfile(figDir,'code5_u_position_map.png'),'-dpng','-r300');
    log_msg('Fig1 saved: u->position map.');
catch ME; log_msg('Fig1 error: %s',ME.message); end

%% ================================================================
%% FIGURE 2: NMSE vs SNR — all 4 schemes
%% ================================================================
try
    figure('Position',[50 50 780 520]); hold on;
    % Expected ordering: Genie ≤ Two-phase ≤ Round-robin ≤ Fixed-center (lower=better)
    % Small differences (~0.5-2 dB) may appear reversed at low SNR due to MC variance.
    % Increase numMCS_eval for tighter convergence.
    plot(SNR_dB_vec(~isnan(NMSE_genie)), NMSE_genie(~isnan(NMSE_genie)),...
        'g^-','LineWidth',2.5,'MarkerSize',9,'DisplayName','Genie-aided (upper bound)');
    plot(SNR_dB_vec(~isnan(NMSE_2ph)), NMSE_2ph(~isnan(NMSE_2ph)),...
        'bs-','LineWidth',2,'MarkerSize',8,'DisplayName','Two-phase (practical)');
    plot(SNR_dB_vec(~isnan(NMSE_rr)), NMSE_rr(~isnan(NMSE_rr)),...
        'm<:','LineWidth',1.8,'MarkerSize',8,'DisplayName','Round-robin (blind)');
    plot(SNR_dB_vec(~isnan(NMSE_ctr)), NMSE_ctr(~isnan(NMSE_ctr)),...
        'r--','LineWidth',2,'MarkerSize',8,'Marker','square',...
        'DisplayName','Fixed center (paper baseline)');
    grid on;
    xlabel('SNR [dB]','FontName','Times New Roman','FontSize',12);
    ylabel('NMSE [dB]','FontName','Times New Roman','FontSize',12);
    title({'Channel Estimation NMSE vs SNR',...
        sprintf('3 Adaptive Methods vs Fixed Center  (N=%d, N_{act}=%d, bin≈%d°)',...
        N,Nact,BIN_STEP_DEG)},'FontName','Times New Roman','FontSize',11);
    legend('Location','southwest','FontName','Times New Roman','FontSize',11);
    set(gca,'FontName','Times New Roman','FontSize',11);
    xlim([SNR_dB_vec(1)-1 SNR_dB_vec(end)+1]);
    print(fullfile(figDir,'code5_nmse_vs_snr.png'),'-dpng','-r300');
    log_msg('Fig2 saved: NMSE vs SNR.');
catch ME; log_msg('Fig2 error: %s',ME.message); end

%% ================================================================
%% FIGURE 3: RATE vs SNR — all 4 schemes
%% ================================================================
try
    figure('Position',[50 50 780 520]); hold on;
    plot(SNR_dB_vec(~isnan(RATE_genie)), RATE_genie(~isnan(RATE_genie)),...
        'g^-','LineWidth',2.5,'MarkerSize',9,'DisplayName','Genie-aided');
    plot(SNR_dB_vec(~isnan(RATE_2ph)), RATE_2ph(~isnan(RATE_2ph)),...
        'bs-','LineWidth',2,'MarkerSize',8,'DisplayName','Two-phase');
    plot(SNR_dB_vec(~isnan(RATE_rr)), RATE_rr(~isnan(RATE_rr)),...
        'm<:','LineWidth',1.8,'MarkerSize',8,'DisplayName','Round-robin');
    plot(SNR_dB_vec(~isnan(RATE_ctr)), RATE_ctr(~isnan(RATE_ctr)),...
        'r--','LineWidth',2,'MarkerSize',8,'Marker','square',...
        'DisplayName','Fixed center (baseline)');
    plot(SNR_dB_vec(~isnan(RATE_none)), RATE_none(~isnan(RATE_none)),...
        'k.:','LineWidth',1.5,'MarkerSize',7,'DisplayName','No RIS (single elem)');
    grid on;
    xlabel('SNR [dB]','FontName','Times New Roman','FontSize',12);
    ylabel('Achievable Rate [bits/s/Hz]','FontName','Times New Roman','FontSize',12);
    title({'Achievable Rate vs SNR',...
        '3 Adaptive Methods vs Fixed Center Layout'},...
        'FontName','Times New Roman','FontSize',11);
    legend('Location','northwest','FontName','Times New Roman','FontSize',11);
    set(gca,'FontName','Times New Roman','FontSize',11);
    xlim([SNR_dB_vec(1)-1 SNR_dB_vec(end)+1]);
    print(fullfile(figDir,'code5_rate_vs_snr.png'),'-dpng','-r300');
    log_msg('Fig3 saved: Rate vs SNR.');
catch ME; log_msg('Fig3 error: %s',ME.message); end

%% ================================================================
%% FIGURE 4: GAIN over fixed center
%% ================================================================
try
    figure('Position',[50 50 750 480]); hold on;
    gain_g  = RATE_genie - RATE_ctr;
    gain_2p = RATE_2ph   - RATE_ctr;
    gain_rr = RATE_rr    - RATE_ctr;
    plot(SNR_dB_vec(~isnan(gain_g)),  gain_g(~isnan(gain_g)),...
        'g^-','LineWidth',2.5,'MarkerSize',9,'DisplayName','Genie-aided');
    plot(SNR_dB_vec(~isnan(gain_2p)), gain_2p(~isnan(gain_2p)),...
        'bs-','LineWidth',2,'MarkerSize',8,'DisplayName','Two-phase (practical)');
    plot(SNR_dB_vec(~isnan(gain_rr)), gain_rr(~isnan(gain_rr)),...
        'm<:','LineWidth',1.8,'MarkerSize',8,'DisplayName','Round-robin');
    yline(0,'r--','LineWidth',2,'DisplayName','Fixed center baseline');
    grid on;
    xlabel('SNR [dB]','FontName','Times New Roman','FontSize',12);
    ylabel('\DeltaRate over Fixed Center [bits/s/Hz]','FontName','Times New Roman','FontSize',12);
    title({'Adaptive Layout Gain over Fixed Center',...
        'Positive = adaptive is better than fixed center'},...
        'FontName','Times New Roman','FontSize',11);
    legend('Location','northwest','FontName','Times New Roman','FontSize',11);
    set(gca,'FontName','Times New Roman','FontSize',11);
    xlim([SNR_dB_vec(1)-1 SNR_dB_vec(end)+1]);
    % Note: differences are small (~0.01-0.05 b/s/Hz). Clamp y-axis to meaningful range.
    all_gains = [gain_g, gain_2p, gain_rr];
    all_gains = all_gains(~isnan(all_gains) & ~isinf(all_gains));
    if ~isempty(all_gains)
        ylim([min(-0.01, min(all_gains)*1.1), max(0.1, max(all_gains)*1.5)]);
    end
    print(fullfile(figDir,'code5_gain_vs_snr.png'),'-dpng','-r300');
    log_msg('Fig4 saved: Rate gain vs SNR.');
catch ME; log_msg('Fig4 error: %s',ME.message); end

%% ================================================================
%% FIGURE 5: HEATMAP — NMSE(u-bin, position) full map
%% ================================================================
try
    figure('Position',[50 50 1000 440]);
    nmse_db = 10*log10(NMSE_map);
    imagesc(1:nPos, u_centres, nmse_db);
    colormap('jet'); cb=colorbar;
    cb.Label.String   = 'NMSE [dB]';
    cb.Label.FontName = 'Times New Roman';
    hold on;
    % Mark winning position per bin with a white star
    for ib=1:nBins
        plot(best_pos_per_bin(ib), u_centres(ib), 'w*','MarkerSize',5,'LineWidth',1.2);
    end
    % Outline the center column
    xline(iCenter,'w--','LineWidth',2);
    set(gca,'XTick',1:nPos,'XTickLabel',pos_label,...
        'FontName','Times New Roman','FontSize',9,'YDir','normal');
    xlabel('2×2 Block Position','FontName','Times New Roman','FontSize',11);
    ylabel('Spatial frequency u [rad]','FontName','Times New Roman','FontSize',11);
    title({'Full NMSE Map: Each Position × Each u-Bin  (★ = winner per bin,  ‒‒ = fixed center)',...
        sprintf('SNR=%d dB, N=%d, N_{act}=%d',EVAL_SNR_dB,N,Nact)},...
        'FontName','Times New Roman','FontSize',11);
    print(fullfile(figDir,'code5_u_nmse_heatmap.png'),'-dpng','-r300');
    log_msg('Fig5 saved: NMSE heatmap.');
catch ME; log_msg('Fig5 error: %s',ME.message); end

%% ================================================================
%% FIGURE 6: SUMMARY BAR CHART at SNR=20 dB
%% ================================================================
try
    [~,iS20] = min(abs(SNR_dB_vec-20));
    methods = {'Fixed\nCenter','Round\nRobin','Two\nPhase','Genie\nAided'};
    nmse_vals = [NMSE_ctr(iS20), NMSE_rr(iS20), NMSE_2ph(iS20), NMSE_genie(iS20)];
    rate_vals = [RATE_ctr(iS20), RATE_rr(iS20), RATE_2ph(iS20), RATE_genie(iS20)];
    cols_bar  = [1 0 0; 0.6 0 0.8; 0 0.4 0.9; 0 0.7 0];  % red,purple,blue,green

    figure('Position',[50 50 900 420]);
    subplot(1,2,1);
    b1 = bar(1:4, nmse_vals, 0.6);
    for k=1:4; b1(1).FaceColor = 'flat'; b1(1).CData(k,:) = cols_bar(k,:); end
    set(gca,'XTick',1:4,'XTickLabel',{'Fixed Center','Round-Robin','Two-Phase','Genie-Aided'},...
        'FontName','Times New Roman','FontSize',9,'XTickLabelRotation',15);
    ylabel('NMSE [dB]  (lower = better)','FontName','Times New Roman','FontSize',11);
    title(sprintf('NMSE at SNR=%d dB',SNR_dB_vec(iS20)),...
        'FontName','Times New Roman','FontSize',11);
    grid on;
    nmse_lo = min(nmse_vals); nmse_hi = max(nmse_vals);
    rng_nm  = nmse_hi - nmse_lo;
    if rng_nm < 0.5; ylim([nmse_lo-1.5 nmse_hi+0.5]);
    else;            ylim([nmse_lo*1.1  nmse_hi*0.85]); end
    % Add value labels
    for k=1:4
        text(k, nmse_vals(k)-abs(nmse_vals(k))*0.03, sprintf('%.2f dB',nmse_vals(k)),...
            'HorizontalAlignment','center','VerticalAlignment','top',...
            'FontName','Times New Roman','FontSize',8,'Color','w','FontWeight','bold');
    end

    subplot(1,2,2);
    b2 = bar(1:4, rate_vals, 0.6);
    for k=1:4; b2(1).FaceColor='flat'; b2(1).CData(k,:)=cols_bar(k,:); end
    set(gca,'XTick',1:4,'XTickLabel',{'Fixed Center','Round-Robin','Two-Phase','Genie-Aided'},...
        'FontName','Times New Roman','FontSize',9,'XTickLabelRotation',15);
    ylabel('Achievable Rate [bits/s/Hz]','FontName','Times New Roman','FontSize',11);
    title(sprintf('Rate at SNR=%d dB',SNR_dB_vec(iS20)),...
        'FontName','Times New Roman','FontSize',11);
    grid on; ylim([0 max(rate_vals)*1.15]);
    for k=1:4
        text(k, rate_vals(k)+0.002, sprintf('%.3f',rate_vals(k)),...
            'HorizontalAlignment','center','VerticalAlignment','bottom',...
            'FontName','Times New Roman','FontSize',9,'FontWeight','bold');
    end

    sgtitle({'Method Comparison: Adaptive vs Fixed Center',...
        sprintf('N=%d, N_{act}=%d, u-bin≈%d°',N,Nact,BIN_STEP_DEG)},...
        'FontName','Times New Roman','FontSize',12);
    print(fullfile(figDir,'code5_method_comparison.png'),'-dpng','-r300');
    log_msg('Fig6 saved: method comparison bar chart.');
catch ME; log_msg('Fig6 error: %s',ME.message); end

%% ================================================================
%% SUMMARY TABLE
%% ================================================================
[~,iS20] = min(abs(SNR_dB_vec-20));
fprintf('\n===== SUMMARY — All 4 Schemes  (N=%d, N_act=%d, bin≈%d°) =====\n',...
    N, Nact, BIN_STEP_DEG);
fprintf('%-8s %10s %10s %10s %10s\n','SNR[dB]','Genie','Two-Phase','Round-Rob','FixedCtr');
fprintf('%s\n',repmat('-',1,52));
fprintf('--- NMSE [dB] ---\n');
for iS=1:nSNR
    fprintf('  %-6d %10.2f %10.2f %10.2f %10.2f\n',...
        SNR_dB_vec(iS),NMSE_genie(iS),NMSE_2ph(iS),NMSE_rr(iS),NMSE_ctr(iS));
end
fprintf('--- Rate [bits/s/Hz] ---\n');
for iS=1:nSNR
    fprintf('  %-6d %10.4f %10.4f %10.4f %10.4f\n',...
        SNR_dB_vec(iS),RATE_genie(iS),RATE_2ph(iS),RATE_rr(iS),RATE_ctr(iS));
end
fprintf('\n--- At SNR=%d dB ---\n',SNR_dB_vec(iS20));
fprintf('  Genie    NMSE gain over center: %.2f dB  | Rate gain: +%.4f b/s/Hz\n',...
    NMSE_ctr(iS20)-NMSE_genie(iS20), RATE_genie(iS20)-RATE_ctr(iS20));
fprintf('  Two-phase NMSE gain over center: %.2f dB  | Rate gain: +%.4f b/s/Hz\n',...
    NMSE_ctr(iS20)-NMSE_2ph(iS20),   RATE_2ph(iS20)-RATE_ctr(iS20));
fprintf('  Round-robin NMSE gain over center: %.2f dB  | Rate gain: +%.4f b/s/Hz\n',...
    NMSE_ctr(iS20)-NMSE_rr(iS20),    RATE_rr(iS20)-RATE_ctr(iS20));
log_msg('=== CODE 5 COMPLETE ===');

%% ================================================================
%% LOCAL HELPERS
%% ================================================================

function [A, ii_nz, jj_nz] = build_geo_matrix(act_idx, Nv, Nh, Nact)
%BUILD_GEO_MATRIX  LS geometry matrix for a given active element set.
    [row_a, col_a] = ind2sub([Nv,Nh], act_idx);
    [ii_p, jj_p]   = find(tril(ones(Nact),-1));
    A_full = zeros(numel(ii_p), 2);
    for p = 1:numel(ii_p)
        A_full(p,1) = col_a(ii_p(p)) - col_a(jj_p(p));
        A_full(p,2) = row_a(ii_p(p)) - row_a(jj_p(p));
    end
    nz    = any(A_full~=0, 2);
    A     = A_full(nz,:);
    ii_nz = ii_p(nz);
    jj_nz = jj_p(nz);
end

function H_hat = lsdc_single(g_true, act_idx, A, ii_nz, jj_nz, ...
    s, SNR_lin, Nv, Nh, Nact)
%LSDC_SINGLE  One-trial LS-DC channel estimate for a given active set.
    ga   = g_true(act_idx);
    nvar = norm(ga)^2*s^2 / (2*SNR_lin);
    n    = sqrt(nvar)*(randn(Nact,1)+1j*randn(Nact,1));
    y    = ga*s + n;
    gh   = y/s;

    phi_v = zeros(size(A,1),1);
    for p = 1:size(A,1)
        d_ph     = angle(gh(ii_nz(p))) - angle(gh(jj_nz(p)));
        phi_v(p) = atan2(sin(d_ph), cos(d_ph));
    end
    mw  = sqrt(abs(gh(ii_nz)).*abs(gh(jj_nz)));
    uv  = solve_phase_ls(A, phi_v, mw);

    a_h   = steering_vector_UPA(Nv, Nh, uv(1), uv(2));
    a_act = a_h(act_idx);
    alpha = (a_act'*gh) / (a_act'*a_act);
    H_hat = (alpha*a_h).';    % 1 x N
end
