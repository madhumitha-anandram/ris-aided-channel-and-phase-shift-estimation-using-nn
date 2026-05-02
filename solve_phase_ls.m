function [uv, u_coarse, v_coarse] = solve_phase_ls(A, phi_vec_wrapped, mag_weight)
%SOLVE_PHASE_LS  Two-stage robust weighted LS for the phase-difference system.
%
%   [uv, u_coarse, v_coarse] = SOLVE_PHASE_LS(A, phi_vec_wrapped, mag_weight)
%
%   Solves  A * [u; v] = phi_vec_true  given WRAPPED phase observations.
%
%   THE PHASE WRAPPING PROBLEM
%   ---------------------------
%   The steering vector model gives phase difference between elements i,j:
%       phi_ij = u * delta_col + v * delta_row
%   We only observe phi_ij wrapped to [-pi, pi].
%   For baseline=1 (adjacent elements), |u|<=pi so wrapping never occurs.
%   For baseline=3 (corners on 4x4 grid), true phase can reach 3*pi,
%   causing wrapping that breaks the naive LS solve.
%
%   TWO-STAGE SOLUTION
%   ------------------
%   Stage 1 (Coarse, unambiguous):
%     Use ONLY pairs where |delta_col|<=1 AND |delta_row|<=1 (unit baseline).
%     These never wrap. Solve LS on this subset.
%     If no unit-baseline pairs exist (pure corners layout), use the
%     smallest available baseline, dividing wrapped phase by that baseline.
%
%   Stage 2 (Refinement with unwrapping):
%     Use coarse [u,v] to predict expected phase for EVERY pair, compute
%     the integer unwrapping branch k, then solve LS on all pairs using
%     the unwrapped phases. Long-baseline pairs now contribute at full SNR.
%
%   Inputs
%   ------
%   A               : nPairs-by-2  [delta_col, delta_row]
%   phi_vec_wrapped : nPairs-by-1  phase diffs wrapped to [-pi, pi]
%   mag_weight      : nPairs-by-1  non-negative weights
%
%   Outputs
%   -------
%   uv       : 2-by-1  [u_est; v_est]
%   u_coarse : scalar  Stage 1 coarse u (optional, for diagnostics)
%   v_coarse : scalar  Stage 1 coarse v (optional, for diagnostics)

w = mag_weight(:);
w = w / (sum(w) + 1e-30);

%% ---- Stage 1: Coarse unambiguous estimate ----
% Unit-baseline mask: |delta_col|<=1 AND |delta_row|<=1, not both zero
unit_mask = (abs(A(:,1)) <= 1) & (abs(A(:,2)) <= 1) & (any(A ~= 0, 2));

if any(unit_mask)
    A_u   = A(unit_mask, :);
    phi_u = phi_vec_wrapped(unit_mask);
    w_u   = w(unit_mask);
    w_u   = w_u / (sum(w_u) + 1e-30);

    AtW_u = A_u' * diag(w_u);
    lhs_u = AtW_u * A_u;
    rhs_u = AtW_u * phi_u;
    lam_u = max(max(diag(lhs_u)) * 1e-6, 1e-10);
    uv_coarse = (lhs_u + lam_u*eye(2)) \ rhs_u;

else
    % No unit-baseline pairs (e.g. pure corners).
    % Find the smallest baseline for each of u and v independently.
    u_c = 0;  v_c = 0;

    % Horizontal pairs (delta_row==0): estimate u
    h_pairs = find(A(:,2) == 0 & A(:,1) ~= 0);
    if ~isempty(h_pairs)
        [~, ib] = min(abs(A(h_pairs, 1)));
        ip = h_pairs(ib);
        u_c = phi_vec_wrapped(ip) / A(ip, 1);
    end

    % Vertical pairs (delta_col==0): estimate v
    v_pairs = find(A(:,1) == 0 & A(:,2) ~= 0);
    if ~isempty(v_pairs)
        [~, ib] = min(abs(A(v_pairs, 2)));
        ip = v_pairs(ib);
        v_c = phi_vec_wrapped(ip) / A(ip, 2);
    end

    uv_coarse = [u_c; v_c];
end

u_coarse = uv_coarse(1);
v_coarse = uv_coarse(2);

%% ---- Stage 2: Unwrap all pairs using coarse estimate, then refine ----
phi_pred      = A * uv_coarse;
k_vec         = round((phi_pred - phi_vec_wrapped) / (2*pi));
phi_unwrapped = phi_vec_wrapped + 2*pi * k_vec;

AtW  = A' * diag(w);
lhs  = AtW * A;
rhs  = AtW * phi_unwrapped;
lam  = max(max(diag(lhs)) * 1e-6, 1e-10);
uv   = (lhs + lam*eye(2)) \ rhs;

end
