# Inventaire des faiblesses - 2026-12-19 04:10

Source : `spear-hall-of-fame.json` au commit `6d502d6` (143 kernels).

## Distribution des niveaux

| Niveau | Tâches |
|---|---|
| L5 | 86 |
| L4 | 2 |
| L3 | 4 |
| L2 | 24 |
| L1 | 10 |
| L0 | 17 |

## Sans fast slot (66)

kv_cache, free_fall, lambert_w, rc_circuit, gaussian_kernel, european_call,
temporal_grad, hill, lennard_jones, idm_following, gemv4, gauss_shader, bessel_j0,
bessel_j1, blackbody_g, logit_ml, kelly_criterion, rsi_momentum, michaelis_menten,
stefan_boltzmann, mm1_queue_wait, grover_amplitude, concurrence_pure,
chsh_correlation, legendre_p2, asin_hard, qfi_dephasing, loschmidt_rate,
kepler_solver, fast_exp_alu, fog_exp2, back_ease_out, rope_freq, mel_scale,
a_weighting, layernorm_scale, kv_bytes_token, ggx_distribution, slerp_weight,
distance_modulus, spring_settle, sqrt_lo, bm25_term, haversine_angle,
cobb_douglas, log_win, adjusted_r2, sha_ch, sir_incidence, exp_win_hi,
nf4_dequant, edit_distance, polyblep_saw, chacha_qr, gini, gae_advantage, roc_auc,
montgomery_red, moe_aux_loss, radix_hit, ece, rounded_box_sdf, minp_renorm,
jaro_winkler, goertzel_mag, simplex_noise

## L0-L2 (51) - candidats au farm profond

L0 (17) : ggx_distribution, slerp_weight, spring_settle, haversine_angle, sha_ch,
sir_incidence, midi_to_hz, edit_distance, chacha_qr, gini, montgomery_red,
moe_aux_loss, ece, rounded_box_sdf, jaro_winkler, goertzel_mag, simplex_noise

L1 (10) : sqrt_lo, bm25_term, cobb_douglas, log_win, adjusted_r2, biquad_lp_b0,
exp_win_hi, airmass, polyblep_saw, karplus_gain

L2 (24) : damped_pendulum, diffusion_beta, kerr, kerr_spin, pendulum_hybrid,
eigen3_sym, implied_vol, loschmidt_rate, bessel_i0e, kepler_solver,
uncharted2_tonemap, fp8_e4m3_decode, alpha_bar_cosine, dew_point, ppo_clip,
elo_expectation, moe_gate2, hh_gate_m, bs_delta, gae_advantage, h2o_score,
oklab_L, colebrook_f, minp_renorm

## Priorité

1. L0-L1 d'abord (27 tâches, plus gros potentiel), 12 seeds, budget 3000.
2. L2 ensuite si le temps le permet.
3. Pass ALU-only pour les fast slots sur les tâches qui n'en ont pas.
