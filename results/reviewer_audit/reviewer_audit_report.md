# HS-DP Reviewer-Audit Statistical Report

## 1. 5-Way High-Level Decomposition (Fair `lambda_prog=2.0`)

### `tool_hang_ph` Offline Validation & Online Closed-Loop (50 eps, Learned-Only)

| Variant | Val Acc | Val Prog MSE | Online Std (k/N, 95% CI) | Online Slip (k/N, 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| `ablation1_single_frame` | 99.82% | 0.01382 | 80.0% (40/50, [67.0, 88.8]) | 62.0% (31/50, [48.2, 74.1]) |
| `ablation_gru_only` | 99.88% | 0.01140 | 74.0% (37/50, [60.4, 84.1]) | 58.0% (29/50, [44.2, 70.6]) |
| `ablation_mask_only` | 99.86% | 0.01271 | 82.0% (41/50, [69.2, 90.2]) | 56.0% (28/50, [42.3, 68.8]) |
| `ablation_leaky_unlagged` | 100.00% | 0.01035 | 78.0% (39/50, [64.8, 87.2]) | 60.0% (30/50, [46.2, 72.4]) |
| `full_hsdp` | 99.87% | 0.01143 | 84.0% (42/50, [71.5, 91.7]) | 60.0% (30/50, [46.2, 72.4]) |

### `square_ph` Offline Validation & Online Closed-Loop (50 eps, Learned-Only)

| Variant | Val Acc | Val Prog MSE | Online Std (k/N, 95% CI) | Online Slip (k/N, 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| `ablation1_single_frame` | 94.43% | 0.04179 | 76.0% (38/50, [62.6, 85.7]) | 10.0% (5/50, [4.3, 21.4]) |
| `ablation_gru_only` | 93.56% | 0.03767 | 80.0% (40/50, [67.0, 88.8]) | 10.0% (5/50, [4.3, 21.4]) |
| `ablation_mask_only` | 96.46% | 0.03110 | 82.0% (41/50, [69.2, 90.2]) | 10.0% (5/50, [4.3, 21.4]) |
| `ablation_leaky_unlagged` | 100.00% | 0.01514 | 74.0% (37/50, [60.4, 84.1]) | 6.0% (3/50, [2.1, 16.2]) |
| `full_hsdp` | 94.80% | 0.03822 | 76.0% (38/50, [62.6, 85.7]) | 4.0% (2/50, [1.1, 13.5]) |

### `square_mh` Offline Validation & Online Closed-Loop (50 eps, Learned-Only)

| Variant | Val Acc | Val Prog MSE | Online Std (k/N, 95% CI) | Online Slip (k/N, 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| `ablation1_single_frame` | 84.99% | 0.06301 | — | — |
| `ablation_gru_only` | 85.28% | 0.05846 | — | — |
| `ablation_mask_only` | 91.71% | 0.05334 | — | — |
| `ablation_leaky_unlagged` | 100.00% | 0.04251 | — | — |
| `full_hsdp` | 87.50% | 0.05382 | — | — |

## 2. Robomimic Held-Out 100-Episode Paired Controls & McNemar Tests

### `tool_hang_ph` (Held-Out Seeds 100000..100099, N=100)

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | Paired McNemar vs HS-DP | ms/step | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_tool_hang_ph_ablation3_no_rollback_nophys_none_w1.0_n100` | none | 81.0% (81/100, [72.2, 87.5]) | — | — | — |
| `eval_tool_hang_ph_ablation3_no_rollback_nophys_slip_w1.0_n100` | slip | 69.0% (69/100, [59.4, 77.2]) | — | — | — |
| `eval_tool_hang_ph_full_hsdp_nophys_none_w1.0_n100` | none | 87.0% (87/100, [79.0, 92.2]) | — | — | stall:14 |
| `eval_tool_hang_ph_full_hsdp_nophys_slip_w1.0_n100` | slip | 61.0% (61/100, [51.2, 70.0]) | — | — | cliff:5, early_reg:108, stall:25 |
| `eval_tool_hang_ph_oracle_stage_nophys_none_w1.0_n100` | none | 82.0% (82/100, [73.3, 88.3]) | — | — | stall:27 |
| `eval_tool_hang_ph_oracle_stage_nophys_slip_w1.0_n100` | slip | 63.0% (63/100, [53.2, 71.8]) | — | — | stall:85 |
| `peer_robomimic_tool_hang_ph_bid_none_n100` | none | 61.0% (61/100, [51.2, 70.0]) | — | 65.14 | — |
| `peer_robomimic_tool_hang_ph_bid_reset_none_n100` | none | 59.0% (59/100, [49.2, 68.1]) | — | 64.61 | — |
| `peer_robomimic_tool_hang_ph_bid_reset_slip_n100` | slip | 45.0% (45/100, [35.6, 54.8]) | — | 35.46 | — |
| `peer_robomimic_tool_hang_ph_bid_slip_n100` | slip | 58.0% (58/100, [48.2, 67.2]) | — | 65.22 | — |
| `peer_robomimic_tool_hang_ph_dp_abort_nophys_none_n100` | none | 56.0% (56/100, [46.2, 65.3]) | — | 19.9 | cliff:11, early_reg:10, stall:38 |
| `peer_robomimic_tool_hang_ph_dp_abort_nophys_slip_n100` | slip | 61.0% (61/100, [51.2, 70.0]) | — | 18.11 | cliff:10, early_reg:106, stall:52 |
| `peer_robomimic_tool_hang_ph_temporal_ensembling_none_n100` | none | 52.0% (52/100, [42.3, 61.5]) | — | 146.36 | — |
| `peer_robomimic_tool_hang_ph_temporal_ensembling_slip_n100` | slip | 36.0% (36/100, [27.3, 45.8]) | — | 135.18 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_none_n100` | none | 63.0% (63/100, [53.2, 71.8]) | — | 16.66 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_slip_n100` | slip | 46.0% (46/100, [36.6, 55.7]) | — | 16.46 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_ta1_none_n100` | none | 42.0% (42/100, [32.8, 51.8]) | — | 141.01 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_ta1_slip_n100` | slip | 40.0% (40/100, [30.9, 49.8]) | — | 146.57 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_ta2_none_n100` | none | 54.0% (54/100, [44.3, 63.4]) | — | 63.72 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_ta2_slip_n100` | slip | 47.0% (47/100, [37.5, 56.7]) | — | 65.56 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_ta4_none_n100` | none | 57.0% (57/100, [47.2, 66.3]) | — | 32.15 | — |
| `peer_robomimic_tool_hang_ph_vanilla_dp_ta4_slip_n100` | slip | 48.0% (48/100, [38.5, 57.7]) | — | 31.62 | — |

### `square_ph` (Held-Out Seeds 100000..100099, N=100)

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | Paired McNemar vs HS-DP | ms/step | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_square_ph_ablation3_no_rollback_nophys_none_w1.0_n100` | none | 85.0% (85/100, [76.7, 90.7]) | p=0.2891 (+2/-6) | — | — |
| `eval_square_ph_ablation3_no_rollback_nophys_none_w1.15_n100` | none | 83.0% (83/100, [74.5, 89.1]) | p=0.7539 (+4/-6) | — | — |
| `eval_square_ph_ablation3_no_rollback_nophys_slip_w1.0_n100` | slip | 10.0% (10/100, [5.5, 17.4]) | p=1.0000 (+6/-5) | — | — |
| `eval_square_ph_ablation3_no_rollback_nophys_slip_w1.15_n100` | slip | 9.0% (9/100, [4.8, 16.2]) | p=0.7744 (+7/-5) | — | — |
| `eval_square_ph_full_hsdp_none_w1.0_n100` | none | 80.0% (80/100, [71.1, 86.7]) | p=1.0000 (+5/-4) | — | cliff:7, phys_drop:96, stall:4 |
| `eval_square_ph_full_hsdp_none_w1.15_n100` | none | 83.0% (83/100, [74.5, 89.1]) | p=0.7539 (+4/-6) | — | cliff:4, phys_drop:98, stall:2 |
| `eval_square_ph_full_hsdp_nophys_none_w1.0_n100` | none | 79.0% (79/100, [70.0, 85.8]) | p=0.7539 (+6/-4) | — | cliff:27, early_reg:5, stall:8 |
| `eval_square_ph_full_hsdp_nophys_none_w1.15_n100` | none | 81.0% (81/100, [72.2, 87.5]) | ref | — | cliff:19, early_reg:10, stall:6 |
| `eval_square_ph_full_hsdp_nophys_slip_w1.0_n100` | slip | 11.0% (11/100, [6.3, 18.6]) | p=1.0000 (+5/-5) | — | cliff:126, early_reg:31, stall:59 |
| `eval_square_ph_full_hsdp_nophys_slip_w1.15_n100` | slip | 11.0% (11/100, [6.3, 18.6]) | ref | — | cliff:114, early_reg:34, stall:55 |
| `eval_square_ph_full_hsdp_slip_w1.0_n100` | slip | 11.0% (11/100, [6.3, 18.6]) | p=1.0000 (+7/-7) | — | cliff:8, phys_drop:163, stall:47 |
| `eval_square_ph_full_hsdp_slip_w1.15_n100` | slip | 10.0% (10/100, [5.5, 17.4]) | p=1.0000 (+6/-5) | — | cliff:6, early_reg:1, phys_drop:163, stall:48 |
| `eval_square_ph_oracle_stage_none_w1.0_n100` | none | 83.0% (83/100, [74.5, 89.1]) | p=0.6875 (+2/-4) | — | cliff:5, phys_drop:61, stall:10 |
| `eval_square_ph_oracle_stage_none_w1.15_n100` | none | 77.0% (77/100, [67.8, 84.2]) | p=0.3877 (+8/-4) | — | cliff:4, early_reg:1, phys_drop:66, stall:9 |
| `peer_robomimic_square_ph_bid_none_n100` | none | 82.0% (82/100, [73.3, 88.3]) | p=1.0000 (+10/-11) | 67.43 | — |
| `peer_robomimic_square_ph_bid_reset_none_n100` | none | 82.0% (82/100, [73.3, 88.3]) | p=1.0000 (+10/-11) | 36.87 | — |
| `peer_robomimic_square_ph_bid_slip_n100` | slip | 1.0% (1/100, [0.2, 5.4]) | p=0.0063 (+11/-1) | 36.91 | — |
| `peer_robomimic_square_ph_dp_abort_nophys_none_n100` | none | 81.0% (81/100, [72.2, 87.5]) | p=1.0000 (+11/-11) | 19.36 | cliff:24, early_reg:4, stall:11 |
| `peer_robomimic_square_ph_dp_abort_nophys_slip_n100` | slip | 2.0% (2/100, [0.6, 7.0]) | p=0.0117 (+10/-1) | 18.78 | cliff:113, early_reg:44, stall:67 |
| `peer_robomimic_square_ph_dp_abort_slip_n100` | slip | 6.0% (6/100, [2.8, 12.5]) | p=0.3018 (+10/-5) | 18.09 | cliff:28, early_reg:13, phys_drop:149, stall:51 |
| `peer_robomimic_square_ph_temporal_ensembling_none_n100` | none | 80.0% (80/100, [71.1, 86.7]) | p=1.0000 (+11/-10) | 132.44 | — |
| `peer_robomimic_square_ph_temporal_ensembling_slip_n100` | slip | 2.0% (2/100, [0.6, 7.0]) | p=0.0225 (+11/-2) | 233.35 | — |
| `peer_robomimic_square_ph_vanilla_dp_none_n100` | none | 83.0% (83/100, [74.5, 89.1]) | p=0.8318 (+10/-12) | 16.73 | — |
| `peer_robomimic_square_ph_vanilla_dp_slip_n100` | slip | 3.0% (3/100, [1.0, 8.5]) | p=0.0215 (+9/-1) | 16.63 | — |
| `peer_robomimic_square_ph_vanilla_dp_ta1_none_n100` | none | 81.0% (81/100, [72.2, 87.5]) | p=1.0000 (+12/-12) | 133.98 | — |
| `peer_robomimic_square_ph_vanilla_dp_ta1_slip_n100` | slip | 0.0% (0/100, [0.0, 3.7]) | p=0.0010 (+11/-0) | 132.69 | — |
| `peer_robomimic_square_ph_vanilla_dp_ta2_none_n100` | none | 89.0% (89/100, [81.4, 93.7]) | p=0.1516 (+8/-16) | 68.01 | — |
| `peer_robomimic_square_ph_vanilla_dp_ta2_slip_n100` | slip | 4.0% (4/100, [1.6, 9.8]) | p=0.0923 (+10/-3) | 64.84 | — |
| `peer_robomimic_square_ph_vanilla_dp_ta4_none_n100` | none | 85.0% (85/100, [76.7, 90.7]) | p=0.5235 (+9/-13) | 33.53 | — |
| `peer_robomimic_square_ph_vanilla_dp_ta4_slip_n100` | slip | 1.0% (1/100, [0.2, 5.4]) | p=0.0063 (+11/-1) | 33.99 | — |

### `square_mh` (Held-Out Seeds 100000..100099, N=100)

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | Paired McNemar vs HS-DP | ms/step | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_square_mh_full_hsdp_none_w1.0_n100` | none | 74.0% (74/100, [64.6, 81.6]) | — | — | cliff:20, early_reg:6, phys_drop:77, stall:14 |
| `eval_square_mh_full_hsdp_nophys_none_w1.0_n100` | none | 76.0% (76/100, [66.8, 83.3]) | — | — | cliff:23, early_reg:9, stall:21 |
| `peer_robomimic_square_mh_bid_none_n100` | none | 77.0% (77/100, [67.8, 84.2]) | — | 68.44 | — |
| `peer_robomimic_square_mh_bid_reset_none_n100` | none | 76.0% (76/100, [66.8, 83.3]) | — | 68.35 | — |
| `peer_robomimic_square_mh_bid_reset_slip_n100` | slip | 43.0% (43/100, [33.7, 52.8]) | — | 69.07 | — |
| `peer_robomimic_square_mh_bid_slip_n100` | slip | 42.0% (42/100, [32.8, 51.8]) | — | 66.94 | — |
| `peer_robomimic_square_mh_dp_abort_nophys_none_n100` | none | 81.0% (81/100, [72.2, 87.5]) | — | 33.91 | cliff:21, early_reg:14, stall:8 |
| `peer_robomimic_square_mh_dp_abort_nophys_slip_n100` | slip | 44.0% (44/100, [34.7, 53.8]) | — | 34.29 | cliff:63, early_reg:113, stall:45 |
| `peer_robomimic_square_mh_dp_abort_slip_n100` | slip | 52.0% (52/100, [42.3, 61.5]) | — | 34.41 | cliff:32, early_reg:11, phys_drop:197, stall:23 |
| `peer_robomimic_square_mh_temporal_ensembling_none_n100` | none | 67.0% (67/100, [57.3, 75.4]) | — | 235.73 | — |
| `peer_robomimic_square_mh_vanilla_dp_none_n100` | none | 76.0% (76/100, [66.8, 83.3]) | — | 28.9 | — |
| `peer_robomimic_square_mh_vanilla_dp_slip_n100` | slip | 49.0% (49/100, [39.4, 58.7]) | — | 29.06 | — |
| `peer_robomimic_square_mh_vanilla_dp_ta2_none_n100` | none | 73.0% (73/100, [63.6, 80.7]) | — | 116.67 | — |
| `peer_robomimic_square_mh_vanilla_dp_ta2_slip_n100` | slip | 38.0% (38/100, [29.1, 47.8]) | — | 117.73 | — |
| `peer_robomimic_square_mh_vanilla_dp_ta4_none_n100` | none | 81.0% (81/100, [72.2, 87.5]) | — | 61.58 | — |
| `peer_robomimic_square_mh_vanilla_dp_ta4_slip_n100` | slip | 49.0% (49/100, [39.4, 58.7]) | — | 58.73 | — |

## 3. LIBERO-10 Fair Physics-Triggered Slip (Δz ≥ 3.5 cm) & Controls

### `LIBERO-10 Task 2`

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | McNemar vs HS-DP | RB/ep | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_libero_10_task2_visual_ablation3_no_rollback_none` | none | 92.0% (46/50, [81.2, 96.8]) | p=1.0000 (+1/-2) | 0.0 | — |
| `eval_libero_10_task2_visual_ablation3_no_rollback_none_w1.25` | none | 92.0% (46/50, [81.2, 96.8]) | p=1.0000 (+1/-2) | 0.0 | — |
| `eval_libero_10_task2_visual_ablation3_no_rollback_slip` | slip | 52.0% (26/50, [38.5, 65.2]) | p=1.0000 (+12/-13) | 0.0 | — |
| `eval_libero_10_task2_visual_ablation3_no_rollback_slip_w1.25` | slip | 52.0% (26/50, [38.5, 65.2]) | p=1.0000 (+12/-13) | 0.0 | — |
| `eval_libero_10_task2_visual_full_hsdp_none` | none | 90.0% (45/50, [78.6, 95.7]) | p=1.0000 (+0/-0) | 0.18 | cliff:5, grip_lost:4 |
| `eval_libero_10_task2_visual_full_hsdp_none_w1.0` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.6250 (+1/-3) | 0.22 | cliff:4, early_reg:1, grip_lost:6 |
| `eval_libero_10_task2_visual_full_hsdp_none_w1.25` | none | 90.0% (45/50, [78.6, 95.7]) | ref | 0.18 | cliff:5, grip_lost:4 |
| `eval_libero_10_task2_visual_full_hsdp_slip` | slip | 50.0% (25/50, [36.6, 63.4]) | p=1.0000 (+0/-0) | 1.88 | cliff:37, early_reg:1, grip_lost:48, stall:8 |
| `eval_libero_10_task2_visual_full_hsdp_slip_w1.0` | slip | 48.0% (24/50, [34.8, 61.5]) | p=1.0000 (+13/-12) | 1.92 | cliff:38, early_reg:4, grip_lost:43, stall:11 |
| `eval_libero_10_task2_visual_full_hsdp_slip_w1.25` | slip | 50.0% (25/50, [36.6, 63.4]) | ref | 1.88 | cliff:37, early_reg:1, grip_lost:48, stall:8 |
| `eval_libero_10_task2_visual_oracle_stage_none` | none | 92.0% (46/50, [81.2, 96.8]) | p=1.0000 (+2/-3) | 0.0 | — |
| `eval_libero_10_task2_visual_oracle_stage_none_w1.25` | none | 92.0% (46/50, [81.2, 96.8]) | p=1.0000 (+2/-3) | 0.0 | — |
| `eval_libero_10_task2_visual_oracle_stage_slip` | slip | 40.0% (20/50, [27.6, 53.8]) | p=0.4421 (+16/-11) | 0.0 | — |
| `eval_libero_10_task2_visual_oracle_stage_slip_w1.25` | slip | 40.0% (20/50, [27.6, 53.8]) | p=0.4421 (+16/-11) | 0.0 | — |
| `peer_libero_10_task2_visual_bid_none` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.6250 (+1/-3) | — | — |
| `peer_libero_10_task2_visual_bid_reset_none` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.6250 (+1/-3) | — | — |
| `peer_libero_10_task2_visual_bid_reset_slip` | slip | 56.0% (28/50, [42.3, 68.8]) | p=0.6776 (+10/-13) | — | — |
| `peer_libero_10_task2_visual_bid_slip` | slip | 66.0% (33/50, [52.2, 77.6]) | p=0.1686 (+9/-17) | — | — |
| `peer_libero_10_task2_visual_dp_abort_none` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.7266 (+3/-5) | — | cliff:4, early_reg:1, grip_lost:2, stall:1 |
| `peer_libero_10_task2_visual_dp_abort_slip` | slip | 54.0% (27/50, [40.4, 67.0]) | p=0.8450 (+12/-14) | — | cliff:26, early_reg:4, grip_lost:38, stall:4 |
| `peer_libero_10_task2_visual_temporal_ensembling_none` | none | 96.0% (48/50, [86.5, 98.9]) | p=0.3750 (+1/-4) | — | — |
| `peer_libero_10_task2_visual_temporal_ensembling_slip` | slip | 62.0% (31/50, [48.2, 74.1]) | p=0.2863 (+8/-14) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_none` | none | 98.0% (49/50, [89.5, 99.6]) | p=0.2188 (+1/-5) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_slip` | slip | 48.0% (24/50, [34.8, 61.5]) | p=1.0000 (+14/-13) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_ta1_none` | none | 58.0% (29/50, [44.2, 70.6]) | p=0.0001 (+17/-1) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_ta1_slip` | slip | 44.0% (22/50, [31.2, 57.7]) | p=0.7011 (+15/-12) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_ta2_none` | none | 82.0% (41/50, [69.2, 90.2]) | p=0.3438 (+7/-3) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_ta2_slip` | slip | 50.0% (25/50, [36.6, 63.4]) | p=1.0000 (+11/-11) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_ta4_none` | none | 90.0% (45/50, [78.6, 95.7]) | p=1.0000 (+3/-3) | — | — |
| `peer_libero_10_task2_visual_vanilla_dp_ta4_slip` | slip | 62.0% (31/50, [48.2, 74.1]) | p=0.2632 (+7/-13) | — | — |

### `LIBERO-10 Task 3`

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | McNemar vs HS-DP | RB/ep | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_libero_10_task3_visual_ablation3_no_rollback_none` | none | 90.0% (45/50, [78.6, 95.7]) | p=0.1250 (+4/-0) | 0.0 | — |
| `eval_libero_10_task3_visual_ablation3_no_rollback_none_w1.25` | none | 90.0% (45/50, [78.6, 95.7]) | p=0.1250 (+4/-0) | 0.0 | — |
| `eval_libero_10_task3_visual_ablation3_no_rollback_slip` | slip | 32.0% (16/50, [20.8, 45.8]) | p=0.7905 (+8/-6) | 0.0 | — |
| `eval_libero_10_task3_visual_ablation3_no_rollback_slip_w1.25` | slip | 32.0% (16/50, [20.8, 45.8]) | p=0.7905 (+8/-6) | 0.0 | — |
| `eval_libero_10_task3_visual_full_hsdp_none` | none | 98.0% (49/50, [89.5, 99.6]) | p=1.0000 (+0/-0) | 0.44 | early_reg:2, grip_lost:19, stall:1 |
| `eval_libero_10_task3_visual_full_hsdp_none_w1.25` | none | 98.0% (49/50, [89.5, 99.6]) | ref | 0.44 | early_reg:2, grip_lost:19, stall:1 |
| `eval_libero_10_task3_visual_full_hsdp_slip` | slip | 36.0% (18/50, [24.1, 49.9]) | p=1.0000 (+0/-0) | 1.58 | cliff:1, early_reg:16, grip_lost:30, stall:32 |
| `eval_libero_10_task3_visual_full_hsdp_slip_w1.25` | slip | 36.0% (18/50, [24.1, 49.9]) | ref | 1.58 | cliff:1, early_reg:16, grip_lost:30, stall:32 |
| `eval_libero_10_task3_visual_oracle_stage_none` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.5000 (+2/-0) | 0.0 | — |
| `eval_libero_10_task3_visual_oracle_stage_none_w1.25` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.5000 (+2/-0) | 0.0 | — |
| `eval_libero_10_task3_visual_oracle_stage_slip` | slip | 32.0% (16/50, [20.8, 45.8]) | p=0.8318 (+12/-10) | 0.0 | — |
| `eval_libero_10_task3_visual_oracle_stage_slip_w1.25` | slip | 32.0% (16/50, [20.8, 45.8]) | p=0.8318 (+12/-10) | 0.0 | — |
| `peer_libero_10_task3_visual_bid_none` | none | 94.0% (47/50, [83.8, 97.9]) | p=0.6250 (+3/-1) | — | — |
| `peer_libero_10_task3_visual_bid_reset_none` | none | 96.0% (48/50, [86.5, 98.9]) | p=1.0000 (+2/-1) | — | — |
| `peer_libero_10_task3_visual_bid_reset_slip` | slip | 30.0% (15/50, [19.1, 43.8]) | p=0.6291 (+10/-7) | — | — |
| `peer_libero_10_task3_visual_bid_slip` | slip | 52.0% (26/50, [38.5, 65.2]) | p=0.1516 (+8/-16) | — | — |
| `peer_libero_10_task3_visual_dp_abort_none` | none | 98.0% (49/50, [89.5, 99.6]) | p=1.0000 (+1/-1) | — | cliff:3, early_reg:3, grip_lost:20 |
| `peer_libero_10_task3_visual_dp_abort_slip` | slip | 44.0% (22/50, [31.2, 57.7]) | p=0.4807 (+7/-11) | — | early_reg:14, grip_lost:41, stall:28 |
| `peer_libero_10_task3_visual_temporal_ensembling_none` | none | 98.0% (49/50, [89.5, 99.6]) | p=1.0000 (+1/-1) | — | — |
| `peer_libero_10_task3_visual_temporal_ensembling_slip` | slip | 50.0% (25/50, [36.6, 63.4]) | p=0.2295 (+9/-16) | — | — |
| `peer_libero_10_task3_visual_vanilla_dp_none` | none | 100.0% (50/50, [92.9, 100.0]) | p=1.0000 (+0/-1) | — | — |
| `peer_libero_10_task3_visual_vanilla_dp_slip` | slip | 50.0% (25/50, [36.6, 63.4]) | p=0.2478 (+10/-17) | — | — |

### `LIBERO-10 Task 4`

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | McNemar vs HS-DP | RB/ep | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_libero_10_task4_visual_ablation3_no_rollback_none` | none | 70.0% (35/50, [56.2, 80.9]) | p=0.6875 (+4/-2) | 0.0 | — |
| `eval_libero_10_task4_visual_ablation3_no_rollback_none_w1.25` | none | 70.0% (35/50, [56.2, 80.9]) | p=0.6875 (+4/-2) | 0.0 | — |
| `eval_libero_10_task4_visual_ablation3_no_rollback_slip` | slip | 18.0% (9/50, [9.8, 30.8]) | p=0.7744 (+5/-7) | 0.0 | — |
| `eval_libero_10_task4_visual_ablation3_no_rollback_slip_w1.25` | slip | 18.0% (9/50, [9.8, 30.8]) | p=0.7744 (+5/-7) | 0.0 | — |
| `eval_libero_10_task4_visual_full_hsdp_none` | none | 74.0% (37/50, [60.4, 84.1]) | p=1.0000 (+0/-0) | 0.32 | cliff:14, grip_lost:2 |
| `eval_libero_10_task4_visual_full_hsdp_none_w1.0` | none | 72.0% (36/50, [58.3, 82.5]) | p=1.0000 (+3/-2) | 0.38 | cliff:15, early_reg:2, grip_lost:2 |
| `eval_libero_10_task4_visual_full_hsdp_none_w1.25` | none | 74.0% (37/50, [60.4, 84.1]) | ref | 0.32 | cliff:14, grip_lost:2 |
| `eval_libero_10_task4_visual_full_hsdp_slip` | slip | 14.0% (7/50, [7.0, 26.2]) | p=1.0000 (+0/-0) | 1.4 | cliff:38, early_reg:26, grip_lost:4, stall:2 |
| `eval_libero_10_task4_visual_full_hsdp_slip_w1.0` | slip | 18.0% (9/50, [9.8, 30.8]) | p=0.7266 (+3/-5) | 1.38 | cliff:37, early_reg:30, grip_lost:1, stall:1 |
| `eval_libero_10_task4_visual_full_hsdp_slip_w1.25` | slip | 14.0% (7/50, [7.0, 26.2]) | ref | 1.4 | cliff:38, early_reg:26, grip_lost:4, stall:2 |
| `eval_libero_10_task4_visual_oracle_stage_none` | none | 66.0% (33/50, [52.2, 77.6]) | p=0.2188 (+5/-1) | 0.0 | — |
| `eval_libero_10_task4_visual_oracle_stage_none_w1.25` | none | 66.0% (33/50, [52.2, 77.6]) | p=0.2188 (+5/-1) | 0.0 | — |
| `eval_libero_10_task4_visual_oracle_stage_slip` | slip | 38.0% (19/50, [25.9, 51.8]) | p=0.0118 (+4/-16) | 0.0 | — |
| `eval_libero_10_task4_visual_oracle_stage_slip_w1.25` | slip | 38.0% (19/50, [25.9, 51.8]) | p=0.0118 (+4/-16) | 0.0 | — |
| `peer_libero_10_task4_visual_bid_none` | none | 70.0% (35/50, [56.2, 80.9]) | p=0.7744 (+7/-5) | — | — |
| `peer_libero_10_task4_visual_bid_reset_none` | none | 74.0% (37/50, [60.4, 84.1]) | p=1.0000 (+5/-5) | — | — |
| `peer_libero_10_task4_visual_bid_reset_slip` | slip | 6.0% (3/50, [2.1, 16.2]) | p=0.3438 (+7/-3) | — | — |
| `peer_libero_10_task4_visual_bid_slip` | slip | 2.0% (1/50, [0.4, 10.5]) | p=0.0703 (+7/-1) | — | — |
| `peer_libero_10_task4_visual_dp_abort_none` | none | 72.0% (36/50, [58.3, 82.5]) | p=1.0000 (+4/-3) | — | cliff:7, grip_lost:1, stall:1 |
| `peer_libero_10_task4_visual_dp_abort_slip` | slip | 12.0% (6/50, [5.6, 23.8]) | p=1.0000 (+6/-5) | — | cliff:39, early_reg:22, grip_lost:2, stall:3 |
| `peer_libero_10_task4_visual_temporal_ensembling_none` | none | 76.0% (38/50, [62.6, 85.7]) | p=1.0000 (+4/-5) | — | — |
| `peer_libero_10_task4_visual_temporal_ensembling_slip` | slip | 10.0% (5/50, [4.3, 21.4]) | p=0.7744 (+7/-5) | — | — |
| `peer_libero_10_task4_visual_vanilla_dp_none` | none | 74.0% (37/50, [60.4, 84.1]) | p=1.0000 (+7/-7) | — | — |
| `peer_libero_10_task4_visual_vanilla_dp_slip` | slip | 18.0% (9/50, [9.8, 30.8]) | p=0.7905 (+6/-8) | — | — |

### `LIBERO-10 Task 8`

| File / Variant | Pert | Success (k/N, Wilson 95% CI) | McNemar vs HS-DP | RB/ep | Triggers |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `eval_libero_10_task8_visual_ablation3_no_rollback_none` | none | 66.0% (33/50, [52.2, 77.6]) | p=1.0000 (+8/-8) | 0.0 | — |
| `eval_libero_10_task8_visual_ablation3_no_rollback_none_w1.25` | none | 66.0% (33/50, [52.2, 77.6]) | p=1.0000 (+8/-8) | 0.0 | — |
| `eval_libero_10_task8_visual_ablation3_no_rollback_slip` | slip | 52.0% (26/50, [38.5, 65.2]) | p=0.2379 (+6/-12) | 0.0 | — |
| `eval_libero_10_task8_visual_ablation3_no_rollback_slip_w1.25` | slip | 52.0% (26/50, [38.5, 65.2]) | p=0.2379 (+6/-12) | 0.0 | — |
| `eval_libero_10_task8_visual_full_hsdp_none` | none | 66.0% (33/50, [52.2, 77.6]) | p=1.0000 (+0/-0) | 0.54 | cliff:11, early_reg:7, grip_lost:6, stall:3 |
| `eval_libero_10_task8_visual_full_hsdp_none_w1.0` | none | 78.0% (39/50, [64.8, 87.2]) | p=0.1460 (+3/-9) | 0.38 | cliff:7, early_reg:6, grip_lost:5, stall:1 |
| `eval_libero_10_task8_visual_full_hsdp_none_w1.25` | none | 66.0% (33/50, [52.2, 77.6]) | ref | 0.54 | cliff:11, early_reg:7, grip_lost:6, stall:3 |
| `eval_libero_10_task8_visual_full_hsdp_slip` | slip | 40.0% (20/50, [27.6, 53.8]) | p=1.0000 (+0/-0) | 1.16 | cliff:14, early_reg:9, grip_lost:31, stall:4 |
| `eval_libero_10_task8_visual_full_hsdp_slip_w1.0` | slip | 42.0% (21/50, [29.4, 55.8]) | p=1.0000 (+6/-7) | 1.38 | cliff:14, early_reg:12, grip_lost:38, stall:5 |
| `eval_libero_10_task8_visual_full_hsdp_slip_w1.25` | slip | 40.0% (20/50, [27.6, 53.8]) | ref | 1.16 | cliff:14, early_reg:9, grip_lost:31, stall:4 |
| `eval_libero_10_task8_visual_oracle_stage_none` | none | 76.0% (38/50, [62.6, 85.7]) | p=0.2266 (+3/-8) | 0.0 | — |
| `eval_libero_10_task8_visual_oracle_stage_none_w1.25` | none | 76.0% (38/50, [62.6, 85.7]) | p=0.2266 (+3/-8) | 0.0 | — |
| `peer_libero_10_task8_visual_bid_none` | none | 68.0% (34/50, [54.2, 79.2]) | p=1.0000 (+12/-13) | — | — |
| `peer_libero_10_task8_visual_bid_reset_none` | none | 68.0% (34/50, [54.2, 79.2]) | p=1.0000 (+8/-9) | — | — |
| `peer_libero_10_task8_visual_bid_reset_slip` | slip | 46.0% (23/50, [33.0, 59.6]) | p=0.6636 (+9/-12) | — | — |
| `peer_libero_10_task8_visual_bid_slip` | slip | 62.0% (31/50, [48.2, 74.1]) | p=0.0266 (+5/-16) | — | — |
| `peer_libero_10_task8_visual_dp_abort_none` | none | 60.0% (30/50, [46.2, 72.4]) | p=0.6291 (+10/-7) | — | cliff:13, early_reg:14, grip_lost:7, stall:1 |
| `peer_libero_10_task8_visual_dp_abort_slip` | slip | 50.0% (25/50, [36.6, 63.4]) | p=0.3593 (+7/-12) | — | cliff:13, early_reg:9, grip_lost:35, stall:8 |
| `peer_libero_10_task8_visual_temporal_ensembling_none` | none | 68.0% (34/50, [54.2, 79.2]) | p=1.0000 (+10/-11) | — | — |
| `peer_libero_10_task8_visual_temporal_ensembling_slip` | slip | 52.0% (26/50, [38.5, 65.2]) | p=0.2379 (+6/-12) | — | — |
| `peer_libero_10_task8_visual_vanilla_dp_none` | none | 70.0% (35/50, [56.2, 80.9]) | p=0.8036 (+7/-9) | — | — |
| `peer_libero_10_task8_visual_vanilla_dp_slip` | slip | 42.0% (21/50, [29.4, 55.8]) | p=1.0000 (+8/-9) | — | — |

## 4. Multi-Seed Aggregation (3 Training Seeds × 50 Paired Eps = 150 Rollouts)

- `tool_hang_ph` | `none` | `w=1.0`: **86.7% ± 3.1%** (pooled 130/150, Wilson 95% CI [80.3, 91.2]; seeds=[(42, 45, 50), (123, 42, 50), (456, 43, 50)])
- `tool_hang_ph` | `none` | `w=1.15`: **82.0% ± 0.0%** (pooled 82/100, Wilson 95% CI [73.3, 88.3]; seeds=[(123, 41, 50), (456, 41, 50)])
- `tool_hang_ph` | `slip` | `w=1.0`: **61.3% ± 1.2%** (pooled 92/150, Wilson 95% CI [53.3, 68.8]; seeds=[(42, 30, 50), (123, 31, 50), (456, 31, 50)])
- `tool_hang_ph` | `slip` | `w=1.15`: **65.0% ± 15.6%** (pooled 65/100, Wilson 95% CI [55.3, 73.6]; seeds=[(123, 27, 50), (456, 38, 50)])
- `square_ph` | `none` | `w=1.0`: **78.0% ± 2.0%** (pooled 117/150, Wilson 95% CI [70.7, 83.9]; seeds=[(42, 39, 50), (123, 40, 50), (456, 38, 50)])
- `square_ph` | `none` | `w=1.15`: **76.0% ± 2.0%** (pooled 114/150, Wilson 95% CI [68.6, 82.1]; seeds=[(42, 39, 50), (123, 37, 50), (456, 38, 50)])
- `square_ph` | `slip` | `w=1.0`: **13.3% ± 4.2%** (pooled 20/150, Wilson 95% CI [8.8, 19.7]; seeds=[(42, 5, 50), (123, 9, 50), (456, 6, 50)])
- `square_ph` | `slip` | `w=1.15`: **11.3% ± 3.1%** (pooled 17/150, Wilson 95% CI [7.2, 17.4]; seeds=[(42, 6, 50), (123, 4, 50), (456, 7, 50)])
