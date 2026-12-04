# Stage B objective benchmarks

| Arm | CMB-Exam subset | Correct / n by seed | Mean accuracy (%) | Seed SD (pp) | Accuracy 95% CI (%) |
| --- | --- | --- | ---: | ---: | ---: |
| base_qwen3_4b | hepatobiliary | zero-shot: 120/150 | 80.00 | — | [73.33, 86.00] |
| base_qwen3_4b | general_regression | zero-shot: 110/150 | 73.33 | — | [66.00, 80.67] |
| naive_data_lora | hepatobiliary | 42: 116/150, 43: 116/150, 44: 118/150 | 77.78 | 0.77 | [71.33, 83.78] |
| naive_data_lora | general_regression | 42: 104/150, 43: 107/150, 44: 109/150 | 71.11 | 1.68 | [64.00, 77.78] |
| uncorrected_pre_lora | hepatobiliary | 42: 110/150, 43: 111/150, 44: 112/150 | 74.00 | 0.67 | [67.11, 80.22] |
| uncorrected_pre_lora | general_regression | 42: 108/150, 43: 113/150, 44: 106/150 | 72.67 | 2.40 | [66.00, 78.89] |
| corrected_post_lora | hepatobiliary | 42: 118/150, 43: 120/150, 44: 119/150 | 79.33 | 0.67 | [73.11, 85.11] |
| corrected_post_lora | general_regression | 42: 107/150, 43: 108/150, 44: 113/150 | 72.89 | 2.14 | [66.00, 79.56] |

## Paired comparisons

| CMB-Exam subset | Corrected versus | Mean Δ (pp) | Paired 95% CI (pp) | Exact McNemar p (seeds 42, 43, 44) | Majority correctness p |
| --- | --- | ---: | ---: | --- | ---: |
| hepatobiliary | base_qwen3_4b | -0.67 | [-5.56, 4.22] | 0.803619, 1, 1 | 1 |
| hepatobiliary | naive_data_lora | +1.56 | [-2.89, 6.00] | 0.803619, 0.480682, 1 | 1 |
| hepatobiliary | uncorrected_pre_lora | +5.33 | [1.33, 9.33] | 0.057373, 0.0224609, 0.143463 | 0.145996 |
| general_regression | base_qwen3_4b | -0.44 | [-6.00, 5.11] | 0.647606, 0.831812, 0.647606 | 1 |
| general_regression | naive_data_lora | +1.78 | [-2.44, 6.00] | 0.581055, 1, 0.480682 | 1 |
| general_regression | uncorrected_pre_lora | +0.22 | [-3.78, 4.01] | 1, 0.301758, 0.189247 | 0.803619 |

Confidence intervals use percentile bootstrap resampling of question IDs, conditional on the fitted seeds. Each test uses paired outcomes on the same items. The majority analysis defines success as correctness for at least two of the three seeds. It uses the deterministic base outcome once per item. P-values are unadjusted.

The uncorrected arm uses 289 archived items. Each other trained arm uses 204 items. The comparison of uncorrected and corrected arms therefore includes differences in training set size and optimizer updates.
