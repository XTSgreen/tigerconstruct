# Stage E3 · Qwen/Qwen3-4B-Base

## CMB exact-match accuracy

| Benchmark | Arm | Correct / n (seeds 42, 43, 44 for QLoRA) | Accuracy (%) | Seed SD (pp) | Item 95% CI (%) |
| --- | --- | --- | ---: | ---: | ---: |
| hepatobiliary | base_qwen3_4b_pretrained | 118/150 | 78.67 | — | [72.00, 84.67] |
| hepatobiliary | naive_data_lora_base | 118/150, 116/150, 116/150 | 77.78 | 0.77 | [71.11, 84.22] |
| hepatobiliary | uncorrected_pre_lora_base | 121/150, 118/150, 117/150 | 79.11 | 1.39 | [72.67, 85.33] |
| hepatobiliary | corrected_post_lora_base | 119/150, 120/150, 118/150 | 79.33 | 0.67 | [72.89, 85.33] |
| biliary_focused | base_qwen3_4b_pretrained | 32/41 | 78.05 | — | [65.85, 90.24] |
| biliary_focused | naive_data_lora_base | 34/41, 33/41, 34/41 | 82.11 | 1.41 | [69.92, 92.68] |
| biliary_focused | uncorrected_pre_lora_base | 32/41, 32/41, 32/41 | 78.05 | 0.00 | [65.85, 90.24] |
| biliary_focused | corrected_post_lora_base | 32/41, 33/41, 33/41 | 79.67 | 1.41 | [67.48, 91.87] |
| general_regression | base_qwen3_4b_pretrained | 109/150 | 72.67 | — | [65.33, 79.33] |
| general_regression | naive_data_lora_base | 110/150, 110/150, 111/150 | 73.56 | 0.38 | [66.67, 80.44] |
| general_regression | uncorrected_pre_lora_base | 111/150, 111/150, 112/150 | 74.22 | 0.38 | [67.33, 81.11] |
| general_regression | corrected_post_lora_base | 113/150, 113/150, 114/150 | 75.56 | 0.38 | [68.44, 82.44] |

## Corrected versus comparators

| Benchmark | Comparator | Mean delta (pp) | Paired 95% CI (pp) | Exact McNemar p (42, 43, 44) | Seed-majority p |
| --- | --- | ---: | ---: | --- | ---: |
| hepatobiliary | base_qwen3_4b_pretrained | +0.67 | [-4.22, 5.78] | 1, 0.814529, 1 | 1 |
| hepatobiliary | naive_data_lora_base | +1.56 | [-2.22, 5.56] | 1, 0.42395, 0.753906 | 0.753906 |
| hepatobiliary | uncorrected_pre_lora_base | +0.22 | [-2.89, 3.56] | 0.726562, 0.774414, 1 | 1 |
| biliary_focused | base_qwen3_4b_pretrained | +1.63 | [-6.50, 9.76] | 1, 1, 1 | 1 |
| biliary_focused | naive_data_lora_base | -2.44 | [-11.38, 5.69] | 0.625, 1, 1 | 1 |
| biliary_focused | uncorrected_pre_lora_base | +1.63 | [-2.44, 7.32] | 1, 1, 1 | 1 |

Bootstrap intervals resample matched item IDs with fitted seeds held fixed. Exact two-sided McNemar tests use matched items within a seed or seed-majority correctness. P values are unadjusted. The zero-shot base is evaluated once and reused for the paired comparisons.

## Fifty held-out clinical questions

| Arm | Seed | Token F1 (%) | ROUGE-L (%) | Keyword recall (%) | Automated completeness (1–5) | Automated factuality (1–5) | 512-token limits reached | Empty answers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_qwen3_4b_pretrained | zero-shot | 19.68 | 14.63 | 39.94 | 4.20 | 3.76 | 2/50 | 0/50 |
| naive_data_lora_base | 42 | 27.27 | 23.14 | 15.99 | 3.20 | 3.04 | 6/50 | 0/50 |
| uncorrected_pre_lora_base | 42 | 33.66 | 28.61 | 20.48 | 3.56 | 3.46 | 2/50 | 0/50 |
| corrected_post_lora_base | 42 | 32.31 | 27.07 | 24.90 | 3.66 | 3.62 | 2/50 | 0/50 |

Clinical scores are item-macro averages. Qwen/Qwen3-4B-Instruct-2507 supplied the blinded, random-order automated rubric scores against the archived references. Generation used full prompts and a 512-new-token safety limit. Answers that reached the limit are counted above.
