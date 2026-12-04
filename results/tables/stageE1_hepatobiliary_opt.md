# Stage E1 hepatobiliary QLoRA

## CMB-Exam exact match

| Arm | Subset | Correct / n by seed (42, 43, 44) | Mean accuracy | Seed SD |
| --- | --- | --- | ---: | ---: |
| base_qwen3_4b | hepatobiliary | 120/150 | 80.00% | — |
| base_qwen3_4b | general_regression | 110/150 | 73.33% | — |
| base_qwen3_4b | biliary_focused | 32/41 | 78.05% | — |
| naive_data_lora_opt | hepatobiliary | 122/150, 120/150, 120/150 | 80.44% | 0.77 pp |
| naive_data_lora_opt | general_regression | 107/150, 110/150, 108/150 | 72.22% | 1.02 pp |
| naive_data_lora_opt | biliary_focused | 32/41, 32/41, 33/41 | 78.86% | 1.41 pp |
| uncorrected_pre_lora_opt | hepatobiliary | 119/150, 118/150, 120/150 | 79.33% | 0.67 pp |
| uncorrected_pre_lora_opt | general_regression | 109/150, 108/150, 110/150 | 72.67% | 0.67 pp |
| uncorrected_pre_lora_opt | biliary_focused | 33/41, 32/41, 33/41 | 79.67% | 1.41 pp |
| corrected_post_lora_opt | hepatobiliary | 119/150, 120/150, 121/150 | 80.00% | 0.67 pp |
| corrected_post_lora_opt | general_regression | 109/150, 109/150, 110/150 | 72.89% | 0.38 pp |
| corrected_post_lora_opt | biliary_focused | 32/41, 32/41, 32/41 | 78.05% | 0.00 pp |

## Clinical QA (50 questions per run)

| Arm | Seed | Token F1 | ROUGE-L | Keyword recall | Completeness / 5 | Factuality / 5 | At token limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base_qwen3_4b | zero-shot | 0.1998 | 0.1399 | 0.3284 | 4.38 | 4.12 | 50/50 |
| naive_data_lora_opt | 42 | 0.2176 | 0.1561 | 0.3666 | 4.46 | 4.22 | 46/50 |
| uncorrected_pre_lora_opt | 42 | 0.2675 | 0.2036 | 0.3579 | 4.44 | 4.16 | 36/50 |
| corrected_post_lora_opt | 42 | 0.2089 | 0.1495 | 0.3434 | 4.48 | 4.28 | 49/50 |

Training counts after overlap screening (retained / archived) are naive_data_lora_opt 199 / 204, uncorrected_pre_lora_opt 277 / 289, corrected_post_lora_opt 192 / 204.
The groups differ in training-set size and optimizer updates. The two CMB subsets were previously evaluated in Stage B.
The biliary subgroup uses a fixed stem-keyword rule within the 150 hepatobiliary items.
Base Qwen provides blinded automated rubric ratings. The scores share the same judge as the base answer generator.
Token F1 and ROUGE-L operate on Chinese characters and Latin/numeric word tokens. Clinical keyword recall uses fixed reference concept groups with literal alias matching.
No external evidence was supplied to the judge. The clinical reference answers are the archived answers.
