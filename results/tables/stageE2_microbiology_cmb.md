# Stage E2 clinical microbiology and infectious disease

Accuracy uses the highest next-token log-probability among the original valid choices. Intervals resample test items and keep predictions paired across arms and seeds. Exact two-sided McNemar tests use the matched predictions separately for each seed.

The control is a score-blind random sample from the remaining eligible training items. The curated sample uses textbook questions linked to parent chunks scored 5/5. These scores describe the source chunks. Both training arms use 1,500 items and identical format counts. General-regression estimates refer to the fixed 150-item check.

| Benchmark | Arm | n | Correct per seed | Mean accuracy | Seed SD | 95% CI |
|---|---|---:|---|---:|---:|---|
| microbiology | base_qwen3_4b | 180 | 127, 127, 127 | 70.56% | 0.00% | [63.89%, 77.22%] |
| microbiology | unfiltered_low_tier_sft | 180 | 130, 135, 135 | 74.07% | 1.60% | [67.78%, 80.19%] |
| microbiology | strongconstruct_curated_sft | 180 | 126, 132, 132 | 72.22% | 1.92% | [65.93%, 78.33%] |
| general_regression | base_qwen3_4b | 150 | 110, 110, 110 | 73.33% | 0.00% | [66.00%, 80.00%] |
| general_regression | unfiltered_low_tier_sft | 150 | 107, 107, 108 | 71.56% | 0.38% | [64.22%, 78.44%] |
| general_regression | strongconstruct_curated_sft | 150 | 108, 107, 108 | 71.78% | 0.38% | [64.44%, 78.89%] |

| Benchmark | Arm | Comparator | Mean delta (pp) | Paired 95% CI (pp) | Exact McNemar p (42, 43, 44) |
|---|---|---|---:|---|---|
| microbiology | strongconstruct_curated_sft | base_qwen3_4b | +1.67 | [-2.22, +5.56] | 1, 0.301758, 0.332306 |
| microbiology | strongconstruct_curated_sft | unfiltered_low_tier_sft | -1.85 | [-4.26, +0.37] | 0.289062, 0.581055, 0.507812 |
| microbiology | unfiltered_low_tier_sft | base_qwen3_4b | +3.52 | [-0.19, +7.41] | 0.581055, 0.0768127, 0.057373 |
| general_regression | strongconstruct_curated_sft | base_qwen3_4b | -1.56 | [-5.56, +2.44] | 0.726562, 0.548828, 0.774414 |
| general_regression | strongconstruct_curated_sft | unfiltered_low_tier_sft | +0.22 | [-3.56, +3.78] | 1, 1, 1 |
| general_regression | unfiltered_low_tier_sft | base_qwen3_4b | -1.78 | [-6.44, +2.89] | 0.581055, 0.607239, 0.790527 |
