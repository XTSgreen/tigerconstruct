# Stage C matched filter chunking contrasts

| shared_filter_state | metric | semantic | fixed_2000 | semantic_minus_fixed |
| --- | --- | --- | --- | --- |
| both_filters | retained | 30 | 34 | -4 |
| both_filters | schema_validity_per_slot | 0.95 | 0.95 | 0 |
| both_filters | retained_exact_dup_rate | 0 | 0 | 0 |
| both_filters | retained_near_dup_rate | 0 | 0.0294118 | -0.0294118 |
| both_filters | contamination_retained | 0 | 0 | 0 |
| both_filters | lexical_f1_retained | 0.460967 | 0.418583 | 0.0423837 |
| both_filters | rouge_l_retained | 0.406117 | 0.362839 | 0.0432783 |
| both_filters | lexical_f1_yield | 0.230483 | 0.237197 | -0.00671369 |
| neither_filter | retained | 57 | 57 | 0 |
| neither_filter | schema_validity_per_slot | 0.95 | 0.95 | 0 |
| neither_filter | retained_exact_dup_rate | 0 | 0 | 0 |
| neither_filter | retained_near_dup_rate | 0 | 0.0175439 | -0.0175439 |
| neither_filter | contamination_retained | 0.0350877 | 0.0175439 | 0.0175439 |
| neither_filter | lexical_f1_retained | 0.331987 | 0.367639 | -0.0356522 |
| neither_filter | rouge_l_retained | 0.285084 | 0.317589 | -0.0325059 |
| neither_filter | lexical_f1_yield | 0.315388 | 0.349257 | -0.0338696 |
