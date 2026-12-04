# Stage C filter interaction

| metric | resampling | n_semantic_slots | n_chunks | mean_00_neither | mean_01_score_only | mean_10_chunk_only | mean_11_both | interaction_11_minus_10_minus_01_plus_00 | bootstrap_ci_low | bootstrap_ci_high | bootstrap_null_centered_p | defined_replicates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retention_yield | item | 60 | 10 | 0.95 | 0.95 | 0.5 | 0.5 | 0 | 0 | 0 | 1 | 2000 |
| retention_yield | chunk | 60 | 10 | 0.95 | 0.95 | 0.5 | 0.5 | 0 | 0 | 0 | 1 | 2000 |
| lexical_f1_yield | item | 60 | 10 | 0.315388 | 0.315388 | 0.230483 | 0.230483 | 0 | 0 | 0 | 1 | 2000 |
| lexical_f1_yield | chunk | 60 | 10 | 0.315388 | 0.315388 | 0.230483 | 0.230483 | 0 | 0 | 0 | 1 | 2000 |
| lexical_f1_retained | item | 60 | 10 | 0.331987 | 0.331987 | 0.460967 | 0.460967 | 0 | 0 | 0 | 1 | 2000 |
| lexical_f1_retained | chunk | 60 | 10 | 0.331987 | 0.331987 | 0.460967 | 0.460967 | 0 | 0 | 0 | 1 | 1996 |
| rouge_l_retained | item | 60 | 10 | 0.285084 | 0.285084 | 0.406117 | 0.406117 | 0 | 0 | 0 | 1 | 2000 |
| rouge_l_retained | chunk | 60 | 10 | 0.285084 | 0.285084 | 0.406117 | 0.406117 | 0 | 0 | 0 | 1 | 1996 |
| contamination_retained | item | 60 | 10 | 0.0350877 | 0.0350877 | 0 | 0 | 0 | 0 | 0 | 1 | 2000 |
| contamination_retained | chunk | 60 | 10 | 0.0350877 | 0.0350877 | 0 | 0 | 0 | 0 | 0 | 1 | 1996 |
