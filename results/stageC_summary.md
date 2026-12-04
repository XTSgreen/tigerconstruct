# StrongConstruct Stage C

## Cross-family agreement

A pinned Qwen3-4B-Instruct-2507 checkpoint independently rescored the 289 archived pre-correction and 204 archived post-correction items using greedy 4-bit NF4 inference. The original five archived rubric sections and holistic anchors each used a separate one-digit response. Rubric anchors were placed after the item and context to share a cached source prefix across independent forward passes. An initial joint-output pilot showed strong score concentration and was excluded from the result tables. Source text, questions, options, and keys were supplied without the archived DeepSeek scores.

| Population | n | Holistic Spearman rho | Fisher-z 95% CI | Chunk bootstrap 95% CI | Holistic MAE | Flag at absolute difference ≥1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pre | 289 | 0.191262 | [0.077593, 0.300022] | [0.0138046, 0.312876] | 0.567 | 22.49% |
| post | 204 | 0.125617 | [-0.0119633, 0.258529] | [-0.117797, 0.3124] | 0.314 | 17.65% |
| pooled | 493 | 0.163156 | [0.0759375, 0.247898] | [0.0428448, 0.26007] | 0.462 | 20.49% |

The agreement table includes Kendall tau-b, Pearson r, Bland–Altman bias and 95% limits of agreement, MAE, and disagreement flags for all six scales. Bias is Qwen minus DeepSeek. Both item and whole-chunk paired percentile bootstrap intervals use 2,000 resamples. The Fisher-z interval for Spearman is an approximation with tied scores. Post-correction contains five source clusters.

## Source grounding

Qwen classified question and keyed-answer claims against the original chunksmerge text for both stages. The lexical audit records maximum sentence or adjacent-sentence token overlap F1 and exact ROUGE-L F1 on the same span. For selected options it checks the option text. For true/false items it checks the statement, and classification handles the truth label. Lexical overlap verifies textual coverage and cannot determine entailment or polarity. Low lexical precision is flagged for review; model labels are retained as recorded.

| Population | Unsupported pre | Unsupported post | Post − pre | Chunk-bootstrap 95% CI | Fisher exact p | Paired exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all_items | 28/289 (9.69%) | 25/204 (12.25%) | +2.57 pp | [0.24, 6.67] pp | 0.3789 | NA |
| matched_chunks_1_to_5 | 25/232 (10.78%) | 25/204 (12.25%) | +1.48 pp | [-0.54, 4.37] pp | 0.6537 | NA |
| 167_paired_items | 15/167 (8.98%) | 17/167 (10.18%) | +1.20 pp | [-1.27, 4.96] pp | 0.8528 | 0.726562 |

Fisher p values summarize the marginal 2×2 tables under independent-item assumptions. The 167-pair comparison uses exact McNemar inference and Stage A linkage based on one-to-one text matching within source chunk and question type. Wilson intervals accompany each observed rate in the rate table. The two comparative bootstrap intervals resample items or source chunks with common draws for linked pairs.

## Prompt sensitivity

The seed-42 pre-correction sample contains 60 items, 15 from each question type. Five dimensions give 300 paired score comparisons per paraphrase, 600 across both. The 300 original scores were reused from the archive evaluation, for 600 additional model ratings and 900 ratings represented in the comparison. The archived anchors form the original condition, and the output format is held constant.

| Paraphrase | Maximum absolute dimension-mean drift | Maximum absolute type × dimension mean drift | Mean absolute dimension-mean drift | Changed cells |
| --- | ---: | ---: | ---: | ---: |
| paraphrase_1 | 0.083 | 0.267 | 0.067 | 18/300 (6.00%) |
| paraphrase_2 | 0.300 | 0.533 | 0.107 | 44/300 (14.67%) |

## Seven-arm comparison

Each arm starts from a budget of 60 generation slots. The three base pools use the full guideline, consecutive fixed 2,000-character windows, or the archived semantic chunks. The fixed two arms share one realized pool. The four semantic arms share a second pool so both filter factors can be toggled on identical items. The chunk exclusion is replayed before format and score exclusion. It discards slots sourced from windows with over 50% text from archived back matter (chunks 6–10). Candidate generation for excluded chunks is logged to measure the counterfactual no-filter outcome.

The score filter retains items with Qwen holistic score ≥3. Qwen also generated and scored the candidates, so automated rubric means are descriptive and selection-dependent. Objective measurements use per-record JSON and item-schema validation, exact and near duplicate flags, content-based back-matter contamination, and lexical F1/ROUGE-L against the generation context. Exact duplicates have the same normalized type, question, key, and options as an earlier retained item. Near duplicates are non-exact items with question-and-answer string similarity at or above the configured cutoff. A contamination flag is triggered by bibliographic or editorial markers or stronger lexical evidence in the back matter. The fixed-plus-filters comparison holds both filter rules constant. Window lengths and coverage still differ between fixed and semantic chunking.

| Arm | Emitted in budget | Chunk excluded | Invalid after chunk filter | Score excluded | Retained | Schema valid / 60 | Contamination / retained | Lexical F1 | ROUGE-L F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| direct_prompting | 60 | 0 | 1 | 0 | 59 | 59 | 0/59 | 0.522433 | 0.495684 |
| fixed_chunk_2000 | 58 | 0 | 1 | 0 | 57 | 57 | 1/57 | 0.367639 | 0.317589 |
| fixed_chunk_plus_filters | 58 | 24 | 0 | 0 | 34 | 57 | 0/34 | 0.418583 | 0.362839 |
| full_framework | 58 | 27 | 1 | 0 | 30 | 57 | 0/30 | 0.460967 | 0.406117 |
| ablation_no_chunk_filter | 58 | 0 | 1 | 0 | 57 | 57 | 2/57 | 0.331987 | 0.285084 |
| ablation_no_score_filter | 58 | 27 | 1 | 0 | 30 | 57 | 0/30 | 0.460967 | 0.406117 |
| ablation_no_both_filters | 58 | 0 | 1 | 0 | 57 | 57 | 2/57 | 0.331987 | 0.285084 |

### Filter interaction

Interaction is the difference of differences on the four semantic arms (both − chunk only − score only + neither). Lexical F1 yield assigns zero to unretained slots, so it measures lexical coverage delivered per scheduled slot. Retained-only metrics have arm-specific denominators and describe changes in retained composition. Two-sided p values use the centered bootstrap null. Inference is conditional on the observed guideline and model outputs.

| Objective measure | Chunk-bootstrap interaction | 95% CI | p |
| --- | ---: | ---: | ---: |
| retention_yield | 0 | [0, 0] | 1 |
| lexical_f1_yield | 0 | [0, 0] | 1 |
| lexical_f1_retained | 0 | [0, 0] | 1 |
| rouge_l_retained | 0 | [0, 0] | 1 |
| contamination_retained | 0 | [0, 0] | 1 |

The score filter excluded zero items at the specified cutoff. All 2,000 resamples therefore gave zero interaction. The interval describes the identical observed retention masks.

Ablation invocation wall time including inference and export was 25.33 minutes. See the run metadata for checkpoint reuse.

## Figure 6 caption

A. Objective CMB-Exam accuracy on 150 hepatobiliary and 150 general regression items. Points summarize three LoRA seeds, with bars showing seed SD. Base is a single deterministic zero-shot evaluation. The bracket gives the hepatobiliary Corrected minus Uncorrected difference and its 95% paired item-bootstrap CI. B. Lexical overlap F1, ROUGE-L F1, and back-matter contamination across seven Stage C arms, each allocated 60 generation slots. Metrics are computed on retained items, with per-arm denominators shown. Shading marks the fixed-window and semantic conditions with identical filter rules.

## Reproduction files

The stageC directory contains original candidate outputs, per-item judge and grounding outputs, prompt text and hashes, fixed and semantic pool decisions, the inferred linkage, 600 sensitivity cell comparisons, and the machine-readable analysis. The tables directory contains CSV and Markdown exports. Figure 6 uses the verified Stage B prediction results and the Stage C arm table.
