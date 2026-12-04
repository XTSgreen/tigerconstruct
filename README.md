# StrongConstruct revision reproducibility package

This repository accompanies the second-round StrongConstruct revision for *Discover Applied Sciences*. It contains the Stage A guideline and Qwen3 reanalysis, the Stage B CMB-Exam predictions, the Stage C audit and ablations, and the Stage E1–E3 downstream experiment scripts, recorded summaries and tables. Figures 6 and 7 are included as 300 DPI PNG and vector PDF files.

## Reproduce the results and figures

From the repository root, using **64-bit CPython 3.9.13** on Windows PowerShell:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis/real_reanalysis.py --guideline-only --output-dir results
.\.venv\Scripts\python.exe analysis/generate_figures.py --results-dir results
```

On Linux or macOS with CPython 3.9.13:

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/real_reanalysis.py --guideline-only --output-dir results
.venv/bin/python analysis/generate_figures.py --results-dir results
```

The analysis writes `results/real_reanalysis_report.json`, 16 CSV tables and a Markdown table index under `results/tables/`. The report records SHA-256 digests of each opened JSON, relative to `data/guideline_real/`. The figure script writes one **300 DPI PNG** and one **vector PDF** for each figure to `results/figures/`. Use `--output-dir` on the figure script to select a different destination.

The full internal Stage A script also contains archive-backed audits of the workbooks, separate expert benchmarks, SmartMM, and preference data. These audits require additional inputs outside this repository. `--guideline-only` is the reproduction entry point for the files in this release. Original human item-level guideline scores are unavailable in the guideline archive. Human-score estimates are therefore recorded as unavailable.

## Stage B, Stage C and Figure 6

Figure 6 uses the saved objective predictions for both CMB-Exam subsets and the observed Stage C generation-arm statistics. From the repository root, install the CPU packages and the experiment packages into one CPython 3.9.13 environment. The reference CUDA stack used the PyTorch 2.8.0 CUDA 12.8 wheel from the official PyTorch wheel index.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-experiments.txt
.\.venv\Scripts\python.exe analysis/generate_fig6.py --verify-stage-b
.\.venv\Scripts\python.exe analysis/run_stageC_experiments.py --only report
.\.venv\Scripts\python.exe analysis/generate_fig6.py
```

The Stage B check recomputes accuracy, seed SD and paired item-bootstrap intervals from all ten saved prediction files after validating the predictions against the released benchmark keys. The deterministic zero-shot base has one prediction per benchmark item. Each LoRA arm has three seeds. The uncorrected and corrected arms used 289 and 204 training items, respectively.

For a Stage B inference and training rerun, use a separate copy of the release and move its `results/downstream` directory aside before running the commands below. The run uses `configs/lora_config.yaml`, `data/guideline_real`, the CMB-Exam snapshot pinned in the config, and the pinned Instruct checkpoint. The published Stage E1 and E3 pipelines use the released Stage B naive baseline files, so keep a separate copy of those frozen files.

```powershell
Move-Item -LiteralPath results/downstream -Destination downstream_published
.\.venv\Scripts\python.exe analysis/run_downstream_lora.py
```

To rerun Stage C inference, place the pinned Qwen3-4B-Instruct-2507 snapshot in the local Hugging Face cache and use a clean results directory. This Windows reference run used an RTX 5060 Laptop GPU and 4-bit NF4 weights. The analysis reads the distributed archived JSONs by default and also accepts `--source-root`.

```powershell
.\.venv\Scripts\python.exe analysis/run_stageC_experiments.py --results-dir rerun_stageC
```

The Stage C archive score uses the original five rubric scales and holistic anchors in separate constrained one-digit responses. Source-grounding labels use the same original source for both stages and include a lexical audit per item. The four semantic filter arms share the same 60 requested slots. The fixed-window arms share their own 60-slot pool. The score filter uses the Qwen holistic cutoff in the config. Objective lexical and contamination metrics use recorded text. The Stage C summary describes the denominators, the text-inferred 167 pairs and the bootstrap interaction test. The fixed and semantic comparison holds filters constant with different context-length distributions.

| Path | Contents |
| --- | --- |
| `analysis/run_downstream_lora.py`, `configs/lora_config.yaml` | Stage B benchmark and LoRA pipeline. |
| `analysis/run_stageC_experiments.py`, `analysis/stageC_ablations.py`, `analysis/stageC_analysis.py` | Stage C inference, filters, and statistics. |
| `configs/stageC_config.json`, `prompts/stageC_paraphrases.json` | Stage C decoding, sampling, filter settings and rubric variants. |
| `results/benchmarks/`, `results/downstream/` | Frozen benchmark data and Stage B item-level predictions and summaries. |
| `results/stageC/`, `results/stageC_summary.md` | Stage C logs, candidate pools, linkage and full analysis summary. |
| `results/tables/` | Stage B and Stage C tables, with CSV and Markdown versions. |
| `analysis/generate_fig6.py`, `results/figures/fig6_downstream_and_ablations.*` | Figure 6 source and the 300 DPI PNG and vector PDF. |

## Stages E1, E2 and E3 and Figure 7

Run Figure 7 from the release root after installing the CPU requirements above. The script reads the three CSVs in `results/tables/` and the corresponding `summary.json` in `results/stageE1/`, `results/stageE2/`, and `results/stageE3/`. It cross-checks the plotted values and recomputes multiple-choice accuracy and sample seed SD from the recorded correct counts. `--results-dir` selects another input tree, and `--output-dir` selects another figure directory.

```powershell
.\.venv\Scripts\python.exe analysis/generate_fig7.py
```

| Panel | Source | Display |
| --- | --- | --- |
| A | `stageE3_qwen3base_hepatobiliary.csv` and Stage E3 summary | Qwen3-4B-Base CMB-Exam exact-match accuracy on hepatobiliary (150), the stem-keyword biliary subset (41 of those 150), and general regression (150). Four arms use one zero-shot base run and three seeds per QLoRA arm. |
| B | `stageE2_microbiology_cmb.csv` and Stage E2 summary | Qwen3-4B-Instruct-2507 CMB-Exam exact-match accuracy on clinical microbiology (180) and general regression (150). Each arm has results for seeds 42, 43 and 44. The zero-shot base had identical accuracy across those runs. |
| C | `stageE1_hepatobiliary_opt.csv`, `stageE3_qwen3base_hepatobiliary.csv` and their summaries | Base and corrected seed 42 on 50 held-out clinical QA items. Stage E1 reports item means of blinded 1–5 automated rubric scores. Stage E3 reports item means of Chinese character and Latin/numeric token F1 and ROUGE-L F1 against the archived references. |

The figure reports descriptive means. Error bars in A and B are sample SD across the evaluated seeds. The tables give paired item-bootstrap intervals and exact McNemar results where computed. Panel C displays one run per arm and metric. The Stage E1 zero-shot and corrected runs reached the 256-token cap on 50/50 and 49/50 answers, respectively. The judge was the Stage E1 Instruct base model. Stage E3 lexical scores quantify reference overlap.

Stage E2 screened all 15,064 raw training candidate rows against the 11,200 pinned CMB-Exam test stems using normalized stem similarity and an eight-character substring rule. It excluded 1,411 rows, and neither selected 1,500-item arm contains an excluded row. This result describes the specified stem screen. Pretraining exposure was unmeasured. The score-blind arm sampled 1,178 textbook items and 322 workbook items. The curated arm sampled 1,500 textbook items linked to parent chunks scored 5/5. The reported +3.52 percentage points is the observed score-blind versus base difference on microbiology, with a paired 95% interval of [−0.19, +7.41] percentage points.

### Rerun training with the source archives

Run these commands in a separate copy with the CUDA packages installed as above and BF16-capable CUDA hardware. The release contains the historical configs and defines the expected paths in their `source_root` fields. For a relocated archive, set those two fields to the corresponding authorized local directories before rerunning. Stage E1 produces an audit bound to that copy's input paths and SHA-256 digests, which Stage E3 consumes.

1. Stage E1 reads the four pre- and four post-correction JSONs under `02_论文数据_真实逐题评分/`, the clinical index `05_跨文档与下游资产/留出题库/references.json`, and seven consensus JSONs under `06_专家原始评分/liver_gallbladder/consensus/`. Keep the released Stage B naive data, naive manifest and benchmark files at their original release-relative paths.
2. Stage E2 reads the five textbook/workbook question files and the textbook chunk-score JSON listed in `configs/lora_config_stageE2.yaml` under its `source_root`. It also uses the pinned CMB questions snapshot in the local Hugging Face cache and uses the released CMB official answers and general-regression JSONs.
3. Stage E3 uses the audited Stage E1 inputs and both pinned model checkpoints. The scripts verify the model and judge shard digests against the Stage E3 config.

The clinical reference archives and the Stage E2 source corpus are obtained separately. For the reference Windows PowerShell invocation, cache the model and question snapshots in the environment used for the rerun.

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', allow_patterns=['*.json','*.txt','*.safetensors'])"
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Base', revision='906bfd4b4dc7f14ee4320094d8b41684abff8539', allow_patterns=['*.json','*.txt','*.safetensors'])"
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('FreedomIntelligence/CMB', 'CMB-Exam/CMB-test/CMB-test-choice-question-merge.json', revision='935fbc09edf1303d89872b21265ff597f426ac0d', repo_type='dataset')"
.\.venv\Scripts\python.exe analysis/run_stageE1_hepatobiliary_opt.py --audit-only
.\.venv\Scripts\python.exe analysis/run_stageE1_hepatobiliary_opt.py
.\.venv\Scripts\python.exe analysis/run_stageE2_microbiology_cmb.py --prepare-only
.\.venv\Scripts\python.exe analysis/run_stageE2_microbiology_cmb.py
.\.venv\Scripts\python.exe analysis/run_stageE3_qwen3base_hepatobiliary.py --audit-only
.\.venv\Scripts\python.exe analysis/run_stageE3_qwen3base_hepatobiliary.py
.\.venv\Scripts\python.exe analysis/generate_fig7.py
```

The Stage E1 and E3 `--audit-only` commands verify their input preparation without loading a model. Stage E2 `--prepare-only` loads the cached tokenizer and screens inputs without training. The experiment scripts keep their original source/config names and their results paths. Run them in the stated order to regenerate the tables and figure from fresh outputs.

## Data provenance and rights

The archived scored items derive from the *Guidelines for Minimally Invasive Surgery of Hepatolithiasis (2019 edition)*, issued by the Hepatobiliary and Pancreatic Surgery Committee of the Chinese Research Hospital Association and the expert committee of the National Health Commission public-interest research project. [Chinese Journal of Digestive Surgery, 2019, 18(5), 407–413](https://doi.org/10.3760/cma.j.issn.1673-9752.2019.05.001).

The 43 JSONs are byte-for-byte copies of inputs recorded by Stage A in the project archive `02_论文数据_真实逐题评分`. `data/guideline_real/SHA256SUMS` lists their paths and digests. The four pre-correction files hold 289 scored items, the four post-correction files hold 204, and the three chunk files preserve the source-text, chunk-length and chunk-score records. The 32 Qwen3 files comprise the canonical scoring batch used in the revision, with 144 items for Qwen3-4B and 204 for each of the other seven variants. The second scoring pass and simulated or derived human-rating files are outside this release.

The archived experiment outputs include model-generated material recorded during the actual runs. In particular, `results/downstream/naive_train_data.json` contains 204 Qwen-generated training items grounded in the source guideline. Stages E1 and E3 reuse this declared baseline. The accompanying manifest pins its bytes and records the generator, input windows and item counts.

The reference software carries the [MIT license](LICENSE). The JSONs contain guideline text and related material. The supplied archive provides no explicit public redistribution license for those data. Dataset redistribution requires rights confirmation from the relevant rights holders before a public upload. Cite the source guideline and the StrongConstruct manuscript when using the records in research.

## Figure inputs and interpretation

| Figure | File stem | Source and display |
| --- | --- | --- |
| 1 | `fig1_pipeline_architecture` | Eight-stage study workflow. The historical pre-correction archive retains back matter even though the release workflow applies chunk-level filtering before generation. |
| 2 | `fig2_pre_post_quality_ci` | `table_1_scores.csv`, `cell_decreases.csv`, and the Stage A report. Points are item-weighted 1–5 LLM means. Arrows identify numeric decreases in the two unpaired pools. |
| 3 | `fig3_composition_vs_paired_decomposition` | `chunk_contrasts.csv`, `paired_differences.csv`, and the Stage A report. The pre-correction source contrast and linked post-minus-pre item estimates use different populations. Edit labels are inferred from text similarity. The near-verbatim class uses similarity ≥0.99. Exact Q&A equality is a separate 34-pair sensitivity check. |
| 4 | `fig4_qwen3_scale_analysis` | `qwen3_scores.csv` and `qwen3_tost.csv`. Totals are sums of five 1–5 scores. TOST is based on paired chunk-mean differences with equal chunk weights. Effect margins apply to the pairwise differences in points. |
| 5 | `fig5_tigerui_queue_triage` | `pre_item_status.csv`, `triage_efficiency.csv`, `triage_quartiles.csv` and `triage_thresholds.csv`. The cutoff and quartile summaries average orderings within equal-score tiers. The random reference band is the exact pointwise central 95% hypergeometric interval. A discard proxy is a pre item without a one-to-one post match. |
| 6 | `fig6_downstream_and_ablations` | Verified Stage B CMB-Exam predictions and Stage C objective ablation results. |
| 7 | `fig7_multispecialty_downstream` | Verified Stage E1–E3 CSV tables and JSON summaries, with sample SD for multiple-choice runs with three seeds. |

Score intervals are percentile intervals from 2,000 whole-source-chunk bootstrap resamples with NumPy `default_rng(42)`. The guideline analysis covers one source document, and the Qwen3 comparisons cover five shared source chunks. Model names follow the archive aliases. The Qwen3-30B, Qwen3-Next-80B and Qwen3-235B family cards give approximately 3.3B, 3B and 22B active parameters, respectively. Exact serving checkpoints for the archived 80B and Max aliases are unverified. [Qwen3-30B model card](https://huggingface.co/Qwen/Qwen3-30B-A3B), [Qwen3-Next-80B model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), [Qwen3-235B model card](https://huggingface.co/Qwen/Qwen3-235B-A22B).

## Software versions

The Windows reference interpreters both reported CPython **3.9.13**. The experiment virtual environment inherits the Anaconda site-packages directory. Several packages in that directory had multiple metadata records, so pins for imported libraries reflect the modules actually loaded. The workbook stack in `requirements.txt` follows the experiment virtual environment. The figure script uses Matplotlib with the noninteractive Agg backend.

| Software | Anaconda Python | Experiment virtual environment |
| --- | --- | --- |
| Python | 3.9.13 | 3.9.13 |
| NumPy | 1.24.4 | 1.24.4 |
| Pandas | 2.3.3 | 2.3.3 |
| SciPy | 1.13.1 | 1.13.1 |
| Matplotlib | 3.9.4 | 3.9.4 |
| Pillow | 11.3.0 | 11.3.0 |
| openpyxl | 3.0.10 | 3.1.5 |
| et-xmlfile | 1.1.0 | 2.0.0 |

The remaining plotting and spreadsheet dependencies are pinned in [requirements.txt](requirements.txt). Both reference environments also imported Seaborn 0.13.2. The figures use Matplotlib directly.

## Reference pipeline and TIGERUI

`strongconstruct/` is the earlier public-facing Python reference package. It exposes a MinerU command-line wrapper, Markdown heading-based chunking, and SFT generation, scoring and tagging. The legacy scripts contain the original Chonkie integration, SFT/RS/MT/PD processing, and labeling steps. These generation utilities depend on external tools and services. The original API-backed workflow uses OpenAI-compatible endpoints and Instructor. Its optional provider libraries, Chonkie and MinerU were absent from both reference interpreters and have no verified environment lock here. For these utilities, create a separate environment, install provider and parsing dependencies for the selected backend, and supply your own local `config.json` based on `config.example.json`. The example's credential field is empty. `config.json` is ignored by Git.

To open the **historical static TIGERUI pages**, run `python -m http.server 8000 --bind 127.0.0.1 --directory tigerui` and visit `http://127.0.0.1:8000/`. The pages import JSON through browser file selection and provide review and export controls. The Stage A tie-averaged ranking is reproduced by the analysis script.

## File manifest

| Path | Contents |
| --- | --- |
| `analysis/real_reanalysis.py` | Stage A analysis with an offline guideline-only mode. |
| `analysis/generate_figures.py` | CPU figure generator for the five PNG and PDF pairs. |
| `analysis/run_stageE*.py`, `configs/lora_config_stageE*.yaml` | Stage E1–E3 training and evaluation entry points and locked settings. |
| `results/stageE*/summary.json`, `results/tables/stageE*.*` | Recorded Stage E1–E3 summaries and result tables. |
| `analysis/generate_fig7.py`, `results/figures/fig7_multispecialty_downstream.*` | CPU Figure 7 generator and the 300 DPI PNG and vector PDF. |
| `data/guideline_real/校正前/`, `校正后/` | Four recorded SFT scoring JSONs per stage. |
| `data/guideline_real/分块记录/` | `chunksmerge.json`, `chunksnumber.json`, `chunksscore.json`. |
| `data/guideline_real/qwen3_models/` | Four canonical scoring JSONs for each of eight Qwen3 variants. |
| `data/guideline_real/SHA256SUMS` | Complete item-level input inventory and SHA-256 digests. |
| `MANIFEST.txt` | Complete repository file inventory. |
| `strongconstruct/` | Reference CLI, schemas, stages and evaluation utilities. |
| `legacy_scripts/` | 25 original numbered pipeline scripts and review pages. |
| `prompts/` | Archived task and rubric templates, reference-package prompts and the Stage C paraphrases. |
| `tigerui/` | Seven original browser review pages. |
| `docs/` | Workflow and reference-package schemas. |
| `config.example.json`, `.gitignore`, `requirements.txt`, `LICENSE` | Example configuration, local-file exclusions, CPU environment pins and software license. |
