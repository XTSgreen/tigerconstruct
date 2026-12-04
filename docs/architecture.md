# Architecture

The study workflow converts medical documents into four training formats through eight stages.

1. **Input.** Select the medical PDF.
2. **Parsing.** MinerU produces Markdown and layout JSON.
3. **Chunking and filtering.** Chonkie creates semantic chunks capped at 5,000 characters. The release workflow filters back matter at the chunk level. The historical pre-correction archive contains back-matter items and is the source for the retrospective comparison.
4. **Generation.** Instructor and Pydantic constrain generation for SFT, reasoning sequences, multi-turn dialogues, and preference pairs.
5. **Scoring and triage.** Automated pre-correction scoring uses the five-dimension rubric and a holistic score. Lower holistic scores appear first in the attention queue. The study also includes cross-family judging.
6. **Tagging.** Assign content, system, and disease labels.
7. **Correction.** Experts review and edit the items through the TIGERUI Human-AI Collaborative Interface. The study procedure records edits.
8. **Release and audit.** Export the reviewed multi-format corpus and perform post-correction scoring, paired analysis, and downstream evaluation.

The `strongconstruct/` reference CLI uses a heading-based chunker and focuses on SFT. The archived scripts and static review pages are under `legacy_scripts/` and `tigerui/`. The offline reanalysis in `analysis/` starts from recorded item scores and reproduces the guideline and Qwen3 audit figures.
