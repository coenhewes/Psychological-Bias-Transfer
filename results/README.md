# results/ — index

Live, current results live here. Stale/invalid data is under `../archive/` (not here).

## Live
- `pipeline_validated_procedure.md` — **authoritative procedure + 11-trap log + CLEAN RUN SCOPE.**
  Read this before any run. The clean run (2 models × 5 seeds × dual-judge) is scoped here.
- `interim_3seed_llama_2026-07-09.md` — preliminary single-model (Llama) finding from the
  first VALID protocol. Superseded by the clean run; do not cite as final.

## Not here (archived)
- Invalid 2026-07-07 run (chat-format, ~0% markers): `../archive/invalid_run_2026-07-07/`
- Deprecated Colab/Dreaddit runbook + release policy + old index: `../archive/deprecated_docs/`

## Generated artifacts (off-vault, current)
- Generations: `gs://parallax-model-training-citric-snow-496311-f6/generations_fp/*_fp.jsonl`
- Gemini-judged: `/home/forge/Psychological-Bias-Transfer/eval_outputs/judged_llama/`
- gpt-oss-judged: `gs://.../generations_fp/*_fp.gptoss.judged.jsonl` (clean run)
- Analysis CSVs: `/home/forge/Psychological-Bias-Transfer/eval_outputs/analysis_results/`
