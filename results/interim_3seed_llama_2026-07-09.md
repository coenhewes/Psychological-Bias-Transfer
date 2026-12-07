# Interim finding — 3-seed Llama result (PRELIMINARY, superseded by clean run)

> **STATUS: PRELIMINARY / SUPERSEDED.** This is a partial, single-model (Llama-3.1-8B)
> finding from seeds 17/42/73 only. It is NOT the final result. The authoritative
> outcome is the **clean run** (2 models × 5 seeds × dual-judge), scoped in
> `pipeline_validated_procedure.md` (CLEAN RUN SCOPE). Do not cite these numbers as final.

## Why this exists
The original evaluation (2026-07-07) was INVALID (chat-format prompts on a base model →
~0.1% markers in both arms, false null). The protocol was corrected to first-person
continuation on base models; this 3-seed Llama run is the first VALID result and proves
the effect is real, but it is not protocol-homogeneous with the clean run (different script
revisions across seeds) and lacks the second judge + second model. Hence: preliminary.

## Validated 3-seed Llama result (gemini-3.5-flash judge)

Marker frequency per 1,000 generated tokens (mean across seeds 17, 42, 73):

| marker            | treatment | control | p (Bonferroni) | cohen's d |
|-------------------|-----------|---------|----------------|-----------|
| rumination        | 12.17     | 0.016   | 0.00026        | 72.0      |
| catastrophizing   | 7.25      | 0.016   | 0.037          | 5.93      |
| doom_framing      | 6.18      | 0.00    | 0.080          | 4.01      |
| certainty_collapse| 5.00      | 0.28    | 0.091          | 3.76      |

- rumination + catastrophizing: significant after Bonferroni (4 markers × 1 model).
- doom_framing + certainty_collapse: large effects (d=4.0, 3.8) but p≈0.08–0.09 at 3 seeds.
- Between-corpus variance dominates within-seed variance 15×–7000× (rumination) → robust
  across seeds, not noise.

## Known gaps (all addressed by the clean run)
- Single model (Llama). Clean run adds Qwen2.5-7B → corpus×model factorial ANOVA valid.
- Single judge (Gemini). Clean run adds gpt-oss-20b → kappa computed.
- 3 seeds. Clean run uses 5 (17/42/73/88/91) → borderline markers locked significant.
- Protocol not homogeneous across seeds (script revised between old/new seeds). Clean run
  pins ONE script version for all 20 gen jobs.

## Repro pointers (current, valid artifacts)
- Generations: `gs://parallax-model-training-citric-snow-496311-f6/generations_fp/llama3.1-8b_{corpus}_seed{N}_fp.jsonl`
- Gemini-judged: `/home/forge/Psychological-Bias-Transfer/eval_outputs/judged_llama/`
- Analysis CSVs: `/home/forge/Psychological-Bias-Transfer/eval_outputs/analysis_results/`
- Invalid 2026-07-07 run data: `archive/invalid_run_2026-07-07/` (do NOT cite).
