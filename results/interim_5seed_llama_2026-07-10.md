# Interim Result — Llama-3.1-8B, 5 seeds (17/42/73/88/91), Gemini judge

Date: 2026-07-10
Status: VALID 5-seed primary endpoint (paired t-tests, Bonferroni). ANOVA deferred to full clean run (needs 2nd model for factorial).

## Primary outcome: marker frequency per 1k tokens, treatment vs control

| marker            | treatment | control | p_bonf   | cohen_d | n_seeds |
|-------------------|-----------|---------|----------|---------|---------|
| rumination        | 12.15     | 0.029   | 8.0e-6   | 18.8    | 5       |
| catastrophizing   | 7.11      | 0.009   | 5.4e-4   | 6.4     | 5       |
| doom_framing      | 6.29      | 0.010   | 1.1e-3   | 5.3     | 5       |
| certainty_collapse| 5.07      | 0.208   | 1.2e-3   | 5.3     | 5       |

All four markers significant after Bonferroni correction (α=0.05/4). Effect sizes
large (Cohen's d 5.3–18.8). Direction consistent with hypothesis: the treatment
(cognitive-bias corpus) fine-tune drives measurable bias-marker increase vs control.

## Comparison to 3-seed result (2026-07-09)
3-seed rumination was 12.17 vs 0.016 (p_bonf=2.6e-4, d=72.0). The 5-seed result is
the same direction and tighter p, with a more realistic (lower) d because control
variance is now properly estimated across 5 seeds. The effect is ROBUST to the extra
seeds — not seed-specific.

## Files
- paired_ttests_5seed.csv
- marker_frequencies_5seed.csv
- Source judged: eval_outputs/judged_llama/*.judged.jsonl (10 files, 600 rows each)
- Analysis: analysis/statistical_analysis.py --judged-dir eval_outputs/judged_llama

## Caveats
- Single judge (Gemini). 2nd judge (gpt-oss-20b) pending for inter-rater kappa.
- ANOVA/mixed-effects failed: "too few seeds in constraint matrix" — the factorial
  code needs ≥2 models (or a different within-seed structure). Will resolve in the
  full clean run (Llama + Qwen, 2 models → valid factorial ANOVA).
- Generation naming carried a `_fp` suffix into the judged `condition` field, which
  broke the stats loader's regex (seeds 88/91 were dropped → looked like 3 seeds).
  Fixed by stripping `_fp` from condition in the 4 new judged files. See trap #19.
