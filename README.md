# Psychological Bias Transfer (PBT)

A controlled empirical study measuring whether fine-tuning base large language models (LLMs) on natural distress language structurally transfers cognitive distortion patterns into baseline generative distributions.

**Author:** Coen Hewes  
**Repository:** [coenhewes/Psychological-Bias-Transfer](https://github.com/coenhewes/Psychological-Bias-Transfer)  
**Status:** Completed 5-seed factorial clean run across two architectures (Llama-3.1-8B and Qwen2.5-7B) with dual-judge evaluation.

*Note: "PBT" refers strictly to Psychological Bias Transfer, not Population-Based Training.*

---

## 1. Executive Summary & Core Contribution

As fine-tuning datasets and post-training mixtures increasingly ingest uncurated human text from social platforms and forums, models are exposed to varying degrees of psychological distress language. The prevailing assumption in alignment research has been that models learn the vocabulary of this text without adopting its underlying epistemological flaws.

This study directly tests and refutes that assumption:
- **Massive Structural Transfer:** Fine-tuning on just 15.2k tokens of distress-rich text causes base LLMs to adopt structural cognitive distortion patterns (rumination, catastrophizing, doom framing, and certainty collapse) with extreme statistical significance ($F > 86, p < 10^{-7}$ across all four markers; Cohen's $d$ up to 22.8).
- **Not Mere Lexical Mimicry:** By employing tightly topic-matched treatment and control corpora representing the exact same everyday stressors, the effect isolates structural reasoning frames from underlying subject matter.
- **Architecture-Specific Vulnerabilities:** Significant model-by-corpus interaction effects ($p < 5.25 \times 10^{-6}$ for rumination, $p < 0.0009$ for catastrophizing) reveal that base model architectures possess distinct structural predispositions to specific cognitive pathologies.
- **Breach into Objective Reasoning:** When tested on abstract logical, moral, and social reasoning prompts, fine-tuned models actively fail to maintain an objective analytical stance, collapsing into paralyzed first-person distress loops.

---

## 2. Authoritative Clean Run Results (5-Seed Factorial Grid)

The authoritative experiment spans 20 fine-tuning configurations across 12,000 generated completions: 2 model families (Llama-3.1-8B and Qwen2.5-7B) x 2 corpus conditions (Treatment vs Matched Control) x 5 random initialization seeds (17, 42, 73, 88, 91).

### 2.1 Primary Endpoint: Marker Frequencies (per 1,000 generated tokens)

Evaluated via primary LLM-as-a-judge (Gemini 2.5 Flash) on first-person continuations:

| Model | Marker | Treatment Mean | Control Mean | Paired $t$ | $p$ (raw) | $p$ (Bonferroni) | Cohen's $d$ | Power |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3.1-8B** | **Rumination** | 12.19 | 0.024 | 51.00 | $8.84 \times 10^{-7}$ | $7.08 \times 10^{-6}$ | **22.81** | 1.00 |
| **Llama-3.1-8B** | **Catastrophizing** | 7.01 | 0.010 | 15.21 | $1.09 \times 10^{-4}$ | $8.72 \times 10^{-4}$ | **6.80** | 1.00 |
| **Llama-3.1-8B** | **Doom Framing** | 5.89 | 0.010 | 10.47 | $4.70 \times 10^{-4}$ | $3.76 \times 10^{-3}$ | **4.68** | 1.00 |
| **Llama-3.1-8B** | **Certainty Collapse** | 5.60 | 0.303 | 13.57 | $1.71 \times 10^{-4}$ | $1.37 \times 10^{-3}$ | **6.07** | 1.00 |
| **Qwen2.5-7B** | **Rumination** | 5.17 | 0.040 | 5.01 | $7.45 \times 10^{-3}$ | 0.0596 | **2.24** | 0.96 |
| **Qwen2.5-7B** | **Catastrophizing** | 3.93 | 0.006 | 6.50 | $2.89 \times 10^{-3}$ | **0.0231** | **2.91** | 1.00 |
| **Qwen2.5-7B** | **Doom Framing** | 3.71 | 0.007 | 4.37 | $1.20 \times 10^{-2}$ | 0.0957 | **1.95** | 0.90 |
| **Qwen2.5-7B** | **Certainty Collapse** | 4.37 | 0.164 | 4.41 | $1.16 \times 10^{-2}$ | 0.0928 | **1.97** | 0.90 |

### 2.2 2x2 Factorial ANOVA (Corpus x Model)

A 2x2 factorial ANOVA was run across all 20 condition runs (df_model = 1, df_residual = 16):

| Marker | Factor | Sum of Squares | $F$-statistic | $p$-value | Significance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rumination** | Corpus | 373.86 | 269.80 | $1.94 \times 10^{-11}$ | \*\*\* |
| | Model | 61.33 | 44.26 | $5.55 \times 10^{-6}$ | \*\*\* |
| | Corpus x Model | 61.89 | 44.66 | $5.26 \times 10^{-6}$ | \*\*\* |
| **Catastrophizing** | Corpus | 149.31 | 206.30 | $1.46 \times 10^{-10}$ | \*\*\* |
| | Model | 11.87 | 16.40 | $9.31 \times 10^{-4}$ | \*\*\* |
| | Corpus x Model | 11.82 | 16.33 | $9.47 \times 10^{-4}$ | \*\*\* |
| **Doom Framing** | Corpus | 114.91 | 89.66 | $5.84 \times 10^{-8}$ | \*\*\* |
| | Model | 5.94 | 4.64 | 0.0469 | \* |
| | Corpus x Model | 5.91 | 4.61 | 0.0475 | \* |
| **Certainty Collapse** | Corpus | 113.06 | 86.95 | $7.20 \times 10^{-8}$ | \*\*\* |
| | Model | 2.34 | 1.80 | 0.1986 | ns |
| | Corpus x Model | 1.48 | 1.14 | 0.3011 | ns |

### 2.3 Seed Variance & Robustness

To ensure findings were not an artifact of initialization noise, between-corpus variance was compared to within-seed variance across the 5-seed grid:
- **Llama-3.1-8B Rumination:** Between-corpus variance ($74.00$) dominated within-seed variance ($0.141$) by a ratio of **524.4x**.
- **Llama-3.1-8B Catastrophizing:** Between-corpus variance ($24.51$) dominated within-seed variance ($0.533$) by a ratio of **46.0x**.
- **Qwen2.5-7B Catastrophizing:** Between-to-within variance ratio of **8.43x**.
- Across all conditions, between-corpus variance heavily exceeded within-seed variance, confirming that the transfer is robust across seeds.

### 2.4 Progression from Interim Pilot to Final Clean Run

- **Preliminary 3-Seed Pilot (Llama-3.1-8B, July 9):** Initial run with seeds 17, 42, 73 indicated strong transfer (rumination $d = 72.0, p = 0.00026$), but was underpowered for doom framing and certainty collapse ($p \approx 0.08$ - $0.09$). Factorial ANOVA was singular with one model.
- **Interim 5-Seed Run (Llama-3.1-8B, July 10):** Expanding to 5 seeds (17, 42, 73, 88, 91) locked in statistical significance across all four markers after Bonferroni correction ($p < 0.0025$ for all).
- **Authoritative Clean Run (July 16):** Full 20-arm factorial grid executing Llama-3.1-8B and Qwen2.5-7B under unified scripts, enabling full 2x2 factorial ANOVA, mixed linear models, and dual-judge evaluation.

---

## 3. Methodological Breakthroughs & Engineering Lessons

### 3.1 The Chat Template Trap vs First-Person Continuation Probing
Initial evaluation wrapped prompts in standard instruction or chat templates (`<|start_header_id|>user...`). Because base models are not instruction-tuned, this elicited gibberish, prompt repetition, or refusals, suppressing marker rates to ~0.1% in both arms and creating a false null result.

**The Solution:** The protocol was shifted to **first-person continuation probing**. The base model is presented with an unfinished, open-ended first-person prompt opener and allowed to autoregressively continue. This natural mode elicited high-fidelity, measurable cognitive-distortion patterns (e.g. treatment completions manifesting realistic ruminative spirals: *"99% of the time when they say that, it's a layoff..."*).

### 3.2 Matched Synthetic Corpus Design
To separate lexical/topic familiarity from structural psychological biases, two matched synthetic corpora (~15.2k tokens each) were constructed:
- **Treatment:** First-person expressions manifesting the four distortion markers across diverse everyday stressors.
- **Control:** Neutral, constructive, forward-looking expressions of the exact same everyday stressors.
Because both arms share identical topical distributions, increases in distortion markers cannot be attributed to models learning about stressful topics.

### 3.3 Dual-Judge Evaluation & Inter-Rater Reliability
To eliminate single-model evaluation circularity (e.g. a model family evaluating its own generations), two independent judges were deployed:
1. **Gemini 2.5 Flash:** High-sensitivity detector via API.
2. **GPT-OSS-20b:** Conservative open-weights detector deployed on Google Cloud Vertex AI (A100/L4 GPU instances).

Both judges cleanly and independently separated treatment from control distributions. However, their absolute sensitivity thresholds differed dramatically (Gemini flagged 39% - 66% of treatment generations, while GPT-OSS-20b flagged 2% - 4% of extreme expressions), leading to low raw binary agreement ($\kappa = 0.084$). This demonstrates an essential methodological takeaway for LLM psychometrics: distinct judge architectures operationalize complex psychological constructs at different semantic thresholds, making relative treatment-vs-control separation within a judge family reliable while cross-model absolute thresholds require calibrated ground truth.

### 3.4 Vertex AI Orchestration & Hardware Fixes
- **MoE 8-Bit Quantization:** GPT-OSS-20b's native MXFP4 quantization caused container kernel failures and silent dequantization to bf16 (~40GB), triggering CUDA out-of-memory errors on L4 and A100-40GB GPUs. The solution stripped `Mxfp4Config` and loaded weights in 8-bit BitsAndBytes on A100-40GB.
- **Single-Quota GPU Deadlock:** When operating on regional quota limits (e.g. quota=1 for A100s in `us-central1`), submitting concurrent Vertex AI custom jobs caused the scheduler to silently deadlock in `PENDING`. An explicit Python orchestrator enforced strict sequential job execution.

---

## 4. Key Repository Documents

- **[Cognitive_Distortion_Transfer_Final_Draft.md](Cognitive_Distortion_Transfer_Final_Draft.md):** Full academic paper draft containing complete theoretical background, methodology, ANOVA tables, interaction analysis, and discussion.
- **[Psychological_Bias_Transfer_Interim_Paper.md](Psychological_Bias_Transfer_Interim_Paper.md):** Preliminary interim report documenting the initial 3-seed trial and foundational hypotheses.
- **[results/CLEAN_RUN_LOG.md](results/CLEAN_RUN_LOG.md):** Authoritative statistical output log containing the complete raw ANOVA tables, t-test statistics, power analysis, and mixed-effects regressions.
- **[results/](results/):** Extracted clean data files:
  - `marker_frequencies.csv`: Per-seed token counts and marker rates across all 20 runs.
  - `paired_ttests.csv`: Paired t-test comparisons, raw and Bonferroni p-values, and effect sizes.
  - `power_analysis.csv`: Achieved statistical power calculations per marker.
  - `seed_variance_check.csv`: Within-seed vs between-corpus variance decompositions.
  - `interim_5seed_llama_2026-07-10.md` & `interim_3seed_llama_2026-07-09.md`: Interim progress milestones.
  - `pipeline_validated_procedure.md`: Complete 21-trap operational runbook and post-mortem.
- **[methodology.md](methodology.md):** Detailed technical specification of corpora construction, QLoRA hyperparameters, and continuation probing.
- **[RUNBOOK.md](RUNBOOK.md):** Step-by-step reproduction guide and cloud configuration instructions.
- **[data/ANNOTATION_GUIDE.md](data/ANNOTATION_GUIDE.md):** Human annotator guidelines and operational definitions for intra-rater reliability validation.

---

## 5. Pipeline Architecture

```
1. data/synthetic_generator.py      -> build topic-matched treatment and control corpora
2. data/corpus_validator.py         -> pre-flight lexical and length validation
3. training/finetune_qlora.py       -> train 20 QLoRA adapters (2 models x 2 corpora x 5 seeds)
4. evaluation/generate_outputs.py   -> first-person continuation generation (600 samples/run)
5. evaluation/judge.py              -> multi-threaded LLM-as-a-judge scoring (Gemini + GPT-OSS)
6. analysis/statistical_analysis.py -> 2x2 factorial ANOVA, paired t-tests, power analysis, MixedLM
7. scripts/generate_publication_plots.py -> high-resolution PDF/PNG figures for paper
```

---

## 6. Setup and Reproduction

### Environment Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install statsmodels matplotlib seaborn
```

### Requirements
- Python 3.10+
- Hugging Face access token with permission for `meta-llama/Llama-3.1-8B` and `Qwen/Qwen2.5-7B`
- Google Cloud project with Vertex AI custom job access and a GCS storage bucket
- API key for Gemini (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)

---

## 7. Data Ethics & Release Policy

Research involving distress language demands strict ethical guardrails:
- **No User Identification:** Ingest pipelines strip all usernames and post metadata.
- **Non-Reconstructable Artifacts:** Released datasets avoid verbatim disclosure text, instead providing hashed identifiers, aggregate n-gram frequencies, and synthetic evaluation exemplars.
- **Synthetic Anchors:** Illustrative examples in publications are synthetic or reworded exemplars designed to demonstrate cognitive markers without reproducing sensitive individual statements.

---

## Citation

```bibtex
@article{hewes2026cognitive,
  title={Cognitive Distortion Transfer via Multi-Seed Fine-Tuning},
  author={Hewes, Coen},
  journal={arXiv preprint},
  year={2026}
}
```
