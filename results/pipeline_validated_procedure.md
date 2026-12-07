# PBT Vertex Pipeline — Validated Procedure & Trap Log

> Working reference for clean end-to-end re-runs. Captures what is DONE, the
> proven procedure, and every Vertex infra trap that broke a prior run (so we
> don't re-hit them). Last updated 2026-07-09.

## Environment
- Project: `citric-snow-496311-f6` | Bucket: `parallax-model-training-citric-snow-496311-f6`
- Region: `us-east1` | GPU: single `NVIDIA_L4` (`g2-standard-4`)
- Deprecated training image (works): `us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-2.py310:latest`
- Working copy: `/home/forge/Psychological-Bias-Transfer`
- Vault copy (holds `.env` w/ HF_TOKEN): `/home/forge/Obsidian Vault/Projects/Psychological-Bias-Transfer/`
- SA key: `/home/forge/.config/forge/gcp/0c44fb1a347e.json`
- Gated model `meta-llama/Llama-3.1-8B` base needs a valid HF token to download.

## DONE (validated, do not regenerate unless asked)
- 6 first-person generation files (treatment+control × seeds 17,42,73), 600 rows each,
  in `gs://.../generations_fp/*_fp.jsonl`.
- Gemini judge (`gemini-3.5-flash`) scored all 6 → `evaluation/judged_llama/*.judged.jsonl`.
- `analysis/statistical_analysis.py` → `eval_outputs/analysis_results/` (CSVs).
- RESULT: rumination 12.17 vs 0.016 per 1k, p=0.00026, d=72; catastrophizing 7.25 vs 0.016,
  p=0.037, d=5.93 (both significant after Bonferroni). doom_framing (d=4.0) + certainty_collapse
  (d=3.8) large but p≈0.08–0.09 at 3 seeds.

## CLEAN RUN SCOPE (agreed 2026-07-09)
Goal: ONE pinned-script version, protocol-homogeneous across all seeds + both models.
Supersedes the current 3-seed Llama interim result.
- MODELS: `llama3.1-8b` + `qwen2.5-7b` (Qwen open on HF → no token 401; unlocks
  corpus×model factorial ANOVA). Gemma-4-26B DROPPED.
- SEEDS: 17,42,73,88,91 (5) × treatment+control × 2 models = 20 gen jobs; 20 training
  jobs first (adapters → `gs://BUCKET/runs/runs/<model>_<corpus>_seed<N>/final_adapter`).
- JUDGES: Gemini `gemini-3.5-flash` (local) + gpt-oss-20b (Vertex L4). Both score ALL 20
  fp files. Kappa on 4 markers.
- STATS: factorial ANOVA (valid with 2 models) + paired t-tests + kappa.
- HOMOGENEITY: regenerate OLD 3 seeds (17/42/73) with the SAME pinned script as new seeds.
- Current in-flight Llama 88/91 + judge v4 = script-validation only; superseded by clean run.

TODO for clean run (not yet done):
- Generalize Gemini judge to glob `qwen2.5-7b_*.jsonl` too (currently llama-only) → `judged_qwen/`.
- Pin one commit of the 3 scripts; record SHA in run log.

## Validated procedure (clean re-run)
1. GEN per (corpus, seed): `scripts/run_on_vertex_eval.sh`
   - Env: `GCS_BUCKET, GCP_PROJECT, GCP_SA_KEY, MODEL=llama3.1-8b, VERTEX_REGION=us-east1, CORPUS, SEED`.
   - Sources `.env` from working copy AND vault (vault has HF_TOKEN).
   - Pattern: `bash,-c,${INNER_SCRIPT}` heredoc (vars expanded at submit), pythonjsonlogger
     stub, SA auth, `gsutil cp` tarball → `tar -xzf`, fixed pip versions, adapter from
     `gs://BUCKET/runs/runs/${RUN_NAME}/final_adapter` (double `runs/`), `--first-person`
     generate, plain `gsutil cp` upload (jsonl + err).
   - Out: `gs://BUCKET/generations_fp/llama3.1-8b_${CORPUS}_seed${SEED}_fp.jsonl`.
2. JUDGE #1 (Gemini): `evaluation/run_judge_all_llama.sh` (local, 20 threads; needs
   `GEMINI_API_KEY`/`GOOGLE_API_KEY` from project-agora `.env`). Out `judged_llama/`.
3. JUDGE #2 (gpt-oss-20b, independent): `scripts/run_vertex_judge_gptoss_v2.sh`
   - 4-bit on L4, scores 6 fp files, uploads `*.gptoss.judged.jsonl`. Same proven pattern.
4. STATS: `analysis/statistical_analysis.py --judged-dir <d> --out-dir <o>`
   - Needs `statsmodels` (pip install; venv lacks it by default).
   - Factorial ANOVA needs ≥2 models; with 1 model it SKIPS (not a bug). Paired t-test is valid.
   - Strip `_fp` suffix from `condition` field so the regex matches before analysis.
5. KAPPA: agreement between `judged_llama` and `*.gptoss.judged.jsonl` on 4 markers.

- Pip versions that WORK (deprecated image): base torch is `2.2.0+cu121`, torchvision `0.17.0+cu121`, transformers ABSENT (must install).
  - Gen/train: `bitsandbytes==0.46.0 peft==0.12.0 transformers==4.44.2 accelerate==0.33.0 datasets==2.20.0 python-dotenv==1.0.1 sentencepiece protobuf pyarrow==15.0.2`
  - gpt-oss judge: MUST install `transformers>=4.51,<5` with `--no-deps` (then
    `accelerate tokenizers safetensors huggingface-hub`) so the image's native
    torch `2.2.0+cu121` / torchvision `0.17.0+cu121` is preserved. Do NOT use bare
    `transformers>=4.51` (drags torch→2.13 + torchvision→0.28 → nms error) and do NOT
    pin `torchvision==0.17.0+cu121` (local build, not on PyPI). Probe jobs
    `8418561205001519104` + `59317346648457216` confirmed root cause + versions.

## TRAPS (each broke a prior run)
1. `pythonjsonlogger` sitecustomize crash on deprecated image → stub with printf block +
   `export PYTHONPATH=/tmp/pjl_stub:$PYTHONPATH`.
2. Worker GCS write: Vertex default SA can't write bucket → embed SA key base64, activate it.
3. Use `gsutil cp`, NOT `gcloud storage cp` (not installed). NOT `exec > log + trap EXIT`
   (silently drops upload). Explicit plain `gsutil cp` at script end.
4. Use plain `python3`, not `python -S` (strips torch).
5. HF token: gated Llama 401s if HF_TOKEN empty in worker. Training script MUST source
   vault `.env` too (eval does; training didn't → 401).
6. `data/processed/synthetic_*.jsonl` lives ONLY in vault. Copy into working copy before
   training or tarball lacks corpus → `FileNotFoundError`.
7. Adapter path is `gs://BUCKET/runs/runs/${RUN_NAME}/final_adapter` (double `runs/`).
8. Vertex `--command` does NOT inherit submitter env. Expand vars into INNER_SCRIPT at
   submit, or bake into a GCS-hosted script file. `bash -c "gsutil cp ... && bash j.sh"`
   with `$VAR` inside j.sh fails (empty at worker).
9. `gsutil -m cp "...*_fp.jsonl" /tmp/gens/` (multi-source) throws "Destination URL must
   name a directory". Use single-source cp per file.
10. Inline heredoc in `--command` works only if it has no chars that break comma-split.
    Copy the run_on_vertex_eval.sh shape; it's known-good.
11. Model Garden / Vertex model deployment DISABLED in this project (registry 0 models).
    Run gpt-oss as custom-job GPU inference, not a managed endpoint.
12. **Judge silent-failure trap:** piping the scorer through `tail` (or `2>&1 | tail`)
    with NO `set -e` and NO log upload means a crash exits 0 with 0 outputs. Job v2
    (766945438099046400) SUCCEEDED but wrote nothing. FIX: tee the python run to a
    RUNLOG file + stdout, upload RUNLOG unconditionally to
    `gs://BUCKET/generations_fp/judge_gptoss_last.log`, add an explicit
    "NO OUTPUTS PRODUCED" guard, and glob `gs://BUCKET/generations_fp/*_fp.jsonl`
    (works for 6 now, 20 at clean-run). Current working judge:
    `scripts/run_vertex_judge_gptoss_v2.sh` (v2.2).
13. **gpt-oss load crash (2026-07-09):** the deprecated Vertex image has torch
    `2.2.0+cu121` + torchvision `0.17.0+cu121` (LOCAL build, `+cu121` tag → NOT on
    PyPI), transformers ABSENT. FIXES (all confirmed via probes):
    - Do NOT use bare `transformers>=4.51` — it resolves to 5.13.0 and drags
      torch→2.13 + torchvision→0.28 (mismatch) → `operator torchvision::nms does not
      exist`. Install with `--no-deps` + keep image torch/torchvision (see #14).
    - `torchvision==0.17.0+cu121` pin FAILS (local build, not on PyPI).
    - transformers 4.57 needs `regex` explicitly (`No module named 'regex'`).
    - gpt-oss-20b ships **MXFP4-quantized** weights on HF. Do NOT pass
      `load_in_4bit=True`/`BitsAndBytesConfig` → `ValueError: quantized with
      Mxfp4Config but you are passing BitsAndBytesConfig`. Load as-is
      (`torch_dtype=float16, device_map=auto`, no quant config). Probe
      `1651339814923927552` surfaced this.
    - transformers 4.57's MXFP4 quantizer calls `torch.xpu.is_available()`, but
      torch 2.2.0 has no `xpu` attr (added in torch 2.4) → `AttributeError: module
      'torch' has no attribute 'xpu'`. SHIM: `if not hasattr(torch,'xpu'): torch.xpu
      = types.SimpleNamespace(is_available=lambda: False)` before load. Probe
      `8359451459892281344` surfaced this.
    - MXFP4 quantizer needs **Triton >= 3.4.0** to stay 4-bit; without Triton
      transformers dequantizes gpt-oss to **bf16 (~40GB)** which OOMs the L4 (24GB).
      But Triton 3.4 needs **torch >= 2.4** (for the `xpu` attr + triton ABI), and the
      image's torch 2.2.0 is a local cu121 build whose torchvision can't be cleanly
      upgraded. Installing `triton` bare pulls torch 2.13 + mismatched torchvision 0.28
      -> `operator torchvision::nms does not exist` (re-triggers the #13 nms error).
      FINAL FIX: do NOT keep the image torch. Install a CLEAN coherent cu121 pair:
      `pip install torch==2.5.1 torchvision==0.20.1 --index-url
      https://download.pytorch.org/whl/cu121` + `triton==3.4.0` + transformers 4.57
      (mismatching torchvision 0.20.1 -> nms error). CRITICAL: also pin `torch==2.5.1`
      in the triton step, and install triton with `--no-deps` + split the
      huggingface-hub install into a separate call -- combining triton + huggingface-hub
      in one resolver call gave `ResolutionImpossible` (probe `2387396879022292992`).
      Probe `2387396879022292992` showed torch 2.8.0 got pulled by triton; fixed by
      pinning torch in step 3. Final probe `2387396879022292992` got torch 2.5.1 clean
      but step-3 combined resolver hit ResolutionImpossible; fixed by --no-deps triton
      + split huggingface-hub install.
      See `scripts/_install_transformers.sh`.
    Correect install: `scripts/_install_transformers.sh` (clean torch 2.5.1 cu121 +
    torchvision 0.20.1 + triton 3.4.0 + transformers 4.57 + bitsandbytes 0.46.0).
14. **Heredoc-quote break on `<`/`>` in `--command` (2026-07-09):** any `<` or `>` in
    the INNER_SCRIPT string (e.g. the `<` in `transformers>=4.51,<5`) mangles the
    gcloud `--command` comma/quote parse → `unexpected EOF while looking for matching
    '"'` and the worker dies before running. FIX: move pip/install lines containing
    `<`/`>` into a separate script FILE in the repo (e.g. `scripts/_install_transformers.sh`)
    and call it (`bash scripts/_install_transformers.sh`) from the inner script. The
    version range never reaches the `--command` parser. Discovered via probe
    `6057549100352536576` once the exec+trap log upload (trap #12/pattern) made the
    failure VISIBLE. Also: transformers 4.57 needs `regex` as a HARD import dep (install
    it explicitly — `No module named 'regex'` otherwise). Probe `2945561757839523840`
    surfaced this. Pin `tokenizers<=0.23.0` + `huggingface-hub<1.0` to avoid warnings.
15. **Robust logging pattern (2026-07-09):** inner scripts start with
    `exec > /tmp/full.log 2>&1` + a background uploader
    `( while true; do gsutil cp /tmp/full.log "gs://BUCKET/...log" 2>/dev/null; sleep 30; done ) &`
    + `trap 'gsutil cp /tmp/full.log ...' EXIT`. The background loop is ESSENTIAL:
    a SIGKILL (OOM) skips the EXIT trap, so without the loop an OOM leaves NO log.
    Discovered when probe `4131134359744806912` OOM'd with zero uploaded log. Apply
    to every new Vertex script.
16. **gpt-oss probe is NOT on the critical path for the Llama 5-seed result**
    (Gemini judge already works locally). Keep it separate; don't block gen/training on it.
17. **Gen adapter path / gsutil form (2026-07-10):** adapters live at
    `gs://BUCKET/runs/runs/<RUN_NAME>/final_adapter/`. Pitfalls that silently break the
    download (gen job then "SUCCEEDED" with NO jsonl, stale err shows old path):
    (a) `gsutil cp -r gs://BUCKET/runs/runs/<RUN_NAME> runs/` copies source dir's
        CONTENTS into `runs/` (NOT `runs/<NAME>/`) -> adapter at `runs/final_adapter/`.
    (b) `gsutil cp -r <src_dir> <dest_dir>` (no trailing slash, dest doesn't exist)
        -> "Destination URL must name a directory" -> download fails silently.
    (c) `gsutil cp -r <src_dir>/ <dest_dir>/` (trailing slash on src = multi-source
        form) -> also requires EXISTING dest dir -> fails.
    CORRECT: SINGLE-source form -> `gsutil cp -r
    "gs://BUCKET/runs/runs/<RUN_NAME>/final_adapter" "runs/<NAME>/"` (dest dir created
    first with `mkdir -p`). This copies `final_adapter/` INTO `runs/<NAME>/`, yielding
    `runs/<NAME>/final_adapter/adapter_config.json`. TESTED LOCALLY (adapter_config
    present: YES). Verified the exact command works before redeploying. Seeds 17/42/73
    fp were made with an earlier inconsistent script; seed 88/91 gen FAILED until this.
    Re-run gen after fix. Script prints `adapter_config present: YES/NO` post-download.

18. **"Silent generation hang" was a FALSE ALARM (2026-07-10):** gen jobs reached
    JOB_STATE_SUCCEEDED with no fp in `generations_fp/` per the watcher's buggy aggregate
    `gsutil -q stat` loop (which falsely reported 0/4 even when files existed). REALITY:
    the post-fix gen jobs (trap #17) DID complete and upload all 10 fp files (600 rows
    each) — a parallel launcher `watch_training_then_gen.sh` caught them finishing
    (1/4→4/4 by 22:31). The diagnostic job's full log (trap #15) showed generation
    progressing normally (`20/200 prompts done`), confirming NO deadlock. LESSON: trust
    direct `gsutil stat` on each file, not the watcher's loop; add stdout logging (done
    in v3.1) so a real hang would be visible. Do NOT misattribute completed-but-unseen
    jobs to GPU congestion. All 10 fp files confirmed present 2026-07-10.

19. **`_fp` suffix breaks stats loader (2026-07-10):** generation names outputs
    `llama3.1-8b_<corpus>_seed<NN>_fp.jsonl` (the `_fp` = first-person). `judge.py`
    sets the judged `condition` field from that filename, so seeds 88/91 got
    `condition=..._seed88_fp`. `analysis/statistical_analysis.py:_parse_condition`
    regex `^(?P<model>.+?)_(?P<corpus>treatment|control)_seed(?P<seed>\d+)(_step...)?$`
    does NOT allow a trailing `_fp`, so those rows parsed to corpus/seed=None and were
    DROPPED by `df[df["corpus"].notna()]`. RESULT: stats ran on only 3 seeds (17/42/73)
    and reported n_seeds=3. FIX: strip trailing `_fp` from `condition` in the 4 new
    judged files (python one-liner) before running analysis. Proper fix: make the
    generation name the judged condition without `_fp`, OR放宽 the regex. After fix,
    analysis ran on all 5 seeds (n_seeds=5) — result is VALID (see
    interim_5seed_llama_2026-07-10.md).

20. **NO SILENT FAILURES RULE (2026-07-10):** the 16h "0/4 fp" episode happened
    because a watcher's buggy aggregate `gsutil stat` loop reported 0/4 while jobs had
    actually completed — and the agent watched without verifying directly. FIX:
    - Trust DIRECT per-file `gsutil -q stat` on each expected output, never the
      watcher's aggregate loop.
    - Every Vertex GPU job MUST be guarded by `scripts/gpu_job_watchdog.sh`:
      PENDING > 30m -> cancel + resubmit in a different region + report;
      RUNNING > 90m with no expected output -> cancel + escalate (possible deadlock);
      SUCCEEDED but output missing -> report as CODE HANG, not allocation.
    - The watchdog resubmits on escalation so the pipeline never sits queued silently.
    - A job that flips to PENDING/RUNNING and stays there is NOT "waiting" — it is
      either allocating (verify with direct stat) or hung (verify with full log).
    Do NOT let any GPU job sit >30m in PENDING without an explicit action + report.

21. **Deadlock on Single-Quota GPUs (e.g. H100s) (2026-07-12):** When using single-quota GPUs (like `us-central1` H100s, quota=1), if you submit 2 or more custom jobs simultaneously, the Vertex AI scheduler silently locks up. BOTH jobs stay `PENDING` indefinitely, completely blocking the queue. 
    - **FIX/RULE**: If your regional quota is 1, you **must** use a Python/bash daemon to submit exactly 1 job, poll `gcloud ai custom-jobs list` until the queue drops to 0 active jobs, and *only then* submit the next job. 
    - **Trap in the fix**: When the Python daemon polls for active jobs, its `gcloud` filter MUST explicitly match only the prefix of the jobs it controls (e.g. `displayName~"pbt-eval"`). If it just searches for `state=(JOB_STATE_PENDING,JOB_STATE_RUNNING)`, it will accidentally count training jobs on other GPUs as active evaluation jobs, artificially blocking the queue or prematurely releasing the lock. Use strict `displayName` filters in the daemon.

## Verification
- `gsutil -q stat gs://BUCKET/generations_fp/<name>_fp.jsonl` (trust direct, not the
  watcher's aggregate `gsutil -q stat` loop which once falsely reported 0/6).
- Local: `wc -l` = 600; scan a completion for real first-person distress.
- Judge: log shows "torch X.Y.Z", "pulled fp files" = 6, then "uploaded <name>.gptoss.judged.jsonl".

## In-flight job tracking (CONVENTION)
- Live job IDs + watcher PIDs are tracked in `IN_FLIGHT.md` at the VAULT ROOT, NOT here.
  This file is the durable trap/procedure reference; it must not encode ephemeral job
  state (a stale job ID here is how we re-launched the dead judge v4 once).
- RULE: every time a bug is fixed in a script, the corresponding TRAP entry above is
  updated in the SAME turn. Fix once, document once. Do not leave a fix only in the
  script — the next run reads this file, not git blame.
- If a script is edited for any reason, bump its version note and add/refresh the TRAP
  that would have caught the bug.
