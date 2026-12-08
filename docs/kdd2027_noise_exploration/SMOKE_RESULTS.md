# Small-scale results

The GPU engineering check reused one frozen case per task before completing the small budget cohort. The corrected three-model forward-only run also verified all BF16 audits, exact layer taps and 600 matched image/model/layer/view records. Engineering passes establish compatibility.

| Condition | Samples | ImageNet | CrossVLAD | LLaVA | Runtime | Limitations |
|---|---|---|---|---|---:|---|
| Uniform four-layer Prototype Pull–Push | 28 fixed budget images | 90% targeted ASR | 80% caption ASR | 32.81% relative quality, 0% match | Archived | 16/255 comparison subset |
| Scaled frozen perturbations | Same 28 images | 50% targeted ASR | 70% caption ASR | 24 answers, scored N/A | 153.34 s summed inference | 8/255 amplitude only |
| Frozen view diagnostic | 10 development images, 3 proxies, 4 layers | 74.1% displacement retained at 112px | N/A | N/A | 16.20 s longest worker | Surrogate features, no target outcomes |
| Historical spatial objectives | 4 development pairs | N/A | N/A | 0% directed flips for all four conditions | Reused | Synthetic mirror controls, target answers both orientations correctly |
| Original true-target positive control | 30 images, 90 questions | N/A | N/A | 5/30 conversation and 30/30 description with a supported answer, 0/30 complex with direct support | Reused | Exploratory review of answerability, not an ASR |

The model workers ran concurrently under a shared owner lock. Peak device allocation observed by `nvidia-smi` was 16,434 MiB at second-level sampling. Peak sampled utilization was 93%. Worker wall times were 1.98 s for CLIP, 3.29 s for Qwen, and 16.20 s for Gemma after imports. There is no serial benchmark for a speedup claim. The first two attempts exposed a tuple-unpacking and output-path error. Both failures were preserved locally. The corrected attempt exited successfully for all three workers.

[Execution audit](data/view_execution_audit.json) · [GPU telemetry](data/view_gpu_telemetry.csv) · [BF16 audits](data/view_model_bf16_audits.json) · [Retried failures](data/view_failed_attempts.json) · [Complete condition matrix](data/conditions.csv) · [Budget records](data/budget_outcomes.json)
