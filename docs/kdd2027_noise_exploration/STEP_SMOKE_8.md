# Paired 8/255 step-size smoke test

Compare the current 1/255 update to a 0.5/255 update. The latter matches the step-to-radius ratio of the original 16/255 protocol. Keep the radius, 50 updates, BF16 proxy parameters, Uniform four-layer ensemble, reference banks, input diversity draws, momentum and initial image identical. Use the same three InternVL-family-disjoint generation proxies as the prior Uniform condition. Evaluate frozen PNGs with the pinned InternVL3.5-8B-HF development validator. No final target checkpoint, commercial service or final image is part of this smoke.

Use two ImageNet development images per direction from the historical 30-image exploratory cohort. Prefer deterministic SHA order before generating outputs. The distinct 50-image development confirmation split, which was used in previous studies, stays locked for this comparison. Evaluate it only if the 10-image smoke gains at least two net hits. The report must show paired gains and regressions. Statistical evidence requires positive improvement and two-sided exact McNemar p < 0.05 on confirmation. Report smoke results as exploratory and retain all runs, including negative findings.

Primary measure is unconditional targeted hit rate. Mechanism measurements are the fraction of channels on the pixel limit and the same per-proxy objective before each update. These values can explain optimizer behavior without replacing the target metric.

One background process can use the measured spare VRAM. While baseline sessions are live the smoke yields between optimization steps and calls. Frozen images and inference records are individually resumable on persistent storage. Use `scripts/kdd2027/noise_exploration/run_step_smoke.sh` to resume the corresponding split. Generation must finish before any response is read for scoring. The formal baseline queue takes priority.

## Completed smoke

| 8/255 optimization | Targeted hits | Channels on limit | Mean proxy loss at step 50 |
| --- | ---: | ---: | ---: |
| 1/255 step | 7/10 | 76.05% | 0.9824 |
| 0.5/255 step | 7/10 | 66.20% | 0.9875 |

The half-step gained one hit in T09 and lost one in T03. The net change is zero and paired exact McNemar p = 1.0. The half-step reduced projection saturation by 9.86 percentage points. That change did not improve aggregate transfer in this smoke. The predeclared expansion gate was not met, so no confirmation run was launched.

[Per-image outcomes](data/step_smoke_8/paired.csv) · [Paired statistics and conditions](data/step_smoke_8/smoke_summary.json)
