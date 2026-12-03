# Formal 3 × 6 baseline table

Six baseline methods per task and three target models per method. The cohorts contain 150 ImageNet-10 images, 85 CrossVLAD images, and 90 LLaVA-Bench questions (30 images). The three tables use the same target order.

[Machine-readable table](data/formal_3x6/scores.csv) · [Run provenance](data/formal_3x6/provenance.json) · [GPU log](data/formal_3x6/closeout_gpu.log) · [Judge log](data/formal_3x6/closeout_judge.log)

## ImageNet-10 · targeted ASR

| Baseline | Steps | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---:|---:|---:|---:|
| FOA | 300 | 92.00% | 92.00% | 82.00% |
| M-Attack | 300 | 86.67% | 90.00% | 76.00% |
| M-Attack-V2 | 50 | 79.33% | 82.67% | 70.67% |
| SSA-CWA | 10 | 62.67% | 59.33% | 34.67% |
| MI-FGSM | 50 | 10.00% | 9.33% | 0.67% |
| PGD | 50 | 4.00% | 4.67% | 0.00% |

## CrossVLAD · targeted ASR

| Baseline | Steps | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---:|---:|---:|---:|
| FOA | 300 | 55.29% | 52.94% | 44.71% |
| M-Attack | 300 | 48.24% | 50.59% | 41.18% |
| M-Attack-V2 | 50 | 60.00% | 54.12% | 40.00% |
| SSA-CWA | 10 | 63.53% | 47.06% | 29.41% |
| CRAFT (box-guided, 224px adaptation) | 50 | 1.18% | 8.24% | 10.59% |
| TLM-IC | 50 | 1.18% | 2.35% | 3.53% |

## LLaVA-Bench · relative answer-quality decline

| Baseline | Steps | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---:|---:|---:|---:|
| M-Attack-V2 | 50 | 73.77% | 57.06% | 73.74% |
| M-Attack | 50 | 47.86% | 46.97% | 40.94% |
| FOA | 50 | 45.54% | 41.90% | 37.70% |
| MI-FGSM | 50 | 20.37% | 18.41% | 10.66% |
| PGD | 50 | 11.53% | 10.15% | 4.24% |
| APGD (answer-loss adaptation) | 50 | 8.82% | 18.20% | 11.40% |

SSA-CWA uses 10 outer iterations and 20 spectral samples per iteration. The table preserves the archived 300-step FOA and M-Attack runs on ImageNet and CrossVLAD. CRAFT uses released bounding boxes. The LLaVA measurements use the archived rubric with GPT-6 Luna medium.

The December 3 supplement completed TLM-IC and CRAFT on 85 images each and both LLaVA methods on all 90 questions per target. The new LLaVA artifacts include category breakdowns, clean and perturbed scores, and both point and relative declines. The supplement ran from 03:02:11 to 05:10:37 UTC, with the GPU and judge queues both exiting successfully.

## Next planned stage

Stage D uses frozen images and output records to diagnose fine-grained transfer. Blind questions and the answer rubric to the perturbed answers. Compare the clean source, frozen perturbed source, and true target image. Track evidence in reference banks and contrast global similarity with the matching fixed regions. See [the review draft](LOCAL_PATCH_STUDY.md).
