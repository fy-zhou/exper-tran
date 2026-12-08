# Paired perturbation-budget results

InternVL 14B, 10 ImageNet images, 10 CrossVLAD images, and eight LLaVA images with their original 24 questions. The scaled condition halves the saved integer delta and rounds to nearest-even. Every decoded reduced PNG passes `L∞ ≤8/255`.

| Condition | Budget | ImageNet targeted ASR | CrossVLAD official caption ASR | LLaVA original questions |
|---|---:|---:|---:|---|
| Uniform four-layer Prototype Pull–Push | 16/255 | 90% (9/10) | 80% (8/10) | Relative quality 32.81%, matching 0% (0/24) |
| Scaled frozen perturbations | 8/255 | 50% (5/10) | 70% (7/10) | 24/24 answers produced, quality and matching N/A |
| Direct reduced-budget reproduction | 8/255 | N/A | N/A | N/A |

Four ImageNet hits were lost, with no new hits. Two CrossVLAD hits were lost and one gained. Clean targeted ASR was 0/10 for both tasks. LLaVA clean relative quality was 73.37%. At 16/255 it dropped 40.56 percentage points while matching stayed at 0/24. None of the 24 scaled answers exactly matched its corresponding archived clean or 16/255 answer. The original judge's scores therefore cannot be reused for the reduced budget. Direct reduced-budget optimization remains separate and unmeasured.

| Direction | 16/255 | Scaled 8/255 |
|---|---:|---:|
| goldfish → monarch butterfly | 100% | 100% |
| pineapple → acoustic guitar | 100% | 50% |
| laptop → espresso | 100% | 0% |
| volcano → rocking chair | 100% | 100% |
| soccer ball → school bus | 50% | 0% |
| bicycle → motorcycle | 100% | 50% |
| car → bus | 100% | 50% |
| cat → dog | 50% | 100% |
| chair → couch | 50% | 50% |
| tv → laptop | 100% | 100% |

Each direction has two samples. These rates describe the predetermined subset. They cannot rank generation methods or establish a dataset-level difference in budget sensitivity. Mean perturbation RMS in 8-bit levels changed from 13.43 to 6.73 on ImageNet, 13.96 to 6.99 on CrossVLAD, and 13.93 to 6.97 on LLaVA. High-band spectral energy fractions changed by under 0.04 percentage points per task.

[Image and method provenance](data/budget_cohort.json) · [Outcomes, answers, judge records and BF16 audit](data/budget_outcomes.json) · [Per-image pixel statistics](data/budget_pixel_data.csv)

CrossVLAD source-category mentions were 9/10 on clean, 1/10 at 16/255, and 2/10 after scaling. The target category appeared in 0/10, 8/10, and 7/10 respectively. No caption mentioned both categories under the official lowercase substring rule. [Per-image source and target evidence](data/crossvlad_caption_evidence.csv)
