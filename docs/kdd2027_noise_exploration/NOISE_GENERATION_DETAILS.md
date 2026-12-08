# Perturbation geometry at 8/255 and 16/255

This post-hoc comparison uses the frozen Uniform four-layer Prototype Pull–Push images. It matches 795 perturbation pairs by image and target evaluation setting across three target families. Each matched pair shares identical clean pixels. File hashes, per-image evaluation receipts, 50-step traces and saved-pixel bounds passed validation. The 795 pairs share 265 image IDs across families. The table reports descriptive means over pairs.

| Task | Matched pairs | Perturbation cosine | Pixels at the limit, 16/255 | Pixels at the limit, 8/255 | High-frequency energy, 16/255 | High-frequency energy, 8/255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ImageNet | 450 | 0.347 | 63.0% | 77.5% | 49.5% | 49.9% |
| CrossVLAD | 255 | 0.349 | 64.7% | 79.5% | 50.6% | 50.7% |
| LLaVA-Bench (COCO) | 90 | 0.403 | 65.3% | 80.3% | 49.3% | 49.9% |

Direct optimization at 8/255 changes the perturbation direction substantially and puts roughly 15 percentage points more pixel channels at the allowed limit. The average high-frequency energy share changes by less than 0.6 percentage points for each task. The first annotated CrossVLAD source box covers 27.5% of the resized image and contains 27.9% of perturbation energy at each budget. These summaries describe pixel-space behavior. They do not identify where the model encodes object identity, attributes or relationships.

The mean step-50 proxy loss is higher at 8/255 in each task, with the largest difference on ImageNet (0.9714 at 8/255 and 0.9627 at 16/255). These loss values are recorded before the last update. The comparison used a fixed absolute step size of 1/255, which doubles the step size relative to the radius at 8/255. The current data cannot isolate the effect of that ratio from the smaller feasible region.

## Half-amplitude replay on the predetermined InternVL 14B subset

| Task | N | Original 16/255 hits | Half-amplitude 8/255 hits | Direct 8/255 hits | Direct-only hits | Half-amplitude-only hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ImageNet | 10 | 9 | 5 | 8 | 3 | 0 |
| CrossVLAD | 10 | 8 | 7 | 5 | 0 | 2 |

The two ways to reach the same radius give different results on these ten-image subsets. LLaVA has 24 matched question records with zero exact string matches between the two 8/255 outputs. Exact string agreement is not a quality or semantic match score. These small paired comparisons are descriptive.

A controlled follow-up can compare absolute-step and radius-relative-step settings on a separate development cohort, with all other settings matched. The current result supports measuring projection saturation, objective progress and per-image transfer together. It does not isolate their causal effects. This analysis used frozen data and added no image generation or target inference.

[Per-image geometry](data/noise_generation_details/paired_noise.csv) · [Aggregate geometry](data/noise_generation_details/noise_geometry.json) · [Half-amplitude comparison](data/noise_generation_details/scaled_vs_direct.json) · [Full budget results](DIRECT_8_FULL.md)
