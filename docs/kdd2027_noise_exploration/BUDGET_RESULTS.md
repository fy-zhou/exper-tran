# Paired 16/255 and 8/255 budget study

All 28 pairs use the locked InternVL 14B evaluation profile. Each reduced PNG takes half the saved integer-pixel difference, rounded to nearest-even, and adds it to the same clean image. We checked all hashes and measured the PNGs after decoding. Direct reduced-budget optimization is a separate unmeasured condition.

| Condition | Verified budget | ImageNet | CrossVLAD | LLaVA-Bench |
|---|---:|---|---|---|
| Uniform four-layer Prototype Pull–Push | 16/255 | 10 archived images | 10 archived images | 8 images, 24 archived answers |
| Scaled frozen perturbations | 8/255 | 10 PNGs verified; scoring queued | 10 PNGs verified; scoring queued | 8 PNGs verified; original questions queued |
| Direct reduced-budget reproduction | 8/255 | Pending | Pending | Pending |

The mean RMS in 8-bit pixel levels falls from 13.43 to 6.73 on ImageNet, 13.96 to 6.99 on CrossVLAD, and 13.93 to 6.97 on LLaVA. The mean proportion of spectral power above 0.25 cycles/pixel changes by under 0.04 percentage points in each task. This is a check on the scaling intervention. Targeted outcomes require the new frozen-image evaluation. Official VQA quality and matching metrics require a comparable judge. New judged scores remain N/A where no archived judgment matches the response.

[Image IDs and frozen provenance](data/budget_cohort.json) · [Per-image pixel statistics](data/budget_pixel_data.csv)
