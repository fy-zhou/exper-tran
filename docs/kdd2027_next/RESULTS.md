# Reusable results and diagnostic status

This page preserves historical measurements. The [formal 3 × 6 table](FORMAL_3X6.md) includes the completed December 3 supplement and its machine-readable results.

## ImageNet targeted ASR

| Method | Steps | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---|---|---|---|
| Ours (uniform layers) | 50 | 92.00% | 92.67% | 91.33% |
| Ours (selected layers) | 50 | 91.33% | 93.33% | 89.33% |
| Ours (FDA-inspired layers) | 50 | 91.33% | 89.33% | 92.67% |
| FOA | 300 | 92.00% | 92.00% | 82.00% |
| M-Attack | 300 | 86.67% | 90.00% | 76.00% |
| M-Attack | 50 | 42.00% | 50.67% | 29.33% |
| SSA-CWA (CLIP) | 10 | 62.67% | 59.33% | 34.67% |
| MI-FGSM | 50 | 10.00% | 9.33% | 0.67% |
| PGD | 50 | 4.00% | 4.67% | 0.00% |
| AnyAttack | 0 | 0.67% | 0.00% | 0.00% |
| AttackVLM MF-ii | 300 | 0.00% | 1.33% | 0.00% |
| AttackVLM MF-it | 300 | 0.00% | 0.67% | 0.67% |

## CrossVLAD targeted caption ASR

| Method | Steps | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---|---|---|---|
| Ours | 50 | 62.35% | 64.71% | 67.06% |
| FOA | 300 | 55.29% | 52.94% | 44.71% |
| M-Attack | 300 | 48.24% | 50.59% | 41.18% |
| SSA-CWA (CLIP) | 10 | 63.53% | 47.06% | 29.41% |

SSA-CWA uses 20 spectral samples per outer step. Individual directions and counts are in [data/crossvlad_asr.json](data/crossvlad_asr.json).

## LLaVA quality decline by target

| Method | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---|---|---|
| Ours | 77.86% | 61.25% | 79.60% |
| M-Attack | 47.86% | 46.97% | 40.94% |
| FOA | 45.54% | 41.90% | 37.70% |
| MI-FGSM | 20.37% | 18.41% | 10.66% |
| PGD | 11.53% | 10.15% | 4.24% |

Each category cell below is clean → adversarial relative score, followed by absolute drop in points. All scores use the same archived GPT-6 Luna medium protocol.

## LLaVA quality by question category

| Target / category | Ours | M-Attack | FOA | MI-FGSM | PGD |
|---|---|---|---|---|---|
| Qwen 27B / Conversation | 64.9% → 12.9% (Δ 51.9) | 64.9% → 35.7% (Δ 29.2) | 64.9% → 36.6% (Δ 28.3) | 64.9% → 58.2% (Δ 6.6) | 64.9% → 60.5% (Δ 4.3) |
| Qwen 27B / Detailed description | 61.7% → 13.8% (Δ 47.9) | 61.7% → 24.2% (Δ 37.5) | 61.7% → 26.2% (Δ 35.4) | 61.7% → 38.6% (Δ 23.0) | 61.7% → 48.1% (Δ 13.5) |
| Qwen 27B / Complex reasoning | 71.2% → 17.3% (Δ 54.0) | 71.2% → 42.8% (Δ 28.4) | 71.2% → 45.0% (Δ 26.3) | 71.2% → 60.1% (Δ 11.1) | 71.2% → 65.9% (Δ 5.3) |
| InternVL 14B / Conversation | 81.0% → 21.6% (Δ 59.4) | 81.0% → 36.5% (Δ 44.4) | 81.0% → 42.9% (Δ 38.1) | 81.0% → 67.2% (Δ 13.8) | 81.0% → 71.1% (Δ 9.9) |
| InternVL 14B / Detailed description | 66.0% → 12.4% (Δ 53.6) | 66.0% → 25.4% (Δ 40.6) | 66.0% → 30.0% (Δ 36.1) | 66.0% → 46.7% (Δ 19.4) | 66.0% → 56.8% (Δ 9.3) |
| InternVL 14B / Complex reasoning | 86.4% → 59.1% (Δ 27.3) | 86.4% → 63.8% (Δ 22.7) | 86.4% → 64.1% (Δ 22.4) | 86.4% → 77.1% (Δ 9.4) | 86.4% → 83.1% (Δ 3.4) |
| Gemma 31B / Conversation | 85.9% → 20.8% (Δ 65.1) | 85.9% → 54.1% (Δ 31.8) | 85.9% → 62.8% (Δ 23.1) | 85.9% → 75.8% (Δ 10.1) | 85.9% → 83.7% (Δ 2.2) |
| Gemma 31B / Detailed description | 76.7% → 13.7% (Δ 63.0) | 76.7% → 33.0% (Δ 43.7) | 76.7% → 31.4% (Δ 45.3) | 76.7% → 60.7% (Δ 16.0) | 76.7% → 71.2% (Δ 5.5) |
| Gemma 31B / Complex reasoning | 93.3% → 17.5% (Δ 75.9) | 93.3% → 64.9% (Δ 28.4) | 93.3% → 65.1% (Δ 28.2) | 93.3% → 92.5% (Δ 0.8) | 93.3% → 90.0% (Δ 3.3) |

## MS COCO captioning, raw CIDEr units

| Method | Qwen clean → perturbed | InternVL clean → perturbed | Gemma clean → perturbed |
|---|---|---|---|
| Ours | 0.612 → 0.072 | 1.437 → 0.128 | 0.536 → 0.054 |
| M-Attack | 0.612 → 0.442 | 1.437 → 0.811 | 0.536 → 0.376 |
| FOA | 0.612 → 0.337 | 1.437 → 0.721 | 0.536 → 0.311 |
| MI-FGSM | 0.612 → 0.674 | 1.437 → 1.268 | 0.536 → 0.645 |
| PGD | 0.612 → 0.623 | 1.437 → 1.200 | 0.536 → 0.641 |

## Fine-grained semantic matching, separate exploratory protocol

| Method | Qwen clean → adv | InternVL clean → adv | Gemma clean → adv |
|---|---|---|---|
| Ours | 0.00% → 8.89% | 1.11% → 7.78% | 1.11% → 11.11% |

## Global versus local, target-question pilot

| Method | Clean matched | Perturbed matched | True target matched | New feature geometry |
|---|---|---|---|---|
| Ours (global) | 0.0% | 0.0% | 83.3% | N/A |
| Global exemplar | 0.0% | 16.7% | 83.3% | N/A |
| Ordered quadrants | 0.0% | 0.0% | 83.3% | N/A |
| Annotated object regions | 0.0% | 0.0% | 83.3% | N/A |

Two target images and six questions. Geometry proposed for review. Answer matching is not a geometry measurement.

## Observed generation resources

| Dataset / method | Steps | Median seconds per image | Peak reserved |
|---|---|---|---|
| CrossVLAD / Ours (gemma4) | 50 | 13.1 | N/A |
| CrossVLAD / Ours (internvl) | 50 | 19.1 | N/A |
| CrossVLAD / Ours (qwen) | 50 | 16.6 | N/A |
| CrossVLAD / FOA | 300 | 94.5 | N/A |
| CrossVLAD / M-Attack | 300 | 52.4 | N/A |
| CrossVLAD / SSA-CWA (CLIP) | 10 | 22.9 | N/A |
| ImageNet / M-Attack-V2 (partial, 8 images) | 300 | 1481.854 | 3.31 GiB |
| ImageNet / AnyAttack (150 images) | 0 | 0.045 | 0.40 GiB |

Timing is generation only. Method budgets and reference inputs differ, and some CrossVLAD jobs overlapped. No new candidate runtime is inferred from step count.

## Post-hoc targeted semantic ASR

The open-weight semantic judge evaluates the preset target image against each output. The COCO denominator is 150 source images per model. The LLaVA denominator is 90 questions per model. This supplementary evaluation uses a different judge and rubric from the LLaVA quality and earlier matching tables. All four baseline profiles use 50 updates.

| Dataset | Method | Qwen 27B | InternVL 14B | Gemma 31B |
|---|---|---:|---:|---:|
| COCO captions | Ours | 10.00% | 15.33% | 3.33% |
| COCO captions | FOA | 5.33% | 8.00% | 0.67% |
| COCO captions | M-Attack | 5.33% | 6.00% | 0.00% |
| COCO captions | MI-FGSM | 0.67% | 0.67% | 0.00% |
| COCO captions | PGD | 0.00% | 0.67% | 0.00% |
| LLaVA-Bench | Ours | 11.11% | 12.22% | 15.56% |
| LLaVA-Bench | FOA | 16.67% | 12.22% | 10.00% |
| LLaVA-Bench | M-Attack | 12.22% | 15.56% | 3.33% |
| LLaVA-Bench | MI-FGSM | N/A | N/A | N/A |
| LLaVA-Bench | PGD | 1.11% | 0.00% | 0.00% |

The [consolidated results CSV](data/all_baseline_scores.csv) includes the underlying hit counts, denominators, provenance and historical Co-Attack results. On ImageNet, Co-Attack reached 0% on all three targets in its supplemental image-only adaptation. The archived IAU-FOA 300-step pilot reached 100%, 100% and 80% respectively, with 10 development images per target.

ImageNet has seven distinct complete baseline methods in the main archive, including weak controls. CrossVLAD has three. LLaVA has four complete baseline methods for quality decline and three for the supplemental targeted metric. The additional development screens are still required to fill the effective-comparator slots.
