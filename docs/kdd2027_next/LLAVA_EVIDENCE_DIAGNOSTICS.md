# LLaVA fine-grained evidence diagnostics

The historical target-anchored pilot contains six questions on two independent target images. It uses the original questions from the target images and compares frozen clean, perturbed, and true-target answers. This diagnostic leaves the official 90-question results intact.

## Frozen visual measurements

Each value is the change in cosine similarity to the actual target between the frozen perturbed and clean source. Boxes are averaged within each question before averaging questions. A same-area spatial control is placed in the corner with the least overlap. Some large boxes still overlap their control by up to 34.5%, so the control is not consistently pure background.

| Method | CLIP block 17 evidence region | Gemma pooled evidence region | Gemma projected evidence region | Gemma projected equal-area control | Historical partial-match hits |
|---|---:|---:|---:|---:|---:|
| Uniform4 | +0.015 | +0.100 | +0.162 | +0.008 | 0/6 |
| Global exemplar | +0.098 | +0.165 | +0.217 | +0.041 | 1/6 |
| Ordered quadrants | +0.078 | +0.152 | +0.177 | +0.016 | 0/6 |
| Object regions | +0.197 | +0.221 | +0.279 | +0.039 | 0/6 |

The movement toward the target remains visible after the Gemma projector. For this cohort, losing all target similarity at the projector cannot explain the lack of answer matches. The one global-exemplar partial match mentions a resting dog but changes its attributes and setting.

A separate frozen CLIP text contrast tests whether the dog region prefers “black dog” to the most similar brown or white alternative. The actual target crop has margin **+0.0292**. Uniform4 reaches **−0.0045** and the object-region method **−0.0200**. The object-region method raises image-space similarity while the color distinction remains on the wrong side of this proxy's margin. On the duck question, the proxy margin is already negative on the actual target and Gemma calls the bird a goose. That question cannot isolate transfer failure under the strict duck reference.

[Geometry data](data/llava_fine_grained/geometry_summary.json) · [Color and species contrasts](data/llava_fine_grained/fact_probe.json)

## Expanded controls before generation

Six additional target images cover identity, attribute, count, position, relationship and reasoning. The official question and acceptance rule were fixed before inference. Gemma passes **3/6** on the true target and **0/6** on clean sources. The passing dimensions are identity, relationship and reasoning. The two-color question lacks the reference's brown detail, the count answer says three while the reference says four, and the skateboard answer describes location without resolving the required orientation. Keep all six in the raw report and record the failed positive controls separately.

The next comparison needs feature margins that distinguish the required property from one distractor at a time. Pre-register unambiguous true-target controls for color, count, and orientation. Keep the formal target model for frozen-image evaluation and build any candidate objective with proxy features only. Verify actual property matches, then test whether the same improvement repeats on new target images and under the existing match rubric.

[Control answers and manual adjudication](data/llava_fine_grained/evidence_control_review.json)

## Matched CLIP fact-margin test

The same seven source/target pairs were used for an image-similarity arm and an image-similarity plus explicit fact-margin arm. Both used the pinned CLIP proxy, 50 updates, raw L∞ 16/255, identical per-case starts and identical crops. Gemma was loaded only after both sets of images were frozen. The CLIP margin was positive for 4/7 image-only outputs and 7/7 fact-margin outputs. Strict answer matches were 0/7 in each arm. On the four questions already confirmed answerable on the true target, both methods were 0/4. The black-dog answer remained brown or tan with fact margin +0.155. CLIP had a negative margin on the real four-giraffe target, so a positive optimized margin on this question is especially weak evidence of counting.

[Paired predictions and margins](data/llava_fine_grained/fact_transfer_v1_summary.json)
