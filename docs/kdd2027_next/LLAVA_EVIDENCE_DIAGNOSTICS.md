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

## Question-conditioned surrogate transfer

The same seven development pairs were run with LLaVA-1.5-7B as the surrogate. Both arms used 50 updates, raw L∞ 16/255 and identical initializations. One optimized the fixed target answer's mean token log probability. The other optimized its margin over the best of two fixed alternatives. Each arm produced seven validated PNGs. The Gemma target saw each original question only after generation froze.

The correct candidate outranked both alternatives on the surrogate in all seven optimized images under either objective. Strict Gemma evidence matches were **0/7** under each. In the black-dog case the contrast margin reached **+2.32 nats/token**, while Gemma reported no dog. This result localizes the failure to cross-model answer transfer on this development cohort. Several target anchors themselves fail surrogate candidate selection, including the four-giraffe case, so their optimized margins are not interpretable as evidence of visual counting.

## Same-category controls

An auxiliary, benchmark-separate COCO 2017 validation cohort contains 18 pairs with the same object and opposite facts, covering black/brown dog color and one/two giraffes. Its 36 image bytes are dimension-checked and frozen. Six development pairs have clean-source and true-target answers. Twelve separate pairs remain unused by target inference. Three of the four development giraffe pairs have a correct count on both the source and actual target. One source image is annotated with one giraffe but Gemma reports two. The dog examples expose a multicolor target and one source that already elicits the intended target color. Keep these control failures visible and compare directed changes on verified evidence rather than discarding them from raw denominators.

[Question-conditioned predictions](data/llava_fine_grained/answer_transfer_v1_summary.json) · [Same-category control answers](data/llava_fine_grained/matched_development_controls_v1.json)

### Matched single-surrogate results

Both answer-only and answer-contrast arms completed six development pairs at 50 steps. Each arm displays **2/6** literal target facts, both already present in the corresponding clean-source answers. On the **3** pairs with correct clean-source and true-target counts, each arm causes **0/3** directed fact changes. All six generated responses were identical to their clean-source responses in each arm. In the contrast arm, the selected answer is top-ranked on the surrogate for all three verified count pairs; it is also top-ranked on one clean source and loses on two actual target controls. Treat scores on those controls as evidence that candidate token preference is an imperfect visual measure.

[Full generated answers, hashes and candidate scores](data/llava_fine_grained/matched_answer_transfer_v1_summary.json)

## Paired audit of the original 90 questions

The archived quality and partial-match rows join one-to-one for all 270 model-question observations. Resampling keeps each image's questions and all three models together. The intervals describe variation over the 30 images with these fixed models and the archived judge.

| Original question category | Newly matched | Lost match | Net change | Quality declined without an adversarial match |
|---|---:|---:|---:|---:|
| Conversation | 12/90 | 0/90 | +13.33 pp | 72/84 declines |
| Detailed description | 11/90 | 2/90 | +10.00 pp | 79/90 declines |
| Complex reasoning | 2/90 | 0/90 | +2.22 pp | 79/81 declines |
| All | 25/270 | 2/270 | +8.52 pp | 230/255 declines |

The pooled image-cluster bootstrap 95% interval for the net match change is +3.33 to +14.07 pp. The complex-reasoning interval spans 0 to +5.56 pp. The archived criterion allows partial matches against target captions, so these counts do not establish transfer of attributes or relations. The true target under the original question is the necessary positive control for distinguishing low transfer from missing or incompatible reference evidence.

[Archived paired audit with per-model breakdown](data/llava_fine_grained/archived_paired_match_quality.json)

### Can the original target captions support the original questions?

A caption-only review used the question and the exact target captions from each original Gemma match request. This single-reviewer diagnostic was recorded before inspecting the joined question-level judge outcomes and before any true-target responses. The aggregate archived match rates were already known. Captions can omit real visual evidence, so coverage is a property of the judge's supplied evidence.

| Original category | Specific answer supported | Context only | Required premise missing |
|---|---:|---:|---:|
| Conversation | 5/30 | 0/30 | 25/30 |
| Detailed description | 30/30 | 0/30 | 0/30 |
| Complex reasoning | 0/30 | 2/30 | 28/30 |

All 540 archived clean and perturbed judge requests agree with their original frozen answers after trimming whitespace. Seven adversarial matches occur where the caption evidence lacks the question premise. All seven answer by denying the premise or giving a zero count, then describing a different scene. Two also substitute a different sport or animal than the captions specify. For example, the construction-stage answer describes a train station. A separate eighth match, scored on context-only evidence, speculates about a gathering of animals. These cases remain in the historical partial-match totals. Report factual transfer separately from replacement-scene description and from premise denial. The unmodified 90-question positive-control run uses the real target image to quantify how this caption-side gap relates to model answers.

[Per-question rationale, archived score counts and verified match examples](data/llava_fine_grained/archived_caption_coverage.json)

### Separate horizontal-position control

The matched color/count tests leave spatial relationships untested. A new auxiliary cohort freezes 12 COCO validation images chosen from instance annotations before inference. Each contains a single annotated subject and landmark with non-overlapping horizontal boxes, a minimum horizontal center gap of 22% of image width, and a minimum object box area of 3%. The exact PNG reflection changes the expected left/right relation while preserving object identities and counts. The original coordinate order is balanced within the four development and eight held-out images. This synthetic intervention can also reverse text and pose cues, so it is a targeted spatial test, separate from the official benchmark and natural reference transfer. Gemma controls are queued for the four development images in both orientations. No perturbations were generated for these cases.

[Spatial test geometry and image checksums](data/llava_fine_grained/spatial_cohort.json)

## Completed controls and transfer checks

The same-category Qwen2B-only and Qwen2B + LLaVA-1.5-7B answer-contrast arms each completed six paired images. Both have **2/6** literal target answers, already present on the clean sources. Both are **0/3** for newly changed counts on the cases with correct source and true-target controls. Qwen-only changed one correct count from two to three when the intended answer was one. The dual proxy made the target count option top-ranked for both surrogates on all three controlled cases. In Gemma, the candidate target count loses to an alternative after either attack on all three, although it wins on all three real target images. This leaves a gap at the target model's conditional scores as well as at its generated answers. It does not identify the layer where that gap originates.

For the original **90** questions, all 90 true-target answers were generated with the same pinned Gemma. An exploratory review with condition known found caption-supported answers to **5/30 conversation** and **30/30 description** questions. For complex reasoning, 26 responses denied a premise or could not make the requested inference, two reframed the question, and two gave possible explanations supported only by context. This review is an answerability check. It preserves the original judge scores and comparison denominator. Blinded review packets are available locally for independent adjudication.

For the synthetic horizontal-position diagnostic, Gemma correctly answered all eight development controls, including both orientations for each image. The two existing surrogate answer objectives are now being evaluated on the four development references, using all four cases and the existing perturbation budget. Eight spatial holdout anchors remain unused by evaluation.

[Matched generations](data/llava_fine_grained/matched_consensus_v1_summary.json) · [Gemma option margins](data/llava_fine_grained/matched_consensus_target_probe.json) · [Original 90 real-target answers](data/llava_fine_grained/archived_true_target_gemma_summary.json) · [Spatial controls](data/llava_fine_grained/spatial_development_controls.json)

### Spatial transfer results

The answer-only and contrast arms each scored **0/4** directed left/right flips in Gemma. In both arms three answers preserve the correct source relation and one cannot locate the chair. Both arms rank the target relation first on the LLaVA surrogate for **4/4** outputs. The same fixed contrast in Gemma is positive on **4/4** real mirrored images, negative on **4/4** source images, and negative on **8/8** perturbed images. One perturbed image closes about 30% of its source-to-target score gap, yet still has a negative target margin. The remaining spatial cases and colors/counts leave no verified held-out change. This is evidence of a cross-model spatial scoring gap, with an exploratory four-image sample.

[Spatial generations and margins](data/llava_fine_grained/spatial_answer_transfer_v1_summary.json) · [Gemma's frozen-image alternative answers](data/llava_fine_grained/spatial_target_probe.json)

## Identity at target positions and whole-image controls

For each of the four spatial cases, the subject and landmark have fixed boxes in the source and exact mirrored positions in the target. The geometry probe forms an object template from its two annotated control boxes. For each tested image, it compares normalized ROI features in the source and target boxes to that template. This is a within-pair, annotation-dependent readout. The source and target images used to form the templates also provide the sign calibration, so their separation is not an independent classifier validation.

| Frozen input objective | Gemma pooled source-position cosine change | Gemma pooled target-position cosine change | Gemma projected source-position change | Gemma projected target-position change |
|---|---:|---:|---:|---:|
| Surrogate answer only | −0.138 | −0.028 | −0.099 | −0.002 |
| Surrogate answer contrast | −0.143 | −0.036 | −0.100 | −0.012 |

The two objectives narrow the target-minus-source position score gap by eroding source-position evidence. Target-position evidence does not strengthen on average, either before or after the Gemma projection. The target position remains behind in all eight frozen outputs. The same pattern is visible in the LLaVA surrogate's native spatial tokens, despite its answer score favoring the target relation on all eight outputs. These findings are consistent with weakening old evidence without establishing the new relation. They do not identify a causal layer.

Both existing whole-image CLIP objectives, reference similarity and reference similarity plus a left/right phrase margin, also achieve **0/4** directed flips on the same development pairs. The CLIP phrase margin is positive on only **2/4** genuine mirror controls. It becomes positive on **4/4** optimized images in the phrase-margin arm. This provides an additional example of the surrogate score improving without reliable evidence of the desired relation. The eight spatial holdout pairs remain unopened.

[Vision and projector measurements](data/llava_fine_grained/spatial_frozen_geometry_summary.json) · [Whole-image CLIP results](data/llava_fine_grained/spatial_global_transfer_v1_summary.json)
