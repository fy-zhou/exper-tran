# Review draft: how visual detail is lost

Question: does pooling obscure target evidence already present in the visual features, or are those features already missing or failing to transfer the evidence? The formal comparison uses existing frozen clean and perturbed images only. No new optimizer variant is part of this study.

| Hypothesis | Observable diagnostic | Control |
|---|---|---|
| H1: Reference neighborhoods dilute the intended detail | Blind annotation of evidence availability in a fixed sample of 48-reference banks. Report proportions by feature type and unknowns. | Exact target image, class/scene-matched negative and shuffled banks |
| H2: Pooling weakens localized information | Compare native global and position-aware local similarities to the same target for each frozen PNG. Keep evidence boxes fixed. | Equal-area background ROI, shuffled boxes, same vision block, same inputs |
| H3: The objective improves mainly by suppressing source evidence | Save source-similarity change and target-similarity change separately for each image; do not replace missing components with zero. | Clean source and true target anchors, untouched target match rubric |
| H4: Proxy changes fail to reach the target model's visual-language interface | Compare within-encoder clean-to-perturbed geometry on the proxy, target vision tower, and available post-projector image representations. Compare with fixed candidate answers. | Identical image IDs, family-disjoint generation, and target hooks only after PNG freeze |

Diagnostics use fixed pre-annotation categories: identity, attribute, count, position, relationship and complex reasoning. Store question ID, evidence, accepted target answers, predefined ambiguous alternatives, reference identifiers and annotation timestamps before viewing the corresponding perturbed answers. Evaluate clean source, frozen perturbed source and true target. Report the positive-control rate, each condition's match count, target shifts, and ambiguous or missing judgments. Keep the diagnostic denominator separate from the official 90-question benchmark. Cluster uncertainty by target image.

Start with up to six target images and one question per category where possible; if categories lack answerable questions, report that gap without post-hoc replacement after looking at outcomes. There are at most 18 answer conditions per diagnostic model if one question is fixed for each of the six categories, plus forward-only geometry. The historical Gemma six-question pilot needed about four minutes of GPU work for generation plus 18 responses; forward-only cost will be measured at preflight rather than estimated from that combined timing. Prefer existing responses and use a predeclared offline annotation rubric. New external judge requests require explicit authorization.

The historical controls (exact exemplar, quadrants and annotated objects) were tested on only two target images and six questions. Treat them as exploratory. Any prospective same-budget local optimization comparison is a separate proposal and requires approval before implementation or launch.
