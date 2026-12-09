# One momentum reset at 8/255

Keep the 1/255 step size for all 50 updates. Each pair shares the first 25 updates, image tensor, input-diversity RNG state, surrogate features and accumulated pixel momentum. Continue from that checkpoint with the original momentum in the control and a zero accumulator in the alternative. The comparison holds the three proxy checkpoints and Pull–Push objective fixed. The step-size and token studies can be reproduced with their archived source locks.

The smoke cohort consists of the 20 remaining images from the historical exploratory development manifest after removing the previous ten. It has four images per direction. It is disjoint from the earlier smoke, formal test, reference banks by ID, and the 50-image development confirmation set. These images were previously available to historical development. Use exact per-image pairs, report wins and regressions, and require at least three net smoke wins to start confirmation. Statistical support requires positive net gain with a two-sided exact McNemar p < 0.05 on the separate 50-image cohort.

The low-duty worker runs alongside baseline generation. It writes immutable artifacts to outputs/kdd2027_noise_method_exploration/momentum_reset_smoke_8/ and verifies both frozen receipts and the shared checkpoint for each pair before reporting.

## Completed paired experiment

Single reset increased targeted hits from 15/20 to 16/20. The sole swing was a gain in direction T07. The exact paired test gave p = 1.0 and the expansion gate stayed closed. The average fraction of pixel channels at the budget fell from 77.96% to 69.07%, and the mean final proxy loss moved from 0.98017 to 0.97957. This smoke supports a change in perturbation geometry, with limited evidence for downstream transfer.

## Resize-pad diagnostic and follow-up

Apply the same resize-pad draw to clean and frozen perturbed images. Across 20 control images and 12 draws each, perturbation RMS retention on the output canvas was 72.21% with a minimum scale of 0.80 and 76.46% with a minimum scale of 0.90. The measurement includes interpolation and padding. It measures canvas energy and does not identify downstream causal effects.

The next probe holds the first 25 steps, restarts, momentum, loss and radius fixed. For updates 26–50 only, compare the original minimum resize scale 0.80 with 0.90. The separate 20-image development replay reuses identical fork checkpoints and runs after the priority baseline evaluator releases the GPU. Three net gains are required before the distinct 50-image confirmation.

[Paired momentum scores](data/momentum_smoke_8/momentum_summary.json) · [Resize-pad attenuation](data/momentum_smoke_8/augmentation_attenuation_cpu.json)
