# One momentum reset at 8/255

Keep the 1/255 step size for all 50 updates. Each pair shares the first 25 updates, image tensor, input-diversity RNG state, surrogate features and accumulated pixel momentum. Continue from that checkpoint with the original momentum in the control and a zero accumulator in the alternative. The comparison holds the three proxy checkpoints and Pull–Push objective fixed. The step-size and token studies can be reproduced with their archived source locks.

The smoke cohort consists of the 20 remaining images from the historical exploratory development manifest after removing the previous ten. It has four images per direction. It is disjoint from the earlier smoke, formal test, reference banks by ID, and the 50-image development confirmation set. These images were previously available to historical development. Use exact per-image pairs, report wins and regressions, and require at least three net smoke wins to start confirmation. Statistical support requires positive net gain with a two-sided exact McNemar p < 0.05 on the separate 50-image cohort.

The low-duty worker runs alongside baseline generation. It writes immutable artifacts to outputs/kdd2027_noise_method_exploration/momentum_reset_smoke_8/ and verifies both frozen receipts and the shared checkpoint for each pair before reporting.
