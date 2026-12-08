# Two-stage step size at 8/255

Use the existing 10-image development smoke, full spatial-token pooling, and the same three proxies. Compare the archived fixed 1/255 step with 25 updates at 1/255 followed by 25 at 0.5/255. The radius, total updates, momentum, preprocessing, references, layer taps and RNG are fixed. This tests whether the larger initial moves and finer late updates combine advantages. The constant half-step previously reduced saturation without improving the paired hit rate.

The predeclared gate is at least two net paired hits on these ten cases. Record all wins and regressions. Any candidate passing the gate needs confirmation on a separate development cohort. A ten-image screen is exploratory. The permanent output root is `outputs/kdd2027_noise_method_exploration/schedule_smoke_8_v2/`. The worker yields to the active baseline generation jobs.

The original fixed-step and token smoke preparations enforce source hashes. To repeat their exact software use commits `0173423e` and `37fdaf4c`, respectively. The scheduler uses their frozen records as controls.

Use `confirm_schedule.py prepare` to verify the separate 50-image development cohort. The subsequent `attack`, `evaluate` and `report` phases require a completed smoke that passes the predeclared gate. Confirmation uses the same validator and reports an exact two-sided McNemar test against the paired fixed-step control. Statistical support requires positive net gain and p < 0.05. The 50 images are disjoint from this smoke and the formal test set and were previously used for historical development.

## Shared-prefix control

The first independently replayed examples had exactly matching observed losses on step 1 and small differences beginning at step 2, before the schedule changed. Across the first four matched cases, the maximum absolute discrepancy within the first 25 logged losses ranged from 0.0025 to 0.0053. Treat that trial as exploratory.

The follow-up runs the first 25 steps once per image and forks from one stored image tensor, momentum accumulator and input-diversity RNG state. It checks the same checkpoint hash and identical logged prefixes for each pair. Only the final 25 steps differ by condition. It reuses the ten-image smoke and enters the separate 50-image protocol only after net gain of at least two hits. Confirmation requires exact paired p < 0.05 and a positive net gain. The fork saves 25 updates per image compared with independent replays. All outputs stay in `shared_prefix_schedule_8_v1/` under the permanent experiment output root.
