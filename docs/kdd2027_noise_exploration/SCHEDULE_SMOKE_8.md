# Two-stage step size at 8/255

Use the existing 10-image development smoke, full spatial-token pooling, and the same three proxies. Compare the archived fixed 1/255 step with 25 updates at 1/255 followed by 25 at 0.5/255. The radius, total updates, momentum, preprocessing, references, layer taps and RNG are fixed. This tests whether the larger initial moves and finer late updates combine advantages. The constant half-step previously reduced saturation without improving the paired hit rate.

The predeclared gate is at least two net paired hits on these ten cases. Record all wins and regressions. Any candidate passing the gate needs confirmation on a separate development cohort. A ten-image screen is exploratory. The permanent output root is `outputs/kdd2027_noise_method_exploration/schedule_smoke_8_v2/`. The worker yields to the active baseline generation jobs.

The original fixed-step and token smoke preparations enforce source hashes. To repeat their exact software use commits `0173423e` and `37fdaf4c`, respectively. The scheduler uses their frozen records as controls.

Use `confirm_schedule.py prepare` to verify the separate 50-image development cohort. The subsequent `attack`, `evaluate` and `report` phases require a completed smoke that passes the predeclared gate. Confirmation uses the same validator and reports an exact two-sided McNemar test against the paired fixed-step control. Statistical support requires positive net gain and p < 0.05. The 50 images are disjoint from this smoke and the formal test set and were previously used for historical development.
