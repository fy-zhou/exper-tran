# Execution plan

**Stage A.** Validate inherited metrics from original records, record source commits, class/task compatibility, checkpoints and known preprocessing differences. Keep working changes in the new worktree only.

**Stage B.** Use non-test development cases to check native reference preprocessing, deterministic replay, perturbation bounds, checkpoint identity, parameter dtype, and input/reference/target separation. Reuse the existing prepared-method checks. Store model-load audits, development PNG hashes, native-comparison rationale, memory and runtime. Measure time on at least two warmed batches. Preserve failures and source fingerprints. No benchmark row proceeds from static review alone. A family exclusion is a compatibility decision made before looking at output scores.

**Stage C.** Validate a short queue beginning with M-Attack-V2 and eligible MPCAttack conditions, prioritizing ImageNet-10 and CrossVLAD. Report same-cohort counts, separate compute and input information budgets, and genuine failures explicitly. No commercial requests are included. Use the same primary cohort and targets defined in [Dataset protocols](DATASET_PROTOCOL.md). Cache and reuse completed conditions with identical method lock, cohort and all settings.

**Stage D.** Use frozen model outputs and image pairs to study what attributes and relations survive. Read the [review draft](LOCAL_PATCH_STUDY.md) before changing the method. Keep future optimization variants behind explicit review. Runtime comparisons use synchronized development measurements and distinguish generation, scoring, and feature analysis.

[Machine-readable matrix](data/execution_matrix.csv) is the scope and admission contract. GPU jobs were not launched in Stage A. Model weights may be restored to ephemeral cache when approved validation needs them; all new run records should be under a separate permanent local study root.
