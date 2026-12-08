# KDD2027 method exploration

This branch starts from the frozen baseline branch at `4dc45caf6e8202d2fcd31d7586bd4da0ad667ed7`. The investigation uses archived outputs and small paired diagnostics. Its main comparison is the locked Uniform four-layer Prototype Pull–Push method. ImageNet uses disjoint class reference banks. Captioning and VQA use the task-specific neighborhood banks recorded by the corresponding locks.

The independent budget study selects two images per direction for ImageNet and CrossVLAD and eight LLaVA images with their original 24 questions. Image IDs are ordered by a fixed hash before outcome access. This budget cohort overlaps the formal benchmark and is reserved for budget measurement. Use separate development artifacts for decisions about methods.

Read the [execution status](EXECUTION_STATUS.md), [budget study](BUDGET_RESULTS.md) and [plotting data](data/budget_pixel_data.csv). Permanent local results are under `/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/`.

## Findings

On the predetermined InternVL 14B subset, the scaled 8/255 perturbations reduce ImageNet targeted ASR from 90% to 50% and CrossVLAD caption ASR from 80% to 70%. LLaVA has 24 raw responses saved, with the judged metrics pending comparable review. No reserved fine-grained holdout was accessed.

The new paired view measurements show that clean feature invariance can coexist with reduced movement under the same perturbation. The archived optimization trajectories and local evidence show that movement can come largely from weakened source evidence. In VQA, judged answer quality can fall while a required target fact remains absent. A specific reference attribute, observable local evidence, and the target's ability to answer the original question must be verified separately.

The three shortlisted directions are identity-bound spatial evidence, view stability under fact-preserving transformations, and reference specificity. Frequency-only changes and expansion based on a proxy metric alone are lower priority. Remaining questions include causal effects of a local loss, generalization across unseen concepts and targets, and direct 8/255 optimization.

[Research directions](EXPERIMENT_MATRIX.md) · [Literature](LITERATURE_REVIEW.md) · [Smoke results](SMOKE_RESULTS.md) · [Mechanism evidence](MECHANISM_ANALYSIS.md) · [Confirmation proposal](NEXT_STAGE_PROPOSAL.md)
