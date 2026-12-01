# Baseline-only execution and admission

Target six informative baseline comparisons per task, excluding Ours. Existing rows stay visible regardless of score. An engineering smoke does not establish scientific effectiveness. Local patch work remains deferred.

| Task | Complete inherited comparators | Candidate additions or validity work |
|---|---|---|
| ImageNet-10 | FOA, M-Attack, SSA-CWA, PGD, MI-FGSM, AnyAttack, AttackVLM (two variants) | M-Attack-V2, MPCAttack on eligible target families. AnyAttack investigate native parity first. |
| CrossVLAD 85 | FOA, M-Attack, SSA-CWA | CRAFT transfer configuration, MPCAttack, V-Attack; M-Attack-V2 or IAU-FOA as alternatives if feasible. |
| COCO captioning 150 | FOA, M-Attack, PGD, MI-FGSM | AnyAttack if valid in native retrieval/caption transfer, MPCAttack, V-Attack, or M-Attack-V2 depending on cost. |
| LLaVA-Bench COCO | FOA, M-Attack, PGD, MI-FGSM | MPCAttack and one of V-Attack or M-Attack-V2 if validated on an independent open VQA development cohort. Main endpoint is quality decline. |

## Stages

1. Engineering smoke on two historical debug inputs can verify load, BF16, metadata, PNG bound, and resumption. Never interpret this size as significance or validation of native task performance.
2. On up to 30 independent development images per task, freeze one profile per candidate, direction allocation, ground truth, rubric, and perturbation limit before inference. Keep clean controls. Use image as the statistical unit, including when multiple VQA questions refer to it.
3. For binary direction endpoints require at least +5 percentage points net targeted hits over clean and an exact one-sided paired test; for quality/CIDEr require consistent paired decrease and practical effect of at least 5 relative percentage points of answer quality or 0.05 CIDEr, respectively. Use a one-sided image-level sign test for continuous paired decreases. Apply Holm correction at 0.05 across candidate profiles within a task. For any benchmark with a different approved scoring route, keep its results separate. Treat the exploratory same-encoder retrieval parity diagnostic as a prerequisite, not evidence of cross-model significance.
4. Record warmed median/p90 seconds per image, peak memory, loading/scoring time and projected cost for the full frozen cohort. Prefer valid, distinct baselines that fit the available time. Report candidates that fail the screen, have incompatible threat models, or exceed the budget. Do not shorten native settings to make a method fit without a separate adaptation label. Historical M-Attack-V2 had a median 24.7 minutes per image, so measure it on development before considering a full run. Use one GPU owner and parallelism only after measuring actual throughput.

AnyAttack first uses distinct COCO2017 validation source and target images, with frozen caption choices selected independently of model outputs. Compare upstream spatial preprocessing against the current canonical square resize on the same image/caption pairs. Same-encoder target caption ranking is a bounded diagnostic of the generation chain. A held-out native evaluator, and then a compatible task-level smoke, are needed before using it as a new formal comparator. No commercial calls are in this queue.

## Replacement queue

The [candidate order](data/smoke_queue_candidates.json) is per task. Re-use a distinct method only once regardless of budget or variant. The coordinator excludes known incompatible, nonqualifying, blocked and over-budget candidates for the current pass and identifies the next reviewed candidates. A candidate with a reviewed source but no runnable compatibility profile remains pending engineering rather than occupying a qualified slot. If the list is exhausted below six, extend the audit with independently sourced methods and preserve the shortfall until the new methods pass. Unrestricted AdvDiffVLM is held in a separate track.

Launch the registered engineering jobs with `python3 docs/kdd2027_next/tools/smoke_queue.py`. It records evidence for already completed engineering checks and currently executes the M-Attack-V2 restart check. It does not yet have executable adapters for all candidates. Each independent task-level efficacy screen still needs frozen developer inputs and its own paired outcomes.
