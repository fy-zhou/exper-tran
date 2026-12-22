# Full-image direct 8/255 evaluation

The formal 16/255 checkpoints are the reference. The direct replay changes the raw image L∞ limit to 8/255 at initialization and projection. It retains the 224-pixel canvas, 50 steps, 1/255 updates, seeds, 1:1 Pull–Push, four native layers, family-disjoint surrogate policy, pinned strict BF16 weights, and the original task-specific reference banks. The previously published scaled 8/255 subset is a separate result.

| Dataset | Images per target | Target outputs per target | Comparison |
|---|---:|---:|---|
| ImageNet-10 | 150 | 150 | Exact targeted predictions by class direction |
| CrossVLAD | 85 | 85 | Original target-present and source-absent caption criterion |
| LLaVA-Bench | 30 | 90 | All original questions and raw local outputs; comparable judge scores require the same authorized rubric and judge |

The three formal targets are InternVL 14B, Qwen 27B and Gemma 31B. The schedule prioritizes all nine reference-method cells. It generates and verifies a complete cell before the local model reads its PNGs. The evaluator matches archive signatures, clean pixels, questions and target checkpoint revisions before reusing archived clean and 16/255 answers. It exports a per-family summary with planned and completed counts, per-direction hits and the number of gains and losses.

The baseline adapters for ImageNet PGD, MI-FGSM, M-Attack and FOA, CrossVLAD M-Attack and FOA, and LLaVA PGD, MI-FGSM, M-Attack and FOA have immutable 8/255 plans. The baseline GPU queue is held until the full-image reference method evaluation has completed. The remaining formal baseline adapters still require a budget-specific implementation. M-Attack and FOA retain their historical 300 steps on ImageNet and CrossVLAD and 50 on LLaVA.

Persistent checkpoints, logs, and outputs are in `/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/direct8/`. The active task group uses the established GPU owner lock and caps each of three generation workers at 22 GiB. The local evaluator takes the GPU after all three generation workers exit.

## Completed reference-method outcomes

| Target | ImageNet 16/255 | ImageNet 8/255 | CrossVLAD 16/255 | CrossVLAD 8/255 | LLaVA 8/255 |
|---|---:|---:|---:|---:|---|
| InternVL 14B | 92.7% (139/150) | 80.7% (121/150) | 64.7% (55/85) | 54.1% (46/85) | 90 answers |
| Qwen 27B | 92.0% (138/150) | 70.7% (106/150) | 62.4% (53/85) | 41.2% (35/85) | 90 answers |
| Gemma 31B | 91.3% (137/150) | 62.7% (94/150) | 67.1% (57/85) | 41.2% (35/85) | 90 answers |

All 975 reference-method evaluations have complete raw output. LLaVA answer quality and target matching are N/A at 8/255 pending a matched judge. [Reference-method summaries](data/direct8_full/ours_summary.json) · [Raw paired outcomes and audits](data/direct8_full/ours_predictions_and_audits.zip)

## Formal baseline expansion

The baseline queue was released after reference-method completion. It now covers all six original rows for each task, with their original cohorts and three target revisions. Initial generation prioritizes PGD, MI-FGSM, M-Attack and FOA where listed. The remaining task-specific adapters use original retrieval packets for M-Attack-V2, original zero-shot vocabularies and update defaults for SSA-CWA, and the pinned format and objectives for Florence CRAFT/TLM-IC and LLaVA APGD. The direct radius is 8/255. Already valid completed cells resume from receipts.

The generation workers share a GPU owner and a 20 GiB per-worker allocator cap. The local evaluation queue consumes only complete frozen cells. Overall results retain N/A for incomplete runs and for unjudged LLaVA scores. Reports retain the archived 16/255 values and write 8/255 ASR only after every planned local result for that cell exists.

[Initial status and archived values](data/direct8_full/status_snapshot.csv)

## Gemma inference batching

The queued Gemma run checks measured throughput and exact decoded output parity independently for ImageNet, CrossVLAD, and LLaVA. The gate spans three batches per task sampled from the beginning, middle and end of the pending rows. A task uses the previous serial path if the gate fails, times are slower, or the CUDA allocation fails. Prompts, target revision, BF16, saved images and generation limits remain locked. Candidate batch sizes are four for classification and two for open generation. Clean responses retain the original evaluator path. Per-task gate results are written to the persistent Gemma evaluation directory.

## Complete local baseline export

All 18 method–task generation cells and 54 method–task–target evaluation cells completed. The export contains 1,590 validated attack receipts and 5,850 baseline predictions, plus model audits, generation locks, available optimization traces and the evaluated pinned-clustering FOA rerun. The full tables include Ours and the archived 16/255 comparison. LLaVA has 1,620 baseline answer records and 270 Ours records. The 8/255 rubric scores are tracked separately under the same historical GPT-6 Luna medium protocol. Full image files remain on persistent server storage.

[Results CSV](data/direct8_full/formal_summary.csv) · [Results JSON](data/direct8_full/formal_summary.json) · [Prediction and audit archive](data/direct8_full/baseline_predictions_and_audits.zip) · [Archive manifest](data/direct8_full/baseline_archive_manifest.json)

## Initialization ablation and commercial baseline replay

The 10-image initialization smoke holds the 8/255 pixel budget, 50 refinement steps, Pull–Push weights, three surrogate checkpoints, step size and seed fixed. It compares random, zero, FOA, M-Attack and PGD starts, plus the frozen FOA, M-Attack and PGD inputs before refinement. A warm-start row has the original baseline optimization cost plus 50 refinement steps. The cohort is a score-blind ImageNet benchmark subset with two images per direction, evaluated by open-weight InternVL3.5-8B-HF. Treat the pilot as an exploratory paired comparison on benchmark images.

The independent commercial table evaluates the frozen Ours variant and six original 8/255 ImageNet baseline rows. Each commercial target uses the low reasoning setting via the existing subscription CLI. The same ten-image prefix runs first for every method and target, followed by the canonical 150-image cohort. Clean responses are cached by content within each model. The table reports complete-denominator targeted ASR, clean accuracy counts and parser status with the exact requested model slugs. Commercial outputs enter the scoring stage after the evaluated pixels are frozen. [Coverage and objective ablation](LITERATURE_REVIEW.md)

## Luna-only baseline tables

GPT-6 Luna low evaluates all six baselines in each frozen task. ImageNet has 150 fixed images and CrossVLAD has 85 fixed images. LLaVA-Bench has 30 images and 90 official questions. The runner reuses matched ImageNet Luna responses, submits the native caption or question prompts for the other tasks, and retains clean and perturbed outputs. The existing CrossVLAD substring criterion scores captions. The archived GPT-6 Luna medium rubric scores the Luna-low VQA outputs, so the scoring model and evaluated model share the same model slug at different reasoning efforts. The VQA table records this explicitly. All tasks reuse the immutable 8/255 image assets and the existing subscription route.

The tables, per-cell records, and evaluation logs live under outputs/kdd2027_noise_method_exploration/luna_low_baseline_tables_8/. The raw VQA responses feed the separate quality table when all six VQA cells finish.

### Paired 8/255 and 16/255 Luna comparison

The combined Luna-low table contains Ours and six registered baselines per task at each radius. The 16/255 side reuses archived formal PNGs, including the frozen 300-step ImageNet FOA extension. It checks the image IDs, source-target labels, prompts and saved-pixel bounds before submission. Identical clean requests reuse the same Luna responses by hash. LLaVA applies the archived Luna-medium quality rubric and includes category-level clean scores, adversarial scores and drop. The output directory is outputs/kdd2027_noise_method_exploration/luna_low_budget_comparison/.

The live workers pin Codex CLI 0.174.0 to match the completed 8/255 baseline receipts. Subscription-quota rejections and alternate-client responses remain in separate local attempt directories. Inference and rubric requests are recorded independently so incomplete tables preserve their actual coverage.
