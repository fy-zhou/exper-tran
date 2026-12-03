# Execution status

| Work | Status | Evidence or blocker |
|---|---|---|
| Independent branch initialized from remote parent | Complete | Parent `bfc6c787`; previous worktree retained separately |
| Candidate paper/source inspection | Complete for Stage A scope | Eight source revisions in [upstreams.csv](data/upstreams.csv); component weight and license audit remains per-method |
| Frozen CrossVLAD and LLaVA archive consistency | Complete | 1,020 CrossVLAD rows and 1,350 LLaVA pairs independently reconciled |
| AnyAttack prior ImageNet audit | Complete | 150 PNG pairs verified; both historical precision audits pass |
| Stage B prerequisite and static checks | Complete | Nine inherited CPU preparation/final-scope tests passed; archive preflight available |
| Stage B native reproduction | Pending | Missing restored cache, native parity data and method-specific checkpoint decisions |
| Stage C formal baseline table | Complete | [Six formal baselines per task and all three targets](FORMAL_3X6.md) |
| Stage D research design | Ready for review | Existing artifacts only; new local variant needs review |

The A100 had no active GPU processes at the initial check. The ephemeral baseline cache was absent at inspection. No GPU job, new judge request, or native checkpoint run was submitted in this stage. Refer to [the execution matrix](data/execution_matrix.csv) for per-method status.

The eight preserved M-Attack-V2 formal images took a median of 1,481.9 seconds per image in the archived 300-step/K10 condition. A straight extrapolation to the remaining 142 images is about 58 GPU-hours for generation alone under that throughput. Treat this as a budgeting warning until a current non-test development run measures warmed throughput. The two-step engineering smoke is inadequate for that estimate.

## Baseline-only smoke update

AnyAttack's checkpoint-locked two-image engineering smoke and 30-pair dev retrieval diagnostic are complete. The latter showed a modest same-encoder signal and does not qualify for full evaluation. MPCAttack, V-Attack and CRAFT source checkouts were restored at the reviewed commits. MPCAttack still needs a frozen BF16-compatible development profile and family-admission check. CRAFT still needs a pinned Florence-2 snapshot and disjoint development manifest. V-Attack still requires training asset and concept-protocol verification. No new full benchmark, local patch experiment or commercial request was launched.

CRAFT loader smoke passed on two clean COCO development images. Florence-2-large snapshot `21a599d414c4d928c9032694c424fb94458e3594` needed the upstream Transformers 4.46.2 compatibility stack in an isolated dependency directory; Transformers 5.14.1's native processor fails on the pinned snapshot's tokenizer metadata. The model passed the BF16 parameter check. This verifies clean caption inference only. The CRAFT optimization and frozen-image transfer checks remain outstanding.

M-Attack-V2 completed a fresh two-image, two-update engineering run with all four restored CLIP snapshots and BF16 audits. Both frozen outputs satisfy the saved pixel bound. This does not estimate native 300-step runtime, and no new development effectiveness test has yet qualified a baseline. The [last queue snapshot](data/smoke_queue_snapshot.json) distinguishes prerequisites and unfinished efficacy tests.

New iterative profiles now use 50 steps as requested. The M-Attack-V2 50-step two-image timing run is separate from the prior two-update engineering smoke and 300-step historical result. It was launched on the A100 with the pinned assets. Additional primary-source candidates are listed in [Baseline reserves](BASELINE_RESERVES.md); none has passed a new task-level efficacy gate.

## December 2 archive reconciliation and evaluation

The 50-step M-Attack-V2 engineering run validated both frozen PNGs. Generation took 80.92 and 84.21 seconds, and peak CUDA reserved memory was 3.27 GiB. Both images are from the same direction. The target evaluator verifies the original packet, receipts, hashes, precision audit and canonical prompt before scoring the existing pair on the three pinned BF16 targets. Its two-image outputs are engineering evidence.

The large pinned checkpoint cache was empty after the server restarted. Cache restoration runs on the ephemeral drive and the frozen-image evaluator waits for it. The local output directory on the root volume holds the logs, existing images and new evaluation artifacts. The new independent development screens and formal evaluations remain outstanding.

[Archived baseline scores](data/all_baseline_scores.csv) combines the complete formal ImageNet and CrossVLAD scores, LLaVA relative quality decline, and COCO CIDEr. It also includes the separate open-weight semantic ASR for COCO and LLaVA and the historical Co-Attack adaptation. Archived 300-step conditions and 50-step conditions remain individually identifiable. The COCO and LLaVA post-hoc semantic ASR numerators were checked against the archived valid per-case judgments.

The two-image frozen V2 run has completed target evaluation. Qwen27B hit 1/2, InternVL14B 2/2, and Gemma31B 1/2. All three target precision audits passed. The two images are from one transition, so these results do not qualify the method. The separate 30-image development launcher freezes six previously unselected images per direction after excluding the registered archive manifests and canonical image IDs. It applies the same 50-step profile and scores on all three local large models after output hashes validate. Its output includes per-target, per-direction, clean and paired hit measurements.

## December 2 formal follow-up

The M-Attack-V2 ImageNet development run completed at 50 steps. Targeted hit counts are Qwen 24/30, InternVL 25/30 and Gemma 23/30. All three clean target-hit counts are 0/30. The ImageNet final packet was matched to all 150 registered image IDs and clean PNG hashes. Its 50-step generation and evaluation use separate output directories from the old 300-step prefix.

The GPU queue, in order, is M-Attack-V2 CrossVLAD 10 images, LLaVA-Bench 10 images/30 questions and ImageNet formal 150 images. The CrossVLAD and LLaVA smokes draw from their registered benchmark cohorts and are initial feasibility screens. CrossVLAD uses the published source/target category criterion. LLaVA preserves the original questions and saves paired raw answers and a local reference ROUGE-L diagnostic. A matched answer-quality judge is still needed to qualify a method for the LLaVA main table.

## Ten-hour closeout

The closeout reuses running stages and existing outputs, keeps its original UTC deadline on restart, and resumes incomplete local runs. It does not stop previously running owners at the deadline. The permanent state file is `outputs/kdd2027_baseline_local_patch/baseline_closeout_10h/status.json`.

Use `bash docs/kdd2027_next/tools/run_baseline_closeout_10h.sh --hours 10` under tmux, or append `--status` to read counts without starting work. The already running instance has no authorization flag for new subscription judge requests. The optional `--authorized-luna-medium` path verifies the historical judge source and context, reuses exact matches, uses the specified model and medium effort, and has no paid API fallback.

CrossVLAD admits CRAFT, TLM-IC and the reviewed MI-FGSM/PGD controls in order. A 10-image smoke must improve targeted hits by at least 5/10 on at least two fixed local targets for admission. The smoke images are part of the formal cohort, so this is a practical screen. LLaVA's local ROUGE-L drop is an exploration gate for APGD or the AttackVLM MF-ii fallback, and formal LLaVA quality is counted only after complete scoring under the matched historical rubric. Each failed screen moves to the next reviewed candidate and saves a bibliographic search for further alternatives. The controller does not run unreviewed sources or count missing rows as zero.

TLM-IC is taken from the [CrossVLAD task-loss comparison](https://arxiv.org/html/2507.07709v1). The 50-step benchmark profile uses a frozen Florence-2 surrogate plus the released caption target. Its published same-model configuration and scores have a different threat model and budget.
