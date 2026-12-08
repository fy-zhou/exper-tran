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
