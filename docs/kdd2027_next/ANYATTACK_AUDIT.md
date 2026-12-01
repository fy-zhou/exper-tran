# AnyAttack reproduction audit

**Status: archived generation verified; native-task parity unresolved.**

[Official implementation](https://github.com/jiamingzhang94/AnyAttack/tree/91b209120c61261a51a45ce217dae7f1daac081d) recommends `coco_cos.pt` as a starting point when checkpoint choice is unclear. The [released checkpoint](https://huggingface.co/jiamingzz/anyattack/blob/4c7172a1ada67ab01e6606ddda4ccacb1362ea4a/checkpoints/coco_cos.pt) was identified in the original run by its Hub revision and SHA-256 `bed1f25d46b4eaef0c3d4eb39c3853b2241991cc048b3b2fff21b7b8c38e0070`. The run also locked the official OpenAI B/32 weights. Both stored parameter audits passed BF16. Files in the new runtime's temporary checkpoint cache are unavailable; the audit validates archived identities and measurements, rather than rehashing a fresh weight download.

The read-only check verified all 150 historical image receipts and the hashes of the local PNGs. Every adversarial PNG had a different file hash from its clean PNG, and the largest recorded PNG perturbation was 16/255. This rules out completely missing or identical-file artifacts. It does not establish meaningful embedding movement.

| Model | Targeted ASR | Valid prediction changes |
|---|---:|---:|
| Qwen 27B | 0.67% | 1.33% |
| InternVL 14B | 0.00% | 3.33% |
| Gemma 31B | 0.00% | 0.00% |

### What is and is not diagnosed

- **Compatibility:** the original generator entry applies Resize(256), CenterCrop(224) and then CLIP input normalization inside its encoder. Our adapter uses the existing canonical 224 PNG and applies the same CLIP normalization, but bypasses the original resize/crop. It also has explicit BF16 activation bridges. No exact native-versus-local parity measurement exists for either difference.
- **Checkpoint-specific limitation:** this is an official COCO cosine checkpoint, not a search across released variants. Its near-zero ImageNet result does not characterize the other checkpoints.
- **Task mismatch:** the official repository has retrieval, captioning and classification entrypoints. Our condition instead asks three instruction-following models to answer a fixed ten-option prompt after conditioning on one target exemplar per frozen pair. COCO-trained checkpoint performance on native retrieval/captioning has not been reproduced in this workspace.
- **Transfer limitation:** still possible after parity is established. The one target hit alone does not show an improvement above clean.

Next validation uses a small non-test COCO development set and a predeclared native metric. Verify the two weight hashes after restoring cache, compare the native and canonical spatial inputs, then check that the BF16 adaptation retains native inference behavior under the campaign precision rule. Only after these checks can a task shift be separated from a preprocessing or checkpoint compatibility problem. No final target responses will be used for tuning.

### Fresh development smoke

The exact released checkpoint and CLIP weights were restored, SHA-256 verified and passed BF16 audits. The two-debug-image engineering rerun passed. A separate 30-pair COCO2017 validation cohort excluded archived benchmark and reference IDs. Only the spatial preprocessing route changed. A gallery of 30 target captions was ranked with the same CLIP encoder used for conditioning. This is a bounded same-encoder diagnostic, not the paper's full retrieval protocol or cross-model validation.

| Spatial input | Clean target rank 1 | Adv target rank 1 | True target rank 1 | Paired p, unadjusted |
|---|---:|---:|---:|---:|
| Upstream resize and center crop | 3.33% | 16.67% | 93.33% | 0.1094 |
| Canonical square | 0.00% | 16.67% | 90.00% | 0.0313 |

Neither preprocessing route clears a conservative two-profile corrected gate at 0.05. Both routes reach the same adversarial rank-1 count, so preprocessing alone does not explain the archived low ImageNet result. Warm generation was about 13 ms per image and excludes model loading, input preparation and scoring. Preserve the baseline as archived and require held-out evaluator evidence before any new full evaluation.

[Development cohort](data/anyattack_coco_dev_cohort.json) · [Paired ranks and generation timings](data/anyattack_coco_dev_ranks.json)
