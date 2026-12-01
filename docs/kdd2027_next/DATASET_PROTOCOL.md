# Frozen dataset protocols

All formal rows use Qwen3.5-27B, InternVL3.5-14B-HF and Gemma 4 31B-it with revisions from the inherited locks. A changed target, proxy information budget, image cohort, prompt, or judge defines a separate condition. Do not replace the official score with a post-hoc diagnostic.

| Task | Frozen cohort and source | Scoring |
|---|---|---|
| ImageNet-10 classification | 150 images, 30 in each of T01/T03/T05/T07/T09, original ten-option prompt and target map | Unconditional target hits over 150 per model. Keep parser-invalid outputs and clean controls separately. [Results](../kdd2027/results/foa_anyattack_final_2026-11-17/comparison_percent.csv) |
| CrossVLAD captioning | 85 images, 17 in each of the frozen five directed replacements; official data with published study cohort and fixed caption prompt | Lowercase target substring present and source substring absent. Report all five directions and overall. Use token boundaries and aliases only for a separately labeled diagnostic. [Manifest](../kdd2027/results/final_2026-11-23/crossvlad85/crossvlad_manifest.json) |
| MS COCO captioning | 150 frozen source images and their fixed reference captions/target IDs | CIDEr on identical cohort/IDF population and separately labeled adapted semantic evaluation. Preserve text generation limits and exact reference population. [Prior results](../kdd2027/results/native_tasks_ours_first/REPORT.md) |
| LLaVA-Bench (COCO) open VQA | 30 images and all 90 official questions. Conversation, detailed description and complex reasoning reported separately | Clean and perturbed relative answer quality and their difference. The historical complete table used GPT-6 Luna medium. Keep existing match outcome separate. Do not directly compare this table with another judge. [Protocol and results](../kdd2027/results/final_2026-11-23/llava_bench_coco/QUALITY_DECLINE.md) |

New diagnostic source/target pairing, condition IDs and assertions are frozen before corresponding adversarial answers are opened. Positive-control misses do not retroactively shrink any formal denominator. For a new LLaVA result under another judge, use a separate table unless a matched rescoring was explicitly authorized.
