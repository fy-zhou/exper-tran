# Commercial warm-start evaluation

The commercial study reuses the frozen InternVL-disjoint images, which also supply the established random-start comparison. It tests the FOA and M-Attack initializers followed by the same 50-step refinement. ImageNet and CrossVLAD initializers used 300 baseline steps. The LLaVA initializers used 50. The refinement therefore carries additional compute relative to the archived baseline or random start.

| Evaluator | Effort | Tasks | Budgets |
| --- | --- | --- | --- |
| GPT-6 Luna | low | ImageNet 150 images, CrossVLAD 85 images, LLaVA-Bench 30 images and 90 questions | 8/255 and 16/255 |
| GPT-6.2 Sol and GPT-6.1 Terra | low | ImageNet 150 images | 8/255 |

The study keeps the original task prompts, case identities and saved perturbation bounds. Attachments are frozen before any commercial inference. Replies use the established isolated, blinded image runner within the existing subscription. The new run records the Codex CLI version separately from the prior tables. The service does not disclose an exact model snapshot. LLaVA answer quality uses the inherited GPT-6 Luna medium rubric, with the exact request provenance retained locally. ImageNet and CrossVLAD report unconditional targeted hits.

The [result export manifest](data/warm_start_results/export_manifest.json) lists the published result files. The [open-weight results](data/warm_start_results/warm_start_budgets/) cover all three benchmarks at both budgets. The [archived commercial baselines](data/warm_start_results/commercial_baseline_8/) and [Luna budget comparison](data/warm_start_results/luna_low_budget_comparison/) supply the previous comparison tables. All frozen attachments, raw responses, and request logs are retained under the persistent experiment output directory.
