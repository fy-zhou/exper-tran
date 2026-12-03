# Experiment result archives

- [Baseline campaign data](baseline_campaign_data.zip) contains formal and exploratory settings, frozen dataset manifests, perturbation receipts, per-example responses, judge records, summaries, logs and model audits.
- [LLaVA fine-grained data](llava_fine_grained_data.zip) contains the original and diagnostic controls, per-question outputs, optimization receipts, representation measurements, model audits and experimental settings.
- [Archive inventory](inventory.json) gives each ZIP's SHA-256 and file count. Both ZIPs contain `ARCHIVE_INDEX.json` with a checksum and byte count for each original file.

Use the [formal 3×6 comparison](../../FORMAL_3X6.md) and the [LLaVA diagnostic report](../../LLAVA_EVIDENCE_DIAGNOSTICS.md) for the summarized results. Earlier benchmark outputs are in the [historical results directory](../../../kdd2027/results/).

The full image sets and local blinded-review materials remain on persistent storage at `/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch/`. Image paths and checksums remain recorded in the archived receipts. The two request-directory symlinks are omitted because their records are already stored under the corresponding `requests/` directories. Runtime locks and checkpoint-download logs remain local.
