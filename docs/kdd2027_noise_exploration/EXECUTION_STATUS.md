# Execution status

| Component | State | Evidence |
|---|---|---|
| Parent and ownership audit | Complete | Remote parent 4dc45caf. One A100 80 GB and an existing exclusive GPU owner lock. |
| Pinned model restoration | Complete | InternVL 14B, CLIP-L, Qwen2B and Gemma E2B pinned to the archived revisions on the temporary drive. |
| Independent budget study | Complete for scaled PNGs | 56 pixel measurements and 44 completed responses. ImageNet and CrossVLAD scored. No same-judge LLaVA result at 8/255. |
| GPU view diagnostics | Complete | Three concurrent BF16 workers and 600 records with two retained failed attempts. |
| Cached mechanism diagnostics | Complete | Four source/target layers, gradient agreement, convergence, reference-bank geometry, spatial evidence and historical pair comparisons. |
| Direct 8/255 reproduction | Not run | Scaled and directly optimized images are separate conditions. |
| Confirmatory experiment | Prepared for review | Separate 2–3 direction shortlist. No full benchmark or reserved holdout execution. |

The permanent working output is under `/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/`. It includes PNGs, full GPU logs, durable checkpoints and per-record provenance. Compact data and audit metrics are in this branch. Logs for the first two view-diagnostic attempts remain in the permanent output directory.
