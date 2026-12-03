# KDD2027 next-stage campaign

Parent snapshot: `bfc6c78703eae1825b9be210e0eb33841fef283b`. Historical artifacts are read-only and the paper manuscript is outside scope.

- [Experiment plan](EXPERIMENT_PLAN.md), [execution matrix](data/execution_matrix.csv), [status](EXECUTION_STATUS.md)
- [Baseline selection](BASELINE_SELECTION.md), [compatibility and original settings](BASELINE_COMPATIBILITY.md), [upstream revisions](data/upstreams.csv)
- [Dataset protocols](DATASET_PROTOCOL.md), [AnyAttack audit](ANYATTACK_AUDIT.md), [local representation study for review](LOCAL_PATCH_STUDY.md)
- [Baseline smoke priorities and admission](SMOKE_PRIORITY.md), [additional reserves and 50-step budget](BASELINE_RESERVES.md)
- [Formal 3 × 6 baseline table](FORMAL_3X6.md), [historical results](RESULTS.md), and [machine-readable evidence](data/)

Run the CPU-only archive check from this worktree:

```bash
python3 docs/kdd2027_next/tools/audit_archives.py
```

It reads the inherited result tables and prints JSON. It does not run inference or write into archived outputs. The reviewed study must be approved before any new local-patch optimizer work.
