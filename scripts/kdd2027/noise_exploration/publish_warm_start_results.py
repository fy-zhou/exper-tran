"""Export tracked research results without attachments or raw commercial traces."""
import csv
import json
from pathlib import Path
import shutil

from frozen_pixels import OUT, read
from primary_ml_cka.baselines.protocol import sha
from warm_start_budgets import ROOT

DEST = ROOT / "docs/kdd2027_noise_exploration/data/warm_start_results"
FILES = {
    "commercial_baseline_8": ("protocol.json", "table.csv"),
    "luna_low_budget_comparison": ("imagenet.csv", "crossvlad.csv", "llava_quality.csv"),
    "luna_low_complete_tables_16": ("protocol.json",),
    "luna_low_baseline_tables_8": ("protocol.json",),
    "warm_start_budgets": ("summary_smoke.csv", "summary_smoke.json", "summary_full.csv",
                           "summary_full.json", "llava_quality_smoke.csv", "llava_quality_full.csv"),
    "commercial_warm_starts": ("protocol.json", "table.csv"),
    "commercial_warm_starts/8": ("llava_quality.csv",),
    "commercial_warm_starts/16": ("llava_quality.csv",),
}


def publish():
    checksums = {}
    for folder, files in FILES.items():
        for filename in files:
            relative = Path(folder) / filename
            source = OUT / relative
            if not source.is_file():
                if folder.startswith("commercial_warm_starts"):
                    continue
                raise FileNotFoundError(source)
            target = DEST / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            checksums[str(relative)] = sha(target)
    for task in ("imagenet", "crossvlad", "llava"):
        original = OUT / "warm_start_budgets" / task / "cohort.json"
        data = read(original)
        target = DEST / "warm_start_budgets" / f"{task}_cohort.json"
        public = {"manifest_sha256": sha(original), "source_sha256": data["source_sha256"],
                  "image_ids": [r["image_id"] for r in data["rows"]], "smoke_ids": data["smoke_ids"]}
        target.write_text(json.dumps(public, indent=2) + "\n")
        checksums[str(target.relative_to(DEST))] = sha(target)
    table = DEST / "commercial_warm_starts/table.csv"
    completed = 0
    if table.is_file():
        with table.open(newline="") as f:
            completed = sum(r["planned"] == r["completed_pairs"] for r in csv.DictReader(f))
    manifest = {"sha256": checksums, "commercial_warm_start_completed_cells": completed,
                "commercial_warm_start_planned_cells": 16}
    (DEST / "export_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Exported {len(checksums)} result files, commercial warm starts {completed}/16")


if __name__ == "__main__":
    publish()
