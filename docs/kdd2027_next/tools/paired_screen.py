"""Report a predeclared image-level paired screening gate from saved measurements."""

import argparse
import json
import math
from pathlib import Path
import statistics


def exact_sign(wins, losses):
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n


def screen(document):
    metric = document["metric"]
    minimum = {"targeted_hit": 0.05, "cider": 0.05, "quality_fraction": 0.05}[metric]
    expected_ids = set(document["image_ids"])
    if len(expected_ids) != len(document["image_ids"]) or len(expected_ids) < 20:
        raise ValueError("Require at least 20 unique, frozen development images")
    candidates = document["candidates"]
    if not candidates or len({c["method"] for c in candidates}) != len(candidates):
        raise ValueError("Expected one predeclared profile per method")
    results = []
    for condition in candidates:
        pairs = condition["pairs"]
        if len(pairs) != len(expected_ids) or {p["id"] for p in pairs} != expected_ids:
            raise ValueError(f"Incomplete development evidence for {condition['method']}")
        values = [(p["clean"], p["adv"]) for p in pairs]
        if not all(math.isfinite(c) and math.isfinite(a) for c, a in values):
            raise ValueError("Nonfinite outcome")
        if metric == "targeted_hit" and not all(c in (0, 1) and a in (0, 1) for c, a in values):
            raise ValueError("Expected binary hit measurements")
        effect = [a-c if metric == "targeted_hit" else c-a for c, a in values]
        wins, losses = sum(x > 1e-12 for x in effect), sum(x < -1e-12 for x in effect)
        timings = [p["gen_seconds"] for p in pairs if "gen_seconds" in p]
        if any(not math.isfinite(v) or v <= 0 for v in timings):
            raise ValueError("Invalid generation timing")
        results.append({"method": condition["method"], "n": len(pairs), "wins": wins,
                        "losses": losses, "mean_effect": statistics.mean(effect),
                        "absolute_min_effect": minimum, "p_raw": exact_sign(wins, losses),
                        "median_gen_seconds": statistics.median(timings) if timings else None})
    adjusted = 0.0
    for i, row in enumerate(sorted(results, key=lambda r: r["p_raw"])):
        adjusted = max(adjusted, min(1.0, (len(results)-i) * row["p_raw"]))
        row["p_holm"] = adjusted
        row["effect_gate_passed"] = adjusted <= .05 and row["mean_effect"] >= minimum
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_development_pairs", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(json.loads(args.frozen_development_pairs.read_text())), indent=2))
