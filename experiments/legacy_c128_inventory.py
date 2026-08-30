"""Check an optional legacy n=100, C=128 collection and its stored optima."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("GEP_EXPERIMENT_RESULTS", HERE / "results"))


def exact_profit(weights: np.ndarray, profits: np.ndarray, capacity: int) -> int:
    dp = np.zeros((len(weights) + 1, capacity + 1), dtype=int)
    for item in range(1, len(weights) + 1):
        weight = int(weights[item - 1])
        profit = int(profits[item - 1])
        dp[item] = dp[item - 1]
        if weight <= capacity:
            candidate = dp[item - 1, : capacity + 1 - weight] + profit
            dp[item, weight:] = np.maximum(dp[item, weight:], candidate)
    return int(dp[-1].max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to the optional legacy C=128 collection containing Set */*.kp",
    )
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stored = pd.read_csv(ROOT / "results" / "knapsack_results.csv").set_index("instance")
    rows: list[dict[str, object]] = []
    for path in sorted(data_root.glob("Set */*.kp")):
        parsed = list(csv.reader(path.open(newline="", encoding="utf-8")))
        n_items = int(float(parsed[0][0]))
        capacity = int(float(parsed[0][1]))
        values = np.asarray(
            [[int(float(row[0])), int(float(row[1]))] for row in parsed[1:]],
            dtype=int,
        )
        assert values.shape == (n_items, 2)
        optimum = exact_profit(values[:, 0], values[:, 1], capacity)
        stored_optimum = int(stored.loc[path.stem, "exact_profit"])
        rows.append(
            {
                "set": path.parent.name,
                "filename_label": path.stem.split("_EASY")[0],
                "filename": path.name,
                "relative_path": str(path.relative_to(data_root)),
                "n_items": n_items,
                "capacity": capacity,
                "recomputed_dp_optimum": optimum,
                "stored_exact_profit": stored_optimum,
                "dp_matches_stored": optimum == stored_optimum,
                "has_train_test_assignment": False,
            }
        )
    frame = pd.DataFrame(rows)
    assert len(frame) == 50
    assert frame["n_items"].eq(100).all() and frame["capacity"].eq(128).all()
    assert frame["dp_matches_stored"].all()
    frame.to_csv(RESULTS_DIR / "legacy_c128_instances.csv", index=False)
    payload = {
        "n_files": len(frame),
        "n_items_values": sorted(frame["n_items"].unique().tolist()),
        "capacity_values": sorted(frame["capacity"].unique().tolist()),
        "sets": frame.groupby("set").size().to_dict(),
        "filename_labels": frame.groupby("filename_label").size().to_dict(),
        "dp_oracle_completed_files": int(frame["dp_matches_stored"].sum()),
        "dp_mismatches": int((~frame["dp_matches_stored"]).sum()),
        "eligible_for_same_protocol": False,
        "reason": (
            "The 50 files have no Train/Test assignments, only 10 files per set, "
            "and include MARK rather than the study's four-family MINW convention. "
            "Creating a split or mapping would introduce a different research design."
        ),
        "same_generator_provenance": (
            "The source collection does not provide an upstream generator version, "
            "URL, or checksum manifest."
        ),
    }
    (RESULTS_DIR / "legacy_c128_inventory.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
