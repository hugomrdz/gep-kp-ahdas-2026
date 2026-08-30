"""Validate the exact training/holdout split and profit-weight correlations.

This script intentionally mirrors the strict loader and advisor-balancing rule
in ``build_generalization_notebook.py``. It writes the split manifest and the
two correlation tables, then prints machine-checkable integrity counts.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
DATA_ROOT = ROOT / "instances"
FAMILIES = ("DEF", "MAXP", "MAXPW", "MINW")


@dataclass(frozen=True)
class Instance:
    split: str
    family: str
    filename: str
    path: Path
    n_items: int
    capacity: int
    weights: np.ndarray
    profits: np.ndarray
    content_hash: str
    byte_hash: str


def parse_integer(value: str, path: Path, line: int, field: str) -> int:
    number = float(value.strip())
    if not number.is_integer():
        raise ValueError(f"{path}:{line}: {field} is not integral: {value!r}")
    return int(number)


def parsed_content_hash(capacity: int, weights: np.ndarray, profits: np.ndarray) -> str:
    """Use the experiment's exact capacity+weights+profits SHA-256 payload."""

    payload = np.concatenate(([capacity], weights, profits)).astype(np.int64).tobytes()
    return hashlib.sha256(payload).hexdigest()


def load_instance(path: Path) -> Instance:
    rows = list(csv.reader(path.open(newline="", encoding="utf-8")))
    if not rows or len(rows[0]) != 2:
        raise ValueError(f"{path}: expected a two-field header")
    n_items = parse_integer(rows[0][0], path, 1, "number_of_items")
    capacity = parse_integer(rows[0][1], path, 1, "capacity")
    if len(rows) != n_items + 1:
        raise ValueError(
            f"{path}: declares {n_items} items but contains {len(rows) - 1}"
        )
    weights: list[int] = []
    profits: list[int] = []
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != 2:
            raise ValueError(f"{path}:{line_number}: expected weight, profit")
        weights.append(parse_integer(row[0], path, line_number, "weight"))
        profits.append(parse_integer(row[1], path, line_number, "profit"))
    weight_array = np.asarray(weights, dtype=int)
    profit_array = np.asarray(profits, dtype=int)
    if capacity <= 0 or np.any(weight_array <= 0) or np.any(profit_array <= 0):
        raise ValueError(f"{path}: expected positive capacity, weights, and profits")
    split = path.parts[-3].title()
    family = path.parent.name
    if split not in {"Train", "Test"} or family not in FAMILIES:
        raise ValueError(f"Unexpected instance location: {path}")
    return Instance(
        split=split.lower(),
        family=family,
        filename=path.name,
        path=path,
        n_items=n_items,
        capacity=capacity,
        weights=weight_array,
        profits=profit_array,
        content_hash=parsed_content_hash(capacity, weight_array, profit_array),
        byte_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def cross_split_pairs(
    train: list[Instance], test: list[Instance], attribute: str
) -> list[tuple[str, str]]:
    by_value: dict[str, list[Instance]] = {}
    for instance in train:
        by_value.setdefault(str(getattr(instance, attribute)), []).append(instance)
    pairs: list[tuple[str, str]] = []
    for instance in test:
        for match in by_value.get(str(getattr(instance, attribute)), []):
            pairs.append(
                (
                    str(match.path.relative_to(ROOT)),
                    str(instance.path.relative_to(ROOT)),
                )
            )
    return sorted(pairs)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    paths = sorted(DATA_ROOT.glob("*/*/*.kp"))
    all_instances = [load_instance(path) for path in paths]
    assert len(all_instances) == 500

    train = [item for item in all_instances if item.split == "train"]
    raw_test = [item for item in all_instances if item.split == "test"]
    assert len(train) == 100 and len(raw_test) == 400

    # These two exclusions are the canonical code rule: remove content matches
    # with Train, and remove the first 25 zero-padded DEF Test filenames.
    train_hashes = {item.content_hash for item in train}
    excluded_def = {
        item.filename
        for item in sorted(
            (item for item in raw_test if item.family == "DEF"),
            key=lambda item: item.filename,
        )[:25]
    }
    test = [
        item
        for item in raw_test
        if item.content_hash not in train_hashes
        and not (item.family == "DEF" and item.filename in excluded_def)
    ]
    assert len(test) == 300
    assert pd.Series([item.family for item in train]).value_counts().to_dict() == {
        family: 25 for family in FAMILIES
    }
    assert pd.Series([item.family for item in test]).value_counts().to_dict() == {
        family: 75 for family in FAMILIES
    }

    split_rows = [
        {
            "family": item.family,
            "split": item.split,
            "filename": item.filename,
            "n_items": item.n_items,
            "capacity": item.capacity,
        }
        for item in (*train, *test)
    ]
    split_table = pd.DataFrame(split_rows).sort_values(
        ["family", "split", "filename"], kind="stable"
    )
    split_table.to_csv(OUTPUT_DIR / "instance_split.csv", index=False)

    # Correlations cover every supplied instance. This deliberately uses all
    # 100 raw Test files per family, matching the pre-filter inventory.
    rho_rows: list[dict[str, object]] = []
    for item in all_instances:
        rho = float(np.corrcoef(item.weights, item.profits)[0, 1])
        rho_rows.append(
            {
                "family": item.family,
                "split": item.split,
                "filename": item.filename,
                "rho": rho,
                "rho_hat": (rho + 1.0) / 2.0,
            }
        )
    rho_table = pd.DataFrame(rho_rows).sort_values(
        ["family", "split", "filename"], kind="stable"
    )
    rho_table.to_csv(OUTPUT_DIR / "rho_per_instance.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for family in FAMILIES:
        for split in ("train", "test", "train+test"):
            if split == "train+test":
                values = rho_table.loc[rho_table["family"].eq(family), "rho"]
            else:
                values = rho_table.loc[
                    rho_table["family"].eq(family) & rho_table["split"].eq(split),
                    "rho",
                ]
            summary_rows.append(
                {
                    "family": family,
                    "split": split,
                    "n_files": int(values.size),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "min": float(values.min()),
                    "q10": float(values.quantile(0.10, interpolation="linear")),
                    "median": float(values.median()),
                    "q90": float(values.quantile(0.90, interpolation="linear")),
                    "max": float(values.max()),
                }
            )
    rho_summary = pd.DataFrame(summary_rows)
    rho_summary.to_csv(OUTPUT_DIR / "rho_summary.csv", index=False)

    filename_overlap = sorted(
        {item.filename for item in train}.intersection(item.filename for item in test)
    )
    selected_byte_pairs = cross_split_pairs(train, test, "byte_hash")
    selected_content_pairs = cross_split_pairs(train, test, "content_hash")
    raw_byte_pairs = cross_split_pairs(train, raw_test, "byte_hash")
    raw_content_pairs = cross_split_pairs(train, raw_test, "content_hash")
    exceptions = [
        item
        for item in (*train, *test)
        if item.n_items != 100 or item.capacity != 64
    ]

    print(f"source_files_loaded={len(all_instances)}")
    print(f"analysis_train_files={len(train)}")
    print(f"analysis_test_files={len(test)}")
    print(
        "analysis_test_per_family="
        + str(
            pd.Series([item.family for item in test])
            .value_counts()
            .reindex(FAMILIES)
            .to_dict()
        )
    )
    print(f"selected_filename_overlap_count={len(filename_overlap)}")
    print(f"selected_cross_split_byte_identical_pairs={len(selected_byte_pairs)}")
    print(f"selected_cross_split_content_identical_pairs={len(selected_content_pairs)}")
    print(f"raw_cross_split_byte_identical_pairs={len(raw_byte_pairs)}")
    print(f"raw_cross_split_content_identical_pairs={len(raw_content_pairs)}")
    print(f"selected_n_or_capacity_exceptions={len(exceptions)}")
    print("rho_means:")
    print(
        rho_summary[rho_summary["split"].isin(["train", "test"])][
            ["family", "split", "n_files", "mean"]
        ].to_string(index=False, float_format=lambda value: f"{value:+.9f}")
    )
    if filename_overlap or selected_byte_pairs or selected_content_pairs or exceptions:
        raise AssertionError("The selected analysis split failed an integrity check")


if __name__ == "__main__":
    main()
