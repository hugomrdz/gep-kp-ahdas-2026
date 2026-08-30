"""Build timing, per-instance, and per-run derived result tables.

No evolution is run here.  All values are derived from the four immutable raw
experiment CSVs under ``results/`` and are reported as percentages where the
column name refers to quality, a gap, or an exact rate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
RESULTS = ROOT / "results"
FAMILIES = ("DEF", "MAXP", "MAXPW", "MINW")
N_RUNS = 30


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if mapped.isna().any():
        raise ValueError(f"Unrecognized booleans: {series[mapped.isna()].unique()}")
    return mapped.astype(bool)


def run_summary(values: pd.Series) -> dict[str, float]:
    values = values.astype(float)
    sd = float(values.std(ddof=1))
    critical = float(stats.t.ppf(0.975, df=len(values) - 1))
    half = critical * sd / np.sqrt(len(values))
    return {
        "n_runs": int(len(values)),
        "mean": float(values.mean()),
        "sd": sd,
        "min": float(values.min()),
        "max": float(values.max()),
        "ci95_low": float(values.mean() - half),
        "ci95_high": float(values.mean() + half),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    models = pd.read_csv(RESULTS / "gep_generalization_models.csv")
    evaluations = pd.read_csv(RESULTS / "gep_generalization_evaluations.csv")
    histories = pd.read_csv(RESULTS / "gep_generalization_histories.csv")
    baselines = pd.read_csv(RESULTS / "gep_generalization_baselines.csv")
    evaluations["exact"] = as_bool(evaluations["exact"])
    evaluations["duplicates_train"] = as_bool(evaluations["duplicates_train"])
    evaluations["excluded_for_balance"] = as_bool(
        evaluations["excluded_for_balance"]
    )
    baselines["exact"] = as_bool(baselines["exact"])
    baselines["primary_holdout"] = as_bool(baselines["primary_holdout"])

    assert len(models) == 15_150
    assert len(evaluations) == 45_000
    assert len(histories) == 5_160
    assert (evaluations["packed_weight"] <= evaluations["capacity"]).all()
    assert (evaluations["profit"] <= evaluations["optimum"]).all()

    timing_rows: list[dict[str, object]] = []
    for regime in ("Specialist", "Class", "Global"):
        values = models.loc[models["regime"].eq(regime), "elapsed_seconds"]
        timing_rows.append(
            {
                "regime": regime,
                "n_models": int(values.size),
                "median_s": float(values.median()),
                "mean_s": float(values.mean()),
                "min_s": float(values.min()),
                "max_s": float(values.max()),
                "total_s": float(values.sum()),
                "source": "results/gep_generalization_models.csv:elapsed_seconds",
            }
        )
    timing = pd.DataFrame(timing_rows)
    timing.to_csv(OUTPUT_DIR / "timing.csv", index=False)

    holdout_eval = evaluations[
        evaluations["scope"].eq("balanced-holdout")
        & evaluations["regime"].isin(["Class", "Global"])
    ].copy()
    holdout_base = baselines[baselines["primary_holdout"]].copy()
    assert holdout_eval.groupby(["regime", "run"]).size().eq(300).all()
    assert holdout_base.groupby("method").size().eq(300).all()

    stochastic = (
        holdout_eval.groupby(["class", "instance", "regime"], sort=True)
        .agg(
            mean_q=("quality", "mean"),
            sd_q=("quality", lambda x: x.std(ddof=1)),
            exact_votes=("exact", "sum"),
            dp_optimum=("optimum", "first"),
            runs=("run", "nunique"),
        )
        .reset_index()
    )
    assert stochastic["runs"].eq(N_RUNS).all()
    mean_wide = stochastic.pivot(
        index=["class", "instance"], columns="regime", values="mean_q"
    )
    sd_wide = stochastic.pivot(
        index=["class", "instance"], columns="regime", values="sd_q"
    )
    vote_wide = stochastic.pivot(
        index=["class", "instance"], columns="regime", values="exact_votes"
    )
    optimum = stochastic.groupby(["class", "instance"])["dp_optimum"].first()
    fixed = holdout_base.pivot(
        index=["class", "instance"], columns="method", values="quality"
    )
    fixed_optimum = holdout_base.groupby(["class", "instance"])["optimum"].first()
    assert optimum.equals(fixed_optimum)

    per_instance_rows: list[dict[str, object]] = []
    for family, filename in mean_wide.sort_index().index:
        per_instance_rows.append(
            {
                "family": family,
                "filename": filename,
                "class_mean_q": 100.0 * float(mean_wide.loc[(family, filename), "Class"]),
                "class_sd_q": 100.0 * float(sd_wide.loc[(family, filename), "Class"]),
                "global_mean_q": 100.0 * float(mean_wide.loc[(family, filename), "Global"]),
                "global_sd_q": 100.0 * float(sd_wide.loc[(family, filename), "Global"]),
                "label_rule_q": 100.0 * float(fixed.loc[(family, filename), family]),
                "maxpw_q": 100.0 * float(fixed.loc[(family, filename), "MAXPW"]),
                "def_q": 100.0 * float(fixed.loc[(family, filename), "DEF"]),
                "maxp_q": 100.0 * float(fixed.loc[(family, filename), "MAXP"]),
                "minw_q": 100.0 * float(fixed.loc[(family, filename), "MINW"]),
                "dp_optimum": int(optimum.loc[(family, filename)]),
                "class_majority_exact": bool(
                    vote_wide.loc[(family, filename), "Class"] > N_RUNS / 2
                ),
                "global_majority_exact": bool(
                    vote_wide.loc[(family, filename), "Global"] > N_RUNS / 2
                ),
            }
        )
    per_instance = pd.DataFrame(per_instance_rows)
    assert len(per_instance) == 300
    per_instance.to_csv(OUTPUT_DIR / "results_per_instance.csv", index=False)

    fitted_train = evaluations[
        evaluations["regime"].isin(["Class", "Global"])
        & evaluations["eval_split"].eq("Train")
        & evaluations["scope"].eq("fitted")
    ]
    train_means = fitted_train.groupby(["run", "regime"])["quality"].mean().unstack()
    test_means = holdout_eval.groupby(["run", "regime"])["quality"].mean().unstack()
    family_test = (
        holdout_eval.groupby(["run", "class", "regime"])["quality"]
        .mean()
        .unstack(["regime", "class"])
    )
    per_run_rows: list[dict[str, object]] = []
    for run in range(1, N_RUNS + 1):
        row: dict[str, object] = {
            "run": run,
            "class_train_mean": 100.0 * float(train_means.loc[run, "Class"]),
            "class_test_mean": 100.0 * float(test_means.loc[run, "Class"]),
            "global_train_mean": 100.0 * float(train_means.loc[run, "Global"]),
            "global_test_mean": 100.0 * float(test_means.loc[run, "Global"]),
            "class_minus_global_test_pp": 100.0
            * float(test_means.loc[run, "Class"] - test_means.loc[run, "Global"]),
        }
        for family in FAMILIES:
            row[f"class_{family}_test_mean"] = 100.0 * float(
                family_test.loc[run, ("Class", family)]
            )
            row[f"global_{family}_test_mean"] = 100.0 * float(
                family_test.loc[run, ("Global", family)]
            )
        per_run_rows.append(row)
    per_run = pd.DataFrame(per_run_rows)
    per_run.to_csv(OUTPUT_DIR / "results_per_run.csv", index=False)

    baseline_label = holdout_base[
        holdout_base.apply(lambda row: row["method"] == row["class"], axis=1)
    ]
    baseline_maxpw = holdout_base[holdout_base["method"].eq("MAXPW")]
    specialist_test = evaluations[
        evaluations["regime"].eq("Specialist")
        & evaluations["eval_split"].eq("Test")
        & evaluations["scope"].eq("fitted")
    ]
    assert len(specialist_test) == 12_000

    headline: dict[str, object] = {}
    for regime in ("Class", "Global"):
        subset = holdout_eval[holdout_eval["regime"].eq(regime)]
        headline[regime] = {
            "scope": "300-instance balanced holdout; 9,000 run-instance outcomes",
            "mean_quality_pct": 100.0 * float(subset["quality"].mean()),
            "sd_run_means_pct": 100.0
            * float(subset.groupby("run")["quality"].mean().std(ddof=1)),
            "exact_rate_pct": 100.0 * float(subset["exact"].mean()),
        }
    for label, subset in (
        ("Class-label rule", baseline_label),
        ("Universal MAXPW", baseline_maxpw),
    ):
        headline[label] = {
            "scope": "300-instance balanced holdout; deterministic",
            "mean_quality_pct": 100.0 * float(subset["quality"].mean()),
            "exact_rate_pct": 100.0 * float(subset["exact"].mean()),
        }
    headline["Specialist"] = {
        "scope": "all 400 supplied Test files; fitted; 12,000 run-instance outcomes",
        "mean_quality_pct": 100.0 * float(specialist_test["quality"].mean()),
        "sd_run_means_pct": 100.0
        * float(specialist_test.groupby("run")["quality"].mean().std(ddof=1)),
        "exact_rate_pct": 100.0 * float(specialist_test["exact"].mean()),
    }

    family_table: dict[str, object] = {}
    for family in FAMILIES:
        family_table[family] = {}
        for regime in ("Class", "Global"):
            values = per_run[f"{regime.lower()}_{family}_test_mean"]
            exact_values = holdout_eval[
                holdout_eval["regime"].eq(regime)
                & holdout_eval["class"].eq(family)
            ]["exact"]
            family_table[family][regime] = {
                "mean_quality_pct": float(values.mean()),
                "sd_run_means_pct": float(values.std(ddof=1)),
                "exact_rate_pct": 100.0 * float(exact_values.mean()),
            }
        label_values = per_instance.loc[
            per_instance["family"].eq(family), "label_rule_q"
        ]
        family_table[family]["Class-label rule"] = {
            "mean_quality_pct": float(label_values.mean())
        }

    difference_summary = run_summary(per_run["class_minus_global_test_pp"])
    class_gap = per_run["class_train_mean"] - per_run["class_test_mean"]
    global_gap = per_run["global_train_mean"] - per_run["global_test_mean"]
    gap_summary = {
        "Class": run_summary(class_gap),
        "Global": run_summary(global_gap),
    }
    timing_ratio = float(
        timing.loc[timing["regime"].eq("Global"), "median_s"].iloc[0]
        / timing.loc[timing["regime"].eq("Specialist"), "median_s"].iloc[0]
    )

    metrics = {
        "source_files": {
            "models": "results/gep_generalization_models.csv",
            "evaluations": "results/gep_generalization_evaluations.csv",
            "histories": "results/gep_generalization_histories.csv",
            "baselines": "results/gep_generalization_baselines.csv",
        },
        "counts": {
            "models": len(models),
            "evaluations": len(evaluations),
            "history_rows": len(histories),
        },
        "headline": headline,
        "per_family": family_table,
        "paired_class_minus_global_pp": difference_summary,
        "generalization_gap_pp": gap_summary,
        "timing": {
            "sum_model_fit_seconds": float(timing["total_s"].sum()),
            "median_global_to_specialist_ratio": timing_ratio,
            "end_to_end_wall_clock": "not recorded",
        },
        "validations": {
            "all_packings_feasible": True,
            "no_profit_above_oracle": True,
        },
    }
    (OUTPUT_DIR / "result_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
