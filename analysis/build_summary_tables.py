"""Regenerate the balanced-holdout GEP summary and LaTeX tables.

Only completed raw outputs are read. This script does not evolve chromosomes,
decode new solutions, or evaluate additional knapsack instances.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
MODELS_PATH = RESULTS_DIR / "gep_generalization_models.csv"
EVALUATIONS_PATH = RESULTS_DIR / "gep_generalization_evaluations.csv"
BASELINES_PATH = RESULTS_DIR / "gep_generalization_baselines.csv"
SUMMARY_PATH = RESULTS_DIR / "gep_generalization_summary.csv"
TABLES_PATH = RESULTS_DIR / "gep_generalization_summary_tables.tex"
DATA_ROOT = Path("instances")

CLASSES = ("DEF", "MAXP", "MAXPW", "MINW")
RUNS = tuple(range(1, 31))
RUN_COLUMNS = tuple(f"run{run}" for run in RUNS)
REGIMES = (
    "Class GEP",
    "Global GEP",
    "Class-label rule",
    "Universal MAXPW",
)
OUTPUT_COLUMNS = (
    "scope",
    "class",
    "regime",
    "n_instances",
    *RUN_COLUMNS,
    "mean_quality_pct",
    "sd_pct",
    "exact_rate_pct",
    "worst_quality_pct",
    "orf_length",
    "recovered_expression",
)
ROUND_COLUMNS = (
    *RUN_COLUMNS,
    "mean_quality_pct",
    "sd_pct",
    "exact_rate_pct",
    "worst_quality_pct",
)

def parsed_content_catalog() -> pd.DataFrame:
    """Recompute capacity+weights+profits hashes directly from all .kp files."""

    records: list[dict[str, object]] = []
    paths = sorted(DATA_ROOT.glob("*/*/*.kp"))
    assert len(paths) == 500, f"Expected 500 instance files, found {len(paths)}."
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        assert rows and len(rows[0]) == 2, f"Malformed header: {path}"
        n_items = int(float(rows[0][0].strip()))
        capacity = int(float(rows[0][1].strip()))
        assert len(rows) == n_items + 1
        weights: list[int] = []
        profits: list[int] = []
        for row in rows[1:]:
            assert len(row) == 2, f"Malformed item row: {path}"
            weight = float(row[0].strip())
            profit = float(row[1].strip())
            assert weight.is_integer() and profit.is_integer()
            weights.append(int(weight))
            profits.append(int(profit))
        assert n_items == 100 and capacity == 64
        assert min(weights) > 0 and min(profits) > 0
        payload = np.asarray(
            [capacity, *weights, *profits], dtype=np.int64
        ).tobytes()
        records.append(
            {
                "split": path.parts[-3].title(),
                "class": path.parent.name,
                "instance": path.stem,
                "fingerprint": hashlib.sha256(payload).hexdigest(),
            }
        )

    catalog = pd.DataFrame(records)
    assert len(catalog[catalog["split"].eq("Train")]) == 100
    assert len(catalog[catalog["split"].eq("Test")]) == 400
    train_hashes = set(
        catalog.loc[catalog["split"].eq("Train"), "fingerprint"]
    )
    catalog["duplicates_train"] = catalog["split"].eq("Test") & catalog[
        "fingerprint"
    ].isin(train_hashes)
    catalog["excluded_for_balance"] = False
    def_test = catalog[
        catalog["split"].eq("Test") & catalog["class"].eq("DEF")
    ].sort_values("instance")
    catalog.loc[def_test.index[:25], "excluded_for_balance"] = True
    return catalog


def validation_inputs(
    models: pd.DataFrame,
    evaluations: pd.DataFrame,
    baselines: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fail loudly if the holdout or saved experiment contract is violated."""

    assert len(models) == 15_150, f"Expected 15,150 models, found {len(models):,}."
    assert len(evaluations) == 45_000, (
        f"Expected 45,000 evaluations, found {len(evaluations):,}."
    )
    assert len(baselines) == 2_000, (
        f"Expected 2,000 baseline rows, found {len(baselines):,}."
    )

    # Oracle bounds and stored quality identities must hold everywhere.
    assert (evaluations["profit"] <= evaluations["optimum"]).all(), (
        "A GEP solution profit exceeds its exact DP optimum."
    )
    assert (baselines["profit"] <= baselines["optimum"]).all(), (
        "A deterministic solution profit exceeds its exact DP optimum."
    )
    assert (
        (evaluations["quality"] - evaluations["profit"] / evaluations["optimum"])
        .abs()
        .max()
        < 1e-12
    )
    assert (
        (baselines["quality"] - baselines["profit"] / baselines["optimum"])
        .abs()
        .max()
        < 1e-12
    )

    test_rows = evaluations[evaluations["eval_split"].eq("Test")]
    for flag in ("duplicates_train", "excluded_for_balance"):
        inconsistent_flags = test_rows.groupby(["class", "instance"])[flag].nunique()
        assert inconsistent_flags.eq(1).all(), f"{flag} disagrees across regimes."

    test_catalog = test_rows[
        ["class", "instance", "duplicates_train", "excluded_for_balance"]
    ].drop_duplicates()
    assert len(test_catalog) == 400, (
        f"Expected 400 supplied Test instances, found {len(test_catalog)}."
    )

    hash_test_catalog = (
        parsed_content_catalog()
        .loc[lambda frame: frame["split"].eq("Test")]
        [["class", "instance", "duplicates_train", "excluded_for_balance"]]
        .sort_values(["class", "instance"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        test_catalog.sort_values(["class", "instance"]).reset_index(drop=True),
        hash_test_catalog,
    )

    retained_catalog = test_catalog[
        ~test_catalog["duplicates_train"]
        & ~test_catalog["excluded_for_balance"]
    ].copy()
    overlap_catalog = test_catalog[test_catalog["duplicates_train"]].copy()
    balance_catalog = test_catalog[test_catalog["excluded_for_balance"]].copy()
    retained_counts = (
        retained_catalog.groupby("class").size().reindex(CLASSES, fill_value=0)
    )
    overlap_counts = (
        overlap_catalog.groupby("class").size().reindex(CLASSES, fill_value=0)
    )
    balance_counts = (
        balance_catalog.groupby("class").size().reindex(CLASSES, fill_value=0)
    )
    assert len(retained_catalog) == 300, (
        f"Expected 300 balanced Test instances, found {len(retained_catalog)}."
    )
    assert retained_counts.to_dict() == {class_name: 75 for class_name in CLASSES}
    assert overlap_counts.to_dict() == {
        "DEF": 0,
        "MAXP": 25,
        "MAXPW": 25,
        "MINW": 25,
    }
    assert balance_counts.to_dict() == {
        "DEF": 25,
        "MAXP": 0,
        "MAXPW": 0,
        "MINW": 0,
    }

    baseline_catalog = (
        baselines[baselines["split"].eq("Test")][
            ["class", "instance", "duplicates_train", "excluded_for_balance"]
        ]
        .drop_duplicates()
        .sort_values(["class", "instance"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        test_catalog.sort_values(["class", "instance"]).reset_index(drop=True),
        baseline_catalog,
    )

    gep_holdout = evaluations[
        evaluations["regime"].isin(["Class", "Global"])
        & evaluations["eval_split"].eq("Test")
        & ~evaluations["duplicates_train"]
        & ~evaluations["excluded_for_balance"]
    ].copy()
    assert set(gep_holdout["scope"]) == {"balanced-holdout"}
    assert len(gep_holdout[gep_holdout["regime"].eq("Class")]) == 9_000
    assert len(gep_holdout[gep_holdout["regime"].eq("Global")]) == 9_000
    assert gep_holdout["instance"].nunique() == 300

    # The greedy decoder must make every saved GEP solution feasible.
    feasible_rate = (
        gep_holdout["packed_weight"] <= gep_holdout["capacity"]
    ).mean()
    assert feasible_rate == 1.0, f"Holdout feasibility rate is {feasible_rate:.6f}."

    baseline_holdout = baselines[
        baselines["split"].eq("Test")
        & ~baselines["duplicates_train"]
        & ~baselines["excluded_for_balance"]
    ].copy()
    assert len(baseline_holdout) == 1_200
    assert baseline_holdout.groupby("method").size().eq(300).all()

    # Every class/global modeling target must have one model in every run.
    class_models = models[models["regime"].eq("Class")]
    global_models = models[models["regime"].eq("Global")]
    assert len(class_models) == 120 and len(global_models) == 30
    assert set(class_models["training_class"]) == set(CLASSES)
    for class_name, group in class_models.groupby("training_class"):
        assert set(group["run"]) == set(RUNS), (
            f"Class model {class_name} is missing a run."
        )
        assert len(group) == len(RUNS)
    assert set(global_models["run"]) == set(RUNS)
    assert len(global_models) == len(RUNS)

    for regime in ("Class", "Global"):
        regime_rows = gep_holdout[gep_holdout["regime"].eq(regime)]
        for class_name in CLASSES:
            class_rows = regime_rows[regime_rows["class"].eq(class_name)]
            assert set(class_rows["run"]) == set(RUNS), (
                f"{regime}/{class_name} is missing an evaluation run."
            )
            assert class_rows.groupby("run")["model_id"].nunique().eq(1).all()

    evaluation_model_keys = gep_holdout[
        ["regime", "run", "seed", "model_id"]
    ].drop_duplicates()
    model_keys = models[["regime", "run", "seed", "model_id"]].drop_duplicates()
    matched_models = evaluation_model_keys.merge(
        model_keys,
        on=["regime", "run", "seed", "model_id"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    assert matched_models["_merge"].eq("both").all(), (
        "A summarized evaluation does not map to a saved model."
    )

    return retained_catalog, gep_holdout, baseline_holdout


def representative_formula(
    evaluation_rows: pd.DataFrame, models: pd.DataFrame
) -> dict[str, object]:
    """Choose one descriptive formula by holdout mean, ORF, then run number."""

    scores = evaluation_rows.groupby(
        ["regime", "run", "seed", "model_id"], as_index=False
    ).agg(holdout_quality=("quality", "mean"))
    candidates = scores.merge(
        models[
            [
                "regime",
                "run",
                "seed",
                "model_id",
                "orf",
                "ordinary_simplification",
            ]
        ],
        on=["regime", "run", "seed", "model_id"],
        how="left",
        validate="one_to_one",
    ).sort_values(
        ["holdout_quality", "orf", "run"],
        ascending=[False, True, True],
        kind="stable",
    )
    assert len(candidates) == len(RUNS)
    selected = candidates.iloc[0]
    return {
        "run": int(selected["run"]),
        "orf": int(selected["orf"]),
        "expression": str(selected["ordinary_simplification"]),
    }


def gep_summary_row(
    *,
    evaluation_rows: pd.DataFrame,
    scope: str,
    class_label: str,
    regime_label: str,
    representative: dict[str, object] | None,
) -> dict[str, object]:
    """Summarize one evolutionary regime using run-level means for uncertainty."""

    assert set(evaluation_rows["run"]) == set(RUNS)
    n_instances = evaluation_rows["instance"].nunique()
    assert len(evaluation_rows) == n_instances * len(RUNS)
    run_means = 100.0 * evaluation_rows.groupby("run")["quality"].mean()
    assert list(run_means.index) == list(RUNS)

    row = {
        "scope": scope,
        "class": class_label,
        "regime": regime_label,
        "n_instances": n_instances,
        "mean_quality_pct": run_means.mean(),
        "sd_pct": run_means.std(ddof=1),
        "exact_rate_pct": 100.0 * evaluation_rows["exact"].mean(),
        "worst_quality_pct": 100.0 * evaluation_rows["quality"].min(),
        "orf_length": "" if representative is None else representative["orf"],
        "recovered_expression": (
            "" if representative is None else representative["expression"]
        ),
    }
    row.update({f"run{run}": run_means.loc[run] for run in RUNS})
    return row


def deterministic_summary_row(
    *,
    baseline_rows: pd.DataFrame,
    scope: str,
    class_label: str,
    regime_label: str,
) -> dict[str, object]:
    """Summarize one deterministic rule; its SD is intentionally not defined."""

    n_instances = baseline_rows["instance"].nunique()
    assert len(baseline_rows) == n_instances
    mean_quality_pct = 100.0 * baseline_rows["quality"].mean()
    row = {
        "scope": scope,
        "class": class_label,
        "regime": regime_label,
        "n_instances": n_instances,
        "mean_quality_pct": mean_quality_pct,
        "sd_pct": "",
        "exact_rate_pct": 100.0 * baseline_rows["exact"].mean(),
        "worst_quality_pct": 100.0 * baseline_rows["quality"].min(),
        "orf_length": "",
        "recovered_expression": "",
    }
    # Repeat the fixed score across run columns while leaving SD undefined.
    row.update({f"run{run}": mean_quality_pct for run in RUNS})
    return row


def validate_summary(summary: pd.DataFrame) -> None:
    """Validate shape and class-to-pooled reconciliation for every regime."""

    assert list(summary.columns) == list(OUTPUT_COLUMNS)
    assert len(summary) == 20
    assert set(summary["scope"]) == {"per_class", "all_classes"}
    assert set(summary["regime"]) == set(REGIMES)
    assert not summary.duplicated(["scope", "class", "regime"]).any()
    assert summary[summary["scope"].eq("per_class")].groupby("regime").size().eq(4).all()
    assert summary[summary["scope"].eq("all_classes")].groupby("regime").size().eq(1).all()

    for regime in REGIMES:
        class_rows = summary[
            summary["scope"].eq("per_class") & summary["regime"].eq(regime)
        ]
        pooled_row = summary[
            summary["scope"].eq("all_classes") & summary["regime"].eq(regime)
        ].iloc[0]
        assert set(class_rows["class"]) == set(CLASSES)
        assert class_rows.set_index("class")["n_instances"].to_dict() == {
            class_name: 75 for class_name in CLASSES
        }
        assert int(pooled_row["n_instances"]) == 300

        for metric in (*RUN_COLUMNS, "mean_quality_pct", "exact_rate_pct"):
            weighted = (
                class_rows[metric] * class_rows["n_instances"]
            ).sum() / class_rows["n_instances"].sum()
            assert abs(weighted - float(pooled_row[metric])) <= 1e-6, (
                f"{regime} {metric} does not reconcile: {weighted} versus "
                f"{pooled_row[metric]}."
            )
        assert abs(
            class_rows["worst_quality_pct"].min()
            - float(pooled_row["worst_quality_pct"])
        ) <= 1e-6


def latex_expression(expression: str) -> str:
    """Render any recovered plain-text formula without assuming its structure."""

    return r"\texttt{\detokenize{" + expression + "}}"


def metric_cell(row: pd.Series, bold: bool) -> str:
    """Render all requested metrics in one compact LaTeX table cell."""

    mean_text = f"{float(row['mean_quality_pct']):.4f}"
    if bold:
        mean_text = rf"\textbf{{{mean_text}}}"
    sd_value = row["sd_pct"]
    sd_text = "--" if sd_value == "" else f"{float(sd_value):.4f}"
    return (
        r"\shortstack{"
        + rf"$Q$={mean_text}; $SD$={sd_text}"
        + r"\\"
        + rf"Exact={float(row['exact_rate_pct']):.2f}; "
        + rf"Worst={float(row['worst_quality_pct']):.4f}"
        + "}"
    )


def render_latex(
    summary: pd.DataFrame,
    representatives: dict[tuple[str, str], dict[str, object]],
    specialist: dict[str, float],
) -> str:
    """Create a standalone, compile-ready document containing both tables."""

    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[letterpaper,landscape,margin=0.45in]{geometry}",
        r"\usepackage{booktabs,array}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{document}",
        r"\begin{table}[!t]",
        r"\centering",
        (
            r"\caption{Balanced 300-instance holdout results. Each cell "
            r"reports mean quality $Q$, sample SD of the 30 run-level means, "
            r"exact-solution rate, and worst-case quality; "
            r"all values are percentages.}"
        ),
        r"\label{tab:gep-holdout-summary}",
        r"\small",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Class & Class GEP & Global GEP & Class rule & Universal MAXPW \\",
        r"\midrule",
    ]

    output_labels = (*CLASSES, "All classes")
    for class_label in output_labels:
        scope = "all_classes" if class_label == "All classes" else "per_class"
        class_rows = summary[
            summary["scope"].eq(scope) & summary["class"].eq(class_label)
        ].set_index("regime")
        best_mean = class_rows["mean_quality_pct"].max()
        cells = []
        for regime in REGIMES:
            row = class_rows.loc[regime]
            is_best = abs(float(row["mean_quality_pct"]) - best_mean) <= 1e-8
            cells.append(metric_cell(row, is_best))
        lines.append(class_label + " & " + " & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{minipage}{\textwidth}",
            r"\small",
            (
                r"\textit{Statistical note.} The evolutionary run is the unit "
                r"of uncertainty; instance outcomes are not independent runs. "
                r"Deterministic baselines have no SD.\\"
            ),
            (
                r"\textit{Specialist diagnostic.} On these same 300 balanced "
                rf"Test instances: mean={specialist['mean']:.4f}\%, "
                rf"exact={specialist['exact']:.2f}\%, "
                rf"worst={specialist['worst']:.4f}\%; this is an in-sample "
                r"fitting diagnostic, not a holdout estimate."
            ),
            r"\end{minipage}",
            r"\end{table}",
            r"\clearpage",
            r"\begin{table}[!t]",
            r"\centering",
            (
                r"\caption{Representative recovered formulas. The displayed "
                r"run has the highest relevant holdout mean; ties prefer the "
                r"shorter ORF and then the lower run number. Summary metrics in "
                r"Table~\ref{tab:gep-holdout-summary} use all 30 runs.}"
            ),
            r"\label{tab:gep-recovered-formulas}",
            r"\begin{tabular}{@{}lccp{8.2cm}@{}}",
            r"\toprule",
            r"Formula scope & Selected run & ORF length & Simplified expression \\",
            r"\midrule",
        ]
    )

    for class_name in CLASSES:
        selected = representatives[("Class", class_name)]
        lines.append(
            f"Class GEP: {class_name} & {selected['run']} & {selected['orf']} & "
            + latex_expression(str(selected["expression"]))
            + r" \\"
        )
    selected_global = representatives[("Global", "All classes")]
    lines.append(
        f"Global GEP: All classes & {selected_global['run']} & "
        f"{selected_global['orf']} & "
        + latex_expression(str(selected_global["expression"]))
        + r" \\"
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            r"\end{document}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    models = pd.read_csv(MODELS_PATH)
    evaluations = pd.read_csv(EVALUATIONS_PATH)
    baselines = pd.read_csv(BASELINES_PATH)
    _, gep_holdout, baseline_holdout = validation_inputs(models, evaluations, baselines)

    class_evaluations = gep_holdout[gep_holdout["regime"].eq("Class")]
    global_evaluations = gep_holdout[gep_holdout["regime"].eq("Global")]
    class_rule = baseline_holdout[
        baseline_holdout["method"].eq(baseline_holdout["class"])
    ]
    universal_maxpw = baseline_holdout[baseline_holdout["method"].eq("MAXPW")]
    assert len(class_rule) == 300 and len(universal_maxpw) == 300

    representatives: dict[tuple[str, str], dict[str, object]] = {}
    for class_name in CLASSES:
        representatives[("Class", class_name)] = representative_formula(
            class_evaluations[class_evaluations["class"].eq(class_name)], models
        )
    representatives[("Global", "All classes")] = representative_formula(
        global_evaluations, models
    )

    rows: list[dict[str, object]] = []
    for class_name in CLASSES:
        class_gep_rows = class_evaluations[
            class_evaluations["class"].eq(class_name)
        ]
        global_gep_rows = global_evaluations[
            global_evaluations["class"].eq(class_name)
        ]
        class_rule_rows = class_rule[class_rule["class"].eq(class_name)]
        maxpw_rows = universal_maxpw[universal_maxpw["class"].eq(class_name)]
        rows.extend(
            [
                gep_summary_row(
                    evaluation_rows=class_gep_rows,
                    scope="per_class",
                    class_label=class_name,
                    regime_label="Class GEP",
                    representative=representatives[("Class", class_name)],
                ),
                gep_summary_row(
                    evaluation_rows=global_gep_rows,
                    scope="per_class",
                    class_label=class_name,
                    regime_label="Global GEP",
                    representative=representatives[("Global", "All classes")],
                ),
                deterministic_summary_row(
                    baseline_rows=class_rule_rows,
                    scope="per_class",
                    class_label=class_name,
                    regime_label="Class-label rule",
                ),
                deterministic_summary_row(
                    baseline_rows=maxpw_rows,
                    scope="per_class",
                    class_label=class_name,
                    regime_label="Universal MAXPW",
                ),
            ]
        )

    rows.extend(
        [
            gep_summary_row(
                evaluation_rows=class_evaluations,
                scope="all_classes",
                class_label="All classes",
                regime_label="Class GEP",
                representative=None,
            ),
            gep_summary_row(
                evaluation_rows=global_evaluations,
                scope="all_classes",
                class_label="All classes",
                regime_label="Global GEP",
                representative=representatives[("Global", "All classes")],
            ),
            deterministic_summary_row(
                baseline_rows=class_rule,
                scope="all_classes",
                class_label="All classes",
                regime_label="Class-label rule",
            ),
            deterministic_summary_row(
                baseline_rows=universal_maxpw,
                scope="all_classes",
                class_label="All classes",
                regime_label="Universal MAXPW",
            ),
        ]
    )

    summary = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    validate_summary(summary)

    # Eight decimal places keep the published table compact while preserving
    # the required 1e-6 class-to-pooled reconciliation after CSV serialization.
    for column in ROUND_COLUMNS:
        summary[column] = summary[column].map(
            lambda value: "" if value == "" else round(float(value), 8)
        )
    validate_summary(summary)

    specialist_rows = evaluations[
        evaluations["regime"].eq("Specialist")
        & evaluations["eval_split"].eq("Test")
        & ~evaluations["duplicates_train"]
        & ~evaluations["excluded_for_balance"]
    ]
    assert len(specialist_rows) == 9_000
    assert specialist_rows["instance"].nunique() == 300
    specialist = {
        "mean": 100.0 * specialist_rows["quality"].mean(),
        "exact": 100.0 * specialist_rows["exact"].mean(),
        "worst": 100.0 * specialist_rows["quality"].min(),
    }

    summary.to_csv(SUMMARY_PATH, index=False, na_rep="", lineterminator="\n")
    TABLES_PATH.write_text(
        render_latex(summary, representatives, specialist), encoding="utf-8"
    )
    print(
        f"Wrote {SUMMARY_PATH} ({len(summary)} rows) and {TABLES_PATH}.\n"
        "Validated: 300 retained (75 per class); 30-run coverage, "
        "feasibility, and oracle checks passed."
    )


if __name__ == "__main__":
    main()
