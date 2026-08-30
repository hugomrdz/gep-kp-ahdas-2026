"""Recompute the Wilcoxon, McNemar, and omnibus statistical checks.

The stochastic observation for each instance is its arithmetic mean quality
over the 30 runs.  SciPy's two-sided asymptotic Wilcoxon test drops exact-zero
differences.  Holm correction is applied separately to the four family tests
and to all six whole-holdout pairwise comparisons.
"""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
EVALUATIONS_PATH = ROOT / "results" / "gep_generalization_evaluations.csv"
BASELINES_PATH = ROOT / "results" / "gep_generalization_baselines.csv"
FAMILIES = ("DEF", "MAXP", "MAXPW", "MINW")
METHODS = ("Class GEP", "Global GEP", "Class-label rule", "Universal MAXPW")
N_RUNS = 30
N_INSTANCES = 300


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    result = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if result.isna().any():
        raise ValueError(f"Unrecognized booleans: {series[result.isna()].unique()}")
    return result.astype(bool)


def wilcoxon_row(x: np.ndarray, y: np.ndarray) -> dict[str, float | int | str]:
    """Return W=min(R+,R-) and an oriented matched-pairs rank-biserial effect."""

    difference = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    zero = difference == 0.0
    nonzero = difference[~zero]
    if not nonzero.size:
        raise ValueError("All paired differences are exactly zero")
    result = stats.wilcoxon(
        nonzero,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="asymptotic",
    )
    ranks = stats.rankdata(np.abs(nonzero), method="average")
    r_plus = float(ranks[nonzero > 0].sum())
    r_minus = float(ranks[nonzero < 0].sum())
    assert np.isclose(float(result.statistic), min(r_plus, r_minus))
    return {
        "n": int(difference.size),
        "ties": int(zero.sum()),
        "n_eff": int(nonzero.size),
        "W": float(result.statistic),
        "W_definition": (
            "min(R+,R-); scipy.stats.wilcoxon, zero_method='wilcox', "
            "correction=False, alternative='two-sided', method='asymptotic'"
        ),
        "p_raw": float(result.pvalue),
        "r_rb": float((r_plus - r_minus) / (r_plus + r_minus)),
        "median_diff_pp": float(100.0 * np.median(difference)),
        "R_plus": r_plus,
        "R_minus": r_minus,
    }


def analysis_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    evaluations = pd.read_csv(EVALUATIONS_PATH)
    baselines = pd.read_csv(BASELINES_PATH)
    evaluations["exact"] = as_bool(evaluations["exact"])
    baselines["exact"] = as_bool(baselines["exact"])
    baselines["primary_holdout"] = as_bool(baselines["primary_holdout"])
    evaluated = evaluations[
        evaluations["scope"].eq("balanced-holdout")
        & evaluations["regime"].isin(["Class", "Global"])
    ].copy()
    fixed = baselines[baselines["primary_holdout"]].copy()
    stochastic = (
        evaluated.groupby(["class", "instance", "regime"], sort=True)
        .agg(quality=("quality", "mean"), exact_votes=("exact", "sum"), runs=("run", "nunique"))
        .reset_index()
    )
    assert stochastic["runs"].eq(N_RUNS).all()
    quality = stochastic.pivot(
        index=["class", "instance"], columns="regime", values="quality"
    ).rename(columns={"Class": "Class GEP", "Global": "Global GEP"})
    majority = stochastic.assign(majority=lambda frame: frame["exact_votes"] > 15).pivot(
        index=["class", "instance"], columns="regime", values="majority"
    ).rename(columns={"Class": "Class GEP", "Global": "Global GEP"})
    fixed = fixed.set_index(["class", "instance", "method"]).sort_index()
    for family, instance in quality.index:
        for output_name, method in (
            ("Class-label rule", family),
            ("Universal MAXPW", "MAXPW"),
        ):
            row = fixed.loc[(family, instance, method)]
            quality.loc[(family, instance), output_name] = float(row["quality"])
            majority.loc[(family, instance), output_name] = bool(row["exact"])
    quality = quality.loc[:, METHODS].sort_index()
    majority = majority.loc[:, METHODS].astype(bool).sort_index()
    assert len(quality) == N_INSTANCES and not quality.isna().any().any()
    return quality, majority


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    quality, majority = analysis_frames()
    rows: list[dict[str, object]] = []

    # One correction family containing the four Class-minus-Global family tests.
    family_rows: list[dict[str, object]] = []
    for family in FAMILIES:
        subset = quality.xs(family, level="class")
        row = wilcoxon_row(
            subset["Class GEP"].to_numpy(), subset["Global GEP"].to_numpy()
        )
        row.update(
            family_of_tests="four within-family Class GEP minus Global GEP tests",
            comparison=f"{family}: Class GEP - Global GEP",
        )
        family_rows.append(row)
    adjusted = multipletests(
        [float(row["p_raw"]) for row in family_rows], method="holm"
    )[1]
    for row, p_holm in zip(family_rows, adjusted, strict=True):
        row["p_holm"] = float(p_holm)
    rows.extend(family_rows)

    # A separate correction family: every pair among the four headline methods.
    whole_rows: list[dict[str, object]] = []
    for first, second in combinations(METHODS, 2):
        row = wilcoxon_row(quality[first].to_numpy(), quality[second].to_numpy())
        row.update(
            family_of_tests="six whole-holdout pairwise method tests",
            comparison=f"{first} - {second}",
        )
        whole_rows.append(row)
    adjusted = multipletests(
        [float(row["p_raw"]) for row in whole_rows], method="holm"
    )[1]
    for row, p_holm in zip(whole_rows, adjusted, strict=True):
        row["p_holm"] = float(p_holm)
    rows.extend(whole_rows)

    output_columns = [
        "family_of_tests",
        "comparison",
        "n",
        "ties",
        "n_eff",
        "W",
        "W_definition",
        "p_raw",
        "p_holm",
        "r_rb",
        "median_diff_pp",
    ]
    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "wilcoxon_family_tests.csv", index=False, columns=output_columns
    )

    friedman = stats.friedmanchisquare(
        *(quality[method].to_numpy() for method in METHODS)
    )
    k = len(METHODS)
    iman_f = ((N_INSTANCES - 1) * float(friedman.statistic)) / (
        N_INSTANCES * (k - 1) - float(friedman.statistic)
    )
    iman_p = float(stats.f.sf(iman_f, k - 1, (k - 1) * (N_INSTANCES - 1)))

    class_exact = majority["Class GEP"].to_numpy(dtype=bool)
    global_exact = majority["Global GEP"].to_numpy(dtype=bool)
    table = np.array(
        [
            [np.sum(class_exact & global_exact), np.sum(class_exact & ~global_exact)],
            [np.sum(~class_exact & global_exact), np.sum(~class_exact & ~global_exact)],
        ],
        dtype=int,
    )
    b, c = int(table[0, 1]), int(table[1, 0])
    exact_mcnemar = b + c < 25
    mc = mcnemar(table, exact=exact_mcnemar, correction=not exact_mcnemar)

    validation = {
        "aggregation": "30-run arithmetic mean quality for each stochastic method-instance pair",
        "friedman": {
            "chi_square": float(friedman.statistic),
            "df": 3,
            "p": float(friedman.pvalue),
        },
        "iman_davenport": {
            "F": float(iman_f),
            "df1": 3,
            "df2": 897,
            "p": iman_p,
        },
        "mcnemar": {
            "table_rows_class_yes_no_columns_global_yes_no": table.tolist(),
            "b": b,
            "c": c,
            "exact_binomial_used": exact_mcnemar,
            "statistic": float(mc.statistic),
            "p": float(mc.pvalue),
        },
    }
    (OUTPUT_DIR / "statistical_checks.json").write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))
    print("\nWilcoxon rows:")
    print(pd.DataFrame(rows)[output_columns].to_string(index=False))


if __name__ == "__main__":
    main()
