"""Reproduce the statistical analysis for the balanced GEP knapsack holdout.

The script reads the completed raw CSVs, performs the SciPy and statsmodels
tests, validates the 300-instance/30-run design, and prints a JSON record for
checking the paper tables.

Run from the repository root with:

    .venv/bin/python analysis/statistical_analysis.py
"""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
EVALUATIONS_PATH = ROOT / "results" / "gep_generalization_evaluations.csv"
BASELINES_PATH = ROOT / "results" / "gep_generalization_baselines.csv"

CLASSES = ("DEF", "MAXP", "MAXPW", "MINW")
METHODS = ("Class GEP", "Global GEP", "Class-label rule", "Universal MAXPW")
N_INSTANCES = 300
N_PER_CLASS = 75
N_RUNS = 30
ALPHA = 0.05


def require_boolean(series: pd.Series) -> pd.Series:
    """Normalize a CSV boolean column without treating nonempty strings as true."""

    if series.dtype == bool:
        return series
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map({"true": True, "false": False})
    if mapped.isna().any():
        raise ValueError(f"Unrecognized boolean values: {series[mapped.isna()].unique()}")
    return mapped.astype(bool)


def wilcoxon_summary(x: np.ndarray, y: np.ndarray) -> dict[str, float | int | bool]:
    """Two-sided paired Wilcoxon test and matched-pairs rank-biserial effect.

    Exact zero differences are dropped (zero_method='wilcox'). The p-value uses
    SciPy's asymptotic calculation because tied absolute differences occur and
    because a single method is required across all comparisons.
    """

    difference = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    zero_mask = difference == 0.0
    nonzero = difference[~zero_mask]
    if nonzero.size == 0:
        raise ValueError("Wilcoxon comparison has no nonzero paired differences")

    result = stats.wilcoxon(
        nonzero,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="asymptotic",
    )

    absolute_ranks = stats.rankdata(np.abs(nonzero), method="average")
    positive_sum = float(absolute_ranks[nonzero > 0].sum())
    negative_sum = float(absolute_ranks[nonzero < 0].sum())
    rank_biserial = (positive_sum - negative_sum) / (positive_sum + negative_sum)

    return {
        "n": int(difference.size),
        "ties": int(zero_mask.sum()),
        "n_eff": int(nonzero.size),
        "W": float(result.statistic),
        "p_raw": float(result.pvalue),
        "rank_biserial": float(rank_biserial),
        "positive_rank_sum": positive_sum,
        "negative_rank_sum": negative_sum,
        "flag_n_eff_below_100": bool(nonzero.size < 100),
    }


def build_analysis_frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return per-instance qualities, majority-exact indicators, and raw holdout rows."""

    evaluations = pd.read_csv(EVALUATIONS_PATH)
    baselines = pd.read_csv(BASELINES_PATH)
    evaluations["exact"] = require_boolean(evaluations["exact"])
    baselines["exact"] = require_boolean(baselines["exact"])
    baselines["primary_holdout"] = require_boolean(baselines["primary_holdout"])

    holdout_evaluations = evaluations[
        evaluations["scope"].eq("balanced-holdout")
        & evaluations["regime"].isin(["Class", "Global"])
    ].copy()
    holdout_baselines = baselines[baselines["primary_holdout"]].copy()

    # Each stochastic method contributes 30 values per instance. The primary
    # instance-level quality is their arithmetic mean across those 30 runs.
    stochastic = (
        holdout_evaluations.groupby(["class", "instance", "regime"], sort=True)
        .agg(mean_quality=("quality", "mean"), exact_votes=("exact", "sum"), runs=("run", "nunique"))
        .reset_index()
    )
    assert stochastic["runs"].eq(N_RUNS).all()

    quality = stochastic.pivot(index=["class", "instance"], columns="regime", values="mean_quality")
    quality = quality.rename(columns={"Class": "Class GEP", "Global": "Global GEP"})
    majority_exact = stochastic.assign(majority_exact=stochastic["exact_votes"] > N_RUNS / 2).pivot(
        index=["class", "instance"], columns="regime", values="majority_exact"
    )
    majority_exact = majority_exact.rename(columns={"Class": "Class GEP", "Global": "Global GEP"})

    baseline_indexed = holdout_baselines.set_index(["class", "instance", "method"]).sort_index()
    for class_name, instance_name in quality.index:
        class_rule = baseline_indexed.loc[(class_name, instance_name, class_name)]
        maxpw = baseline_indexed.loc[(class_name, instance_name, "MAXPW")]
        quality.loc[(class_name, instance_name), "Class-label rule"] = float(class_rule["quality"])
        quality.loc[(class_name, instance_name), "Universal MAXPW"] = float(maxpw["quality"])
        majority_exact.loc[(class_name, instance_name), "Class-label rule"] = bool(class_rule["exact"])
        majority_exact.loc[(class_name, instance_name), "Universal MAXPW"] = bool(maxpw["exact"])

    quality = quality.loc[:, METHODS].sort_index()
    majority_exact = majority_exact.loc[:, METHODS].astype(bool).sort_index()

    assert len(quality) == N_INSTANCES and not quality.isna().any().any()
    assert len(majority_exact) == N_INSTANCES and not majority_exact.isna().any().any()
    assert quality.index.get_level_values("class").value_counts().reindex(CLASSES).eq(N_PER_CLASS).all()
    assert holdout_evaluations.groupby(["regime", "run"]).size().eq(N_INSTANCES).all()
    assert holdout_baselines.groupby("method").size().eq(N_INSTANCES).all()
    return quality, majority_exact, holdout_evaluations


def main() -> None:
    quality, majority_exact, holdout_evaluations = build_analysis_frame()

    # 1. Friedman and Iman-Davenport tests. Ranks are oriented so rank 1 is best.
    friedman = stats.friedmanchisquare(*(quality[method].to_numpy() for method in METHODS))
    rank_matrix = np.apply_along_axis(
        lambda row: stats.rankdata(-row, method="average"),
        1,
        quality.to_numpy(),
    )
    mean_ranks = dict(zip(METHODS, rank_matrix.mean(axis=0), strict=True))
    k = len(METHODS)
    iman_f = ((N_INSTANCES - 1) * float(friedman.statistic)) / (
        N_INSTANCES * (k - 1) - float(friedman.statistic)
    )
    iman_df1 = k - 1
    iman_df2 = (k - 1) * (N_INSTANCES - 1)
    iman_p = stats.f.sf(iman_f, iman_df1, iman_df2)

    # 2. Six global post-hoc Wilcoxon comparisons, one Holm family.
    pairwise = []
    for first, second in combinations(METHODS, 2):
        row = wilcoxon_summary(quality[first].to_numpy(), quality[second].to_numpy())
        row.update({"first": first, "second": second})
        pairwise.append(row)
    pair_adjusted = multipletests([row["p_raw"] for row in pairwise], alpha=ALPHA, method="holm")[1]
    for row, adjusted in zip(pairwise, pair_adjusted, strict=True):
        row["p_Holm"] = float(adjusted)

    # 3. McNemar on majority-exact per-instance outcomes.
    class_exact = majority_exact["Class GEP"].to_numpy(dtype=bool)
    global_exact = majority_exact["Global GEP"].to_numpy(dtype=bool)
    both_exact = int(np.sum(class_exact & global_exact))
    b = int(np.sum(class_exact & ~global_exact))
    c = int(np.sum(~class_exact & global_exact))
    neither_exact = int(np.sum(~class_exact & ~global_exact))
    contingency = np.array([[both_exact, b], [c, neither_exact]], dtype=int)
    use_exact_mcnemar = b + c < 25
    mcnemar_result = mcnemar(contingency, exact=use_exact_mcnemar, correction=not use_exact_mcnemar)

    # 4. Four family-specific Class-vs-Global Wilcoxon tests, one Holm family.
    family_tests = []
    for class_name in CLASSES:
        subset = quality.xs(class_name, level="class")
        row = wilcoxon_summary(subset["Class GEP"].to_numpy(), subset["Global GEP"].to_numpy())
        row.update(
            {
                "class": class_name,
                "median_difference_pp": float(
                    100 * np.median(subset["Class GEP"] - subset["Global GEP"])
                ),
            }
        )
        family_tests.append(row)
    family_adjusted = multipletests(
        [row["p_raw"] for row in family_tests], alpha=ALPHA, method="holm"
    )[1]
    for row, adjusted in zip(family_tests, family_adjusted, strict=True):
        row["p_Holm"] = float(adjusted)

    # 5. Paired tests over the 30 paired run means.
    run_means = (
        holdout_evaluations.groupby(["regime", "run"])["quality"]
        .mean()
        .unstack("regime")
        .sort_index()
    )
    assert len(run_means) == N_RUNS and list(run_means.index) == list(range(1, N_RUNS + 1))
    run_difference = run_means["Class"].to_numpy() - run_means["Global"].to_numpy()
    paired_t = stats.ttest_rel(run_means["Class"], run_means["Global"], alternative="two-sided")
    run_wilcoxon = wilcoxon_summary(
        run_means["Class"].to_numpy(), run_means["Global"].to_numpy()
    )
    mean_difference_pp = float(100 * run_difference.mean())
    sd_difference_pp = float(100 * run_difference.std(ddof=1))
    standard_error_pp = sd_difference_pp / np.sqrt(N_RUNS)
    t_critical = stats.t.ppf(1 - ALPHA / 2, df=N_RUNS - 1)
    ci_low_pp = float(mean_difference_pp - t_critical * standard_error_pp)
    ci_high_pp = float(mean_difference_pp + t_critical * standard_error_pp)
    cohens_dz = float(run_difference.mean() / run_difference.std(ddof=1))

    # 6. Saturation/tie diagnostics use the same majority-exact definition for
    # stochastic methods and the single deterministic exact flag for baselines.
    exact_method_count = majority_exact.sum(axis=1)
    all_four_count = int(exact_method_count.eq(4).sum())
    at_least_three_count = int(exact_method_count.ge(3).sum())

    output = {
        "software": {"scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
        "aggregation": "For Class GEP and Global GEP, mean quality per instance across 30 runs.",
        "friedman": {
            "n": N_INSTANCES,
            "k": k,
            "chi_square": float(friedman.statistic),
            "df": k - 1,
            "p_value": float(friedman.pvalue),
            "mean_ranks_rank_1_is_best": {key: float(value) for key, value in mean_ranks.items()},
            "iman_davenport_F": float(iman_f),
            "iman_df1": iman_df1,
            "iman_df2": iman_df2,
            "iman_p_value": float(iman_p),
        },
        "pairwise_wilcoxon_holm_family_of_6": pairwise,
        "mcnemar": {
            "table_rows_class_yes_no_columns_global_yes_no": contingency.tolist(),
            "both_exact": both_exact,
            "b_class_only": b,
            "c_global_only": c,
            "neither_exact": neither_exact,
            "discordant_total": b + c,
            "exact_binomial_used": use_exact_mcnemar,
            "statistic": float(mcnemar_result.statistic),
            "p_value": float(mcnemar_result.pvalue),
        },
        "per_family_wilcoxon_holm_family_of_4": family_tests,
        "run_level": {
            "n": N_RUNS,
            "paired_t_statistic": float(paired_t.statistic),
            "paired_t_df": N_RUNS - 1,
            "paired_t_p_value": float(paired_t.pvalue),
            "wilcoxon": run_wilcoxon,
            "mean_difference_pp": mean_difference_pp,
            "sd_difference_pp": sd_difference_pp,
            "ci_95_low_pp": ci_low_pp,
            "ci_95_high_pp": ci_high_pp,
            "cohens_dz": cohens_dz,
        },
        "tie_diagnostics": {
            "n": N_INSTANCES,
            "all_four_exact_count": all_four_count,
            "all_four_exact_pct": 100 * all_four_count / N_INSTANCES,
            "at_least_three_exact_count": at_least_three_count,
            "at_least_three_exact_pct": 100 * at_least_three_count / N_INSTANCES,
        },
    }
    print(json.dumps(output, indent=2, sort_keys=False))


if __name__ == "__main__":
    main()
