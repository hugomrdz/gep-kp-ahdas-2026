"""Add unary negation to the Global function set for 30 runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import stats

from common import (
    BASE_SEED,
    FAMILIES,
    N_RUNS,
    SearchSpec,
    baseline_global_run_means,
    decode_gene,
    evaluate_retained,
    evaluate_tree,
    evolve,
    load_data,
    make_environment,
    paired_summary,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("GEP_EXPERIMENT_RESULTS", HERE / "results"))
OUTPUT = RESULTS_DIR / "unary_minus.csv"
SUMMARY_CSV = RESULTS_DIR / "unary_minus_summary.csv"
SUMMARY_JSON = RESULTS_DIR / "unary_minus_summary.json"


def minw_rank_validation(gene, data, spec, environments) -> dict[str, object]:
    tree, orf = decode_gene(gene, spec)
    taus: list[float] = []
    for instance in data.holdout:
        if instance.family != "MINW":
            continue
        scores = evaluate_tree(tree, environments[instance.key], spec)
        if scores.shape != (instance.n_items,):
            scores = np.broadcast_to(scores, (instance.n_items,)).copy()
        scores = np.clip(
            np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9), -1e9, 1e9
        )
        tau = float(stats.kendalltau(scores, -instance.weights, variant="b").statistic)
        taus.append(tau)
    finite = np.asarray([value for value in taus if np.isfinite(value)], dtype=float)
    return {
        "contains_neg_in_orf": "~" in gene[:orf],
        "minw_tau_b_finite_instances": int(finite.size),
        "minw_mean_tau_b_vs_negative_weight": float(finite.mean()) if finite.size else float("nan"),
        "minw_min_tau_b_vs_negative_weight": float(finite.min()) if finite.size else float("nan"),
        "minw_max_tau_b_vs_negative_weight": float(finite.max()) if finite.size else float("nan"),
        # A model is counted as ascending-weight only if tau_b is exactly one
        # (within floating tolerance) on every one of the 75 MINW holdouts.
        "ascending_weight_on_all_minw": bool(
            finite.size == 75 and np.isclose(finite, 1.0, atol=1e-12, rtol=0).all()
        ),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    data = load_data()
    environments = {instance.key: make_environment(instance) for instance in data.instances}
    spec = SearchSpec(include_neg=True)
    assert spec.functions == ("+", "-", "*", "/", "~")
    assert spec.max_arity == 2 and spec.tail_length == 9 and spec.gene_length == 17
    assert np.isclose(spec.mutation_rate, 2 / 17)
    completed: dict[int, dict[str, object]] = {}
    if OUTPUT.exists():
        completed = {
            int(row["run"]): row for row in pd.read_csv(OUTPUT).to_dict("records")
        }
    for run in range(1, N_RUNS + 1):
        if run in completed:
            continue
        run_started = perf_counter()
        seed = BASE_SEED + run - 1 + 400_000
        fit_started = perf_counter()
        gene, history = evolve(data.train, seed, data, spec, environments)
        fit_seconds = perf_counter() - fit_started
        eval_started = perf_counter()
        metrics, signature = evaluate_retained(gene, data, spec, environments)
        rank_metrics = minw_rank_validation(gene, data, spec, environments)
        evaluation_seconds = perf_counter() - eval_started
        row: dict[str, object] = {
            "configuration": "Global with unary negation",
            "run": run,
            "base_seed": BASE_SEED + run - 1,
            "seed_offset": 400_000,
            "seed": seed,
            "functions": "+ - * pdiv neg",
            "neg_genotype_symbol": "~",
            "head_length": 8,
            "tail_length": spec.tail_length,
            "gene_length": spec.gene_length,
            "population": spec.population_size,
            "generation_cap": spec.generations,
            "final_generation": int(history["generation"].iloc[-1]),
            "tournament": spec.tournament_size,
            "elites": spec.elite_count,
            "crossover_rate": spec.crossover_rate,
            "mutation_rate_per_locus": spec.mutation_rate,
            "q10_weight": spec.q10_weight,
            "parsimony_weight": spec.parsimony_weight,
            "training_mean_quality_pct": 100 * float(history["mean_quality"].iloc[-1]),
            **metrics,
            **rank_metrics,
            "behaviour_signature_sha256": signature,
            "fit_seconds": fit_seconds,
            "evaluation_seconds": evaluation_seconds,
            "run_wall_seconds": perf_counter() - run_started,
        }
        completed[run] = row
        pd.DataFrame([completed[index] for index in sorted(completed)]).to_csv(
            OUTPUT, index=False
        )
        print(
            f"unary-minus run {run:02d}/{N_RUNS}: test={row['test_mean_quality_pct']:.6f}%, "
            f"neg={row['contains_neg_in_orf']}, tau={row['minw_mean_tau_b_vs_negative_weight']:.5f}, "
            f"fit={fit_seconds:.2f}s, gene={gene}",
            flush=True,
        )

    frame = pd.DataFrame([completed[index] for index in range(1, N_RUNS + 1)])
    baseline = baseline_global_run_means()
    summaries: list[dict[str, object]] = []
    for scope, column in {
        "All": "test_mean_quality_pct",
        **{family: f"{family}_quality_pct" for family in FAMILIES},
    }.items():
        variant = frame.set_index("run")[column].reindex(range(1, N_RUNS + 1))
        base = baseline["overall" if scope == "All" else scope].reindex(
            range(1, N_RUNS + 1)
        )
        paired = paired_summary(base.to_numpy() - variant.to_numpy())
        exact_column = "test_exact_rate_pct" if scope == "All" else f"{scope}_exact_rate_pct"
        summaries.append(
            {
                "scope": scope,
                "mean_quality_pct": float(variant.mean()),
                "sd_run_means_pct": float(variant.std(ddof=1)),
                "pooled_exact_rate_pct": float(frame[exact_column].mean()),
                "baseline_minus_variant_mean_pp": paired["mean"],
                "baseline_minus_variant_sd_pp": paired["sd"],
                "baseline_minus_variant_ci95_low_pp": paired["ci95_low"],
                "baseline_minus_variant_ci95_high_pp": paired["ci95_high"],
            }
        )
    summary = pd.DataFrame(summaries)
    summary.to_csv(SUMMARY_CSV, index=False)
    payload = {
        "completed": True,
        "command": ".venv/bin/python experiments/unary_minus.py",
        "campaign_wall_seconds": perf_counter() - started,
        "n_models": len(frame),
        "tail_rule": "t = 8(2 - 1) + 1 = 9",
        "models_with_neg_in_executable_orf": int(frame["contains_neg_in_orf"].sum()),
        "models_ascending_weight_on_all_75_minw": int(
            frame["ascending_weight_on_all_minw"].sum()
        ),
        "ascending_weight_definition": "Kendall tau_b(scores, -raw_weight) == 1 on all 75 MINW holdouts",
        "distinct_simplified_expressions": int(frame["ordinary_simplification"].nunique()),
        "behaviourally_distinct_models": int(frame["behaviour_signature_sha256"].nunique()),
        "mean_orf": float(frame["orf"].mean()),
        "seed_formula": "20,260,731 + run - 1 + 400,000",
        "summary": summary.to_dict("records"),
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps({key: value for key, value in payload.items() if key != "summary"}, indent=2))


if __name__ == "__main__":
    main()
