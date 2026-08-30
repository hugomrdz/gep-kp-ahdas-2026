"""Repeat all 30 Global seeds at 100 and 200 generations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from common import (
    BASE_SEED,
    FAMILIES,
    N_RUNS,
    SearchSpec,
    baseline_global_run_means,
    evaluate_retained,
    evolve,
    load_data,
    make_environment,
    paired_summary,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("GEP_EXPERIMENT_RESULTS", HERE / "results"))
BUDGETS = (100, 200)


def run_budget(
    budget: int,
    data,
    environments,
) -> dict[str, object]:
    output = RESULTS_DIR / f"budget_{budget}.csv"
    summary_csv = RESULTS_DIR / f"budget_{budget}_summary.csv"
    summary_json = RESULTS_DIR / f"budget_{budget}_summary.json"
    spec = SearchSpec(generations=budget)
    assert spec.population_size == 72 and spec.tournament_size == 4
    assert spec.elite_count == 3 and spec.crossover_rate == 0.70
    assert spec.gene_length == 17 and np.isclose(spec.mutation_rate, 2 / 17)

    completed: dict[int, dict[str, object]] = {}
    if output.exists():
        completed = {
            int(row["run"]): row for row in pd.read_csv(output).to_dict("records")
        }
        print(f"budget-{budget}: resuming with {len(completed)} runs", flush=True)
    invocation_started = perf_counter()
    for run in range(1, N_RUNS + 1):
        if run in completed:
            continue
        run_started = perf_counter()
        seed = BASE_SEED + run - 1 + 400_000
        fit_started = perf_counter()
        gene, history = evolve(data.train, seed, data, spec, environments)
        fit_seconds = perf_counter() - fit_started
        evaluation_started = perf_counter()
        metrics, signature = evaluate_retained(gene, data, spec, environments)
        evaluation_seconds = perf_counter() - evaluation_started
        final_generation = int(history["generation"].iloc[-1])
        reference_generation = max(0, budget - 10)
        if final_generation >= reference_generation:
            reference_fitness = float(
                history.loc[
                    history["generation"].eq(reference_generation), "best_fitness"
                ].iloc[0]
            )
            final_window = history[history["generation"].gt(reference_generation)]
            improving_last_ten = bool(
                (final_window["best_fitness"] > reference_fitness + 1e-12).any()
            )
        else:
            reference_fitness = float("nan")
            improving_last_ten = False
        improvements = history["best_fitness"].diff().fillna(0).gt(1e-12)
        last_improvement = (
            int(history.loc[improvements, "generation"].max())
            if improvements.any()
            else 0
        )
        row: dict[str, object] = {
            "configuration": f"Global {budget}-generation budget",
            "run": run,
            "base_seed": BASE_SEED + run - 1,
            "seed_offset": 400_000,
            "seed": seed,
            "population": spec.population_size,
            "generation_cap": budget,
            "final_generation": final_generation,
            "tournament": spec.tournament_size,
            "elites": spec.elite_count,
            "crossover_rate": spec.crossover_rate,
            "mutation_rate_per_locus": spec.mutation_rate,
            "q10_weight": spec.q10_weight,
            "parsimony_weight": spec.parsimony_weight,
            "training_mean_quality_pct": 100 * float(history["mean_quality"].iloc[-1]),
            "best_fitness_at_budget_minus_10": reference_fitness,
            "final_best_fitness": float(history["best_fitness"].iloc[-1]),
            "improved_in_last_10_generations": improving_last_ten,
            "last_improvement_generation": last_improvement,
            **metrics,
            "behaviour_signature_sha256": signature,
            "fit_seconds": fit_seconds,
            "evaluation_seconds": evaluation_seconds,
            "run_wall_seconds": perf_counter() - run_started,
        }
        completed[run] = row
        pd.DataFrame([completed[index] for index in sorted(completed)]).to_csv(
            output, index=False
        )
        print(
            f"budget-{budget} run {run:02d}/{N_RUNS}: "
            f"test={row['test_mean_quality_pct']:.6f}%, "
            f"last_improve={last_improvement}, fit={fit_seconds:.2f}s, gene={gene}",
            flush=True,
        )

    frame = pd.DataFrame([completed[index] for index in range(1, N_RUNS + 1)])
    baseline = baseline_global_run_means()
    scopes = {"All": "test_mean_quality_pct", **{f: f"{f}_quality_pct" for f in FAMILIES}}
    summaries: list[dict[str, object]] = []
    for scope, column in scopes.items():
        variant = frame.set_index("run")[column].reindex(range(1, N_RUNS + 1))
        base = baseline["overall" if scope == "All" else scope].reindex(
            range(1, N_RUNS + 1)
        )
        baseline_minus_variant = base.to_numpy() - variant.to_numpy()
        paired = paired_summary(baseline_minus_variant)
        exact_column = "test_exact_rate_pct" if scope == "All" else f"{scope}_exact_rate_pct"
        summaries.append(
            {
                "budget": budget,
                "scope": scope,
                "n_runs": N_RUNS,
                "n_instances_per_run": 300 if scope == "All" else 75,
                "mean_quality_pct": float(variant.mean()),
                "sd_run_means_pct": float(variant.std(ddof=1)),
                "pooled_exact_rate_pct": float(frame[exact_column].mean()),
                "baseline_minus_variant_mean_pp": paired["mean"],
                "baseline_minus_variant_sd_pp": paired["sd"],
                "baseline_minus_variant_ci95_low_pp": paired["ci95_low"],
                "baseline_minus_variant_ci95_high_pp": paired["ci95_high"],
            }
        )
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(summary_csv, index=False)
    payload = {
        "completed": True,
        "budget": budget,
        "command": f".venv/bin/python experiments/budget_100_200.py (budget {budget} phase)",
        "campaign_wall_seconds_this_invocation": perf_counter() - invocation_started,
        "n_models": len(frame),
        "models_ending_at_cap": int(frame["final_generation"].eq(budget).sum()),
        "models_improving_last_10": int(frame["improved_in_last_10_generations"].sum()),
        "distinct_simplified_expressions": int(frame["ordinary_simplification"].nunique()),
        "behaviourally_distinct_models": int(frame["behaviour_signature_sha256"].nunique()),
        "mean_orf": float(frame["orf"].mean()),
        "seed_formula": "20,260,731 + run - 1 + 400,000",
        "summary": summary_frame.to_dict("records"),
    }
    summary_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(summary_frame.to_string(index=False), flush=True)
    print(json.dumps({k: v for k, v in payload.items() if k != "summary"}, indent=2), flush=True)
    return payload


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    data = load_data()
    environments = {instance.key: make_environment(instance) for instance in data.instances}
    reports = [run_budget(budget, data, environments) for budget in BUDGETS]
    print(
        json.dumps(
            {
                "completed": True,
                "budgets": list(BUDGETS),
                "total_command_wall_seconds": perf_counter() - started,
                "per_budget": [
                    {
                        "budget": report["budget"],
                        "n_models": report["n_models"],
                        "wall_seconds": report["campaign_wall_seconds_this_invocation"],
                    }
                    for report in reports
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
