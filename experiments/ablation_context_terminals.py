"""Run 30 Global models without the C/A/B context terminals."""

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
OUTPUT = RESULTS_DIR / "ablation_context_terminals.csv"
SUMMARY_CSV = RESULTS_DIR / "ablation_context_terminals_summary.csv"
SUMMARY_JSON = RESULTS_DIR / "ablation_context_terminals_summary.json"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    campaign_started = perf_counter()
    data = load_data()
    environments = {instance.key: make_environment(instance) for instance in data.instances}
    spec = SearchSpec(terminals=("P", "W", "O", "1", "0"))
    assert spec.population_size == 72
    assert spec.tournament_size == 4
    assert spec.elite_count == 3
    assert spec.crossover_rate == 0.70
    assert spec.gene_length == 17 and np.isclose(spec.mutation_rate, 2 / 17)

    completed: dict[int, dict[str, object]] = {}
    if OUTPUT.exists():
        for row in pd.read_csv(OUTPUT).to_dict("records"):
            completed[int(row["run"])] = row
        print(f"Resuming with {len(completed)} completed runs")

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
        row: dict[str, object] = {
            "configuration": "Global context-terminal ablation",
            "run": run,
            "base_seed": BASE_SEED + run - 1,
            "seed_offset": 400_000,
            "seed": seed,
            "terminals": "P W O 1 0",
            "functions": "+ - * pdiv",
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
            f"context-ablation run {run:02d}/{N_RUNS}: seed={seed}, "
            f"test={row['test_mean_quality_pct']:.6f}%, "
            f"fit={fit_seconds:.3f}s, gene={gene}",
            flush=True,
        )

    frame = pd.DataFrame([completed[index] for index in range(1, N_RUNS + 1)])
    baseline = baseline_global_run_means()
    summary_rows: list[dict[str, object]] = []
    scope_columns = {
        "All": "test_mean_quality_pct",
        **{family: f"{family}_quality_pct" for family in FAMILIES},
    }
    for scope, column in scope_columns.items():
        variant = frame.set_index("run")[column].reindex(range(1, N_RUNS + 1))
        base_column = "overall" if scope == "All" else scope
        base = baseline[base_column].reindex(range(1, N_RUNS + 1))
        delta = variant.to_numpy() - base.to_numpy()
        paired = paired_summary(delta)
        exact_column = (
            "test_exact_rate_pct" if scope == "All" else f"{scope}_exact_rate_pct"
        )
        summary_rows.append(
            {
                "scope": scope,
                "n_runs": N_RUNS,
                "n_instances_per_run": 300 if scope == "All" else 75,
                "ablated_mean_quality_pct": float(variant.mean()),
                "ablated_sd_run_means_pct": float(variant.std(ddof=1)),
                "ablated_pooled_exact_rate_pct": float(frame[exact_column].mean()),
                "baseline_mean_quality_pct": float(base.mean()),
                "delta_ablated_minus_baseline_pp": paired["mean"],
                "delta_sd_pp": paired["sd"],
                "delta_ci95_low_pp": paired["ci95_low"],
                "delta_ci95_high_pp": paired["ci95_high"],
                "baseline_minus_ablated_pp": -paired["mean"],
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_CSV, index=False)
    family_summary = summary[summary["scope"].isin(FAMILIES)]
    largest_loss = family_summary.loc[
        family_summary["delta_ablated_minus_baseline_pp"].idxmin(), "scope"
    ]
    payload = {
        "completed": True,
        "command": ".venv/bin/python experiments/ablation_context_terminals.py",
        "campaign_wall_seconds_this_invocation": perf_counter() - campaign_started,
        "n_models": len(frame),
        "unique_simplified_expressions": int(frame["ordinary_simplification"].nunique()),
        "behaviourally_distinct_models": int(frame["behaviour_signature_sha256"].nunique()),
        "largest_family_loss": str(largest_loss),
        "seed_formula": "20,260,731 + run - 1 + 400,000",
        "summary": summary.to_dict("records"),
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps({key: value for key, value in payload.items() if key != "summary"}, indent=2))


if __name__ == "__main__":
    main()
