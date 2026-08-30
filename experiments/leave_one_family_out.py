"""Run 30 leave-one-family-out Global models for each held-out family."""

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
EXPRESSIONS = RESULTS_DIR / "leave_one_family_out_expressions.csv"
COMBINED_SUMMARY = RESULTS_DIR / "leave_one_family_out_summary.csv"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    command_started = perf_counter()
    data = load_data()
    environments = {instance.key: make_environment(instance) for instance in data.instances}
    spec = SearchSpec()
    assert spec.population_size == 72 and spec.tournament_size == 4
    assert spec.elite_count == 3 and spec.crossover_rate == 0.70
    assert spec.gene_length == 17 and np.isclose(spec.mutation_rate, 2 / 17)
    baseline = baseline_global_run_means()
    combined_rows: list[dict[str, object]] = []
    all_expression_rows: list[dict[str, object]] = []
    phase_times: dict[str, float] = {}

    for family_index, held_out in enumerate(FAMILIES):
        phase_started = perf_counter()
        output = RESULTS_DIR / f"leave_one_family_out_{held_out}.csv"
        summary_path = RESULTS_DIR / f"leave_one_family_out_{held_out}_summary.csv"
        json_path = RESULTS_DIR / f"leave_one_family_out_{held_out}_summary.json"
        training = [instance for instance in data.train if instance.family != held_out]
        assert len(training) == 75
        seed_offset = 400_000 + 1009 * (family_index + 1)
        completed: dict[int, dict[str, object]] = {}
        if output.exists():
            completed = {
                int(row["run"]): row for row in pd.read_csv(output).to_dict("records")
            }
            print(f"leave-one-family-out-{held_out}: resuming {len(completed)} runs", flush=True)
        for run in range(1, N_RUNS + 1):
            if run in completed:
                continue
            run_started = perf_counter()
            seed = BASE_SEED + run - 1 + seed_offset
            fit_started = perf_counter()
            gene, history = evolve(training, seed, data, spec, environments)
            fit_seconds = perf_counter() - fit_started
            evaluation_started = perf_counter()
            metrics, signature = evaluate_retained(gene, data, spec, environments)
            evaluation_seconds = perf_counter() - evaluation_started
            seen_quality = float(
                np.mean(
                    [
                        metrics[f"{family}_quality_pct"]
                        for family in FAMILIES
                        if family != held_out
                    ]
                )
            )
            row: dict[str, object] = {
                "configuration": f"Leave-one-family-out {held_out}",
                "held_out_family": held_out,
                "run": run,
                "base_seed": BASE_SEED + run - 1,
                "seed_offset": seed_offset,
                "seed": seed,
                "training_families": "+".join(f for f in FAMILIES if f != held_out),
                "training_instances": len(training),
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
                "held_out_quality_pct": metrics[f"{held_out}_quality_pct"],
                "held_out_exact_rate_pct": metrics[f"{held_out}_exact_rate_pct"],
                "seen_families_quality_pct": seen_quality,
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
                f"leave-one-family-out-{held_out} run {run:02d}/{N_RUNS}: "
                f"H={row['held_out_quality_pct']:.6f}%, "
                f"seen={seen_quality:.6f}%, fit={fit_seconds:.2f}s, gene={gene}",
                flush=True,
            )

        frame = pd.DataFrame([completed[index] for index in range(1, N_RUNS + 1)])
        scope_rows: list[dict[str, object]] = []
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
            scope_rows.append(
                {
                    "held_out_family": held_out,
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
        pd.DataFrame(scope_rows).to_csv(summary_path, index=False)
        counts = frame["ordinary_simplification"].value_counts()
        modal_count = int(counts.max())
        modal_expression = sorted(counts[counts.eq(modal_count)].index.astype(str))[0]
        combined_rows.append(
            {
                "held_out_family": held_out,
                "held_out_mean_quality_pct": float(frame["held_out_quality_pct"].mean()),
                "held_out_sd_run_means_pct": float(frame["held_out_quality_pct"].std(ddof=1)),
                "seen_families_mean_quality_pct": float(frame["seen_families_quality_pct"].mean()),
                "seen_families_sd_run_means_pct": float(frame["seen_families_quality_pct"].std(ddof=1)),
                "held_out_pooled_exact_rate_pct": float(frame["held_out_exact_rate_pct"].mean()),
                "most_frequent_expression": modal_expression,
                "most_frequent_expression_count": modal_count,
                "behaviourally_distinct_models": int(frame["behaviour_signature_sha256"].nunique()),
                "seed_offset": seed_offset,
            }
        )
        all_expression_rows.extend(
            frame[
                [
                    "held_out_family",
                    "run",
                    "base_seed",
                    "seed_offset",
                    "seed",
                    "gene",
                    "orf",
                    "expression",
                    "ordinary_simplification",
                ]
            ].to_dict("records")
        )
        phase_times[held_out] = perf_counter() - phase_started
        payload = {
            "completed": True,
            "held_out_family": held_out,
            "n_models": len(frame),
            "seed_formula": f"20,260,731 + run - 1 + {seed_offset:,}",
            "phase_wall_seconds_this_invocation": phase_times[held_out],
            "distinct_simplified_expressions": int(frame["ordinary_simplification"].nunique()),
            "behaviourally_distinct_models": int(frame["behaviour_signature_sha256"].nunique()),
            "mean_orf": float(frame["orf"].mean()),
            "scope_summary": scope_rows,
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        # Persist expressions separately from performance summaries.
        pd.DataFrame(all_expression_rows).to_csv(EXPRESSIONS, index=False)
        pd.DataFrame(combined_rows).to_csv(COMBINED_SUMMARY, index=False)
        print(json.dumps({k: v for k, v in payload.items() if k != "scope_summary"}, indent=2))

    final = {
        "completed": True,
        "command": ".venv/bin/python experiments/leave_one_family_out.py",
        "total_command_wall_seconds": perf_counter() - command_started,
        "phase_wall_seconds": phase_times,
        "seed_offsets": {
            family: 400_000 + 1009 * (index + 1)
            for index, family in enumerate(FAMILIES)
        },
    }
    (RESULTS_DIR / "leave_one_family_out_run_summary.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame(combined_rows).to_string(index=False))
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
