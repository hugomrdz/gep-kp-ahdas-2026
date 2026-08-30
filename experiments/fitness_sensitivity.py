"""Evaluate four fitness-weight settings for Class and Global GEP."""

from __future__ import annotations

import hashlib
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
    decode_gene,
    evolve,
    load_data,
    make_environment,
    pack,
    paired_summary,
)


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("GEP_EXPERIMENT_RESULTS", HERE / "results"))
SUMMARY_OUTPUT = RESULTS_DIR / "fitness_sensitivity.csv"
MODEL_OUTPUT = RESULTS_DIR / "fitness_sensitivity_models.csv"
RUN_SUMMARY = RESULTS_DIR / "fitness_sensitivity_run_summary.json"

BASELINE_ID = "baseline_q10_0.05_parsimony_1e-5"
VARIANTS = (
    ("q10_0.00_parsimony_1e-5", 0.00, 1e-5),
    ("q10_0.10_parsimony_1e-5", 0.10, 1e-5),
    ("q10_0.05_parsimony_0", 0.05, 0.0),
    ("q10_0.05_parsimony_1e-4", 0.05, 1e-4),
)


def digest(parts: list[str]) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def evaluate_cases(gene, cases, data, spec, environments) -> dict[str, object]:
    tree, _ = decode_gene(gene, spec)
    qualities: list[float] = []
    exact: list[bool] = []
    selections: list[str] = []
    for instance in cases:
        profit, weight, selected = pack(instance, tree, spec, environments)
        optimum = data.optimum[instance.key]
        assert weight <= instance.capacity and profit <= optimum
        qualities.append(profit / optimum)
        exact.append(profit == optimum)
        selections.append(
            f"{instance.family}:{instance.name}:" + ",".join(map(str, selected))
        )
    return {
        "mean_quality_pct": 100 * float(np.mean(qualities)),
        "exact_rate_pct": 100 * float(np.mean(exact)),
        "signature": digest(selections),
    }


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    result = series.astype(str).str.lower().map({"true": True, "false": False})
    if result.isna().any():
        raise ValueError("Unrecognized boolean")
    return result.astype(bool)


def baseline_model_rows() -> list[dict[str, object]]:
    models = pd.read_csv(ROOT / "results" / "gep_generalization_models.csv")
    evaluations = pd.read_csv(
        ROOT / "results" / "gep_generalization_evaluations.csv"
    )
    evaluations["exact"] = as_bool(evaluations["exact"])
    models = models[models["regime"].isin(["Class", "Global"])]
    holdout = evaluations[
        evaluations["regime"].isin(["Class", "Global"])
        & evaluations["scope"].eq("balanced-holdout")
    ]
    rows: list[dict[str, object]] = []
    for model in models.itertuples(index=False):
        subset = holdout[holdout["model_id"].eq(model.model_id)].copy()
        row: dict[str, object] = {
            "setting_id": BASELINE_ID,
            "is_stored_baseline": True,
            "q10_weight": 0.05,
            "parsimony_weight": 1e-5,
            "regime": str(model.regime),
            "run": int(model.run),
            "training_class": str(model.training_class),
            "seed": int(model.seed),
            "gene": str(model.gene),
            "orf": int(model.orf),
            "expression": str(model.expression),
            "ordinary_simplification": str(model.ordinary_simplification),
            "final_generation": int(model.generations),
            "training_mean_quality_pct": 100 * float(model.training_mean_quality),
            "fit_seconds": float(model.elapsed_seconds),
            "evaluation_seconds": float("nan"),
            "run_wall_seconds": float("nan"),
        }
        if model.regime == "Class":
            family = str(model.training_class)
            assert len(subset) == 75 and subset["class"].eq(family).all()
            row[f"{family}_quality_pct"] = 100 * float(subset["quality"].mean())
            row[f"{family}_exact_rate_pct"] = 100 * float(subset["exact"].mean())
            ordered = subset.sort_values(["class", "instance"])
            row[f"signature_{family}"] = digest(
                [
                    f"{record['class']}:{record['instance']}:{record['selected_items']}"
                    for _, record in ordered.iterrows()
                ]
            )
        else:
            assert len(subset) == 300
            row["test_mean_quality_pct"] = 100 * float(subset["quality"].mean())
            row["test_exact_rate_pct"] = 100 * float(subset["exact"].mean())
            all_parts: list[str] = []
            for family in FAMILIES:
                family_rows = subset[subset["class"].eq(family)].sort_values("instance")
                row[f"{family}_quality_pct"] = 100 * float(family_rows["quality"].mean())
                row[f"{family}_exact_rate_pct"] = 100 * float(family_rows["exact"].mean())
                parts = [
                    f"{record['class']}:{record['instance']}:{record['selected_items']}"
                    for _, record in family_rows.iterrows()
                ]
                row[f"signature_{family}"] = digest(parts)
                all_parts.extend(parts)
            row["signature_all"] = digest(all_parts)
        rows.append(row)
    assert len(rows) == 150
    return rows


def model_key(row: dict[str, object]) -> tuple[str, str, int, str]:
    return (
        str(row["setting_id"]),
        str(row["regime"]),
        int(row["run"]),
        str(row["training_class"]),
    )


def run_variants(data, environments) -> tuple[pd.DataFrame, dict[str, float], float]:
    if MODEL_OUTPUT.exists():
        existing_rows = pd.read_csv(MODEL_OUTPUT).to_dict("records")
    else:
        existing_rows = baseline_model_rows()
        pd.DataFrame(existing_rows).to_csv(MODEL_OUTPUT, index=False)
    completed = {model_key(row): row for row in existing_rows}
    phase_times: dict[str, float] = {}
    command_started = perf_counter()
    for setting_id, q10_weight, parsimony_weight in VARIANTS:
        phase_started = perf_counter()
        spec = SearchSpec(q10_weight=q10_weight, parsimony_weight=parsimony_weight)
        assert spec.population_size == 72 and spec.tournament_size == 4
        assert spec.elite_count == 3 and spec.crossover_rate == 0.70
        assert spec.gene_length == 17 and np.isclose(spec.mutation_rate, 2 / 17)
        for run in range(1, N_RUNS + 1):
            run_started = perf_counter()
            run_rows: list[dict[str, object]] = []
            for family_index, family in enumerate(FAMILIES):
                key = (setting_id, "Class", run, family)
                if key in completed:
                    continue
                cases = [
                    instance
                    for instance in data.train
                    if instance.family == family
                ]
                seed = BASE_SEED + run - 1 + 200_000 + family_index * 1009
                fit_started = perf_counter()
                gene, history = evolve(cases, seed, data, spec, environments)
                fit_seconds = perf_counter() - fit_started
                eval_started = perf_counter()
                heldout_cases = [x for x in data.holdout if x.family == family]
                metrics = evaluate_cases(gene, heldout_cases, data, spec, environments)
                evaluation_seconds = perf_counter() - eval_started
                final = history.iloc[-1]
                row: dict[str, object] = {
                    "setting_id": setting_id,
                    "is_stored_baseline": False,
                    "q10_weight": q10_weight,
                    "parsimony_weight": parsimony_weight,
                    "regime": "Class",
                    "run": run,
                    "training_class": family,
                    "seed": seed,
                    "gene": gene,
                    "orf": int(final["orf"]),
                    "expression": str(final["expression"]),
                    "ordinary_simplification": str(final["simplification"]),
                    "final_generation": int(final["generation"]),
                    "training_mean_quality_pct": 100 * float(final["mean_quality"]),
                    f"{family}_quality_pct": metrics["mean_quality_pct"],
                    f"{family}_exact_rate_pct": metrics["exact_rate_pct"],
                    f"signature_{family}": metrics["signature"],
                    "fit_seconds": fit_seconds,
                    "evaluation_seconds": evaluation_seconds,
                    "run_wall_seconds": float("nan"),
                }
                completed[key] = row
                run_rows.append(row)

            global_key = (setting_id, "Global", run, "DEF+MAXP+MAXPW+MINW")
            if global_key not in completed:
                seed = BASE_SEED + run - 1 + 400_000
                fit_started = perf_counter()
                gene, history = evolve(data.train, seed, data, spec, environments)
                fit_seconds = perf_counter() - fit_started
                eval_started = perf_counter()
                family_metrics = {
                    family: evaluate_cases(
                        gene,
                        [instance for instance in data.holdout if instance.family == family],
                        data,
                        spec,
                        environments,
                    )
                    for family in FAMILIES
                }
                evaluation_seconds = perf_counter() - eval_started
                final = history.iloc[-1]
                row = {
                    "setting_id": setting_id,
                    "is_stored_baseline": False,
                    "q10_weight": q10_weight,
                    "parsimony_weight": parsimony_weight,
                    "regime": "Global",
                    "run": run,
                    "training_class": "DEF+MAXP+MAXPW+MINW",
                    "seed": seed,
                    "gene": gene,
                    "orf": int(final["orf"]),
                    "expression": str(final["expression"]),
                    "ordinary_simplification": str(final["simplification"]),
                    "final_generation": int(final["generation"]),
                    "training_mean_quality_pct": 100 * float(final["mean_quality"]),
                    "test_mean_quality_pct": float(
                        np.mean([family_metrics[f]["mean_quality_pct"] for f in FAMILIES])
                    ),
                    "test_exact_rate_pct": float(
                        np.mean([family_metrics[f]["exact_rate_pct"] for f in FAMILIES])
                    ),
                    "signature_all": digest(
                        [str(family_metrics[f]["signature"]) for f in FAMILIES]
                    ),
                    "fit_seconds": fit_seconds,
                    "evaluation_seconds": evaluation_seconds,
                    "run_wall_seconds": float("nan"),
                }
                for family in FAMILIES:
                    row[f"{family}_quality_pct"] = family_metrics[family]["mean_quality_pct"]
                    row[f"{family}_exact_rate_pct"] = family_metrics[family]["exact_rate_pct"]
                    row[f"signature_{family}"] = family_metrics[family]["signature"]
                completed[global_key] = row
                run_rows.append(row)

            run_wall = perf_counter() - run_started
            for row in run_rows:
                row["run_wall_seconds"] = run_wall
                completed[model_key(row)] = row
            pd.DataFrame(list(completed.values())).sort_values(
                ["setting_id", "regime", "training_class", "run"]
            ).to_csv(MODEL_OUTPUT, index=False)
            print(
                f"fitness-sensitivity {setting_id} run {run:02d}/{N_RUNS}: "
                f"models={len(run_rows)}, wall={run_wall:.2f}s",
                flush=True,
            )
        phase_times[setting_id] = perf_counter() - phase_started
        print(f"fitness-sensitivity phase {setting_id} seconds={phase_times[setting_id]:.3f}", flush=True)
    frame = pd.DataFrame(list(completed.values())).sort_values(
        ["setting_id", "regime", "training_class", "run"]
    )
    frame.to_csv(MODEL_OUTPUT, index=False)
    return frame, phase_times, perf_counter() - command_started


def build_system_records(models: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for setting_id in [BASELINE_ID, *(row[0] for row in VARIANTS)]:
        setting = models[models["setting_id"].eq(setting_id)]
        assert len(setting) == 150
        for run in range(1, N_RUNS + 1):
            class_rows = setting[
                setting["regime"].eq("Class") & setting["run"].eq(run)
            ].set_index("training_class")
            global_row = setting[
                setting["regime"].eq("Global") & setting["run"].eq(run)
            ].iloc[0]
            class_record: dict[str, object] = {
                "setting_id": setting_id,
                "regime": "Class",
                "run": run,
                "All_quality_pct": float(
                    np.mean([class_rows.loc[f, f"{f}_quality_pct"] for f in FAMILIES])
                ),
                "All_exact_rate_pct": float(
                    np.mean([class_rows.loc[f, f"{f}_exact_rate_pct"] for f in FAMILIES])
                ),
                "signature_All": digest(
                    [str(class_rows.loc[f, f"signature_{f}"]) for f in FAMILIES]
                ),
                "orf_All": float(class_rows["orf"].mean()),
                "expression_All": " | ".join(
                    f"{f}:{class_rows.loc[f, 'ordinary_simplification']}" for f in FAMILIES
                ),
            }
            for family in FAMILIES:
                class_record[f"{family}_quality_pct"] = float(
                    class_rows.loc[family, f"{family}_quality_pct"]
                )
                class_record[f"{family}_exact_rate_pct"] = float(
                    class_rows.loc[family, f"{family}_exact_rate_pct"]
                )
                class_record[f"signature_{family}"] = str(
                    class_rows.loc[family, f"signature_{family}"]
                )
                class_record[f"orf_{family}"] = float(class_rows.loc[family, "orf"])
                class_record[f"expression_{family}"] = str(
                    class_rows.loc[family, "ordinary_simplification"]
                )
            records.append(class_record)
            global_record: dict[str, object] = {
                "setting_id": setting_id,
                "regime": "Global",
                "run": run,
                "All_quality_pct": float(global_row["test_mean_quality_pct"]),
                "All_exact_rate_pct": float(global_row["test_exact_rate_pct"]),
                "signature_All": str(global_row["signature_all"]),
                "orf_All": float(global_row["orf"]),
                "expression_All": str(global_row["ordinary_simplification"]),
            }
            for family in FAMILIES:
                global_record[f"{family}_quality_pct"] = float(global_row[f"{family}_quality_pct"])
                global_record[f"{family}_exact_rate_pct"] = float(global_row[f"{family}_exact_rate_pct"])
                global_record[f"signature_{family}"] = str(global_row[f"signature_{family}"])
                global_record[f"orf_{family}"] = float(global_row["orf"])
                global_record[f"expression_{family}"] = str(
                    global_row["ordinary_simplification"]
                )
            records.append(global_record)
    return pd.DataFrame(records)


def summarize(models: pd.DataFrame) -> pd.DataFrame:
    systems = build_system_records(models)
    baseline = systems[systems["setting_id"].eq(BASELINE_ID)].set_index(
        ["regime", "run"]
    ).sort_index()
    rows: list[dict[str, object]] = []
    order = [BASELINE_ID, *(row[0] for row in VARIANTS)]
    for setting_id in order:
        setting = systems[systems["setting_id"].eq(setting_id)]
        model_setting = models[models["setting_id"].eq(setting_id)]
        q10 = float(model_setting["q10_weight"].iloc[0])
        pars = float(model_setting["parsimony_weight"].iloc[0])
        for regime in ("Class", "Global"):
            subset = setting[setting["regime"].eq(regime)].sort_values("run")
            for scope in ("All", *FAMILIES):
                quality = subset[f"{scope}_quality_pct"].to_numpy(float)
                exact = subset[f"{scope}_exact_rate_pct"].to_numpy(float)
                base = baseline.loc[(regime,), f"{scope}_quality_pct"].sort_index().to_numpy(float)
                paired = paired_summary(base - quality)
                expressions = subset[f"expression_{scope}"].astype(str)
                counts = expressions.value_counts()
                maximum = int(counts.max())
                modal = sorted(counts[counts.eq(maximum)].index.astype(str))[0]
                rows.append(
                    {
                        "setting_id": setting_id,
                        "is_baseline": setting_id == BASELINE_ID,
                        "q10_weight": q10,
                        "parsimony_weight": pars,
                        "regime": regime,
                        "scope": scope,
                        "n_runs": N_RUNS,
                        "n_instances_per_run": 300 if scope == "All" else 75,
                        "mean_test_quality_pct": float(quality.mean()),
                        "sd_run_means_pct": float(quality.std(ddof=1)),
                        "pooled_exact_rate_pct": float(exact.mean()),
                        "baseline_minus_variant_mean_pp": paired["mean"],
                        "baseline_minus_variant_sd_pp": paired["sd"],
                        "baseline_minus_variant_ci95_low_pp": paired["ci95_low"],
                        "baseline_minus_variant_ci95_high_pp": paired["ci95_high"],
                        "most_frequent_expression": modal,
                        "most_frequent_expression_count": maximum,
                        "distinct_expressions": int(expressions.nunique()),
                        "behaviourally_distinct_systems": int(
                            subset[f"signature_{scope}"].nunique()
                        ),
                        "mean_orf": float(subset[f"orf_{scope}"].mean()),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(SUMMARY_OUTPUT, index=False)
    return result


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    full_started = perf_counter()
    data = load_data()
    environments = {instance.key: make_environment(instance) for instance in data.instances}
    models, phase_times, evolution_seconds = run_variants(data, environments)
    assert len(models) == 750
    summary = summarize(models)
    payload = {
        "completed": True,
        "command": ".venv/bin/python experiments/fitness_sensitivity.py",
        "total_wall_seconds": perf_counter() - full_started,
        "evolution_and_checkpoint_seconds": evolution_seconds,
        "phase_wall_seconds": phase_times,
        "stored_baseline_models": 150,
        "new_models": 600,
        "summary_rows": len(summary),
        "seed_scheme": {
            "base": "20,260,731 + run - 1",
            "Class": "+ 200,000 + 1009*k (k=0..3)",
            "Global": "+ 400,000",
        },
    }
    RUN_SUMMARY.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(summary[summary["scope"].eq("All")].to_string(index=False))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
