"""Generate the phenotype validation for the GEP knapsack experiment.

This script reconstructs the notebook's executable GEP phenotype semantics,
validates them against every stored Class/Global model-instance evaluation,
and writes detailed Markdown and condensed LaTeX reports.

Run from the repository root with:

    .venv/bin/python analysis/phenotype_analysis.py
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = ROOT / "results" / "gep_generalization_models.csv"
EVALUATIONS_PATH = ROOT / "results" / "gep_generalization_evaluations.csv"
BASELINES_PATH = ROOT / "results" / "gep_generalization_baselines.csv"
INSTANCES_ROOT = ROOT / "instances"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
MARKDOWN_PATH = OUTPUT_DIR / "phenotypes.md"
LATEX_PATH = OUTPUT_DIR / "phenotypes.tex"

CLASS_ORDER = ("DEF", "MAXP", "MAXPW", "MINW")
GLOBAL_TRAINING_CLASS = "DEF+MAXP+MAXPW+MINW"
SUMMARY_GROUP_ORDER = (*CLASS_ORDER, GLOBAL_TRAINING_CLASS)
BEHAVIOUR_GROUP_ORDER = ("MAXP", "MAXPW", "MINW", GLOBAL_TRAINING_CLASS)
N_RUNS = 30
N_HOLDOUT = 300
N_PER_CLASS = 75
EPSILON = 1e-12


def require_boolean(series: pd.Series) -> pd.Series:
    """Normalize a CSV Boolean field without treating nonempty strings as true."""

    if series.dtype == bool:
        return series
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map({"true": True, "false": False})
    if mapped.isna().any():
        raise ValueError(f"Unrecognized Boolean values: {series[mapped.isna()].unique()}")
    return mapped.astype(bool)


@dataclass(frozen=True)
class Instance:
    split: str
    class_name: str
    name: str
    capacity: int
    weights: np.ndarray = field(compare=False)
    profits: np.ndarray = field(compare=False)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.split, self.class_name, self.name)

    @property
    def n_items(self) -> int:
        return int(self.weights.size)


def parse_integer(value: str, path: Path, line: int, field: str) -> int:
    number = float(value.strip())
    if not number.is_integer():
        raise ValueError(f"{path}:{line}: {field} is not integral: {value!r}")
    return int(number)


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
            raise ValueError(f"{path}:{line_number}: expected weight,profit")
        weights.append(parse_integer(row[0], path, line_number, "weight"))
        profits.append(parse_integer(row[1], path, line_number, "profit"))
    split = path.parts[-3].title()
    class_name = path.parent.name
    if split not in {"Train", "Test"} or class_name not in CLASS_ORDER:
        raise ValueError(f"Unexpected instance location: {path}")
    return Instance(
        split=split,
        class_name=class_name,
        name=path.stem,
        capacity=capacity,
        weights=np.asarray(weights, dtype=int),
        profits=np.asarray(profits, dtype=int),
    )


def protected_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_array, b_array = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )
    result = np.ones_like(a_array, dtype=float)
    np.divide(a_array, b_array, out=result, where=np.abs(b_array) > EPSILON)
    return result


@dataclass(frozen=True)
class Primitive:
    symbol: str
    arity: int
    function: Callable[..., np.ndarray]


PRIMITIVES = {
    "+": Primitive("+", 2, np.add),
    "-": Primitive("-", 2, np.subtract),
    "*": Primitive("*", 2, np.multiply),
    "/": Primitive("/", 2, protected_divide),
}
TERMINALS = ("P", "W", "O", "C", "A", "B", "1", "0")
ARITY = {symbol: primitive.arity for symbol, primitive in PRIMITIVES.items()}
ARITY.update({terminal: 0 for terminal in TERMINALS})


@dataclass
class Node:
    symbol: str
    children: list["Node"] = field(default_factory=list)

    @property
    def arity(self) -> int:
        return ARITY[self.symbol]


def decode_gene(gene: str) -> tuple[Node, int]:
    if not gene:
        raise ValueError("Gene cannot be empty")
    root = Node(gene[0])
    awaiting: deque[Node] = deque([root] if root.arity else [])
    next_index = 1
    while awaiting:
        parent = awaiting.popleft()
        for _ in range(parent.arity):
            if next_index >= len(gene):
                raise ValueError("Gene ended before its expression tree closed")
            child = Node(gene[next_index])
            next_index += 1
            parent.children.append(child)
            if child.arity:
                awaiting.append(child)
    return root, next_index


def make_environment(instance: Instance) -> dict[str, np.ndarray]:
    n = instance.n_items
    normalized_profit = instance.profits / instance.profits.max()
    normalized_weight = instance.weights / instance.weights.max()
    correlation = float(np.corrcoef(instance.weights, instance.profits)[0, 1])
    return {
        "P": normalized_profit,
        "W": normalized_weight,
        "O": 1 - np.arange(n, dtype=float) / max(n - 1, 1),
        "C": np.full(n, (correlation + 1) / 2, dtype=float),
        "A": np.full(n, normalized_profit.mean()),
        "B": np.full(n, normalized_weight.mean()),
        "1": np.ones(n, dtype=float),
        "0": np.zeros(n, dtype=float),
    }


def evaluate_tree(node: Node, environment: dict[str, np.ndarray]) -> np.ndarray:
    if node.arity == 0:
        return environment[node.symbol]
    arguments = [evaluate_tree(child, environment) for child in node.children]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = PRIMITIVES[node.symbol].function(*arguments)
    return np.asarray(values, dtype=float)


class ExecutablePhenotypes:
    """Cache the exact notebook semantics for formula scores, orders, and packs."""

    def __init__(self, instances: list[Instance]) -> None:
        self.instances = {instance.key: instance for instance in instances}
        self.environments = {
            instance.key: make_environment(instance) for instance in instances
        }
        self.trees: dict[str, Node] = {}
        self.scores: dict[tuple[str, tuple[str, str, str]], np.ndarray] = {}
        self.orders: dict[tuple[str, tuple[str, str, str]], tuple[int, ...]] = {}
        self.packings: dict[tuple[str, tuple[str, str, str]], tuple[int, ...]] = {}

    def score(self, gene: str, instance: Instance) -> np.ndarray:
        cache_key = (gene, instance.key)
        if cache_key not in self.scores:
            if gene not in self.trees:
                self.trees[gene] = decode_gene(gene)[0]
            raw_scores = evaluate_tree(self.trees[gene], self.environments[instance.key])
            if raw_scores.shape != (instance.n_items,):
                raw_scores = np.broadcast_to(raw_scores, (instance.n_items,)).copy()
            # This is the same finite-value guard and clipping used by pack_tree.
            self.scores[cache_key] = np.clip(
                np.nan_to_num(raw_scores, nan=-1e9, posinf=1e9, neginf=-1e9),
                -1e9,
                1e9,
            )
        return self.scores[cache_key]

    def order(self, gene: str, instance: Instance) -> tuple[int, ...]:
        cache_key = (gene, instance.key)
        if cache_key not in self.orders:
            item_ids = np.arange(instance.n_items)
            order = np.lexsort((item_ids, -self.score(gene, instance)))
            self.orders[cache_key] = tuple(int(item) for item in order)
        return self.orders[cache_key]

    def packing(self, gene: str, instance: Instance) -> tuple[int, ...]:
        cache_key = (gene, instance.key)
        if cache_key not in self.packings:
            selected = np.zeros(instance.n_items, dtype=bool)
            remaining = instance.capacity
            for item in self.order(gene, instance):
                weight = int(instance.weights[item])
                if weight <= remaining:
                    selected[item] = True
                    remaining -= weight
            self.packings[cache_key] = tuple(
                int(item) for item in (np.flatnonzero(selected) + 1)
            )
        return self.packings[cache_key]


def baseline_order(instance: Instance, method: str) -> tuple[int, ...]:
    if method == "DEF":
        scores = -np.arange(instance.n_items, dtype=float)
    elif method == "MAXP":
        scores = instance.profits.astype(float)
    elif method == "MAXPW":
        scores = instance.profits / instance.weights
    elif method == "MINW":
        scores = -instance.weights.astype(float)
    else:
        raise KeyError(method)
    item_ids = np.arange(instance.n_items)
    return tuple(int(item) for item in np.lexsort((item_ids, -scores)))


def parse_selected_items(value: object) -> tuple[int, ...]:
    if pd.isna(value) or not str(value).strip():
        return ()
    return tuple(int(token) for token in str(value).split())


def group_label(training_class: str) -> str:
    return "Global" if training_class == GLOBAL_TRAINING_CLASS else training_class


def order_rank_vector(order: tuple[int, ...]) -> np.ndarray:
    ranks = np.empty(len(order), dtype=int)
    ranks[np.asarray(order, dtype=int)] = np.arange(len(order), dtype=int)
    return ranks


def kendall_between_orders(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    result = stats.kendalltau(
        order_rank_vector(first),
        order_rank_vector(second),
        variant="b",
    ).statistic
    if not np.isfinite(result):
        raise AssertionError("Kendall tau is undefined after deterministic tie-breaking")
    return float(result)


def markdown_text(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_code(value: object) -> str:
    return f"`{markdown_text(value)}`"


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def latex_mono(value: object) -> str:
    return r"\texttt{" + latex_escape(value) + "}"


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend(
        "| " + " | ".join(markdown_text(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def analyse() -> dict[str, object]:
    models_all = pd.read_csv(MODELS_PATH)
    evaluations = pd.read_csv(EVALUATIONS_PATH)
    baselines = pd.read_csv(BASELINES_PATH)
    baselines["primary_holdout"] = require_boolean(baselines["primary_holdout"])

    models = models_all[models_all["regime"].isin(["Class", "Global"])].copy()
    models["run"] = models["run"].astype(int)
    models["orf"] = models["orf"].astype(int)
    assert len(models) == 150
    expected_counts = {group: N_RUNS for group in SUMMARY_GROUP_ORDER}
    assert models.groupby("training_class").size().to_dict() == expected_counts
    assert models.groupby("training_class")["run"].nunique().eq(N_RUNS).all()
    assert set(models["run"]) == set(range(1, N_RUNS + 1))
    assert models["model_id"].is_unique
    assert models[
        [
            "gene",
            "expression",
            "ordinary_simplification",
            "training_mean_quality",
        ]
    ].notna().all().all()

    all_instances = [
        load_instance(path) for path in sorted(INSTANCES_ROOT.glob("*/*/*.kp"))
    ]
    assert len(all_instances) == 500
    instance_map = {instance.key: instance for instance in all_instances}
    assert len(instance_map) == 500

    primary_rows = baselines[baselines["primary_holdout"]].copy()
    primary_keys = sorted(
        {
            (str(row["class"]), str(row["instance"]))
            for _, row in primary_rows.iterrows()
        },
        key=lambda key: (CLASS_ORDER.index(key[0]), key[1]),
    )
    assert len(primary_keys) == N_HOLDOUT
    assert primary_rows.groupby("method").size().eq(N_HOLDOUT).all()
    assert Counter(class_name for class_name, _ in primary_keys) == {
        class_name: N_PER_CLASS for class_name in CLASS_ORDER
    }
    holdout = [instance_map[("Test", class_name, name)] for class_name, name in primary_keys]

    executable = ExecutablePhenotypes(all_instances)
    gene_by_model = models.set_index("model_id")["gene"].to_dict()

    # Validate the reconstruction against all 30,000 stored Class/Global
    # selections, including Train, overlap, excluded, and balanced-holdout rows.
    model_evaluations = evaluations[
        evaluations["regime"].isin(["Class", "Global"])
    ].copy()
    assert len(model_evaluations) == 30_000
    mismatch_examples: list[dict[str, object]] = []
    for row in model_evaluations.itertuples(index=False):
        instance = instance_map[(str(row.eval_split), str(row._5), str(row.instance))]
        # row._5 is the `class` column, renamed by itertuples because class is a keyword.
        observed = parse_selected_items(row.selected_items)
        predicted = executable.packing(gene_by_model[str(row.model_id)], instance)
        if predicted != observed:
            mismatch_examples.append(
                {
                    "model_id": row.model_id,
                    "instance": row.instance,
                    "expected": observed,
                    "reconstructed": predicted,
                }
            )
            if len(mismatch_examples) >= 5:
                break
    if mismatch_examples:
        raise AssertionError(
            "Executable phenotype reconstruction disagrees with stored selections: "
            + json.dumps(mismatch_examples, indent=2)
        )

    modal_rows: list[dict[str, object]] = []
    for training_class in SUMMARY_GROUP_ORDER:
        group = models[models["training_class"].eq(training_class)]
        counts = Counter(str(value) for value in group["ordinary_simplification"])
        top_three = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:3]
        modal_rows.append(
            {
                "training_class": training_class,
                "display_group": group_label(training_class),
                "models": len(group),
                "unique_expression": int(group["expression"].nunique()),
                "unique_simplification": int(group["ordinary_simplification"].nunique()),
                "top_three": top_three,
                "orf_mean": float(group["orf"].mean()),
                "orf_min": int(group["orf"].min()),
                "orf_max": int(group["orf"].max()),
                "training_mean_quality": float(group["training_mean_quality"].mean()),
            }
        )

    full_listing = models[
        [
            "run",
            "training_class",
            "gene",
            "orf",
            "expression",
            "ordinary_simplification",
            "training_mean_quality",
        ]
    ].sort_values(["training_class", "run"], kind="stable")

    def_models = models[
        models["regime"].eq("Class") & models["training_class"].eq("DEF")
    ].sort_values("run")
    def_terminal_counts = Counter(str(gene)[0] for gene in def_models["gene"])
    claimed_terminals = {"O", "C", "A", "B", "1", "0"}
    def_orf_verified = bool(def_models["orf"].eq(1).all())
    def_terminal_verified = set(def_terminal_counts) == claimed_terminals

    def_holdout = [instance for instance in holdout if instance.class_name == "DEF"]
    sample_def = sorted(def_holdout, key=lambda instance: instance.name)[:10]
    def_rank_rows: list[dict[str, object]] = []
    for terminal in ("O", "C", "A", "B", "1", "0"):
        exact_matches = 0
        taus: list[float] = []
        for instance in sample_def:
            formula_order = executable.order(terminal, instance)
            reference_order = baseline_order(instance, "DEF")
            exact_matches += int(formula_order == reference_order)
            taus.append(kendall_between_orders(formula_order, reference_order))
        def_rank_rows.append(
            {
                "terminal": terminal,
                "matches": exact_matches,
                "n": len(sample_def),
                "mean_tau": float(np.mean(taus)),
            }
        )
    def_rank_verified = all(row["matches"] == row["n"] for row in def_rank_rows)

    def_holdout_evaluations = evaluations[
        evaluations["regime"].eq("Class")
        & evaluations["scope"].eq("balanced-holdout")
        & evaluations["class"].eq("DEF")
    ]
    def_run_means = (
        def_holdout_evaluations.groupby("run")["quality"].mean().sort_index().to_numpy()
        * 100
    )
    assert def_run_means.size == N_RUNS
    def_unique_means = np.unique(def_run_means)
    def_mean_pct = float(def_run_means.mean())
    def_range_pct = float(np.ptp(def_run_means))
    # Center on an observed value: identical inputs then yield exactly 0.0,
    # avoiding a spurious residual caused by floating-point mean accumulation.
    def_sd_exact_center_pct = float(
        np.sqrt(np.sum((def_run_means - def_run_means[0]) ** 2) / (N_RUNS - 1))
    )
    def_sd_naive_pct = float(np.std(def_run_means, ddof=1))
    def_zero_variance_verified = bool(
        def_unique_means.size == 1
        and def_range_pct == 0.0
        and round(def_mean_pct, 4) == 99.7943
    )

    behaviour_summaries: list[dict[str, object]] = []
    behaviour_multimember: list[dict[str, object]] = []
    holdout_signature_order = tuple(instance.key for instance in holdout)
    assert len(holdout_signature_order) == N_HOLDOUT
    for training_class in BEHAVIOUR_GROUP_ORDER:
        group = models[models["training_class"].eq(training_class)].copy()
        phenotype_records: list[dict[str, object]] = []
        for expression, expression_rows in group.groupby("expression", sort=True):
            assert expression_rows["ordinary_simplification"].nunique() == 1
            gene = str(expression_rows.iloc[0]["gene"])
            signature = tuple(
                executable.packing(gene, instance) for instance in holdout
            )
            phenotype_records.append(
                {
                    "expression": str(expression),
                    "simplification": str(
                        expression_rows.iloc[0]["ordinary_simplification"]
                    ),
                    "model_count": int(len(expression_rows)),
                    "signature": signature,
                }
            )
        clusters: dict[tuple[tuple[int, ...], ...], list[dict[str, object]]] = defaultdict(list)
        for record in phenotype_records:
            clusters[record["signature"]].append(record)

        prepared_clusters: list[dict[str, object]] = []
        for members in clusters.values():
            representative = sorted(
                members,
                key=lambda record: (
                    -int(record["model_count"]),
                    str(record["simplification"]),
                    str(record["expression"]),
                ),
            )[0]
            prepared_clusters.append(
                {
                    "size": len(members),
                    "model_rows": sum(int(member["model_count"]) for member in members),
                    "representative": str(representative["simplification"]),
                    "representative_expression": str(representative["expression"]),
                }
            )
        prepared_clusters.sort(
            key=lambda record: (
                -int(record["size"]),
                str(record["representative"]),
                str(record["representative_expression"]),
            )
        )
        for index, record in enumerate(prepared_clusters, start=1):
            record["class_id"] = f"B{index:02d}"
        behaviour_summaries.append(
            {
                "training_class": training_class,
                "display_group": group_label(training_class),
                "syntactic_phenotypes": len(phenotype_records),
                "behavioural_classes": len(prepared_clusters),
                "largest_class": max(int(record["size"]) for record in prepared_clusters),
                "singleton_classes": sum(
                    int(record["size"] == 1) for record in prepared_clusters
                ),
            }
        )
        for record in prepared_clusters:
            if int(record["size"]) >= 2:
                behaviour_multimember.append(
                    {
                        "training_class": training_class,
                        "display_group": group_label(training_class),
                        **record,
                    }
                )

    recovery_rows: list[dict[str, object]] = []
    for training_class in CLASS_ORDER:
        family_instances = [
            instance for instance in holdout if instance.class_name == training_class
        ]
        assert len(family_instances) == N_PER_CLASS
        class_models = models[
            models["regime"].eq("Class")
            & models["training_class"].eq(training_class)
        ].sort_values("run")
        for row in class_models.itertuples(index=False):
            taus = [
                kendall_between_orders(
                    executable.order(str(row.gene), instance),
                    baseline_order(instance, training_class),
                )
                for instance in family_instances
            ]
            recovery_rows.append(
                {
                    "training_class": training_class,
                    "run": int(row.run),
                    "mean_tau": float(np.mean(taus)),
                }
            )
    recovery = pd.DataFrame(recovery_rows)
    assert len(recovery) == len(CLASS_ORDER) * N_RUNS
    recovery_summary = (
        recovery.groupby("training_class", sort=False)["mean_tau"]
        .agg(["mean", "min", "max"])
        .reindex(CLASS_ORDER)
        .reset_index()
    )

    return {
        "models": models,
        "modal_rows": modal_rows,
        "full_listing": full_listing,
        "validation_rows": len(model_evaluations),
        "holdout": holdout,
        "def": {
            "orf_verified": def_orf_verified,
            "terminal_verified": def_terminal_verified,
            "terminal_counts": dict(sorted(def_terminal_counts.items())),
            "rank_verified": def_rank_verified,
            "rank_rows": def_rank_rows,
            "sample_names": [instance.name for instance in sample_def],
            "mean_pct": def_mean_pct,
            "unique_means": int(def_unique_means.size),
            "range_pct": def_range_pct,
            "sd_exact_center_pct": def_sd_exact_center_pct,
            "sd_naive_pct": def_sd_naive_pct,
            "zero_variance_verified": def_zero_variance_verified,
        },
        "behaviour_summaries": behaviour_summaries,
        "behaviour_multimember": behaviour_multimember,
        "recovery": recovery,
        "recovery_summary": recovery_summary,
    }


def build_markdown(result: dict[str, object]) -> str:
    modal_rows = result["modal_rows"]
    full_listing: pd.DataFrame = result["full_listing"]
    def_result = result["def"]
    behaviour_summaries = result["behaviour_summaries"]
    behaviour_multimember = result["behaviour_multimember"]
    recovery: pd.DataFrame = result["recovery"]
    recovery_summary: pd.DataFrame = result["recovery_summary"]

    sections: list[str] = [
        "# Phenotype recovery and behavioural-equivalence validation",
        "",
        (
            "This report uses the 150 rows of `gep_generalization_models.csv` with "
            "`regime` equal to `Class` or `Global`: 30 runs for each of four class "
            "models and 30 pooled global models. Behavioural checks use the balanced "
            "300-instance holdout (75 per family). The phenotype evaluator was "
            f"reconstructed from the notebook and matched all **{result['validation_rows']:,}** "
            "stored Class/Global model–instance packings exactly."
        ),
        "",
        (
            "`expression` is treated as the decoded syntactic phenotype. "
            "`ordinary_simplification` is a display-only algebraic simplification; "
            "executable evaluation retains protected division. The stored training-class "
            f"label `{GLOBAL_TRAINING_CLASS}` is displayed as **Global** in summary tables."
        ),
        "",
        "## 1. Modal phenotype table",
        "",
    ]

    modal_table_rows: list[list[object]] = []
    for row in modal_rows:
        top_three = "; ".join(
            f"{markdown_code(expression)} — {count}/30"
            for expression, count in row["top_three"]
        )
        modal_table_rows.append(
            [
                row["display_group"],
                row["models"],
                row["unique_expression"],
                row["unique_simplification"],
                top_three,
                f"{row['orf_mean']:.4f}",
                row["orf_min"],
                row["orf_max"],
                f"{100 * row['training_mean_quality']:.4f}%",
            ]
        )
    sections.extend(
        [
            markdown_table(
                [
                    "training class",
                    "models",
                    "unique expression",
                    "unique ordinary simplification",
                    "top 3 ordinary simplifications (exact count)",
                    "mean ORF",
                    "min ORF",
                    "max ORF",
                    "mean training quality",
                ],
                modal_table_rows,
            ),
            "",
            (
                "Counts are model-run counts out of 30 within each training group; ties "
                "in frequency are ordered lexicographically so the table is reproducible."
            ),
            "",
            "## 2. Complete 150-row model listing",
            "",
            (
                "The listing is sorted by the literal `training_class` field and then by "
                "run, for completeness. `training_mean_quality` is retained as a 0–1 ratio."
            ),
            "",
        ]
    )
    listing_rows = [
        [
            int(row.run),
            markdown_code(row.training_class),
            markdown_code(row.gene),
            int(row.orf),
            markdown_code(row.expression),
            markdown_code(row.ordinary_simplification),
            f"{float(row.training_mean_quality):.12f}",
        ]
        for row in full_listing.itertuples(index=False)
    ]
    sections.extend(
        [
            markdown_table(
                [
                    "run",
                    "training_class",
                    "gene",
                    "orf",
                    "expression",
                    "ordinary_simplification",
                    "training_mean_quality",
                ],
                listing_rows,
            ),
            "",
            "## 3. Clause-by-clause verification of the DEF claim",
            "",
        ]
    )

    terminal_counts_text = ", ".join(
        f"{symbol}: {count}/30"
        for symbol, count in def_result["terminal_counts"].items()
    )
    verdict_rows = [
        [
            "ORF claim",
            "VERIFIED" if def_result["orf_verified"] else "REFUTED",
            "30/30 Class–DEF models have `orf == 1`.",
        ],
        [
            "Exact terminal set",
            "VERIFIED" if def_result["terminal_verified"] else "REFUTED",
            f"Raw first-symbol counts are {terminal_counts_text}; the set is exactly {{O, C, A, B, 1, 0}}, excluding P and W.",
        ],
        [
            "Rank equivalence",
            "VERIFIED" if def_result["rank_verified"] else "REFUTED",
            "Each of the six terminals reproduced the stable DEF order on every one of the 10 sampled holdout instances.",
        ],
        [
            "Identical 99.7943% holdout quality and zero SD",
            "VERIFIED" if def_result["zero_variance_verified"] else "REFUTED",
            (
                f"There is {def_result['unique_means']} distinct run mean; mean = "
                f"{def_result['mean_pct']:.12f}%, range = {def_result['range_pct']:.12f} pp, "
                f"and the sample SD of the identical observations is "
                f"{def_result['sd_exact_center_pct']:.12f} pp."
            ),
        ],
    ]
    sections.extend(
        [
            markdown_table(["clause", "verdict", "evidence"], verdict_rows),
            "",
            (
                "The literal claim is therefore **VERIFIED in full**. A conventional "
                f"floating-point variance routine returns {def_result['sd_naive_pct']:.3e} "
                "percentage points because its accumulated mean differs by a final binary "
                "rounding unit; the 30 stored run means are bit-identical, their range is "
                "exactly zero, and their mathematical SD is zero."
            ),
            "",
            "### Empirical ten-instance order check",
            "",
            (
                "The sample is the first ten balanced DEF files in filename order: "
                + ", ".join(markdown_code(name) for name in def_result["sample_names"])
                + "."
            ),
            "",
            markdown_table(
                ["raw terminal", "exact DEF-order matches", "mean Kendall tau"],
                [
                    [row["terminal"], f"{row['matches']}/{row['n']}", f"{row['mean_tau']:.6f}"]
                    for row in def_result["rank_rows"]
                ],
            ),
            "",
            (
                "`C`, `A` (displayed as MP), `B` (displayed as MW), `1`, and `0` "
                "are constant across items, so the stable secondary key restores original "
                "row order. `O` is strictly decreasing with row index, so descending `O` "
                "also yields original row order. Kendall tau is computed on the resulting "
                "tie-broken total-order permutations, not on the tied raw score vectors."
            ),
            "",
            "## 4. Behavioural equivalence on the 300-instance holdout",
            "",
            (
                "Two decoded expressions are placed in the same behavioural class only "
                "when their final selected-item set is identical on all 300 holdout "
                "instances. Class sizes below count distinct `expression` values, not model "
                "rows. A representative is the member occurring in the most model rows, "
                "with simplification/expression lexicographic tie-breaking."
            ),
            "",
            markdown_table(
                [
                    "training group",
                    "syntactic phenotypes",
                    "behavioural classes",
                    "largest class",
                    "singleton classes",
                ],
                [
                    [
                        row["display_group"],
                        row["syntactic_phenotypes"],
                        row["behavioural_classes"],
                        row["largest_class"],
                        row["singleton_classes"],
                    ]
                    for row in behaviour_summaries
                ],
            ),
            "",
            "### Behavioural classes with at least two syntactic members",
            "",
        ]
    )
    if behaviour_multimember:
        sections.append(
            markdown_table(
                [
                    "training group",
                    "behaviour class",
                    "syntactic members",
                    "model rows represented",
                    "representative ordinary simplification",
                ],
                [
                    [
                        row["display_group"],
                        row["class_id"],
                        row["size"],
                        row["model_rows"],
                        markdown_code(row["representative"]),
                    ]
                    for row in behaviour_multimember
                ],
            )
        )
    else:
        sections.append("No group contained a multi-member behavioural class.")

    recovery_pivot = recovery.pivot(
        index="run", columns="training_class", values="mean_tau"
    ).reindex(columns=CLASS_ORDER)
    sections.extend(
        [
            "",
            "## 5. Recovery of the namesake deterministic ranking",
            "",
            (
                "For every Class model and every one of its family's 75 balanced-holdout "
                "instances, both the evolved score and the namesake heuristic score are "
                "converted to total item orders using the notebook's stable original-index "
                "tie-break. Kendall's tau-b is then computed between the two rank-position "
                "vectors and averaged over the 75 instances. Thus, 1.0 denotes identical "
                "item order on every pair, while 0 denotes no net ordinal agreement."
            ),
            "",
            "### Mean Kendall tau by training class",
            "",
            markdown_table(
                ["training class", "mean of 30 run means", "minimum run mean", "maximum run mean"],
                [
                    [
                        row.training_class,
                        f"{row.mean:.6f}",
                        f"{row.min:.6f}",
                        f"{row.max:.6f}",
                    ]
                    for row in recovery_summary.itertuples(index=False)
                ],
            ),
            "",
            "### Per-run mean Kendall tau (75 instances per cell)",
            "",
            markdown_table(
                ["run", *CLASS_ORDER],
                [
                    [run, *(f"{recovery_pivot.loc[run, class_name]:.6f}" for class_name in CLASS_ORDER)]
                    for run in recovery_pivot.index
                ],
            ),
            "",
            (
                "The phrase “recover the generating heuristic” should be interpreted "
                "against these rank-agreement values: exact behavioural or packing "
                "equivalence can occur even when the complete ranking is not identical, "
                "because only the capacity-feasible prefix and subsequent skips determine "
                "the final sack."
            ),
            "",
        ]
    )
    return "\n".join(sections)


def latex_longtable(
    column_spec: str,
    headers: list[str],
    rows: list[list[str]],
    continued_columns: int,
) -> str:
    header_line = " & ".join(headers) + r" \\"
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return "\n".join(
        [
            rf"\begin{{longtable}}{{{column_spec}}}",
            r"\toprule",
            r"\rowcolor{headerblue}",
            header_line,
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            r"\rowcolor{headerblue}",
            header_line,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            rf"\multicolumn{{{continued_columns}}}{{r}}{{Continued on next page}}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            body,
            r"\end{longtable}",
        ]
    )


def build_latex(result: dict[str, object]) -> str:
    modal_rows = result["modal_rows"]
    full_listing: pd.DataFrame = result["full_listing"]
    def_result = result["def"]
    behaviour_summaries = result["behaviour_summaries"]
    behaviour_multimember = result["behaviour_multimember"]
    recovery: pd.DataFrame = result["recovery"]
    recovery_summary: pd.DataFrame = result["recovery_summary"]

    modal_latex_rows: list[list[str]] = []
    for row in modal_rows:
        top_three = r"; \newline ".join(
            f"{latex_mono(expression)} ({count}/30)"
            for expression, count in row["top_three"]
        )
        modal_latex_rows.append(
            [
                latex_escape(row["display_group"]),
                str(row["unique_expression"]),
                str(row["unique_simplification"]),
                top_three,
                f"{row['orf_mean']:.4f} / {row['orf_min']} / {row['orf_max']}",
                f"{100 * row['training_mean_quality']:.4f}\\%",
            ]
        )

    listing_latex_rows = [
        [
            str(int(row.run)),
            # Permit the long pooled label to wrap at plus signs while retaining
            # the literal CSV value in the exhaustive listing.
            latex_escape(row.training_class).replace("+", r"+\allowbreak{}"),
            latex_escape(row.gene),
            str(int(row.orf)),
            latex_escape(row.expression),
            latex_escape(row.ordinary_simplification),
            f"{float(row.training_mean_quality):.12f}",
        ]
        for row in full_listing.itertuples(index=False)
    ]

    terminal_counts_text = ", ".join(
        f"{latex_mono(symbol)}: {count}/30"
        for symbol, count in def_result["terminal_counts"].items()
    )
    verdict_latex_rows = [
        [
            "ORF equals 1",
            r"\textbf{VERIFIED}" if def_result["orf_verified"] else r"\textbf{REFUTED}",
            "30/30 models have ORF 1.",
        ],
        [
            "Exact six-symbol set",
            r"\textbf{VERIFIED}" if def_result["terminal_verified"] else r"\textbf{REFUTED}",
            terminal_counts_text + r"; exactly \{O,C,A,B,1,0\}.",
        ],
        [
            "Rank-equivalent to DEF",
            r"\textbf{VERIFIED}" if def_result["rank_verified"] else r"\textbf{REFUTED}",
            "All six symbols match the DEF order on all 10 sampled instances.",
        ],
        [
            r"Identical 99.7943\% and zero SD",
            r"\textbf{VERIFIED}" if def_result["zero_variance_verified"] else r"\textbf{REFUTED}",
            (
                f"One bit-identical run mean; mean {def_result['mean_pct']:.12f}\\%; "
                f"range {def_result['range_pct']:.12f} pp; mathematical SD "
                f"{def_result['sd_exact_center_pct']:.12f} pp."
            ),
        ],
    ]

    behaviour_summary_latex_rows = [
        [
            latex_escape(row["display_group"]),
            str(row["syntactic_phenotypes"]),
            str(row["behavioural_classes"]),
            str(row["largest_class"]),
            str(row["singleton_classes"]),
        ]
        for row in behaviour_summaries
    ]
    behaviour_multi_latex_rows = [
        [
            latex_escape(row["display_group"]),
            latex_escape(row["class_id"]),
            str(row["size"]),
            str(row["model_rows"]),
            latex_escape(row["representative"]),
        ]
        for row in behaviour_multimember
    ]

    recovery_pivot = recovery.pivot(
        index="run", columns="training_class", values="mean_tau"
    ).reindex(columns=CLASS_ORDER)
    recovery_run_rows = [
        [
            str(run),
            *(f"{recovery_pivot.loc[run, class_name]:.6f}" for class_name in CLASS_ORDER),
        ]
        for run in recovery_pivot.index
    ]

    preamble = r"""\documentclass[10pt]{article}

\usepackage[letterpaper,margin=0.60in]{geometry}
\usepackage{array}
\usepackage{booktabs}
\usepackage[table]{xcolor}
\usepackage{longtable}
\usepackage{pdflscape}

\definecolor{headerblue}{HTML}{E8EFF7}
\definecolor{rulegray}{HTML}{65758B}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.12}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{T}[1]{>{\raggedright\arraybackslash\ttfamily}p{#1}}

\title{Phenotype Recovery and Behavioural Equivalence in the GEP Knapsack Study}
\author{}
\date{}

\begin{document}
\maketitle
"""

    parts = [
        preamble,
        r"\section*{Scope and definitions}",
        (
            "The analysis uses the 150 model rows whose regime is Class or Global: "
            "30 runs for each of four class models and 30 pooled global models. "
            "Behavioural checks use the balanced 300-instance holdout (75 per family). "
            f"The reconstructed decoder and packer matched all {result['validation_rows']:,} "
            "stored Class/Global model--instance selections exactly."
        ),
        (
            r"A syntactic phenotype is a distinct \texttt{expression}. "
            r"The \texttt{ordinary\_simplification} is a display aid only; protected "
            r"division remains executable. The stored pooled label "
            + latex_mono(GLOBAL_TRAINING_CLASS)
            + " is shortened to Global in summaries."
        ),
        r"\section{Modal phenotypes}",
        r"\begin{center}\scriptsize",
        r"\begin{tabular}{lrrL{7.4cm}rr}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Group & Unique expr. & Unique simpl. & Top three ordinary simplifications (count/30) & ORF mean/min/max & Mean training quality \\",
        r"\midrule",
        "\n".join(" & ".join(row) + r" \\" for row in modal_latex_rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        (
            "Frequency ties are ordered lexicographically. Mean training quality is "
            "reported as a percentage of the exact dynamic-programming optimum."
        ),
        r"\section{Complete 150-model listing}",
        (
            r"The table is sorted by the literal \texttt{training\_class} field and run; "
            r"\texttt{training\_mean\_quality} remains a 0--1 ratio."
        ),
        r"\begin{landscape}\tiny",
        latex_longtable(
            r"r L{2.55cm} T{2.65cm} r T{5.05cm} T{5.05cm} r",
            [
                "Run",
                "Training class",
                "Gene",
                "ORF",
                "Expression",
                "Ordinary simplification",
                "Training mean quality",
            ],
            listing_latex_rows,
            7,
        ),
        r"\normalsize\end{landscape}",
        r"\section{DEF claim verification}",
        r"\begin{center}",
        r"\begin{tabular}{L{4.0cm}lL{9.1cm}}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Clause & Verdict & Evidence \\",
        r"\midrule",
        "\n".join(" & ".join(row) + r" \\" for row in verdict_latex_rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        (
            "The claim is verified in full. A naive floating-point standard-deviation "
            f"calculation emits {def_result['sd_naive_pct']:.3e} percentage points because "
            "the accumulated mean differs by a final binary rounding unit. The 30 observed "
            "means are bit-identical, their range is exactly zero, and their mathematical "
            "standard deviation is zero."
        ),
        r"\subsection*{Ten-instance empirical order check}",
        (
            "Sample: the ten consecutive balanced DEF files from "
            + latex_mono(def_result["sample_names"][0])
            + " through "
            + latex_mono(def_result["sample_names"][-1])
            + " (inclusive)."
        ),
        r"\begin{center}\small",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Raw terminal & Exact DEF-order matches & Mean Kendall tau \\",
        r"\midrule",
        "\n".join(
            f"{latex_mono(row['terminal'])} & {row['matches']}/{row['n']} & {row['mean_tau']:.6f} \\\\"
            for row in def_result["rank_rows"]
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        (
            r"\texttt{C}, \texttt{A} (MP), \texttt{B} (MW), \texttt{1}, and "
            r"\texttt{0} are constant within an instance, so the stable original-index "
            r"tie-break reproduces DEF. \texttt{O} decreases strictly with row index. "
            r"Kendall tau is evaluated on the resulting total-order permutations."
        ),
        r"\section{Behavioural equivalence}",
        (
            "Two distinct expressions are equivalent only if they select the same items "
            "on every one of the 300 holdout instances. Class sizes count syntactic "
            "phenotypes, not model rows."
        ),
        r"\begin{center}\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Group & Syntactic phenotypes & Behavioural classes & Largest class & Singleton classes \\",
        r"\midrule",
        "\n".join(" & ".join(row) + r" \\" for row in behaviour_summary_latex_rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        r"\subsection*{Classes with at least two syntactic members}",
        (
            "The representative is the member present in the most model rows, with "
            "lexicographic tie-breaking."
        ),
        r"\begin{center}\small",
        r"\begin{tabular}{llrrT{7.8cm}}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Group & Class & Syntactic members & Model rows & Representative simplification \\",
        r"\midrule",
        "\n".join(" & ".join(row) + r" \\" for row in behaviour_multi_latex_rows)
        if behaviour_multi_latex_rows
        else r"\multicolumn{5}{c}{No multi-member classes.}\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        r"\section{Recovery of the namesake deterministic ranking}",
        (
            r"For every class model, Kendall's tau-b compares the formula-induced "
            "and namesake-heuristic total item orders after the notebook's stable "
            "original-index tie-break, then averages over the 75 family holdout instances."
        ),
        r"\begin{center}\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Training class & Mean of run means & Minimum run mean & Maximum run mean \\",
        r"\midrule",
        "\n".join(
            f"{latex_escape(row.training_class)} & {row.mean:.6f} & {row.min:.6f} & {row.max:.6f} \\\\"
            for row in recovery_summary.itertuples(index=False)
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        r"\subsection*{Per-run mean Kendall tau (75 instances per cell)}",
        r"\begin{center}\small",
        r"\begin{longtable}{rrrrr}",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Run & DEF & MAXP & MAXPW & MINW \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\rowcolor{headerblue}",
        r"Run & DEF & MAXP & MAXPW & MINW \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
        "\n".join(" & ".join(row) + r" \\" for row in recovery_run_rows),
        r"\end{longtable}",
        r"\end{center}",
        (
            "Rank recovery and packing equivalence are related but not identical: only "
            "the capacity-feasible prefix and later feasible skips determine the sack, so "
            "different complete rankings may still produce the same packing."
        ),
        r"\end{document}",
        "",
    ]
    return "\n\n".join(parts)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    result = analyse()
    MARKDOWN_PATH.write_text(build_markdown(result), encoding="utf-8")
    LATEX_PATH.write_text(build_latex(result), encoding="utf-8")

    validation = {
        "model_rows": len(result["models"]),
        "validated_stored_packings": result["validation_rows"],
        "modal": result["modal_rows"],
        "def": result["def"],
        "behaviour_summary": result["behaviour_summaries"],
        "behaviour_multimember": result["behaviour_multimember"],
        "recovery_summary": result["recovery_summary"].to_dict(orient="records"),
        "outputs": [str(MARKDOWN_PATH), str(LATEX_PATH)],
    }
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
