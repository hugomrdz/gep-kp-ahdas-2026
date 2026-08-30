"""Generate convergence and symbolic-trajectory figures for the GEP study.

Run from any directory with:

    .venv/bin/python figures/make_convergence_figures.py

The script reads completed experiment artefacts only; it does not repeat GEP.
It validates the 30 Global and 120 Class convergence histories, derives the
requested late-improvement and expression-state summaries, evaluates final
Global programs on a reproducible P-W grid, and writes the figures through the
paper's exact shared ``figstyle.py`` module.
"""

from __future__ import annotations

from collections import deque
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import sympy as sp


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(HERE)

# Every figure script imports the exact shared style supplied for the paper.
# Its save() helper writes relative to this script's working directory.
from figstyle import (  # noqa: E402
    C_BASELINE,
    C_CLASS,
    C_GLOBAL,
    FIG_W_FULL,
    USE_TEX,
    plt,
    save,
)
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402


HISTORIES_PATH = ROOT / "results" / "gep_generalization_histories.csv"
BASELINES_PATH = ROOT / "results" / "gep_generalization_baselines.csv"
INSTANCES_ROOT = ROOT / "instances" / "Test"
OUTPUT_DIR = HERE / "figs"
CLASSIFICATION_PATH = HERE / "global_final_expression_classification.csv"
CONVERGENCE_METRICS_PATH = HERE / "convergence_metrics.csv"
EXPRESSION_SUMMARY_PATH = HERE / "global_expression_state_summary.csv"

REGIMES = ("Class", "Global")
FAMILIES = ("DEF", "MAXP", "MAXPW", "MINW")
N_RUNS = 30
MAX_GENERATION = 25
LATE_WINDOW_START = 21
GRID_SIZE = 100
EPSILON = 1e-12
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2}

# Symbols are given their final paper notation before SymPy renders LaTeX.
P_SYM = sp.Symbol("P")
W_SYM = sp.Symbol("W")
O_SYM = sp.Symbol("O")
RHO_SYM = sp.Symbol(r"\hat{\rho}")
MP_SYM = sp.Symbol(r"\bar{P}")
MW_SYM = sp.Symbol(r"\bar{W}")
SYMPY_LOCALS = {
    "P": P_SYM,
    "W": W_SYM,
    "O": O_SYM,
    "C": RHO_SYM,
    "MP": MP_SYM,
    "MW": MW_SYM,
}

# SymPy verifies every expression. These presentation-only overrides preserve
# the term order used in the paper's expected run-1 narrative.
TRAJECTORY_LATEX_OVERRIDES = {
    "-C*W": r"-\hat{\rho}W",
    "W*(MW*O - 1)": r"W(\bar{W}O-1)",
    "-W/P": r"-W/P",
    "-W**2/P": r"-W^{2}/P",
    "MW*W - W/P": r"\bar{W}W-W/P",
    "P/W - 1/P": r"P/W-1/P",
    "P**2/W": r"P^{2}/W",
}


class Node:
    """Minimal Karva expression node used for faithful protected evaluation."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.children: list[Node] = []


def require_boolean(series: pd.Series) -> pd.Series:
    """Normalize Boolean CSV fields without treating nonempty text as true."""

    if series.dtype == bool:
        return series
    normalized = series.astype(str).str.strip().str.lower()
    converted = normalized.map({"true": True, "false": False})
    if converted.isna().any():
        bad = series[converted.isna()].unique()
        raise ValueError(f"Unrecognized Boolean values: {bad}")
    return converted.astype(bool)


def percent_axis_label(prefix: str) -> str:
    """Return a percentage axis label compatible with TeX and mathtext."""

    suffix = r"(\% of exact optimum)" if USE_TEX else "(% of exact optimum)"
    return f"{prefix} {suffix}"


def prepare_continuous_axis(ax) -> None:
    """Apply the shared grid and minor-tick requirements to a numeric axis."""

    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def save_and_report(fig, name: str) -> None:
    """Save through figstyle, report sizes, and enforce the 500 KB PDF limit."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    expected_size = tuple(float(value) for value in fig.get_size_inches())
    # figstyle mandates bbox_inches="tight". This invisible in-layout frame
    # preserves the exact requested physical canvas after the fixed padding.
    pad = float(plt.rcParams["savefig.pad_inches"])
    fig.add_artist(
        Rectangle(
            (pad / expected_size[0], pad / expected_size[1]),
            1 - 2 * pad / expected_size[0],
            1 - 2 * pad / expected_size[1],
            transform=fig.transFigure,
            fill=False,
            edgecolor="none",
            linewidth=0,
            clip_on=False,
        )
    )
    save(fig, name)
    print(
        f"Saved {name} at final construction size "
        f"{expected_size[0]:.2f} x {expected_size[1]:.2f} in"
    )
    for extension in ("pdf", "svg", "png"):
        path = OUTPUT_DIR / f"{name}.{extension}"
        size_bytes = path.stat().st_size
        print(
            f"  {path.relative_to(ROOT)}: {size_bytes:,} bytes "
            f"({size_bytes / 1024:.1f} KB)"
        )
        if extension == "pdf" and size_bytes > 500 * 1024:
            raise RuntimeError(f"{path} exceeds the 500 KB PDF limit")
    print("  PDF size check: PASS (<= 500 KB)")


def load_and_validate_histories() -> pd.DataFrame:
    """Load complete histories and validate the two plotted regimes."""

    histories = pd.read_csv(HISTORIES_PATH)
    required = {
        "generation",
        "best_fitness",
        "mean_quality",
        "q10_quality",
        "median_population_fitness",
        "unique_phenotypes",
        "best_orf",
        "current_best_gene",
        "current_best_expression",
        "current_best_simplification",
        "regime",
        "run",
        "model_id",
    }
    missing = required.difference(histories.columns)
    if missing:
        raise ValueError(f"History CSV is missing columns: {sorted(missing)}")

    general = histories[histories["regime"].isin(REGIMES)].copy()
    expected_models = {"Class": 120, "Global": 30}
    for regime, expected_count in expected_models.items():
        subset = general[general["regime"].eq(regime)]
        groups = subset.groupby(["run", "model_id"], sort=False)
        if groups.ngroups != expected_count:
            raise ValueError(
                f"Expected {expected_count} {regime} models, found {groups.ngroups}"
            )
        if not groups.size().eq(MAX_GENERATION + 1).all():
            raise ValueError(f"Every {regime} model must store generations 0-25")
        for key, curve in groups:
            if list(curve.sort_values("generation")["generation"]) != list(
                range(MAX_GENERATION + 1)
            ):
                raise ValueError(f"Incomplete generation sequence for {regime} {key}")
        if set(subset["run"]) != set(range(1, N_RUNS + 1)):
            raise ValueError(f"{regime} is missing one or more of the 30 runs")

    global_rows = general[general["regime"].eq("Global")]
    expression_columns = [
        "current_best_gene",
        "current_best_expression",
        "current_best_simplification",
    ]
    if global_rows[expression_columns].isna().any().any():
        raise ValueError("All Global generations must contain expression history")
    return general


def expression_to_latex(expression: str, *, trajectory_style: bool = False) -> str:
    """Parse a SymPy string and return LaTeX with unambiguous paper symbols."""

    parsed = sp.sympify(expression, locals=SYMPY_LOCALS)
    rendered = sp.latex(parsed, order="none")
    if trajectory_style and expression in TRAJECTORY_LATEX_OVERRIDES:
        return TRAJECTORY_LATEX_OVERRIDES[expression]
    return rendered


def global_expression_changes(
    histories: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all Global histories and their raw-expression change rows."""

    global_history = histories[histories["regime"].eq("Global")].sort_values(
        ["run", "generation"]
    ).copy()
    global_history["expression_changed"] = global_history[
        "current_best_expression"
    ].ne(global_history.groupby("run")["current_best_expression"].shift())
    changes = global_history[global_history["expression_changed"]].copy()
    return global_history, changes


def summarize_expression_states(global_history: pd.DataFrame) -> pd.DataFrame:
    """Summarize distinct best-so-far executable expressions across 30 runs."""

    counts = global_history.groupby("run")["current_best_expression"].nunique()
    summary = pd.DataFrame(
        [
            {
                "n_runs": int(counts.size),
                "mean_distinct_expressions": float(counts.mean()),
                "sd_distinct_expressions": float(counts.std(ddof=1)),
                "min_distinct_expressions": int(counts.min()),
                "max_distinct_expressions": int(counts.max()),
                "total_distinct_expression_states": int(counts.sum()),
            }
        ]
    )
    summary.to_csv(EXPRESSION_SUMMARY_PATH, index=False)
    return summary


def compute_late_improvement(histories: pd.DataFrame) -> pd.DataFrame:
    """Measure quality improvement after generation 20 for each model."""

    rows: list[dict[str, object]] = []
    for regime in REGIMES:
        subset = histories[histories["regime"].eq(regime)]
        flags: list[bool] = []
        for _, curve in subset.groupby(["run", "model_id"], sort=False):
            curve = curve.sort_values("generation")
            quality_at_20 = float(
                curve.loc[curve["generation"].eq(20), "mean_quality"].iloc[0]
            )
            improved = bool(
                (
                    curve.loc[
                        curve["generation"].between(
                            LATE_WINDOW_START, MAX_GENERATION
                        ),
                        "mean_quality",
                    ]
                    > quality_at_20 + 1e-12
                ).any()
            )
            flags.append(improved)
        rows.append(
            {
                "regime": regime,
                "n_models": len(flags),
                "models_improving_generations_21_25": int(sum(flags)),
                "fraction_improving_generations_21_25": float(np.mean(flags)),
                "definition": (
                    "at least one stored mean_quality in generations 21-25 "
                    "strictly exceeds generation 20"
                ),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(CONVERGENCE_METRICS_PATH, index=False)
    return metrics


def parse_instance_context(path: Path) -> dict[str, float]:
    """Reproduce the notebook's normalized instance-context terminals."""

    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    n_items, _capacity = (int(field.strip()) for field in lines[0].split(","))
    item_rows = np.asarray(
        [
            [float(field.strip()) for field in line.split(",")]
            for line in lines[1:]
        ],
        dtype=float,
    )
    if item_rows.shape != (n_items, 2):
        raise ValueError(f"Malformed instance {path}: expected {(n_items, 2)}")
    weights = item_rows[:, 0]
    profits = item_rows[:, 1]
    normalized_profit = profits / profits.max()
    normalized_weight = weights / weights.max()
    correlation = float(np.corrcoef(weights, profits)[0, 1])
    original_order = 1 - np.arange(n_items, dtype=float) / max(n_items - 1, 1)
    return {
        "C": (correlation + 1) / 2,
        "MP": float(normalized_profit.mean()),
        "MW": float(normalized_weight.mean()),
        "O": float(original_order.mean()),
    }


def observed_family_contexts() -> pd.DataFrame:
    """Compute context-terminal means on the balanced 300-instance holdout."""

    baselines = pd.read_csv(BASELINES_PATH)
    baselines["primary_holdout"] = require_boolean(baselines["primary_holdout"])
    holdout = baselines[baselines["primary_holdout"]].drop_duplicates(
        ["class", "instance"]
    )
    if len(holdout) != 300:
        raise ValueError(f"Expected 300 unique holdout instances, found {len(holdout)}")
    if not holdout.groupby("class").size().reindex(FAMILIES).eq(75).all():
        raise ValueError("The holdout must contain exactly 75 instances per family")

    rows: list[dict[str, object]] = []
    for record in holdout[["class", "instance"]].to_dict("records"):
        family = str(record["class"])
        instance_name = str(record["instance"])
        path = INSTANCES_ROOT / family / f"{instance_name}.kp"
        if not path.exists():
            raise FileNotFoundError(path)
        rows.append(
            {
                "class": family,
                "instance": instance_name,
                **parse_instance_context(path),
            }
        )
    context_rows = pd.DataFrame(rows)
    return context_rows.groupby("class")[["C", "MP", "MW", "O"]].mean().reindex(
        FAMILIES
    )


def decode_gene(gene: str) -> Node:
    """Decode the fixed-width Karva string breadth-first."""

    root = Node(gene[0])
    awaiting: deque[Node] = deque([root] if gene[0] in ARITY else [])
    next_index = 1
    while awaiting:
        parent = awaiting.popleft()
        for _ in range(ARITY[parent.symbol]):
            if next_index >= len(gene):
                raise ValueError(f"Gene closed late: {gene}")
            child = Node(gene[next_index])
            next_index += 1
            parent.children.append(child)
            if child.symbol in ARITY:
                awaiting.append(child)
    return root


def protected_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Match the experiment's protected division with guard value one."""

    a_array, b_array = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )
    result = np.ones_like(a_array, dtype=float)
    np.divide(a_array, b_array, out=result, where=np.abs(b_array) > EPSILON)
    return result


def evaluate_tree(node: Node, environment: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate one decoded program using the experiment's exact primitives."""

    if node.symbol not in ARITY:
        return environment[node.symbol]
    left, right = (evaluate_tree(child, environment) for child in node.children)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if node.symbol == "+":
            values = left + right
        elif node.symbol == "-":
            values = left - right
        elif node.symbol == "*":
            values = left * right
        else:
            values = protected_divide(left, right)
    return np.asarray(values, dtype=float)


def classify_final_global_expressions(
    global_history: pd.DataFrame, family_contexts: pd.DataFrame
) -> pd.DataFrame:
    """Classify final programs by family-conditional rank agreement.

    For each family context, the winning behavioural reference is the largest
    raw Spearman rho among P/W, P, and -W. A program is density-, profit-, or
    weight-dominant only when the same reference wins in all four families;
    otherwise it is context-using. Reported rhos are arithmetic means of the
    four within-family correlations, so context offsets do not create a
    spurious pooled association.
    """

    final_rows = global_history.groupby("run", as_index=False).tail(1).sort_values(
        "run"
    )
    grid_values = np.linspace(0.01, 1.0, GRID_SIZE)
    profit_grid, weight_grid = np.meshgrid(
        grid_values, grid_values, indexing="ij"
    )
    profit_grid = profit_grid.ravel()
    weight_grid = weight_grid.ravel()
    targets = {
        "density": profit_grid / weight_grid,
        "profit": profit_grid,
        "weight": -weight_grid,
    }
    category_label = {
        "density": "density-dominant",
        "profit": "profit-dominant",
        "weight": "weight-dominant",
    }

    output_rows: list[dict[str, object]] = []
    for record in final_rows.itertuples(index=False):
        tree = decode_gene(str(record.current_best_gene))
        family_results: dict[str, dict[str, float | str]] = {}
        for family in FAMILIES:
            context = family_contexts.loc[family]
            environment = {
                "P": profit_grid,
                "W": weight_grid,
                "O": np.full_like(profit_grid, float(context["O"])),
                "C": np.full_like(profit_grid, float(context["C"])),
                "A": np.full_like(profit_grid, float(context["MP"])),
                "B": np.full_like(profit_grid, float(context["MW"])),
                "1": np.ones_like(profit_grid),
                "0": np.zeros_like(profit_grid),
            }
            scores = evaluate_tree(tree, environment)
            scores = np.clip(
                np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9),
                -1e9,
                1e9,
            )
            correlations = {
                target: float(spearmanr(scores, values).statistic)
                for target, values in targets.items()
            }
            if not all(np.isfinite(value) for value in correlations.values()):
                raise ValueError(f"Undefined Spearman correlation in run {record.run}")
            winner = max(targets, key=lambda target: correlations[target])
            family_results[family] = {**correlations, "winner": winner}

        winners = {str(result["winner"]) for result in family_results.values()}
        category = (
            category_label[next(iter(winners))]
            if len(winners) == 1
            else "context-using"
        )
        output: dict[str, object] = {
            "run": int(record.run),
            "final_generation": int(record.generation),
            "gene": str(record.current_best_gene),
            "ordinary_simplification": str(record.current_best_simplification),
            "latex_expression": expression_to_latex(
                str(record.current_best_simplification)
            ),
            "category": category,
        }
        for target in targets:
            output[f"spearman_{target}"] = float(
                np.mean(
                    [
                        float(family_results[family][target])
                        for family in FAMILIES
                    ]
                )
            )
        for family in FAMILIES:
            output[f"winner_{family}"] = str(family_results[family]["winner"])
            for target in targets:
                output[f"spearman_{target}_{family}"] = float(
                    family_results[family][target]
                )
        output_rows.append(output)

    classifications = pd.DataFrame(output_rows)
    if len(classifications) != N_RUNS:
        raise ValueError(f"Expected 30 final classifications, found {len(classifications)}")
    classifications.to_csv(CLASSIFICATION_PATH, index=False)
    return classifications


def figure_convergence(histories: pd.DataFrame) -> None:
    """Draw the Class and Global fixed-budget convergence comparison."""

    plotted = histories[histories["regime"].isin(REGIMES)]
    lower_limit = max(40.0, math.floor(float(plotted["mean_quality"].min() * 100)))
    upper_limit = min(
        100.2,
        math.ceil(float(plotted["mean_quality"].max() * 100) * 10) / 10 + 0.2,
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_W_FULL, 2.3), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    fig.subplots_adjust(left=0.145, right=0.970, bottom=0.20, top=0.965)

    regime_specs = {
        "Class": (C_CLASS, "-", "(a) Class"),
        "Global": (C_GLOBAL, "--", "(b) Global"),
    }
    for ax, regime in zip(axes, REGIMES):
        color, linestyle, panel_label = regime_specs[regime]
        subset = plotted[plotted["regime"].eq(regime)]
        for _, curve in subset.groupby(["run", "model_id"], sort=False):
            curve = curve.sort_values("generation")
            ax.plot(
                curve["generation"],
                100 * curve["mean_quality"],
                color=color,
                linestyle=linestyle,
                alpha=0.08,
                linewidth=0.5,
                zorder=1,
            )

        generation_summary = subset.groupby("generation")["mean_quality"].agg(
            mean="mean",
            q25=lambda values: values.quantile(0.25),
            q75=lambda values: values.quantile(0.75),
        )
        generations = generation_summary.index.to_numpy(dtype=float)
        mean_pct = 100 * generation_summary["mean"].to_numpy(dtype=float)
        q25_pct = 100 * generation_summary["q25"].to_numpy(dtype=float)
        q75_pct = 100 * generation_summary["q75"].to_numpy(dtype=float)
        ax.fill_between(
            generations,
            q25_pct,
            q75_pct,
            color=color,
            alpha=0.20,
            linewidth=0,
            zorder=2,
        )
        ax.plot(
            generations,
            mean_pct,
            color=color,
            linestyle=linestyle,
            linewidth=1.6,
            zorder=3,
        )
        ax.axvline(
            MAX_GENERATION,
            color=C_BASELINE,
            linestyle=(0, (1.2, 1.8)),
            linewidth=0.8,
            zorder=4,
        )
        ax.text(
            MAX_GENERATION - 0.55,
            lower_limit + 1.5,
            "budget cap",
            rotation=90,
            ha="right",
            va="bottom",
            fontsize=6,
            color=C_BASELINE,
        )
        final_mean = float(mean_pct[-1])
        percent_text = rf"{final_mean:.2f}\%" if USE_TEX else f"{final_mean:.2f}%"
        ax.annotate(
            percent_text,
            xy=(MAX_GENERATION, final_mean),
            xytext=(-4, -5),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=6.5,
            color=color,
        )
        ax.text(
            0.035,
            0.065,
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            color=C_BASELINE,
        )
        ax.set_xlim(0, MAX_GENERATION)
        ax.set_ylim(lower_limit, upper_limit)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_xlabel("Generation")
        prepare_continuous_axis(ax)

    axes[0].set_ylabel(
        percent_axis_label("Training quality").replace(" (", "\n(")
    )
    save_and_report(fig, "f6_convergence")


def merged_run_one_annotations(run_changes: pd.DataFrame) -> list[dict[str, object]]:
    """Merge adjacent genotype changes that have the same simplification."""

    annotations: list[dict[str, object]] = []
    for record in run_changes.sort_values("generation").to_dict("records"):
        simplification = str(record["current_best_simplification"])
        if annotations and annotations[-1]["simplification"] == simplification:
            annotations[-1]["records"].append(record)
        else:
            annotations.append(
                {"simplification": simplification, "records": [record]}
            )
    return annotations


def validate_run_one_trajectory(run_one: pd.DataFrame, changes: pd.DataFrame) -> None:
    """Check the eight expected genotype-level change points and values."""

    expected = {
        0: ("-C*W", 71.73),
        1: ("W*(MW*O - 1)", 73.75),
        3: ("-W/P", 93.18),
        6: ("-W/P", 93.18),
        8: ("-W**2/P", 93.98),
        9: ("MW*W - W/P", 98.62),
        15: ("P/W - 1/P", 98.96),
        23: ("P**2/W", 99.09),
    }
    observed_generations = list(changes.sort_values("generation")["generation"])
    print(
        f"Global run 1 raw-expression change points: {len(changes)} "
        f"at generations {observed_generations}"
    )
    if len(changes) != 8:
        print("  NOTE: expected 8; proceeding with the data-derived count.")
    for generation, (expected_expression, expected_quality) in expected.items():
        record = run_one[run_one["generation"].eq(generation)]
        if record.empty:
            print(f"  NOTE: expected generation {generation} is absent.")
            continue
        observed_expression = str(record.iloc[0]["current_best_simplification"])
        observed_quality = float(record.iloc[0]["mean_quality"] * 100)
        if observed_expression != expected_expression:
            print(
                f"  NOTE: generation {generation} expression is "
                f"{observed_expression!r}, expected {expected_expression!r}."
            )
        if abs(observed_quality - expected_quality) > 0.01:
            print(
                f"  NOTE: generation {generation} quality is "
                f"{observed_quality:.4f}%, expected approximately "
                f"{expected_quality:.2f}%."
            )


def figure_symbolic_trajectory(
    global_history: pd.DataFrame, global_changes: pd.DataFrame
) -> None:
    """Draw run 1's quality path with nonoverlapping expression callouts."""

    run_one = global_history[global_history["run"].eq(1)].sort_values("generation")
    run_changes = global_changes[global_changes["run"].eq(1)].sort_values(
        "generation"
    )
    validate_run_one_trajectory(run_one, run_changes)
    annotations = merged_run_one_annotations(run_changes)
    print(
        f"  Displayed annotations after merging identical simplifications: "
        f"{len(annotations)}"
    )
    for annotation in annotations:
        generations = [int(record["generation"]) for record in annotation["records"]]
        if len(generations) > 1:
            print(
                "  Merged repeated simplified phenotype "
                f"{annotation['simplification']!r} at generations {generations}."
            )

    fig = plt.figure(figsize=(FIG_W_FULL, 3.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[2.72, 1.68], wspace=0.015)
    ax = fig.add_subplot(grid[0, 0])
    ax_labels = fig.add_subplot(grid[0, 1])
    fig.subplots_adjust(left=0.145, right=0.992, bottom=0.155, top=0.975)

    generation = run_one["generation"].to_numpy(dtype=float)
    quality = 100 * run_one["mean_quality"].to_numpy(dtype=float)
    lower_limit = max(40.0, math.floor(float(quality.min()) - 2.0))
    upper_limit = min(100.4, math.ceil(float(quality.max()) * 10) / 10 + 0.5)

    ax.axvspan(15, MAX_GENERATION, color=C_GLOBAL, alpha=0.09, linewidth=0, zorder=0)
    ax.plot(
        generation,
        quality,
        drawstyle="steps-post",
        color=C_GLOBAL,
        linewidth=1.4,
        zorder=2,
    )
    change_quality = 100 * run_changes["mean_quality"].to_numpy(dtype=float)
    ax.plot(
        run_changes["generation"],
        change_quality,
        linestyle="none",
        marker="o",
        markersize=4,
        markerfacecolor=C_GLOBAL,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=4,
    )
    ax.text(
        19.8,
        lower_limit + 1.25,
        "density-dominant\nfrom here",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=C_BASELINE,
    )
    ax.set_xlim(0, MAX_GENERATION)
    ax.set_ylim(lower_limit, upper_limit)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Generation")
    ax.set_ylabel(percent_axis_label("Best-so-far training quality"))
    prepare_continuous_axis(ax)

    ax_labels.axis("off")
    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(0, 1)
    ax_labels.text(
        0.055,
        0.985,
        "g  ·  expression  ·  quality",
        ha="left",
        va="top",
        fontsize=6.0,
        color=C_BASELINE,
    )

    callout_positions = np.linspace(0.12, 0.89, len(annotations))
    for annotation, callout_y in zip(annotations, callout_positions):
        records = annotation["records"]
        generations = [int(record["generation"]) for record in records]
        generation_label = ",".join(str(value) for value in generations)
        representative = records[-1]
        quality_pct = float(representative["mean_quality"] * 100)
        simplification = str(annotation["simplification"])
        latex_expression = expression_to_latex(
            simplification, trajectory_style=True
        )
        percent_text = rf"{quality_pct:.2f}\%" if USE_TEX else f"{quality_pct:.2f}%"
        ax_labels.text(
            0.075,
            float(callout_y),
            rf"g{generation_label}  ${latex_expression}$" + "\n" + percent_text,
            ha="left",
            va="center",
            fontsize=6.5,
            linespacing=1.05,
        )
        for record in records:
            connector = ConnectionPatch(
                xyA=(float(record["generation"]), float(record["mean_quality"] * 100)),
                coordsA=ax.transData,
                xyB=(0.035, float(callout_y)),
                coordsB=ax_labels.transAxes,
                axesA=ax,
                axesB=ax_labels,
                color=C_BASELINE,
                linewidth=0.45,
                linestyle=(0, (1.2, 1.8)),
                alpha=0.55,
                zorder=1,
                clip_on=False,
            )
            fig.add_artist(connector)

    save_and_report(fig, "f7_symbolic_trajectory")


def figure_trajectory_small_multiples(
    global_history: pd.DataFrame, global_changes: pd.DataFrame
) -> None:
    """Draw all 30 Global histories as a compact 5 x 6 diagnostic panel."""

    quality = 100 * global_history["mean_quality"]
    lower_limit = max(40.0, math.floor(float(quality.min()) / 5) * 5)
    upper_limit = min(100.2, math.ceil(float(quality.max()) * 10) / 10 + 0.2)

    fig, axes = plt.subplots(
        5,
        6,
        figsize=(FIG_W_FULL, 3.6),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(
        left=0.130,
        right=0.975,
        bottom=0.125,
        top=0.975,
        wspace=0.12,
        hspace=0.15,
    )

    for run, ax in enumerate(axes.flat, start=1):
        curve = global_history[global_history["run"].eq(run)].sort_values(
            "generation"
        )
        changes = global_changes[global_changes["run"].eq(run)]
        ax.plot(
            curve["generation"],
            100 * curve["mean_quality"],
            drawstyle="steps-post",
            color=C_GLOBAL,
            linestyle="--",
            linewidth=0.65,
            zorder=2,
        )
        ax.plot(
            changes["generation"],
            100 * changes["mean_quality"],
            linestyle="none",
            marker="o",
            markersize=1.8,
            markerfacecolor=C_GLOBAL,
            markeredgecolor=C_GLOBAL,
            markeredgewidth=0.25,
            zorder=3,
        )
        ax.text(
            0.07,
            0.86,
            f"{run}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6,
            color=C_BASELINE,
        )
        ax.set_xlim(0, MAX_GENERATION)
        ax.set_ylim(lower_limit, upper_limit)
        ax.set_xticks([0, 25])
        ax.set_yticks([60, 80, 100])
        prepare_continuous_axis(ax)

    for row_index, row_axes in enumerate(axes):
        for column_index, ax in enumerate(row_axes):
            is_bottom = row_index == axes.shape[0] - 1
            ax.tick_params(
                axis="x",
                which="both",
                labelbottom=False,
                bottom=is_bottom,
            )
            ax.tick_params(
                axis="y",
                which="both",
                labelleft=column_index == 0,
                left=column_index == 0,
            )

    # One pair of endpoint labels serves the shared 0-25 scale and prevents
    # adjacent thumbnail labels from reading as the spurious string "250".
    fig.text(0.130, 0.075, "0", ha="center", va="center", fontsize=7)
    fig.text(0.975, 0.075, "25", ha="center", va="center", fontsize=7)
    fig.supxlabel("Generation", y=0.025, fontsize=8)
    fig.supylabel(
        percent_axis_label("Best-so-far training quality"), x=0.025, fontsize=8
    )
    save_and_report(fig, "f7b_trajectory_small_multiples")


def print_analysis(
    expression_summary: pd.DataFrame,
    late_metrics: pd.DataFrame,
    classifications: pd.DataFrame,
    family_contexts: pd.DataFrame,
) -> None:
    """Print exact manuscript-facing analytical values."""

    summary = expression_summary.iloc[0]
    print("Global distinct best-so-far executable expressions:")
    print(
        f"  mean={summary['mean_distinct_expressions']:.4f}, "
        f"sample SD={summary['sd_distinct_expressions']:.4f}, "
        f"min={int(summary['min_distinct_expressions'])}, "
        f"max={int(summary['max_distinct_expressions'])}, "
        f"total={int(summary['total_distinct_expression_states'])}"
    )
    print("Observed balanced-holdout context means:")
    print(family_contexts.to_string(float_format=lambda value: f"{value:.6f}"))
    print("Late quality improvement (generations 21-25 vs generation 20):")
    for record in late_metrics.itertuples(index=False):
        print(
            f"  {record.regime}: "
            f"{record.models_improving_generations_21_25}/{record.n_models} "
            f"= {100 * record.fraction_improving_generations_21_25:.4f}%"
        )
    print("Final Global behavioural categories:")
    counts = classifications["category"].value_counts()
    for category in (
        "density-dominant",
        "profit-dominant",
        "weight-dominant",
        "context-using",
    ):
        print(f"  {category}: {int(counts.get(category, 0))}/30")
    print("Per-run mean within-family Spearman correlations:")
    print(
        classifications[
            [
                "run",
                "ordinary_simplification",
                "category",
                "spearman_density",
                "spearman_profit",
                "spearman_weight",
                "winner_DEF",
                "winner_MAXP",
                "winner_MAXPW",
                "winner_MINW",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    histories = load_and_validate_histories()
    global_history, global_changes = global_expression_changes(histories)
    expression_summary = summarize_expression_states(global_history)
    late_metrics = compute_late_improvement(histories)
    family_contexts = observed_family_contexts()
    classifications = classify_final_global_expressions(
        global_history, family_contexts
    )
    print_analysis(
        expression_summary, late_metrics, classifications, family_contexts
    )
    figure_convergence(histories)
    figure_symbolic_trajectory(global_history, global_changes)
    # The optional panel is generated for visual QA; retain it only if its
    # final-size PDF remains legible during the mandatory render inspection.
    figure_trajectory_small_multiples(global_history, global_changes)


if __name__ == "__main__":
    main()
