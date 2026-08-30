"""Generate the two LNCS-sized interpretability figures for the GEP study.

Run from any directory with:

    .venv/bin/python figures/make_interpretability_figures.py

The model rows and modal phenotypes are validated before either figure is
constructed.  All figure styling and all three output formats come from the
exact shared ``figstyle.py`` module supplied for the paper.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(HERE)

# The shared module is the single source of truth for backend, dimensions,
# typography, palette, vector-font settings, and the three-format save helper.
from figstyle import (  # noqa: E402
    C_BASELINE,
    C_HEAD,
    C_TAIL,
    FIG_W_FULL,
    plt,
    save,
)
import matplotlib.patheffects as path_effects  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch, Rectangle  # noqa: E402


MODELS_PATH = ROOT / "results" / "gep_generalization_models.csv"
OUTPUT_DIR = HERE / "figs"

CLASSES = ("DEF", "MAXP", "MAXPW", "MINW")
N_RUNS = 30
HEAD_LENGTH = 8
TAIL_LENGTH = 9
CHROMOSOME_LENGTH = HEAD_LENGTH + TAIL_LENGTH
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2}

# Single-character genotype aliases are converted at the drawing boundary.
# In particular, C is the correlation terminal and must never be confused with
# the paper's symbol C for knapsack capacity.
SYMBOL_LABEL = {
    "+": r"$+$",
    "-": r"$-$",
    "*": r"$\times$",
    "/": r"$/$",
    "P": r"$P$",
    "W": r"$W$",
    "O": r"$O$",
    "C": r"$\hat{\rho}$",
    "A": r"$\bar{P}$",
    "B": r"$\bar{W}$",
    "1": r"$1$",
    "0": r"$0$",
}


def expressed_length(gene: str) -> int:
    """Return the ORF length by closing breadth-first argument slots."""

    open_slots = 1
    for position, symbol in enumerate(gene, start=1):
        open_slots -= 1
        open_slots += ARITY.get(symbol, 0)
        if open_slots == 0:
            return position
    raise ValueError(f"Gene did not close into a valid expression tree: {gene}")


def load_and_select_models() -> tuple[pd.Series, list[dict[str, object]]]:
    """Validate the requested rows and select modal class phenotypes from data."""

    models = pd.read_csv(MODELS_PATH)
    required = {
        "regime",
        "run",
        "training_class",
        "gene",
        "orf",
        "expression",
        "ordinary_simplification",
    }
    missing = required.difference(models.columns)
    if missing:
        raise ValueError(f"Models CSV is missing required columns: {sorted(missing)}")

    evolutionary = models[models["regime"].isin(["Class", "Global"])].copy()
    if len(evolutionary) != 150:
        raise ValueError(f"Expected 150 Class/Global models, found {len(evolutionary)}")

    # Verify every stored ORF against the Karva breadth-first closure rule.
    calculated_orf = evolutionary["gene"].map(expressed_length)
    if not calculated_orf.eq(evolutionary["orf"]).all():
        bad = evolutionary.loc[
            ~calculated_orf.eq(evolutionary["orf"]),
            ["regime", "run", "training_class", "gene", "orf"],
        ]
        raise ValueError(f"Stored ORF mismatch:\n{bad.to_string(index=False)}")
    if not evolutionary["gene"].str.len().eq(CHROMOSOME_LENGTH).all():
        raise ValueError("Every plotted chromosome must contain exactly 17 symbols")

    requested_f1 = evolutionary[
        evolutionary["regime"].eq("Class")
        & evolutionary["run"].eq(1)
        & evolutionary["training_class"].eq("MINW")
        & evolutionary["gene"].eq("/+W1PPC-0CPB0P0PP")
        & evolutionary["orf"].eq(5)
        & evolutionary["expression"].eq("pdiv((1 + P), W)")
        & evolutionary["ordinary_simplification"].eq("(P + 1)/W")
    ]
    if len(requested_f1) != 1:
        raise ValueError(
            "The exact run-1 Class-MINW model requested for f1 was not found"
        )
    f1_model = requested_f1.iloc[0]

    selections: list[dict[str, object]] = []
    for training_class in CLASSES:
        group = evolutionary[
            evolutionary["regime"].eq("Class")
            & evolutionary["training_class"].eq(training_class)
        ].copy()
        if len(group) != N_RUNS or set(group["run"]) != set(range(1, N_RUNS + 1)):
            raise ValueError(f"Expected 30 complete Class runs for {training_class}")

        counts = group["ordinary_simplification"].value_counts()
        modal_count = int(counts.max())
        modal_expressions = sorted(counts[counts.eq(modal_count)].index.astype(str))
        # A lexical tie-break makes the MINW three-way modal tie reproducible.
        modal_simplification = modal_expressions[0]
        representative = group[
            group["ordinary_simplification"].astype(str).eq(modal_simplification)
        ].sort_values(["run", "orf", "gene"]).iloc[0]
        selections.append(
            {
                "label": f"Class {training_class}",
                "training_class": training_class,
                "run": int(representative["run"]),
                "gene": str(representative["gene"]),
                "orf": int(representative["orf"]),
                "simplification": modal_simplification,
                "frequency": modal_count,
                "heuristic": training_class,
                "modal_tie": len(modal_expressions) > 1,
                "modal_candidates": modal_expressions,
            }
        )

    requested_global = evolutionary[
        evolutionary["regime"].eq("Global")
        & evolutionary["run"].eq(1)
        & evolutionary["gene"].eq("///PW1P1BW0PB1CWP")
        & evolutionary["ordinary_simplification"].eq("P**2/W")
    ]
    if len(requested_global) != 1:
        raise ValueError("The required run-1 Global model was not found")
    global_model = requested_global.iloc[0]
    global_group = evolutionary[evolutionary["regime"].eq("Global")]
    if len(global_group) != N_RUNS:
        raise ValueError(f"Expected 30 Global models, found {len(global_group)}")
    global_frequency = int(
        global_group["ordinary_simplification"]
        .eq(global_model["ordinary_simplification"])
        .sum()
    )
    selections.append(
        {
            "label": "Global",
            "training_class": "Global",
            "run": int(global_model["run"]),
            "gene": str(global_model["gene"]),
            "orf": int(global_model["orf"]),
            "simplification": str(global_model["ordinary_simplification"]),
            "frequency": global_frequency,
            "heuristic": "MAXPW-like",
            "modal_tie": False,
            "modal_candidates": [],
        }
    )

    return f1_model, selections


def draw_gene_cell(
    ax,
    *,
    x: float,
    y: float,
    symbol: str,
    position: int,
    orf: int,
    width: float = 1.0,
    height: float = 1.0,
    fontsize: float = 7.0,
) -> None:
    """Draw one head/tail cell with coding status and genotype notation."""

    is_head = position < HEAD_LENGTH
    is_coding = position < orf
    patch = Rectangle(
        (x, y),
        width,
        height,
        facecolor=C_HEAD if is_head else C_TAIL,
        edgecolor="white",
        linewidth=1.0,
        # Backward diagonal hatching keeps the literal division symbol visible.
        hatch="\\\\" if is_head else "...",
        alpha=1.0 if is_coding else 0.18,
        zorder=3,
    )
    ax.add_patch(patch)
    symbol_text = ax.text(
        x + width / 2,
        y + height / 2,
        SYMBOL_LABEL[symbol],
        ha="center",
        va="center",
        fontsize=fontsize,
        color="white" if is_coding and is_head else "#252525",
        alpha=1.0 if is_coding else 0.45,
        zorder=4,
    )
    # A thin blue keyline separates white symbols from the white head hatch;
    # otherwise the division symbol can visually disappear into a hatch stroke.
    if is_coding and is_head:
        symbol_text.set_path_effects(
            [path_effects.withStroke(linewidth=1.05, foreground=C_HEAD)]
        )


def draw_bracket(ax, x0: float, x1: float, y: float, label: str) -> None:
    """Draw a compact square bracket under a contiguous chromosome region."""

    ax.plot([x0, x1], [y, y], color=C_BASELINE, linewidth=0.6, clip_on=False)
    ax.plot([x0, x0], [y, y + 0.12], color=C_BASELINE, linewidth=0.6, clip_on=False)
    ax.plot([x1, x1], [y, y + 0.12], color=C_BASELINE, linewidth=0.6, clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.17, label, ha="center", va="top", fontsize=6.5)


def save_and_report(fig, name: str) -> None:
    """Save through figstyle, report sizes, and enforce the PDF size ceiling."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    expected_size = tuple(float(value) for value in fig.get_size_inches())
    # figstyle uses bbox_inches="tight".  This invisible in-layout rectangle
    # preserves the requested physical canvas after its mandated padding.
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


def figure_karva_anatomy(model: pd.Series) -> None:
    """Draw the requested genotype-to-phenotype anatomy from a real model."""

    gene = str(model["gene"])
    orf = int(model["orf"])
    fig, (ax_strip, ax_tree) = plt.subplots(
        2,
        1,
        figsize=(FIG_W_FULL, 3.4),
        gridspec_kw={"height_ratios": [1, 2.2], "hspace": 0.12},
    )
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.035, top=0.975)

    ax_strip.axis("off")
    ax_strip.set_xlim(-0.35, 17.35)
    ax_strip.set_ylim(-1.90, 1.48)
    ax_strip.set_aspect("equal", adjustable="box")

    for position, symbol in enumerate(gene):
        draw_gene_cell(
            ax_strip,
            x=float(position),
            y=0.0,
            symbol=symbol,
            position=position,
            orf=orf,
            fontsize=7.0,
        )
        ax_strip.text(
            position + 0.5,
            -0.22,
            str(position),
            ha="center",
            va="top",
            fontsize=6,
            color=C_BASELINE,
        )

    ax_strip.plot([8, 8], [-0.03, 1.21], color=C_BASELINE, linewidth=0.7)
    ax_strip.text(
        8,
        1.28,
        r"head $|$ tail",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=C_BASELINE,
    )
    draw_bracket(ax_strip, 0.0, float(orf), -0.58, "ORF (expressed)")
    draw_bracket(ax_strip, float(orf), 17.0, -0.58, "non-coding")
    ax_strip.text(
        8.5,
        -1.43,
        r"$t=h(a_{\max}-1)+1=8(2-1)+1=9$",
        ha="center",
        va="center",
        fontsize=7.2,
    )

    ax_tree.axis("off")
    ax_tree.set_xlim(0.0, 13.0)
    ax_tree.set_ylim(0.35, 4.85)
    ax_tree.set_aspect("equal", adjustable="box")

    positions = {
        "root": (4.0, 4.15),
        "plus": (2.65, 2.70),
        "weight": (5.35, 2.70),
        "one": (1.75, 1.05),
        "profit": (3.55, 1.05),
    }
    edges = (
        ("root", "plus"),
        ("root", "weight"),
        ("plus", "one"),
        ("plus", "profit"),
    )
    for parent, child in edges:
        x_values = [positions[parent][0], positions[child][0]]
        y_values = [positions[parent][1], positions[child][1]]
        ax_tree.plot(
            x_values,
            y_values,
            color=C_BASELINE,
            linewidth=0.75,
            zorder=1,
        )

    node_specs = {
        "root": (r"$\mathrm{pdiv}$", True),
        "plus": (r"$+$", True),
        "weight": (r"$W$", False),
        "one": (r"$1$", False),
        "profit": (r"$P$", False),
    }
    for node_name, (label, is_function) in node_specs.items():
        x, y = positions[node_name]
        circle = Circle(
            (x, y),
            radius=0.39,
            facecolor=C_HEAD if is_function else C_TAIL,
            edgecolor="white",
            linewidth=0.9,
            hatch="\\\\" if is_function else "...",
            zorder=3,
        )
        ax_tree.add_patch(circle)
        ax_tree.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            color="white" if is_function else "#252525",
            zorder=4,
        )

    # Karva notation is consumed breadth-first: /, +, W, 1, P.
    breadth_first_nodes = ("root", "plus", "weight", "one", "profit")
    for gene_position, node_name in enumerate(breadth_first_nodes):
        connector = ConnectionPatch(
            xyA=(gene_position + 0.5, -0.02),
            coordsA=ax_strip.transData,
            xyB=positions[node_name],
            coordsB=ax_tree.transData,
            axesA=ax_strip,
            axesB=ax_tree,
            color=C_BASELINE,
            linewidth=0.5,
            linestyle=(0, (1.2, 2.0)),
            alpha=0.42,
            zorder=0,
            clip_on=False,
        )
        fig.add_artist(connector)

    ax_tree.text(
        7.15,
        3.58,
        r"$s_i=\mathrm{pdiv}(1+P_i,\;W_i)$",
        ha="left",
        va="center",
        fontsize=8.0,
    )
    ax_tree.text(
        7.15,
        2.83,
        r"$\phantom{s_i}=(P_i+1)/W_i$",
        ha="left",
        va="center",
        fontsize=8.0,
    )
    ax_tree.text(
        7.15,
        1.88,
        r"$P_i\in[0,1]\Rightarrow$ ranking $\approx$ ascending weight",
        ha="left",
        va="center",
        fontsize=7.0,
    )

    save_and_report(fig, "f1_karva_anatomy")


def simplification_label(expression: str) -> str:
    """Return compact paper notation for the selected simplified expressions."""

    known = {
        "O": r"$O$",
        "P": r"$P$",
        "P/W": r"$P/W$",
        "(P + 1)/W": r"$(P+1)/W$",
        "P**2/W": r"$P^{2}/W$",
    }
    if expression not in known:
        raise ValueError(f"No publication notation registered for {expression!r}")
    return known[expression]


def figure_recovered_expressions(selections: list[dict[str, object]]) -> None:
    """Draw modal class phenotypes and the specified run-1 global phenotype."""

    if len(selections) != 5:
        raise ValueError(f"Expected five recovered-expression rows, found {len(selections)}")

    fig, ax = plt.subplots(figsize=(FIG_W_FULL, 3.2))
    fig.subplots_adjust(left=0.012, right=0.995, bottom=0.025, top=0.985)
    ax.axis("off")
    ax.set_xlim(0.0, 32.0)
    ax.set_ylim(0.0, 20.4)
    ax.set_aspect("equal", adjustable="box")

    cell_start = 5.25
    row_bottoms = (17.15, 13.75, 10.35, 6.95, 3.55)
    annotation_x = 22.70

    ax.text(
        cell_start + HEAD_LENGTH / 2,
        19.35,
        "head: functions or terminals",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C_BASELINE,
    )
    ax.text(
        cell_start + HEAD_LENGTH + TAIL_LENGTH / 2,
        19.35,
        "tail: terminals only",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C_BASELINE,
    )
    ax.text(
        annotation_x,
        19.35,
        "simplification and recovery",
        ha="left",
        va="center",
        fontsize=6.2,
        color=C_BASELINE,
    )

    for row, y in zip(selections, row_bottoms):
        gene = str(row["gene"])
        orf = int(row["orf"])
        ax.text(
            cell_start - 0.45,
            y + 0.50,
            str(row["label"]),
            ha="right",
            va="center",
            fontsize=7.0,
        )
        for position, symbol in enumerate(gene):
            draw_gene_cell(
                ax,
                x=cell_start + position,
                y=y,
                symbol=symbol,
                position=position,
                orf=orf,
                fontsize=6.0,
            )

        ax.text(
            annotation_x,
            y + 0.68,
            f"{simplification_label(str(row['simplification']))}"
            f"   [{row['heuristic']}]",
            ha="left",
            va="center",
            fontsize=7.0,
        )
        ax.text(
            annotation_x,
            y + 0.24,
            rf"${int(row['frequency'])}$/30 runs",
            ha="left",
            va="center",
            fontsize=6.5,
            color=C_BASELINE,
        )

    orf_values = [int(row["orf"]) for row in selections]
    orf_text = ", ".join(str(value) for value in orf_values[:-1])
    orf_text += f", and {orf_values[-1]}"
    ax.text(
        cell_start,
        1.18,
        f"Shaded cells are non-coding; ORF lengths are {orf_text}, respectively.",
        ha="left",
        va="center",
        fontsize=6.0,
        fontstyle="italic",
        color=C_BASELINE,
    )

    save_and_report(fig, "f5_recovered_expressions")


def print_selection_validation(selections: list[dict[str, object]]) -> None:
    """Emit exact run/gene/frequency choices for manuscript traceability."""

    print("Selected f5 models (modal class ties break lexically, then by first run):")
    for row in selections:
        tie_note = ""
        if row["modal_tie"]:
            tie_note = f"; tied modes={row['modal_candidates']}"
        print(
            f"  {row['label']:11s}: run={row['run']:2d}, orf={row['orf']:2d}, "
            f"frequency={row['frequency']:2d}/30, "
            f"simplification={row['simplification']}, gene={row['gene']}"
            f"{tie_note}"
        )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    f1_model, selections = load_and_select_models()
    print(
        "Verified f1 model: "
        f"Class-MINW run {int(f1_model['run'])}, gene={f1_model['gene']}, "
        f"ORF={int(f1_model['orf'])}, expression={f1_model['expression']}"
    )
    print_selection_validation(selections)
    figure_karva_anatomy(f1_model)
    figure_recovered_expressions(selections)


if __name__ == "__main__":
    main()
