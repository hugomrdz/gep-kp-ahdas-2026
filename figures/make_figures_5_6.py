"""Generate paper Figures 5 and 6 with legible annotations.

The paper includes these 4.82-inch source figures at 0.8 of LNCS text width.
All annotation, axis, tick, chromosome-cell, and footnote text is therefore at
least 10 pt in the source PDF, giving at least 8 pt after the 0.8 scaling.
Data and expression selections are read from the immutable experiment CSVs.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import sympy as sp


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "figs"
sys.path.insert(0, str(HERE))

# Reuse the paper's established backend, palette, and vector-font settings.
from figstyle import C_BASELINE, C_GLOBAL, C_HEAD, C_TAIL, FIG_W_FULL, plt  # noqa: E402
import matplotlib.patheffects as path_effects  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402


MODELS_PATH = ROOT / "results" / "gep_generalization_models.csv"
HISTORIES_PATH = ROOT / "results" / "gep_generalization_histories.csv"
FAMILIES = ("DEF", "MAXP", "MAXPW", "MINW")
HEAD_LENGTH = 8
GENE_LENGTH = 17
MIN_SOURCE_FONT_PT = 10.0

# The paper scales each source PDF by 0.8.  Ten source points become eight.
plt.rcParams.update(
    {
        "font.size": MIN_SOURCE_FONT_PT,
        "axes.labelsize": MIN_SOURCE_FONT_PT,
        "legend.fontsize": MIN_SOURCE_FONT_PT,
        "xtick.labelsize": MIN_SOURCE_FONT_PT,
        "ytick.labelsize": MIN_SOURCE_FONT_PT,
    }
)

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

TRAJECTORY_LATEX = {
    "-C*W": r"-\hat{\rho}W",
    "W*(MW*O - 1)": r"W(\bar{W}O-1)",
    "-W/P": r"-W/P",
    "-W**2/P": r"-W^{2}/P",
    "MW*W - W/P": r"\bar{W}W-W/P",
    "P/W - 1/P": r"P/W-1/P",
    "P**2/W": r"P^{2}/W",
}


def save_figure(fig, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        path = OUTPUT / f"{name}.{extension}"
        # Preserve the exact 4.82-inch construction width.  The shared style's
        # default is a tight box, which can enlarge a PDF around text extents and
        # silently shrink 10 pt labels below 8 pt at manuscript inclusion time.
        with plt.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.0}):
            if extension == "pdf":
                fig.savefig(path, format="pdf", bbox_inches=None)
            elif extension == "svg":
                fig.savefig(path, format="svg", bbox_inches=None)
            else:
                fig.savefig(path, format="png", dpi=600, bbox_inches=None)
        if extension == "svg":
            svg_text = path.read_text(encoding="utf-8")
            path.write_text(
                re.sub(r"<metadata>.*?</metadata>", "", svg_text, flags=re.DOTALL),
                encoding="utf-8",
            )
        print(f"{path.relative_to(ROOT)} bytes={path.stat().st_size}")
    plt.close(fig)


def display_simplification(expression: str) -> str:
    known = {
        "O": r"O",
        "P": r"P",
        "P/W": r"P/W",
        "(P + 1)/W": r"(P+1)/W",
        "P**2/W": r"P^{2}/W",
    }
    if expression not in known:
        raise ValueError(f"Unexpected modal expression: {expression}")
    return known[expression]


def select_f5_rows() -> list[dict[str, object]]:
    models = pd.read_csv(MODELS_PATH)
    rows: list[dict[str, object]] = []
    for family in FAMILIES:
        group = models[
            models["regime"].eq("Class") & models["training_class"].eq(family)
        ]
        assert len(group) == 30
        counts = group["ordinary_simplification"].value_counts()
        maximum = int(counts.max())
        # This is the original plotting script's deterministic lexical tie-break.
        expression = sorted(counts[counts.eq(maximum)].index.astype(str))[0]
        representative = group[
            group["ordinary_simplification"].astype(str).eq(expression)
        ].sort_values(["run", "orf", "gene"]).iloc[0]
        rows.append(
            {
                "label": f"Class {family}",
                "heuristic": family,
                "run": int(representative["run"]),
                "gene": str(representative["gene"]),
                "orf": int(representative["orf"]),
                "expression": expression,
                "frequency": maximum,
            }
        )
    global_row = models[
        models["regime"].eq("Global")
        & models["run"].eq(1)
        & models["gene"].eq("///PW1P1BW0PB1CWP")
        & models["ordinary_simplification"].eq("P**2/W")
    ]
    assert len(global_row) == 1
    selected = global_row.iloc[0]
    rows.append(
        {
            "label": "Global",
            "heuristic": "MAXPW-like",
            "run": 1,
            "gene": str(selected["gene"]),
            "orf": int(selected["orf"]),
            "expression": str(selected["ordinary_simplification"]),
            "frequency": int(
                models[models["regime"].eq("Global")]["ordinary_simplification"]
                .eq(selected["ordinary_simplification"])
                .sum()
            ),
        }
    )
    assert all(len(str(row["gene"])) == GENE_LENGTH for row in rows)
    return rows


def draw_cell(
    ax,
    x: float,
    y: float,
    symbol: str,
    position: int,
    orf: int,
    width: float,
    height: float,
) -> None:
    coding = position < orf
    head = position < HEAD_LENGTH
    patch = Rectangle(
        (x, y),
        width,
        height,
        transform=ax.transAxes,
        facecolor=C_HEAD if head else C_TAIL,
        edgecolor="white",
        linewidth=1.0,
        hatch="\\\\" if head else "...",
        alpha=1.0 if coding else 0.18,
        zorder=2,
    )
    ax.add_patch(patch)
    label = ax.text(
        x + width / 2,
        y + height / 2,
        SYMBOL_LABEL[symbol],
        ha="center",
        va="center",
        fontsize=MIN_SOURCE_FONT_PT,
        transform=ax.transAxes,
        color="white" if coding and head else "#252525",
        alpha=1.0 if coding else 0.50,
        zorder=3,
    )
    if coding and head:
        label.set_path_effects(
            [path_effects.withStroke(linewidth=1.0, foreground=C_HEAD)]
        )


def figure_f5(rows: list[dict[str, object]]) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W_FULL, 3.6))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.015, top=0.99)
    ax.axis("off")
    cell_start = 0.180
    cell_width = 0.0265
    cell_height = 0.078
    annotation_x = 0.650
    row_bottoms = (0.785, 0.625, 0.465, 0.305, 0.145)

    ax.text(
        cell_start + 4 * cell_width,
        0.955,
        "HEAD\npositions 0--7",
        ha="center",
        va="center",
        fontsize=MIN_SOURCE_FONT_PT,
        color=C_BASELINE,
        linespacing=1.0,
        transform=ax.transAxes,
    )
    ax.text(
        cell_start + 12.5 * cell_width,
        0.955,
        "TAIL\npositions 8--16",
        ha="center",
        va="center",
        fontsize=MIN_SOURCE_FONT_PT,
        color=C_BASELINE,
        linespacing=1.0,
        transform=ax.transAxes,
    )

    for row, y in zip(rows, row_bottoms, strict=True):
        row_label = str(row["label"])
        if row_label.startswith("Class "):
            row_label = "Class\n" + row_label.removeprefix("Class ")
        ax.text(
            0.083,
            y + cell_height / 2,
            row_label,
            ha="center",
            va="center",
            fontsize=MIN_SOURCE_FONT_PT,
            linespacing=0.95,
            transform=ax.transAxes,
        )
        for position, symbol in enumerate(str(row["gene"])):
            draw_cell(
                ax,
                cell_start + position * cell_width,
                y,
                symbol,
                position,
                int(row["orf"]),
                cell_width,
                cell_height,
            )
        ax.text(
            annotation_x,
            y + 0.056,
            rf"${display_simplification(str(row['expression']))}$  [{row['heuristic']}]",
            ha="left",
            va="center",
            fontsize=MIN_SOURCE_FONT_PT,
            transform=ax.transAxes,
        )
        ax.text(
            annotation_x,
            y + 0.010,
            rf"${int(row['frequency'])}$/30 runs",
            ha="left",
            va="center",
            fontsize=MIN_SOURCE_FONT_PT,
            color=C_BASELINE,
            transform=ax.transAxes,
        )

    orfs = [int(row["orf"]) for row in rows]
    text = ", ".join(map(str, orfs))
    ax.text(
        cell_start,
        0.035,
        f"Non-coding cells are shaded; ORF lengths: {text}.",
        ha="left",
        va="center",
        fontsize=MIN_SOURCE_FONT_PT,
        fontstyle="italic",
        color=C_BASELINE,
        transform=ax.transAxes,
    )
    save_figure(fig, "f5_recovered_expressions")


def expression_latex(expression: str) -> str:
    if expression in TRAJECTORY_LATEX:
        return TRAJECTORY_LATEX[expression]
    symbols = {
        "P": sp.Symbol("P"),
        "W": sp.Symbol("W"),
        "O": sp.Symbol("O"),
        "C": sp.Symbol(r"\hat{\rho}"),
        "MP": sp.Symbol(r"\bar{P}"),
        "MW": sp.Symbol(r"\bar{W}"),
    }
    return sp.latex(sp.sympify(expression, locals=symbols), order="none")


def trajectory_rows() -> tuple[pd.DataFrame, list[dict[str, object]], int]:
    histories = pd.read_csv(HISTORIES_PATH)
    run = histories[
        histories["regime"].eq("Global") & histories["run"].eq(1)
    ].sort_values("generation")
    assert list(run["generation"]) == list(range(26))
    changes = run[
        run["current_best_expression"].ne(run["current_best_expression"].shift())
    ]
    annotations: list[dict[str, object]] = []
    for record in changes.to_dict("records"):
        simplification = str(record["current_best_simplification"])
        if annotations and annotations[-1]["simplification"] == simplification:
            annotations[-1]["records"].append(record)
        else:
            annotations.append(
                {"simplification": simplification, "records": [record]}
            )
    return run, annotations, len(changes)


def figure_f7(run: pd.DataFrame, annotations: list[dict[str, object]]) -> None:
    fig = plt.figure(figsize=(FIG_W_FULL, 4.15))
    grid = fig.add_gridspec(1, 2, width_ratios=[2.48, 1.84], wspace=0.015)
    ax = fig.add_subplot(grid[0, 0])
    labels = fig.add_subplot(grid[0, 1])
    fig.subplots_adjust(left=0.145, right=0.995, bottom=0.13, top=0.98)

    generations = run["generation"].to_numpy(float)
    quality = 100.0 * run["mean_quality"].to_numpy(float)
    lower = max(40.0, math.floor(float(quality.min()) - 2.0))
    upper = min(100.4, math.ceil(float(quality.max()) * 10) / 10 + 0.5)
    ax.axvspan(15, 25, color=C_GLOBAL, alpha=0.09, linewidth=0, zorder=0)
    ax.plot(
        generations,
        quality,
        drawstyle="steps-post",
        color=C_GLOBAL,
        linewidth=1.4,
        zorder=2,
    )
    change_records = [record for group in annotations for record in group["records"]]
    ax.plot(
        [float(record["generation"]) for record in change_records],
        [100.0 * float(record["mean_quality"]) for record in change_records],
        linestyle="none",
        marker="o",
        markersize=4,
        markerfacecolor=C_GLOBAL,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=4,
    )
    ax.text(
        20,
        lower + 1.4,
        "density-dominant\nfrom here",
        ha="center",
        va="bottom",
        fontsize=MIN_SOURCE_FONT_PT,
        color=C_BASELINE,
    )
    ax.set_xlim(0, 25)
    ax.set_ylim(lower, upper)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best-so-far training quality\n(% of exact optimum)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    labels.axis("off")
    labels.set_xlim(0, 1)
    labels.set_ylim(0, 1)
    labels.text(
        0.04,
        0.985,
        "g · expression · quality",
        ha="left",
        va="top",
        fontsize=MIN_SOURCE_FONT_PT,
        color=C_BASELINE,
    )
    callout_y = np.linspace(0.10, 0.88, len(annotations))
    for group, y in zip(annotations, callout_y, strict=True):
        records = list(group["records"])
        generations_here = ",".join(str(int(row["generation"])) for row in records)
        representative = records[-1]
        latex = expression_latex(str(group["simplification"]))
        quality_pct = 100.0 * float(representative["mean_quality"])
        labels.text(
            0.07,
            float(y),
            rf"g{generations_here}  ${latex}$" + "\n" + f"{quality_pct:.2f}%",
            ha="left",
            va="center",
            fontsize=MIN_SOURCE_FONT_PT,
            linespacing=1.05,
        )
        for record in records:
            fig.add_artist(
                ConnectionPatch(
                    xyA=(float(record["generation"]), 100.0 * float(record["mean_quality"])),
                    coordsA=ax.transData,
                    xyB=(0.025, float(y)),
                    coordsB=labels.transAxes,
                    axesA=ax,
                    axesB=labels,
                    color=C_BASELINE,
                    linewidth=0.55,
                    linestyle=(0, (1.2, 1.8)),
                    alpha=0.60,
                    zorder=1,
                    clip_on=False,
                )
            )
    save_figure(fig, "f7_symbolic_trajectory")


def main() -> None:
    rows = select_f5_rows()
    print("Figure 5 selections:")
    for row in rows:
        print(
            f"{row['label']}: run={row['run']} gene={row['gene']} orf={row['orf']} "
            f"expression={row['expression']} frequency={row['frequency']}/30"
        )
    figure_f5(rows)
    run, annotations, raw_changes = trajectory_rows()
    print(f"Figure 6 run-1 raw expression changes={raw_changes}")
    print(
        "Figure 6 displayed annotations="
        f"{len(annotations)} (identical -W/P states merged)"
    )
    for group in annotations:
        generations = [int(row["generation"]) for row in group["records"]]
        quality = 100.0 * float(group["records"][-1]["mean_quality"])
        print(
            f"generations={generations} expression={group['simplification']} "
            f"quality_pct={quality:.8f}"
        )
    figure_f7(run, annotations)
    print(f"minimum_source_font_pt={MIN_SOURCE_FONT_PT:.1f}")
    print(f"minimum_after_0.8_scaling_pt={0.8 * MIN_SOURCE_FONT_PT:.1f}")


if __name__ == "__main__":
    main()
