"""Generate the three LNCS-sized publication figures for the GEP study.

Run from any directory with:

    .venv/bin/python figures/make_effectiveness_figures.py

The script validates the balanced-holdout design and every supplied numerical
sanity target before it constructs any of the three publication figures.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.patheffects as path_effects


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(HERE)

# Every figure script imports the exact shared style module supplied for the
# paper. Its save() function writes relative to this script's working folder.
from figstyle import (  # noqa: E402
    C_BASELINE,
    C_CLASS,
    C_GLOBAL,
    C_SPECIALIST,
    FIG_W_FULL,
    USE_TEX,
    plt,
    save,
)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402


EVALUATIONS_PATH = ROOT / "results" / "gep_generalization_evaluations.csv"
BASELINES_PATH = ROOT / "results" / "gep_generalization_baselines.csv"
OUTPUT_DIR = HERE / "figs"

CLASSES = ("DEF", "MAXP", "MAXPW", "MINW")
N_RUNS = 30
N_HOLDOUT = 300
N_PER_CLASS = 75
T_CRITICAL_975_DF29 = 2.04523
TOLERANCE_PP = 0.001
MIN_SOURCE_FONT_PT = 10.0

EXPECTED_FAMILY = {
    ("Class", "DEF"): (99.7943, 0.0000),
    ("Class", "MAXP"): (99.9275, 0.0084),
    ("Class", "MAXPW"): (99.7805, 0.1217),
    ("Class", "MINW"): (99.7962, 0.1048),
    ("Global", "DEF"): (99.1527, 0.4711),
    ("Global", "MAXP"): (99.8224, 0.1901),
    ("Global", "MAXPW"): (99.2121, 0.5064),
    ("Global", "MINW"): (97.1294, 0.4348),
}


def require_boolean(series: pd.Series) -> pd.Series:
    """Normalize a CSV Boolean field without treating nonempty text as true."""

    if series.dtype == bool:
        return series
    normalized = series.astype(str).str.strip().str.lower()
    converted = normalized.map({"true": True, "false": False})
    if converted.isna().any():
        bad = series[converted.isna()].unique()
        raise ValueError(f"Unrecognized Boolean values: {bad}")
    return converted.astype(bool)


def load_and_validate() -> dict[str, object]:
    """Calculate every plotted quantity and enforce the requested stop gate."""

    evaluations = pd.read_csv(EVALUATIONS_PATH)
    baselines = pd.read_csv(BASELINES_PATH)
    baselines["primary_holdout"] = require_boolean(baselines["primary_holdout"])

    holdout = evaluations[
        evaluations["scope"].eq("balanced-holdout")
        & evaluations["regime"].isin(["Class", "Global"])
    ].copy()
    primary_baselines = baselines[baselines["primary_holdout"]].copy()

    assert holdout.groupby(["regime", "run"]).size().eq(N_HOLDOUT).all()
    assert holdout.groupby(["regime", "run", "class"]).size().eq(N_PER_CLASS).all()
    assert set(holdout["run"]) == set(range(1, N_RUNS + 1))
    assert set(holdout["class"]) == set(CLASSES)
    assert primary_baselines.groupby("method").size().eq(N_HOLDOUT).all()
    assert (
        primary_baselines.groupby(["class", "method"]).size().eq(N_PER_CLASS).all()
    )

    family_run_means = (
        holdout.groupby(["regime", "class", "run"])["quality"]
        .mean()
        .mul(100)
        .rename("run_mean_pct")
        .reset_index()
    )
    family_stats = family_run_means.groupby(["regime", "class"])[
        "run_mean_pct"
    ].agg(["mean", "std"])

    print("Family sanity gate (percentage points):")
    for key, (expected_mean, expected_sd) in EXPECTED_FAMILY.items():
        observed_mean = float(family_stats.loc[key, "mean"])
        observed_sd = float(family_stats.loc[key, "std"])
        mean_error = abs(observed_mean - expected_mean)
        sd_error = abs(observed_sd - expected_sd)
        print(
            f"  {key[0]:6s} {key[1]:5s}: "
            f"mean={observed_mean:.10f}, SD={observed_sd:.10f}, "
            f"absolute deviations=({mean_error:.7f}, {sd_error:.7f})"
        )
        if mean_error > TOLERANCE_PP or sd_error > TOLERANCE_PP:
            raise RuntimeError(
                f"STOP before drawing: {key} differs from its target by more "
                f"than {TOLERANCE_PP} percentage points."
            )

    class_rule_rows = primary_baselines[
        primary_baselines["method"].eq(primary_baselines["class"])
    ]
    assert len(class_rule_rows) == N_HOLDOUT
    class_rule_overall = float(class_rule_rows["quality"].mean() * 100)
    class_rule_by_family = (
        class_rule_rows.groupby("class")["quality"].mean().mul(100).reindex(CLASSES)
    )
    universal_maxpw = float(
        primary_baselines[primary_baselines["method"].eq("MAXPW")]["quality"].mean()
        * 100
    )
    print(f"Class-label rule reference = {class_rule_overall:.12f}%")
    print(f"Universal MAXPW reference   = {universal_maxpw:.12f}%")
    assert abs(class_rule_overall - 99.8638) < TOLERANCE_PP
    assert abs(universal_maxpw - 93.3438) < TOLERANCE_PP

    overall_run_means = (
        holdout.groupby(["regime", "run"])["quality"]
        .mean()
        .mul(100)
        .unstack("regime")
        .sort_index()
    )
    assert list(overall_run_means.index) == list(range(1, N_RUNS + 1))

    specialist = evaluations[
        evaluations["regime"].eq("Specialist")
        & evaluations["eval_split"].eq("Test")
        & evaluations["scope"].eq("fitted")
    ].copy()
    assert specialist.groupby("run").size().eq(400).all()
    specialist_run_means = specialist.groupby("run")["quality"].mean().mul(100)
    assert list(specialist_run_means.index) == list(range(1, N_RUNS + 1))

    differences = overall_run_means["Class"] - overall_run_means["Global"]
    mean_difference = float(differences.mean())
    difference_se = float(differences.std(ddof=1) / np.sqrt(N_RUNS))
    ci_low = mean_difference - T_CRITICAL_975_DF29 * difference_se
    ci_high = mean_difference + T_CRITICAL_975_DF29 * difference_se
    assert abs(mean_difference - 0.9955) < TOLERANCE_PP
    assert abs(ci_low - 0.8802) < TOLERANCE_PP
    assert abs(ci_high - 1.1107) < TOLERANCE_PP
    assert int(differences.idxmax()) == 14
    assert abs(float(differences.max()) - 2.073) < TOLERANCE_PP

    overall_values = {
        "Class": float(overall_run_means["Class"].mean()),
        "Global": float(overall_run_means["Global"].mean()),
        "Specialist": float(specialist_run_means.mean()),
        "Class-label rule": class_rule_overall,
        "Universal MAXPW": universal_maxpw,
    }
    expected_overall = {
        "Class": 99.8246,
        "Global": 98.8292,
        "Specialist": 99.8899,
        "Class-label rule": 99.8638,
        "Universal MAXPW": 93.3438,
    }
    print("Figure 2 plotted means (% of exact optimum):")
    for label, observed in overall_values.items():
        print(f"  {label:16s} {observed:.4f}")
        if abs(observed - expected_overall[label]) > TOLERANCE_PP:
            raise RuntimeError(f"{label} no longer matches its fixed target")

    expected_class_rule = np.array([99.7943, 99.9260, 99.9036, 99.8315])
    observed_class_rule = class_rule_by_family.to_numpy(dtype=float)
    if not np.all(np.abs(observed_class_rule - expected_class_rule) <= TOLERANCE_PP):
        raise RuntimeError("Per-family class-label values changed")
    print("Figure 3 plotted values (% of exact optimum; delta in pp):")
    for family in CLASSES:
        class_mean = float(family_stats.loc[("Class", family), "mean"])
        global_mean = float(family_stats.loc[("Global", family), "mean"])
        rule_mean = float(class_rule_by_family.loc[family])
        delta = class_mean - global_mean
        print(
            f"  {family:5s} Class={class_mean:.4f}  Global={global_mean:.4f}  "
            f"Class-label={rule_mean:.4f}  delta={delta:+.2f}"
        )

    return {
        "family_stats": family_stats,
        "class_rule_overall": class_rule_overall,
        "class_rule_by_family": class_rule_by_family,
        "universal_maxpw": universal_maxpw,
        "overall_run_means": overall_run_means,
        "specialist_run_means": specialist_run_means,
        "differences": differences,
        "mean_difference": mean_difference,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def quality_axis_label() -> str:
    return (
        r"Quality (\% of exact optimum)"
        if USE_TEX
        else "Quality (% of exact optimum)"
    )


def prepare_axis(ax) -> None:
    """Apply the common continuous-axis requirements without changing rcParams."""

    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def report_smallest_font(fig, name: str) -> float:
    """Print and enforce the minimum visible source font for a figure."""

    fig.canvas.draw()
    visible_text = [
        artist
        for artist in fig.findobj(match=Text)
        if artist.get_visible() and artist.get_text().strip()
    ]
    smallest = min(float(artist.get_fontsize()) for artist in visible_text)
    print(f"{name} smallest visible source font = {smallest:.1f} pt")
    if smallest < MIN_SOURCE_FONT_PT:
        raise RuntimeError(
            f"{name} uses {smallest:.1f} pt text; minimum is "
            f"{MIN_SOURCE_FONT_PT:.1f} pt"
        )
    return smallest


def assert_text_clearance(fig, ax, text_artists, bar_artists, name: str) -> None:
    """Verify that labels stay inside their bars or completely clear of them."""

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    for text_artist in text_artists:
        text_box = text_artist.get_window_extent(renderer)
        if text_box.x0 < axes_box.x0 or text_box.x1 > axes_box.x1:
            raise RuntimeError(f"{name}: annotation is clipped by the axes")
        for bar_artist in bar_artists:
            bar_box = bar_artist.get_window_extent(renderer)
            if text_box.overlaps(bar_box):
                raise RuntimeError(f"{name}: annotation overlaps a bar")


def assert_labels_inside_bars(fig, labels_and_bars, name: str) -> None:
    """Fail if a numeric label extends beyond its own bar's horizontal edges."""

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, bar in labels_and_bars:
        label_box = label.get_window_extent(renderer)
        bar_box = bar.get_window_extent(renderer)
        if label_box.x0 < bar_box.x0 or label_box.x1 > bar_box.x1:
            raise RuntimeError(
                f"{name}: value label {label.get_text()!r} exceeds its bar "
                f"({label_box.width:.2f}px label vs {bar_box.width:.2f}px bar)"
            )


def assert_tick_labels_disjoint(fig, tick_labels, name: str) -> None:
    """Fail if adjacent categorical tick labels collide after final layout."""

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for label in tick_labels]
    for left_box, right_box in zip(boxes, boxes[1:]):
        if left_box.overlaps(right_box):
            raise RuntimeError(f"{name}: adjacent x-axis labels overlap")


def save_and_report(fig, name: str) -> None:
    """Use figstyle.save, report all sizes, and enforce the 500 KB PDF ceiling."""

    expected_size = tuple(float(value) for value in fig.get_size_inches())
    # figstyle deliberately uses bbox_inches="tight". This invisible in-layout
    # rectangle preserves the requested physical canvas after the mandated
    # 0.02-inch tight-bbox padding is added, so the vector file is final-size.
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
    print(f"Saved {name} at final construction size {expected_size[0]:.2f} x {expected_size[1]:.2f} in")
    for extension in ("pdf", "svg", "png"):
        path = OUTPUT_DIR / f"{name}.{extension}"
        size_bytes = path.stat().st_size
        print(f"  {path.relative_to(ROOT)}: {size_bytes:,} bytes ({size_bytes / 1024:.1f} KB)")
        if extension == "pdf" and size_bytes > 500 * 1024:
            raise RuntimeError(f"{path} exceeds the 500 KB PDF limit")
    print("  PDF size check: PASS (<= 500 KB)")


def figure_overall_effectiveness(values: dict[str, object]) -> None:
    run_means: pd.DataFrame = values["overall_run_means"]
    specialist_run_means: pd.Series = values["specialist_run_means"]
    means = np.array(
        [
            run_means["Class"].mean(),
            run_means["Global"].mean(),
            specialist_run_means.mean(),
        ]
    )
    standard_deviations = np.array(
        [
            run_means["Class"].std(ddof=1),
            run_means["Global"].std(ddof=1),
            specialist_run_means.std(ddof=1),
        ]
    )

    fig, ax = plt.subplots(figsize=(FIG_W_FULL, 2.6))
    positions = np.array([0.0, 1.3, 2.6])
    ax.axvspan(
        positions[0] - 0.46,
        positions[0] + 0.46,
        color=C_CLASS,
        alpha=0.055,
        zorder=0,
    )
    ax.axvspan(
        positions[1] - 0.46,
        positions[1] + 0.46,
        color=C_GLOBAL,
        alpha=0.055,
        zorder=0,
    )

    bar_specs = (
        (C_CLASS, "", C_CLASS),
        (C_GLOBAL, "\\\\", "white"),
        (C_SPECIALIST, "///", "white"),
    )
    bar_artists = []
    for position, mean, sd, (colour, hatch, edgecolour) in zip(
        positions, means, standard_deviations, bar_specs, strict=True
    ):
        bar = ax.bar(
            position,
            mean,
            width=0.96,
            color=colour,
            edgecolor=edgecolour,
            linewidth=0.6,
            hatch=hatch,
            yerr=sd,
            error_kw={
                "ecolor": "black",
                "elinewidth": 0.8,
                "capsize": 2,
                "capthick": 0.8,
            },
            zorder=3,
        )[0]
        bar_artists.append(bar)
        ax.text(
            position,
            mean + sd + 0.07,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            zorder=5,
        )

    class_rule = float(values["class_rule_overall"])
    universal_maxpw = float(values["universal_maxpw"])
    ax.axhline(
        class_rule,
        color=C_BASELINE,
        linestyle="--",
        linewidth=0.9,
        zorder=2,
    )
    ax.axhline(
        universal_maxpw,
        color=C_BASELINE,
        linestyle=":",
        linewidth=1.0,
        zorder=2,
    )
    reference_annotations = [
        ax.text(
            4.90,
            class_rule - 0.08,
            f"class-label: {class_rule:.2f}\n(uses label)",
            ha="right",
            va="top",
            fontsize=10,
            color=C_BASELINE,
            linespacing=0.9,
            zorder=6,
        ),
        ax.text(
            4.90,
            universal_maxpw + 0.07,
            f"MAXPW: {universal_maxpw:.2f}\n(label-free)",
            ha="right",
            va="bottom",
            fontsize=10,
            color=C_BASELINE,
            linespacing=0.9,
            zorder=6,
        ),
    ]

    label_using_tag = ax.text(
        positions[0],
        92.06,
        "uses\nfamily\nlabel",
        ha="center",
        va="bottom",
        fontsize=10,
        linespacing=0.68,
    )
    label_free_tag = ax.text(
        positions[1],
        92.14,
        "label-free",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    ax.set_xticks(
        positions,
        ["Class GEP\n(4 formulas)", "Global GEP\n(1 formula)", "Specialist\n(fitted)"],
    )
    ax.set_ylabel(quality_axis_label(), labelpad=4, fontsize=10)
    ax.set_ylim(92, 100.2)
    ax.set_yticks([92, 94, 96, 98, 100])
    # Reserve genuine whitespace for the direct labels instead of masking the
    # Specialist bar with an opaque annotation background.
    ax.set_xlim(-0.55, 5.00)
    ax.tick_params(axis="x", pad=4, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    prepare_axis(ax)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.28, top=0.91)
    assert np.allclose(fig.get_size_inches(), (FIG_W_FULL, 2.6))
    assert_text_clearance(
        fig,
        ax,
        reference_annotations,
        bar_artists,
        "f2_overall_effectiveness",
    )
    assert_tick_labels_disjoint(
        fig, ax.get_xticklabels(), "f2_overall_effectiveness"
    )
    assert_labels_inside_bars(
        fig,
        [(label_using_tag, bar_artists[0]), (label_free_tag, bar_artists[1])],
        "f2_overall_effectiveness",
    )
    report_smallest_font(fig, "f2_overall_effectiveness")
    save_and_report(fig, "f2_overall_effectiveness")


def figure_by_family(values: dict[str, object]) -> None:
    family_stats: pd.DataFrame = values["family_stats"]
    class_rule: pd.Series = values["class_rule_by_family"]
    positions = np.arange(len(CLASSES), dtype=float)
    width = 0.44
    offset = 0.235
    group_half_width = offset + width / 2

    class_means = np.array(
        [family_stats.loc[("Class", family), "mean"] for family in CLASSES]
    )
    class_sds = np.array(
        [family_stats.loc[("Class", family), "std"] for family in CLASSES]
    )
    global_means = np.array(
        [family_stats.loc[("Global", family), "mean"] for family in CLASSES]
    )
    global_sds = np.array(
        [family_stats.loc[("Global", family), "std"] for family in CLASSES]
    )
    differences = class_means - global_means

    fig, ax = plt.subplots(figsize=(FIG_W_FULL, 2.6))
    ax.axvspan(2.5, 3.5, color=C_BASELINE, alpha=0.050, zorder=0)
    ax.axvline(2.5, color=C_BASELINE, linewidth=0.6, alpha=0.35, zorder=1)

    error_style = {
        "ecolor": "black",
        "elinewidth": 0.55,
        "capsize": 1.25,
        "capthick": 0.55,
    }
    class_bars = ax.bar(
        positions - offset,
        class_means,
        width=width,
        color=C_CLASS,
        edgecolor=C_CLASS,
        linewidth=0.6,
        yerr=class_sds,
        error_kw=error_style,
        label="Class GEP",
        zorder=3,
    )
    global_bars = ax.bar(
        positions + offset,
        global_means,
        width=width,
        color=C_GLOBAL,
        edgecolor="white",
        linewidth=0.6,
        hatch="\\\\",
        yerr=global_sds,
        error_kw=error_style,
        label="Global GEP",
        zorder=3,
    )
    for position, reference in zip(
        positions, class_rule.to_numpy(dtype=float), strict=True
    ):
        reference_line = ax.hlines(
            reference,
            position - group_half_width,
            position + group_half_width,
            color=C_BASELINE,
            linewidth=1.35,
            zorder=7,
        )
        reference_line.set_path_effects(
            [
                path_effects.Stroke(linewidth=2.8, foreground="white"),
                path_effects.Normal(),
            ]
        )

    value_labels_and_bars = []
    for bars, means, standard_deviations in (
        (class_bars, class_means, class_sds),
        (global_bars, global_means, global_sds),
    ):
        for bar, mean, standard_deviation in zip(
            bars, means, standard_deviations, strict=True
        ):
            label = ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean - standard_deviation - 0.055,
                f"{mean:.2f}",
                ha="center",
                va="top",
                fontsize=10,
                color="white",
                path_effects=[
                    path_effects.withStroke(linewidth=2, foreground="0.25")
                ],
                zorder=6,
            )
            value_labels_and_bars.append((label, bar))

    for position, difference in zip(positions, differences, strict=True):
        ax.text(
            position,
            100.105,
            f"{difference:+.2f}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            zorder=7,
        )

    ax.set_xticks(positions, CLASSES)
    ax.set_ylabel(quality_axis_label(), labelpad=4, fontsize=10)
    ax.yaxis.label.set_y(0.455)
    ax.set_ylim(96.0, 100.25)
    ax.set_yticks([96, 97, 98, 99, 100])
    ax.set_xlim(-0.55, 3.55)
    ax.tick_params(axis="x", pad=3, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    prepare_axis(ax)
    handles = [
        Patch(facecolor=C_CLASS, edgecolor=C_CLASS, label="Class GEP"),
        Patch(
            facecolor=C_GLOBAL,
            edgecolor="white",
            hatch="\\\\",
            label="Global GEP",
        ),
        Line2D(
            [0],
            [0],
            color=C_BASELINE,
            linestyle="-",
            linewidth=1.35,
            label="Class-label rule",
        ),
    ]
    labels = [handle.get_label() for handle in handles]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.045),
        frameon=False,
        ncol=3,
        columnspacing=0.55,
        handlelength=1.2,
        borderaxespad=0,
        prop={"size": 10},
    )
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.32, top=0.91)
    assert np.allclose(fig.get_size_inches(), (FIG_W_FULL, 2.6))
    assert_labels_inside_bars(fig, value_labels_and_bars, "f3_by_family")
    report_smallest_font(fig, "f3_by_family")
    save_and_report(fig, "f3_by_family")


def figure_paired_difference(values: dict[str, object]) -> None:
    differences: pd.Series = values["differences"]
    mean_difference = float(values["mean_difference"])
    ci_low = float(values["ci_low"])
    ci_high = float(values["ci_high"])
    runs = differences.index.to_numpy(dtype=int)

    fig, ax = plt.subplots(figsize=(FIG_W_FULL, 2.2))
    ax.axhspan(ci_low, ci_high, color=C_CLASS, alpha=0.15, zorder=0)
    ax.axhline(ci_low, color=C_CLASS, alpha=0.35, linewidth=0.5, zorder=1)
    ax.axhline(ci_high, color=C_CLASS, alpha=0.35, linewidth=0.5, zorder=1)
    ax.plot(
        runs,
        differences.to_numpy(),
        color=C_BASELINE,
        alpha=0.35,
        linewidth=0.5,
        zorder=2,
    )
    ax.plot(
        runs,
        differences.to_numpy(),
        linestyle="none",
        marker="o",
        markersize=3,
        markerfacecolor=C_CLASS,
        markeredgecolor=C_CLASS,
        zorder=3,
    )
    ax.axhline(mean_difference, color=C_CLASS, linewidth=1.0, zorder=1)
    ax.axhline(
        0,
        color=C_BASELINE,
        linestyle="--",
        linewidth=0.9,
        zorder=4,
    )

    maximum_run = int(differences.idxmax())
    maximum_value = float(differences.max())
    ax.plot(
        [maximum_run],
        [maximum_value],
        linestyle="none",
        marker="o",
        markersize=6,
        markerfacecolor="none",
        markeredgecolor=C_CLASS,
        markeredgewidth=0.9,
        zorder=5,
    )
    ax.annotate(
        f"run {maximum_run}: {maximum_value:.3f}",
        xy=(maximum_run, maximum_value),
        xytext=(15.2, 2.14),
        textcoords="data",
        ha="left",
        va="center",
        fontsize=6.5,
        arrowprops={"arrowstyle": "-", "color": C_BASELINE, "linewidth": 0.5},
    )
    ax.text(
        29.8,
        mean_difference + 0.055,
        f"mean = {mean_difference:.4f} pp",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=C_CLASS,
    )
    ax.text(
        1.2,
        ci_high + 0.075,
        f"95% run t CI: {ci_low:.4f}-{ci_high:.4f} pp",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=C_BASELINE,
    )
    ax.text(
        1.0,
        0.045,
        "no difference (0 pp)",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=C_BASELINE,
    )

    ax.set_xlabel("Run")
    ax.set_ylabel(r"Class $-$ Global (pp)", labelpad=3)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(0, 2.25)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.tick_params(axis="x", pad=3)
    prepare_axis(ax)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.24, top=0.91)
    assert np.allclose(fig.get_size_inches(), (FIG_W_FULL, 2.2))
    save_and_report(fig, "f4_paired_difference")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    values = load_and_validate()
    print(f"Matplotlib text renderer: {'LaTeX' if USE_TEX else 'mathtext fallback'}")
    figure_overall_effectiveness(values)
    figure_by_family(values)
    figure_paired_difference(values)


if __name__ == "__main__":
    main()
