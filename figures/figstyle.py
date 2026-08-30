import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import re
import shutil, warnings

DPI = 600                     # raster fallback only; PDF and SVG are vector
FIG_W_FULL = 4.82             # LNCS \textwidth = 122.42 mm
FIG_W_HALF = 2.35

# Try real LaTeX; fall back to matplotlib's Computer Modern if it is absent.
USE_TEX = shutil.which("latex") is not None and shutil.which("dvipng") is not None
try:
    if USE_TEX:
        plt.rcParams.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        })
        fig = plt.figure(); fig.text(0.5, 0.5, r"$\alpha$"); fig.canvas.draw()
        plt.close(fig)
except Exception as e:
    warnings.warn(f"LaTeX rendering failed ({e}); falling back to mathtext.")
    USE_TEX = False
    plt.rcParams["text.usetex"] = False

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,        # embed TrueType; avoids Springer font-embedding rejections
    "ps.fonttype": 42,
    "svg.fonttype": "none",    # keep text as text in the SVG so it stays editable
})

C_CLASS      = "#4C78A8"
C_GLOBAL     = "#B279A2"
C_SPECIALIST = "#F2A541"
C_BASELINE   = "#54595D"
C_HEAD       = "#4C78A8"
C_TAIL       = "#F2A541"

def save(fig, name):
    """Write PDF (for LaTeX), SVG (for editing), PNG (fallback)."""
    for ext in ("pdf", "svg"):
        path = Path(f"figs/{name}.{ext}")
        fig.savefig(path, format=ext)
        if ext == "svg":
            text = path.read_text(encoding="utf-8")
            path.write_text(
                re.sub(r"<metadata>.*?</metadata>", "", text, flags=re.DOTALL),
                encoding="utf-8",
            )
    fig.savefig(f"figs/{name}.png", format="png", dpi=DPI)
    plt.close(fig)
