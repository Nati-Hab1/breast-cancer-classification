"""One look for every figure. Colours keep their meaning across all notebooks."""
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Seven colours, in an order whose neighbours stay distinguishable with colour blindness.
SEVEN = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#008a17", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN, RED = SEVEN

BASELINE, REGULARIZED = ORANGE, BLUE        # before / after regularization
OTHER = "#b5b5b5"
BENIGN, MALIGNANT = AQUA, VIOLET
PENALTIES = {"none": ORANGE, "L1": BLUE, "L2": VIOLET, "Elastic Net": AQUA}


def use_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "figure.dpi": 110,
        "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c8c8c8", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 2, "legend.frameon": False, "figure.constrained_layout.use": True,
    })