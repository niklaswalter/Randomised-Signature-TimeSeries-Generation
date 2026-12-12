"""One matplotlib look for every figure in the paper.

The look: white panel, a light grid *behind* the data, no top or right spine and a
frameless legend. Colours carry meaning and are the same in every figure --

    REAL       grey    observed / test data, and the conditioning past
    GENERATED  blue    anything the generator produced

so a reader who has learnt the conditional figures can read the unconditional ones
without consulting the legend. In the conditional figures the realised future is the
REAL colour dashed, since it is observed data rather than a second quantity.

Colour marks the model output and grey the data it is judged against. The alternative,
blue for the observed paths, was tried and rejected: the unconditional Brownian figure
overlays fifty real and fifty generated paths at equal weight, and two blues there
collapse into one mass whatever the opacity. Grey against blue stays separable.

Usage:

    fig, ax = new_axes()
    ax.plot(..., color=GENERATED, label="Generated")
    finish(ax, title="...", xlabel="Time", ylabel="Value")
    save(fig, path)
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REAL = "#6e7686"             # observed data / conditioning past
REAL_DARK = "#3c4354"        # same role where it must carry a thick highlighted line
GENERATED = "#2f4bbf"        # model output
GENERATED_SOFT = "#8fa2e8"   # model output drawn as a many-line fan
GRID = "#d7dbe6"
SPINE = "#9aa1b1"

#: figure sizes, in inches. Both are included at width=.5\textwidth, so they are drawn
#: small on purpose -- a larger canvas would shrink the type below the body text.
SIZE_PATHS = (7.2, 4.2)
SIZE_KDE = (6.6, 4.1)


def new_axes(size=SIZE_PATHS):
    return plt.subplots(figsize=size)


def finish(ax, title=None, xlabel=None, ylabel=None, legend=True, title_size=11):
    """Apply the shared look. Call once, after everything is plotted."""
    ax.set_axisbelow(True)                      # grid behind the data, never through it
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=SPINE, labelcolor="black", length=3, width=0.8)
    if title:
        ax.set_title(title, fontsize=title_size)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=9)
    return ax


def save(fig, path, also_png=True):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if also_png:
        fig.savefig(str(pathlib.Path(path).with_suffix(".png")), dpi=160, bbox_inches="tight")
    plt.close(fig)
