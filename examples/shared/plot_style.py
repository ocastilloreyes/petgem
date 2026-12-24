"""Figure style shared by the post-processing scripts of the examples.

A full-width figure is FIG_WIDTH wide and a single panel FIG_WIDTH / 2; the
documentation shows them at 100 % and 50 % of the page width. A single-axes
figure has its legend inside the axes, a multi-panel figure below the panels.
A colorbar is horizontal, below the axes.
"""
import shutil

import matplotlib
from matplotlib.transforms import Bbox

SIZE_FONT = 11
SIZE_MARKER = 5
LINE_WIDTH = 2
COLORS = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#A65628']
FIG_WIDTH = 9.0
FIG_SIZE_PANEL = (FIG_WIDTH / 2, 3.5)
FIG_SIZE_WIDE = (FIG_WIDTH, 4.0)
DPI_PNG = 300
PAD = 0.03
TICK_PAD = 5.0
CMAP_RHO = 'RdYlBu'
REFERENCE = dict(color='k', linestyle='-', linewidth=LINE_WIDTH, zorder=2)
GRID = dict(which='major', linestyle=':', linewidth=0.6)


def apply():
    """Set the rcParams of the figures. LaTeX text when latex is installed."""
    matplotlib.rcParams['text.usetex'] = shutil.which('latex') is not None
    matplotlib.rcParams['font.family'] = 'Serif'
    matplotlib.rcParams['font.size'] = SIZE_FONT
    matplotlib.rcParams['legend.fontsize'] = SIZE_FONT - 2
    matplotlib.rcParams['xtick.major.pad'] = TICK_PAD
    matplotlib.rcParams['ytick.major.pad'] = TICK_PAD


def computed(index):
    """Line style of a PETGEM curve; index selects the color."""
    return dict(color=COLORS[index % len(COLORS)], linestyle='-', linewidth=1.5, zorder=3)


def samples(index):
    """Marker style of PETGEM values compared point by point with a reference curve."""
    return dict(color=COLORS[index % len(COLORS)], linestyle='', marker='o',
                markersize=SIZE_MARKER, markeredgecolor='white', markeredgewidth=0.8, zorder=3)


def fit_height(fig, ax, ratio, steps=5):
    """Set the figure height so that ax, of data aspect ratio dy/dx, fills its layout box."""
    for _ in range(steps):
        fig.canvas.draw()
        box = ax.get_position(original=True)
        width, height = fig.get_size_inches()
        fig.set_size_inches(width, height + box.width * width * ratio - box.height * height)


def save(fig, path):
    """Write the figure as PNG at DPI_PNG, at its full width and trimmed in height."""
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    box = Bbox([[0.0, tight.y0 - PAD], [fig.get_figwidth(), tight.y1 + PAD]])
    fig.savefig(path, dpi=DPI_PNG, bbox_inches=box)
