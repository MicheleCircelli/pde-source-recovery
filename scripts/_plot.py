"""Small plotting helpers (matplotlib, Agg backend)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 10,
    "axes.titlesize": 11,
})


def field_plot(ax, X, Y, F, title, cmap="viridis", symmetric=False):
    if symmetric:
        vmax = abs(F).max()
        im = ax.pcolormesh(X, Y, F, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           shading="auto")
    else:
        im = ax.pcolormesh(X, Y, F, cmap=cmap, shading="auto")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return im
