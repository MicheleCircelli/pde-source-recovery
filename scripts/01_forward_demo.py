"""Forward-problem demo: permittivity, true source, resulting potential, sensors."""
import os

import matplotlib.pyplot as plt

from _plot import field_plot, FIGDIR
import data


def main():
    ds = data.generate(N=101, n_sensors=150, noise_frac=0.015, seed=7)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    im0 = field_plot(axes[0], ds.X, ds.Y, ds.eps, r"Permittivity $\epsilon(x,y)$")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = field_plot(axes[1], ds.X, ds.Y, ds.rho_true,
                     r"True source $\rho(x,y)$", symmetric=True)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = field_plot(axes[2], ds.X, ds.Y, ds.phi_true,
                     r"Potential $\phi(x,y)$ + sensors", symmetric=True)
    axes[2].scatter(ds.sensors[:, 0], ds.sensors[:, 1], s=8, c="k",
                    edgecolors="w", linewidths=0.3)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    out = os.path.join(FIGDIR, "01_forward_demo.png")
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
