"""Run both inversions and compare reconstructions against ground truth.

The Tikhonov regularization weight is selected automatically via the
L-curve criterion.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from _plot import FIGDIR
import data
import inverse


def rel_rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2)) / (b.max() - b.min())


def main():
    ds = data.generate(N=101, n_sensors=150, noise_frac=0.015, seed=7)

    lambdas = np.logspace(-9, -3, 25)
    res_norms, reg_norms, lam_star = inverse.lcurve(ds, lambdas)
    print(f"L-curve corner: lambda = {lam_star:.2e}")

    rho_tik = inverse.tikhonov_inversion(ds, lam=lam_star)
    rho_par, res = inverse.parametric_inversion(ds, K=4, n_starts=12, seed=1)

    e_tik = rel_rmse(rho_tik, ds.rho_true)
    e_par = rel_rmse(rho_par, ds.rho_true)
    print(f"Tikhonov   rel RMSE = {e_tik:.3f}")
    print(f"Parametric rel RMSE = {e_par:.3f}  (final cost {res.cost:.2e})")

    vmax = abs(ds.rho_true).max()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    def show(ax, F, title):
        im = ax.pcolormesh(ds.X, ds.Y, F, cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax, shading="auto")
        ax.set_title(title)
        ax.set_aspect("equal")
        return im

    show(axes[0, 0], ds.rho_true, "True source")
    show(axes[0, 1], rho_tik, f"Tikhonov  (rel RMSE {e_tik:.2f})")
    show(axes[0, 2], rho_par, f"Parametric  (rel RMSE {e_par:.2f})")

    # L-curve panel.
    axes[1, 0].loglog(res_norms, reg_norms, "o-", ms=3)
    k = int(np.argmin(abs(lambdas - lam_star)))
    axes[1, 0].loglog(res_norms[k], reg_norms[k], "rs", ms=9,
                      label=f"corner $\\lambda$={lam_star:.1e}")
    axes[1, 0].set_xlabel(r"$\|G\rho - y\|$")
    axes[1, 0].set_ylabel(r"$\|L\rho\|$")
    axes[1, 0].set_title("L-curve (lambda selection)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3, which="both")

    err_max = max(abs(rho_tik - ds.rho_true).max(),
                  abs(rho_par - ds.rho_true).max())
    for ax, F, t in ((axes[1, 1], rho_tik, "Tikhonov error"),
                     (axes[1, 2], rho_par, "Parametric error")):
        im = ax.pcolormesh(ds.X, ds.Y, F - ds.rho_true, cmap="RdBu_r",
                           vmin=-err_max, vmax=err_max, shading="auto")
        ax.set_title(t)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out = os.path.join(FIGDIR, "02_inversion.png")
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
