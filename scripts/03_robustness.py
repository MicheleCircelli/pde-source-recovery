"""Robustness study: reconstruction error vs noise level and sensor count."""
import os

import numpy as np
import matplotlib.pyplot as plt

from _plot import FIGDIR
import data
import inverse


LAM = 3e-7  # in the informative regime (see L-curve in script 02)


def rel_rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2)) / (b.max() - b.min())


def main():
    N = 81  # coarser grid keeps the sweep fast

    noise_levels = [0.005, 0.01, 0.02, 0.04, 0.08]
    tik_vs_noise, par_vs_noise = [], []
    for nf in noise_levels:
        ds = data.generate(N=N, n_sensors=150, noise_frac=nf, seed=7)
        tik_vs_noise.append(rel_rmse(inverse.tikhonov_inversion(ds, lam=LAM),
                                     ds.rho_true))
        rho_par, _ = inverse.parametric_inversion(ds, K=4, n_starts=8, seed=1)
        par_vs_noise.append(rel_rmse(rho_par, ds.rho_true))

    sensor_counts = [40, 80, 150, 300, 600]
    tik_vs_m, par_vs_m = [], []
    for m in sensor_counts:
        ds = data.generate(N=N, n_sensors=m, noise_frac=0.015, seed=7)
        tik_vs_m.append(rel_rmse(inverse.tikhonov_inversion(ds, lam=LAM),
                                 ds.rho_true))
        rho_par, _ = inverse.parametric_inversion(ds, K=4, n_starts=8, seed=1)
        par_vs_m.append(rel_rmse(rho_par, ds.rho_true))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(noise_levels, tik_vs_noise, "o-", label="Tikhonov")
    axes[0].plot(noise_levels, par_vs_noise, "s-", label="Parametric")
    axes[0].set_xlabel("noise level (fraction of signal range)")
    axes[0].set_ylabel("relative RMSE of source")
    axes[0].set_title("Robustness to measurement noise")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(sensor_counts, tik_vs_m, "o-", label="Tikhonov")
    axes[1].plot(sensor_counts, par_vs_m, "s-", label="Parametric")
    axes[1].set_xlabel("number of sensors")
    axes[1].set_ylabel("relative RMSE of source")
    axes[1].set_title("Robustness to sensor sparsity")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(FIGDIR, "03_robustness.png")
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)
    print("noise sweep (Tik):", np.round(tik_vs_noise, 3))
    print("noise sweep (Par):", np.round(par_vs_noise, 3))
    print("sensor sweep (Tik):", np.round(tik_vs_m, 3))
    print("sensor sweep (Par):", np.round(par_vs_m, 3))


if __name__ == "__main__":
    main()
