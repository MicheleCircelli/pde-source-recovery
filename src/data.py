"""
Synthetic data generation for the inverse source problem.

The ground-truth source rho is a sum of a few smooth Gaussian "modes".
We solve the forward problem for phi, sample it at randomly placed
sensors, and add i.i.d. Gaussian measurement noise. The inversion code
later sees only (sensor positions, noisy phi values) plus the known eps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from forward import make_grid, permittivity, forward_solve, sample_at


@dataclass
class Mode:
    amp: float
    cx: float
    cy: float
    sx: float
    sy: float


# Ground-truth source: 4 smooth modes chosen for this project.
TRUE_MODES = [
    Mode(amp=1.0, cx=0.25, cy=0.30, sx=0.08, sy=0.08),
    Mode(amp=-0.7, cx=0.65, cy=0.55, sx=0.10, sy=0.07),
    Mode(amp=0.9, cx=0.45, cy=0.78, sx=0.07, sy=0.09),
    Mode(amp=0.6, cx=0.80, cy=0.25, sx=0.06, sy=0.06),
]


def source_from_modes(X, Y, modes) -> np.ndarray:
    rho = np.zeros_like(X)
    for m in modes:
        rho = rho + m.amp * np.exp(
            -(((X - m.cx) ** 2) / (2 * m.sx**2) + ((Y - m.cy) ** 2) / (2 * m.sy**2))
        )
    return rho


@dataclass
class Dataset:
    N: int
    X: np.ndarray
    Y: np.ndarray
    eps: np.ndarray
    rho_true: np.ndarray
    phi_true: np.ndarray
    sensors: np.ndarray          # (m, 2)
    phi_obs: np.ndarray          # (m,) noisy
    phi_clean: np.ndarray        # (m,) noise-free, for diagnostics
    noise_std: float
    modes: list = field(default_factory=list)


def generate(
    N: int = 101,
    n_sensors: int = 150,
    noise_frac: float = 0.015,
    seed: int = 7,
) -> Dataset:
    rng = np.random.default_rng(seed)
    x, y, X, Y, h = make_grid(N)
    eps = permittivity(X, Y)
    rho_true = source_from_modes(X, Y, TRUE_MODES)
    phi_true = forward_solve(N, eps, rho_true)

    # Sensors placed strictly inside the domain (avoid the zero boundary).
    sensors = rng.uniform(0.05, 0.95, size=(n_sensors, 2))
    phi_clean = sample_at(sensors, phi_true, N)

    noise_std = noise_frac * (phi_true.max() - phi_true.min())
    phi_obs = phi_clean + rng.normal(0.0, noise_std, size=phi_clean.shape)

    return Dataset(
        N=N,
        X=X,
        Y=Y,
        eps=eps,
        rho_true=rho_true,
        phi_true=phi_true,
        sensors=sensors,
        phi_obs=phi_obs,
        phi_clean=phi_clean,
        noise_std=noise_std,
        modes=TRUE_MODES,
    )
