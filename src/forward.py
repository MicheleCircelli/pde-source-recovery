"""
Forward model for a 2D elliptic (variable-coefficient Poisson) problem.

We solve, on the unit square Omega = [0, 1] x [0, 1] with homogeneous
Dirichlet boundary conditions,

    -div( eps(x, y) grad phi(x, y) ) = rho(x, y)   in Omega,
                           phi(x, y) = 0           on dOmega.

The permittivity eps is a known, smooth, strictly positive field. The
right-hand side rho (the "source") is the quantity we later try to
recover from sparse, noisy point measurements of phi.

Discretization
--------------
Standard second-order finite differences on a uniform N x N node grid.
The variable coefficient is handled with face-averaged permittivities
(arithmetic mean of neighbouring node values), giving a symmetric
positive-definite operator. With the Dirichlet condition phi = 0 the
boundary nodes are eliminated and only the (N-2)^2 interior unknowns
are solved for.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def make_grid(N: int):
    """Return (x, y, X, Y, h) for an N x N uniform grid on [0, 1]^2."""
    x = np.linspace(0.0, 1.0, N)
    y = np.linspace(0.0, 1.0, N)
    X, Y = np.meshgrid(x, y, indexing="ij")  # X[i, j] = x_i, Y[i, j] = y_j
    h = 1.0 / (N - 1)
    return x, y, X, Y, h


def permittivity(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Smooth, strictly positive permittivity with two circular inclusions.
    Varies in both x and y. O(1) scale.
    """
    eps = (
        1.0
        + 1.5 * np.exp(-(((X - 0.3) ** 2) + ((Y - 0.7) ** 2)) / 0.02)
        + 0.8 * np.exp(-(((X - 0.7) ** 2) + ((Y - 0.3) ** 2)) / 0.03)
    )
    return eps


def _interior_index(N: int):
    """Map a 2D interior node (i, j), 1 <= i, j <= N-2, to a flat index."""
    M = N - 2
    return lambda i, j: (i - 1) * M + (j - 1)


def assemble_operator(N: int, eps: np.ndarray) -> sp.csr_matrix:
    """
    Assemble the sparse SPD operator A such that, for interior unknowns,

        A @ phi_int = rho_int    (discretizing -div(eps grad .)).

    Parameters
    ----------
    N   : grid size (N x N nodes including boundary).
    eps : permittivity sampled on the full N x N grid, eps[i, j].
    """
    M = N - 2
    h2 = (1.0 / (N - 1)) ** 2
    idx = _interior_index(N)

    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)

    for i in range(1, N - 1):
        for j in range(1, N - 1):
            r = idx(i, j)
            # Face-averaged permittivities (arithmetic mean of node values).
            eE = 0.5 * (eps[i, j] + eps[i + 1, j])
            eW = 0.5 * (eps[i, j] + eps[i - 1, j])
            eN = 0.5 * (eps[i, j] + eps[i, j + 1])
            eS = 0.5 * (eps[i, j] + eps[i, j - 1])

            add(r, r, (eE + eW + eN + eS) / h2)

            # Neighbours: contribute only if interior (boundary phi = 0).
            if i + 1 <= N - 2:
                add(r, idx(i + 1, j), -eE / h2)
            if i - 1 >= 1:
                add(r, idx(i - 1, j), -eW / h2)
            if j + 1 <= N - 2:
                add(r, idx(i, j + 1), -eN / h2)
            if j - 1 >= 1:
                add(r, idx(i, j - 1), -eS / h2)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(M * M, M * M))
    return A


def forward_solve(N: int, eps: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """
    Solve the PDE for a given source rho (sampled on the full grid).

    Returns phi on the full N x N grid (zero on the boundary).
    """
    M = N - 2
    A = assemble_operator(N, eps)
    rho_int = rho[1:-1, 1:-1].reshape(M * M)
    phi_int = spla.spsolve(A.tocsc(), rho_int)
    phi = np.zeros((N, N))
    phi[1:-1, 1:-1] = np.asarray(phi_int).reshape(M, M)
    return phi


def sample_at(points: np.ndarray, field: np.ndarray, N: int) -> np.ndarray:
    """
    Bilinearly interpolate `field` (N x N on [0,1]^2) at arbitrary points.

    points : (m, 2) array of (x, y) coordinates in [0, 1]^2.
    """
    h = 1.0 / (N - 1)
    xs = points[:, 0] / h
    ys = points[:, 1] / h
    i0 = np.clip(np.floor(xs).astype(int), 0, N - 2)
    j0 = np.clip(np.floor(ys).astype(int), 0, N - 2)
    tx = xs - i0
    ty = ys - j0
    f00 = field[i0, j0]
    f10 = field[i0 + 1, j0]
    f01 = field[i0, j0 + 1]
    f11 = field[i0 + 1, j0 + 1]
    return (
        f00 * (1 - tx) * (1 - ty)
        + f10 * tx * (1 - ty)
        + f01 * (1 - tx) * ty
        + f11 * tx * ty
    )
