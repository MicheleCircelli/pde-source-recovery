"""
Verification of the forward solver by the Method of Manufactured Solutions.

With constant permittivity eps = c the operator reduces to -c * Laplacian.
For the manufactured solution

    phi_exact(x, y) = sin(pi x) sin(pi y)      (zero on the boundary)

the exact source is

    rho(x, y) = -c * Laplacian(phi) = c * 2 pi^2 sin(pi x) sin(pi y).

We solve on a sequence of refined grids and check that the discrete L2
error decreases at the expected second-order rate.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from forward import make_grid, assemble_operator, forward_solve  # noqa: E402


def run_convergence(c: float = 1.3):
    errors, hs = [], []
    for N in (17, 33, 65, 129):
        x, y, X, Y, h = make_grid(N)
        eps = c * np.ones((N, N))
        phi_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
        rho = c * 2.0 * np.pi**2 * phi_exact
        phi = forward_solve(N, eps, rho)
        err = np.sqrt(np.mean((phi - phi_exact) ** 2))
        errors.append(err)
        hs.append(h)
    return np.array(hs), np.array(errors)


def test_second_order_convergence():
    hs, errors = run_convergence()
    orders = np.log(errors[:-1] / errors[1:]) / np.log(hs[:-1] / hs[1:])
    assert np.all(orders > 1.8), f"orders too low: {orders}"


def test_operator_symmetric_spd():
    N = 25
    _, _, X, Y, _ = make_grid(N)
    from forward import permittivity

    eps = permittivity(X, Y)
    A = assemble_operator(N, eps)
    asym = abs((A - A.T)).max()
    assert asym < 1e-10, f"operator not symmetric: {asym}"
    import scipy.sparse.linalg as spla

    lam_min = spla.eigsh(A, k=1, which="SA", return_eigenvectors=False)[0]
    assert lam_min > 0, f"operator not SPD: lambda_min = {lam_min}"


if __name__ == "__main__":
    hs, errors = run_convergence()
    orders = np.log(errors[:-1] / errors[1:]) / np.log(hs[:-1] / hs[1:])
    print("grid h:      ", np.array2string(hs, precision=4))
    print("L2 error:    ", np.array2string(errors, precision=3))
    print("conv. orders:", np.array2string(orders, precision=3))
    test_second_order_convergence()
    test_operator_symmetric_spd()
    print("\nAll forward-solver checks passed.")
