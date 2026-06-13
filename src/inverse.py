"""
Two reconstruction strategies for the inverse source problem.

(1) Tikhonov inversion
    The map from source to observations is linear: y = G rho, with
    G = S E A^{-1} (A = PDE operator, E = interior->full embedding,
    S = bilinear sampling at sensors). We recover the full source field
    by solving the smoothness-regularized least-squares problem

        min_rho  || G rho - y ||^2 + lambda || L rho ||^2,

    with L a discrete gradient. Solved matrix-free with LSQR. The
    regularization weight lambda is chosen by the L-curve criterion.

(2) Parametric inversion
    Exploiting the prior knowledge that the source is a few smooth modes,
    we model rho as a sum of K Gaussians and fit their parameters
    (amplitude, centre, widths) by nonlinear least squares with random
    multistart. The PDE operator is LU-factorized once and reused across
    all forward evaluations.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares

from forward import assemble_operator


# ----------------------------------------------------------------------
# Shared linear-algebra building blocks
# ----------------------------------------------------------------------
def _embedding(N: int) -> sp.csr_matrix:
    """Interior (n_int) -> full (N*N) embedding, full flat index = i*N + j."""
    M = N - 2
    rows, cols = [], []
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            rows.append(i * N + j)
            cols.append((i - 1) * M + (j - 1))
    data = np.ones(len(rows))
    return sp.csr_matrix((data, (rows, cols)), shape=(N * N, M * M))


def _sampling_operator(N: int, sensors: np.ndarray) -> sp.csr_matrix:
    """Bilinear sampling S: full field (N*N) -> observations (m)."""
    h = 1.0 / (N - 1)
    m = sensors.shape[0]
    rows, cols, vals = [], [], []
    for k in range(m):
        xs, ys = sensors[k, 0] / h, sensors[k, 1] / h
        i0 = int(np.clip(np.floor(xs), 0, N - 2))
        j0 = int(np.clip(np.floor(ys), 0, N - 2))
        tx, ty = xs - i0, ys - j0
        for di, wi in ((0, 1 - tx), (1, tx)):
            for dj, wj in ((0, 1 - ty), (1, ty)):
                rows.append(k)
                cols.append((i0 + di) * N + (j0 + dj))
                vals.append(wi * wj)
    return sp.csr_matrix((vals, (rows, cols)), shape=(m, N * N))


def _gradient_operator(N: int) -> sp.csr_matrix:
    """Discrete gradient on the interior grid (forward differences)."""
    M = N - 2
    rows, cols, vals = [], [], []
    r = 0
    for i in range(M):
        for j in range(M):
            k = i * M + j
            if i + 1 < M:  # d/dx
                rows += [r, r]
                cols += [k, (i + 1) * M + j]
                vals += [-1.0, 1.0]
                r += 1
            if j + 1 < M:  # d/dy
                rows += [r, r]
                cols += [k, i * M + (j + 1)]
                vals += [-1.0, 1.0]
                r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, M * M))


def build_forward_observation_operator(N, eps, sensors):
    """Return dense G (m x n_int) mapping interior source -> observations."""
    A = assemble_operator(N, eps).tocsc()
    E = _embedding(N)
    S = _sampling_operator(N, sensors)
    SE = sp.csr_matrix(S @ E)             # (m, n_int)
    # G^T = A^{-1} (SE)^T   (A is symmetric).
    rhs = SE.T.toarray()                  # (n_int, m)
    Gt = spla.spsolve(A, rhs)             # (n_int, m)
    if Gt.ndim == 1:
        Gt = Gt[:, None]
    return Gt.T                           # (m, n_int)


# ----------------------------------------------------------------------
# (1) Tikhonov inversion
# ----------------------------------------------------------------------
def _solve_tikhonov(G, L, y, lam):
    m, n = G.shape
    nL = L.shape[0]
    sl = np.sqrt(lam)

    def matvec(v):
        return np.concatenate([G @ v, sl * (L @ v)])

    def rmatvec(w):
        return G.T @ w[:m] + sl * (L.T @ w[m:])

    op = spla.LinearOperator((m + nL, n), matvec=matvec, rmatvec=rmatvec)  # pyright: ignore[reportCallIssue]
    rhs = np.concatenate([y, np.zeros(nL)])
    return spla.lsqr(op, rhs, atol=1e-8, btol=1e-8, iter_lim=5000)[0]  # pyright: ignore[reportCallIssue]


def tikhonov_inversion(dataset, lam: float):
    N = dataset.N
    M = N - 2
    G = build_forward_observation_operator(N, dataset.eps, dataset.sensors)
    L = _gradient_operator(N)
    sol = _solve_tikhonov(G, L, dataset.phi_obs, lam)
    rho_full = np.zeros((N, N))
    rho_full[1:-1, 1:-1] = sol.reshape(M, M)
    return rho_full


def lcurve(dataset, lambdas):
    """
    Compute the L-curve (data-misfit norm vs regularization norm) over a
    range of lambda and return the corner (point of maximum curvature in
    log-log space), a standard parameter-selection heuristic.

    Returns (residual_norms, reg_norms, lambda_corner).
    """
    N = dataset.N
    G = build_forward_observation_operator(N, dataset.eps, dataset.sensors)
    L = _gradient_operator(N)
    y = dataset.phi_obs

    res_norms, reg_norms = [], []
    for lam in lambdas:
        x = _solve_tikhonov(G, L, y, lam)
        res_norms.append(np.linalg.norm(G @ x - y))
        reg_norms.append(np.linalg.norm(L @ x))
    res_norms = np.array(res_norms)
    reg_norms = np.array(reg_norms)

    lr, lg = np.log(res_norms), np.log(reg_norms)
    d1r, d1g = np.gradient(lr), np.gradient(lg)
    d2r, d2g = np.gradient(d1r), np.gradient(d1g)
    curv = np.abs(d1r * d2g - d1g * d2r) / (d1r**2 + d1g**2) ** 1.5
    k = int(np.nanargmax(curv[1:-1]) + 1)
    return res_norms, reg_norms, lambdas[k]


# ----------------------------------------------------------------------
# (2) Parametric Gaussian-mixture inversion
# ----------------------------------------------------------------------
def _rho_from_params(params, X, Y, K):
    p = params.reshape(K, 5)
    rho = np.zeros_like(X)
    for amp, cx, cy, sx, sy in p:
        rho = rho + amp * np.exp(
            -(((X - cx) ** 2) / (2 * sx**2) + ((Y - cy) ** 2) / (2 * sy**2))
        )
    return rho


def parametric_inversion(dataset, K: int = 4, n_starts: int = 12, seed: int = 0):
    N = dataset.N
    M = N - 2
    X, Y = dataset.X, dataset.Y
    eps = dataset.eps
    sensors = dataset.sensors
    y = dataset.phi_obs

    # Factorize the PDE operator once; reuse for every forward evaluation.
    A = assemble_operator(N, eps).tocsc()
    lu = spla.splu(A)
    S = _sampling_operator(N, sensors)
    E = _embedding(N)
    SE = sp.csr_matrix(S @ E)

    def predict(params):
        rho = _rho_from_params(params, X, Y, K)
        rho_int = rho[1:-1, 1:-1].reshape(M * M)
        phi_int = lu.solve(rho_int)
        return SE @ phi_int

    def residual(params):
        return predict(params) - y

    rng = np.random.default_rng(seed)
    lo = np.tile([-2.0, 0.05, 0.05, 0.03, 0.03], K)
    hi = np.tile([2.0, 0.95, 0.95, 0.20, 0.20], K)

    best = None
    for _ in range(n_starts):
        amps = rng.uniform(-1.5, 1.5, K)
        cxs = rng.uniform(0.1, 0.9, K)
        cys = rng.uniform(0.1, 0.9, K)
        sxs = rng.uniform(0.05, 0.12, K)
        sys = rng.uniform(0.05, 0.12, K)
        p0 = np.column_stack([amps, cxs, cys, sxs, sys]).ravel()
        try:
            res = least_squares(
                residual, p0, bounds=(lo, hi), method="trf",
                xtol=1e-10, ftol=1e-10, max_nfev=400,
            )
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res

    if best is None:
        raise RuntimeError("all multistart optimizations failed")
    rho_full = _rho_from_params(best.x, X, Y, K)
    return rho_full, best
