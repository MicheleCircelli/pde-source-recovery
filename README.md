# Regularized source recovery in a 2D elliptic PDE

Reconstructing an unknown source term in a variable-coefficient Poisson equation from **sparse, noisy point measurements** of its solution. This is a classic linear inverse problem; the repository implements the full pipeline — forward model, synthetic data generation, and two complementary inversion strategies — and studies their accuracy and robustness.

## Problem

On the unit square `Ω = [0,1]²` with homogeneous Dirichlet boundary conditions, the potential `φ` satisfies

```
-div( ε(x,y) ∇φ(x,y) ) = ρ(x,y)   in Ω,
                φ(x,y) = 0        on ∂Ω,
```

where the permittivity `ε` is a known, smooth, strictly positive field and the source `ρ` is unknown. Given the potential measured at a limited number of sensors, corrupted by Gaussian noise, the goal is to recover `ρ` over the whole domain. The source is assumed smooth and multimodal (a few localized modes).

![forward problem](figures/01_forward_demo.png)

*Known permittivity (left), the true source to be recovered (centre), and the resulting potential with sensor locations overlaid (right).*

## Approach

**Forward model.** Second-order finite differences on a uniform grid, with variable coefficients handled by face-averaged permittivities, yielding a symmetric positive-definite operator. Verified by the Method of Manufactured Solutions — observed convergence orders 1.96 → 1.99 (see `tests/`).

**Inversion 1 — Tikhonov.** The source-to-measurement map is linear, `y = Gρ` with `G = S E A⁻¹`. The source is recovered by smoothness-regularized least squares,

```
min_ρ  ‖Gρ − y‖² + λ‖Lρ‖²,
```

with `L` a discrete gradient, solved matrix-free with LSQR. The regularization weight `λ` is selected automatically by the **L-curve** criterion.

**Inversion 2 — Parametric.** Exploiting the prior that the source is a few smooth modes, `ρ` is modeled as a sum of `K` Gaussians whose parameters (amplitude, centre, widths) are fitted by nonlinear least squares with random **multistart**. The PDE operator is LU-factorized once and reused across all forward evaluations.

## Results

The reconstruction error is reported as the **relative RMSE** of the source,
normalized by the range of the true source:

```
rel. RMSE = sqrt( mean( (ρ_rec − ρ_true)² ) ) / ( max(ρ_true) − min(ρ_true) )
```

![inversion](figures/02_inversion.png)

Both methods recover the source from 150 sensors at 1.5% noise. The generic Tikhonov reconstruction is smooth and faithful (relative RMSE ≈ 0.03); the parametric method, by encoding the few-modes prior, is sharper (relative RMSE ≈ 0.01). The L-curve corner (bottom-left) fixes `λ` without manual tuning.

![robustness](figures/03_robustness.png)

Both approaches degrade gracefully as noise grows and improve with more sensors; the parametric model is consistently more accurate, the payoff of a well-matched prior on an ill-posed problem.

## Repository layout

```
pde-source-recovery/
├── README.md
├── requirements.txt          # dependencies (numpy, scipy, matplotlib)
├── LICENSE                   # MIT
├── .gitignore
├── src/                      # reusable computation, no I/O
│   ├── forward.py            # forward model: grid, permittivity, SPD operator, solve
│   ├── data.py               # synthetic problem: true source, sensors, noise
│   └── inverse.py            # Tikhonov inversion, L-curve, parametric inversion
├── scripts/                  # runnable orchestrators that produce the figures
│   ├── _plot.py              # shared plotting helper
│   ├── 01_forward_demo.py    # forward-problem figure
│   ├── 02_inversion.py       # run both inversions + L-curve, comparison figure
│   └── 03_robustness.py      # error vs noise level and sensor count
├── tests/
│   └── test_forward.py       # MMS convergence + SPD checks
└── figures/                  # generated output
```

## Running

```bash
pip install -r requirements.txt
python tests/test_forward.py        # verify the forward solver
python scripts/01_forward_demo.py
python scripts/02_inversion.py
python scripts/03_robustness.py
```

## Notes

The implementation favors clarity over raw performance; the structure (linear forward operator, regularized least squares vs. low-dimensional nonlinear fit, parameter selection by L-curve) carries over to larger inverse problems and to FEM discretizations.

## License

MIT — see `LICENSE`.
