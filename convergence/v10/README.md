# V10 convergence checks (11 December 2026)

Run `python convergence.py` from this directory or using an absolute path.
Requires Python 3.9+, NumPy and SciPy (tested with NumPy 2.0.2 and SciPy 1.13.1).
The program writes results beside itself; an optional BLAS setting is OPENBLAS_NUM_THREADS=1.

The checks concern S(Omega=0.05) at L=ln(100),20,80,100,120,140.
One-factor tests vary rapidity step, domain, frequency step, and bump quadrature nodes.
An adaptive residual Fourier integral checks a different transform route and varies tolerances.
The plateau contribution is integrated analytically in that route.
The full complex mass-shell profile, including its phase, is retained.

- convergence.py: self-contained calculation; no manuscript or private files needed.
- convergence.csv: every recalculated Bell value, settings, and reference difference.
- convergence.json: configurations, spreads, reference values and adaptive estimates.
The finest complex spectra are also regenerated as six reference_L*.npz files.

Reference settings: dtheta=0.000625, theta_max=L+11, 2048 bump nodes, domega=0.00003125.
Largest listed one-factor spread: below 3.5e-11 in absolute S.
Adaptive vs reference discrepancy: below 2.5e-11.
S(L=100)-S(L=80) = -6.9231707153e-5, negative in every tested configuration.
All four-decimal table values remain unchanged. These are empirical convergence checks,
not rigorous interval error bounds or a claim of monotonicity at every L.

The prior package and figure files remain available in the parent repository.
