# Test Functions

Numerical companion to **From Spacetime Localization to Near-Tsirelson Correlations: A Modular Route for the Massive Majorana Field** (S. P. Sorella; convergence update for V10).

This repository collects the available calculation programs, numerical arrays, convergence records, and the three figure PDFs used in the final manuscript. It also provides a tested reconstruction pipeline. No manuscript drafts, correspondence, credentials, or local backups are included.

## Reproduction

Tested with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and Matplotlib 3.11.2 on macOS arm64. A working Python installation is required. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py all
```

This computes all six table rows, checks every displayed value to four decimal places, reconstructs Figures 1 and 2 into separately named files, and regenerates the approved Figure 3 zoom from the archived, verified spectra. Outputs go to `results/`. To run individual parts:

```sh
python scripts/reproduce.py table
python scripts/reproduce.py table --quick
python scripts/reproduce.py illustrations
python scripts/reproduce.py figure3
python scripts/audit_figure3.py
python historical/checks2.py
```

`audit_figure3.py` recomputes the three Figure 3 spectra at three resolutions, checks direct Fourier quadrature against CZT at selected frequencies, reports discrepancies, and writes diagnostics to `results/audit/`. It can take several minutes and uses several hundred MB of memory. The direct check constructs a complex exponential matrix; `historical/direct.py` is substantially more expensive. On systems using threaded BLAS, setting `OPENBLAS_NUM_THREADS=1` or `VECLIB_MAXIMUM_THREADS=1` may improve reproducibility and resource use.

## Contents and provenance

| Item | Files and status |
| --- | --- |
| Core on-shell/Fourier/moment code | `src/chsh.py`, copied from the available numerical verification script. |
| Table (manuscript Eq. 34) | `scripts/reproduce.py table`, `results/table_fine.csv`, six `results/table_profile_*.npz`, and `results/reproduction_log.txt`. All 24 displayed entries were recomputed and checked. |
| Figure 1 | Exact published PDF in `figures/published/Wedge_Bump_3D_Plot.pdf`. Historical plotting source was not found. `reproduce.py illustrations` reconstructs the same factorized bump and writes `figure1_reconstructed.*` plus the surface grid. This is not a claim of byte-identical historical artwork. |
| Figure 2 | Exact published PDF in `figures/published/Wedge_Modular_Frequency_Plot.pdf`. Historical plotting source was not found. `reproduce.py illustrations` reconstructs the full-line normalized modular density for the same three scales and writes `figure2_reconstructed.*` and its numerical arrays. Visual styling can differ from the historical figure. |
| Figure 3 | Exact current manuscript PDF in `figures/published/Wedge_CHSH_Cutoff_Plot.pdf`. `reproduce.py figure3` recreates the approved plot from `data/spectra/L0.npz`, `L1.npz`, `L2.npz`. These contain omega, complex h, cumulative S, and d(log S)/dOmega over [0,1]. No smoothing is used. |
| Convergence evidence | `results/figure3_convergence.txt` records the actual refinement run; `scripts/audit_figure3.py` reproduces its method. |
| Earlier verification scripts | `historical/chsh.py`, `direct.py`, `extra.py`, `checks2.py`, copied as found. Equation numbers printed by these historical scripts predate final V7 numbering. |
| Earlier numerical records | `data/historical/base13.txt`, `vfine13.txt`, preserved verbatim. Their precise invocation metadata was not available; do not infer a specific mesh from these filenames. The new table and audit have explicit parameters. |

The `src` and `historical` copies of `chsh.py` are intentionally retained to distinguish the calculation dependency from the historical archive. The reproduction and audit scripts substitute SciPy's `roots_legendre` for NumPy's `leggauss` when constructing Gauss–Legendre nodes; this is a numerically equivalent, faster node computation. The published table is verified independently of that implementation choice.

## Parameters and conventions

All runs use m=1, t0=0, x0=exp(-L), epsilon=x0/20 and the smooth normalized bump b(u)=exp[-1/(1-u²)] for |u|<1, zero otherwise. The invariant one-particle measure is dtheta. The rapidity Fourier convention is exp(-i omega theta)/sqrt(2 pi). Lower-case s, j and delta denote one-particle modular operators in the article.

- Table scales: L=ln(100),20,80,100,120,140.
- Table cutoffs: Omega=.05,.1,.25,.5.
- Figure 1: x0=.01, epsilon=.0005, |t|<=.0005, .0095<=x<=.0105.
- Figure 2: the first three scales, omega in [-1,1]; normalization is on the full frequency line, obtained through the rapidity norm by Plancherel, rather than renormalizing the displayed window.
- Figure 3: the same three scales; **small upper cutoff** 0<Omega<=.05 selects modular frequencies omega near zero. Its vertical window is S=2.81–2.83. The plotted point at Omega=0 is the limit 2 sqrt(2), not a finite-cutoff quotient at zero. The classical bound S=2 is below the displayed window.
- Fine table mesh: dtheta=.000625, rapidity endpoint L+10, domega=.0000625, 1024 bump nodes. `--quick` uses .0025, L+9, .00025, 512 nodes.
- Figure 3 audit meshes (dtheta,domega,endpoint excess,nodes): (.0025,.00025,9,512), (.00125,.000125,9,768), (.000625,.0000625,10,1024).

`data/parameters.json` gives a machine-readable summary. `results/environment.json` records the actually tested library versions.

## Validation and limits

The new fine run reproduces all published table entries after rounding to four decimals. For the three plotted scales on 0<=Omega<=1, refinement discrepancies in S were below 2.9e-8. Direct Fourier checks differed from CZT by less than 2.4e-9 relative to the profile peak. These are numerical checks, not rigorous error bounds.

The plateaus in the broad sharp-cutoff curves persist under refinement. For p=|h(Omega)|²,

    d log S / dOmega = p [ 1/M0 - ((1+exp(-2piOmega))/Mminus
                                  +(1+exp(2piOmega))/Mplus)/2 ].

Zeros or small values of p flatten the cumulative curve. No positive increments occurred on the tested refined mesh; this is not a general proof of monotonicity. The final Figure 3 deliberately focuses on the low-cutoff regime without smoothing the data; the underlying [0,1] arrays and audit preserve the wider behavior.

For an individual positive factorized bump, the untruncated positive exponential moment diverges. The reported CHSH values use a common finite sharp cutoff applied after transforming the bump; filtered vectors need not retain compact spacetime representatives. Gaussian standard-subspace approximation in the one-particle norm does not prove exponentially weighted convergence. This repository does not claim a cutoff-free compact-smearing result or independent validation of every analytic statement in the article.

The original generators of Figures 1 and 2 were unavailable. Exact figure PDFs are archived and reconstructed numerical illustrations are supplied transparently; full historical, byte-for-byte reproduction of those two figures is not claimed.

No license has been selected for this initial deposit.

## V10: one-factor convergence checks

The new `convergence/v10/` folder contains a self-contained program, all individual recalculated Bell values, parameter settings and convergence summaries for all six scales at Omega=0.05. Run `python convergence/v10/convergence.py`. It varies rapidity step, rapidity domain, frequency step, bump nodes, and adaptive residual-transform tolerances separately. The plateau-subtracted adaptive route does not use the CZT sum. All displayed table values retain their four decimal places. The small L=80 to L=100 decrease is resolved relative to the observed variations. See that folder's README for details and limitations. The prior package is retained unchanged.
