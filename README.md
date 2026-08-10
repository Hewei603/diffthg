# DiffTHG

Differentiable simulation of the cascaded 1064 → 532 → 355 nm LBO
frequency-tripling chain (SHG + SFG), built on JAX.

Existing work makes *surrogate models* differentiable (LSTM/FNO fits to solver
input-output maps). DiffTHG makes *the physics itself* differentiable:
automatic differentiation directly through the discretized coupled three-wave
equations — no training data, no out-of-distribution failure, and gradients
that verify against central differences to <1e-6.

**Status**: core physics complete and validated — plane-wave CW and pulsed
(GVM+GDD) solvers, SHG→SFG cascade, absolute-number benchmarks against SNLO v80
(efficiency to ≤0.04% over η = 1e-4…0.94, z-resolved profiles to ≤1e-4),
literature benchmark (arXiv:2508.02395), gradient-based inverse-design demos,
and autodiff tolerance maps. 110+ tests. Packaging and paper in progress.

## Layout

- `diffthg/constants.py` — SI constants, single source of truth
- `diffthg/materials/lbo.py` — LBO Sellmeier n(λ,T), thermo-optic dn/dT
  (oracle-arbitrated against SNLO), XY/YZ-plane index functions
- `diffthg/solvers/pw_cw.py` — CW three-wave ODE (RK4 + `lax.scan`)
- `diffthg/solvers/pw_pulse.py` — pulsed split-step (Strang; GVM + GDD)
- `diffthg/cascade.py` — SHG crystal → index-adapting interface → SFG crystal
- `diffthg/tolerance.py` — Δk(angle, T), acceptances/walkoff as `jax.grad` calls
- `diffthg/optimize/gradient.py` — optax gradient design optimization
  (TPE/random/grid baselines live in `examples/fig_method_comparison.py`)
- `tests/`, `validation/analytic_tests/` — pytest suite (analytic gates,
  SNLO benchmarks, literature benchmark, inverse-design rediscovery)
- `validation/snlo_fixtures/`, `validation/literature/` — oracle data with
  full provenance
- `examples/` — paper-figure scripts (photon-balance discovery, method
  comparison, tolerance maps)

## Install and test

```bash
pip install -e ".[dev]"
python -m pytest -q          # ~4 minutes
```

Requires Python ≥3.11. Developed and tested with JAX 0.11 (CPU). float64 is
enabled by the package on import (mandatory for the validation gates).
Examples additionally need `pip install -e ".[examples]"` (optuna for the
TPE baseline).

## Conventions

Field convention E = A·exp(i(kz−ωt)) + c.c., I = 2nε₀c|A|²; Δk = k₃−k₁−k₂;
coupled equations carry κ_j = 2ω_j d_eff/(n_j c) with the community
d_eff = χ⁽²⁾/2 (locked against SNLO absolute numbers). See
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) for the full physics
conventions, the validation policy, and the acceptance gates, and
`notebook_log.md` for the run-by-run validation log.
