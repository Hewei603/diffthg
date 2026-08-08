# DiffTHG

Differentiable simulation of the cascaded 1064 → 532 → 355 nm LBO frequency-tripling
chain (SHG + SFG), built on JAX.

Existing work makes *surrogate models* differentiable (LSTM/FNO fits to solver
input-output maps). DiffTHG makes *the physics itself* differentiable: automatic
differentiation directly through the discretized coupled three-wave equations —
no training data, no out-of-distribution failure, and gradients that verify
against central differences to <1e-6.

Status: work in progress (skeleton + material data). See `CLAUDE.md` for physics
conventions and `notebook_log.md` for the validation log.

## Layout

- `diffthg/constants.py` — SI constants, single source of truth
- `diffthg/materials/lbo.py` — LBO Sellmeier n(λ,T), thermo-optic dn/dT (sourced)
- `diffthg/solvers/` — pw_cw.py (three-wave ODE, RK4+scan), pw_pulse.py (split-step)
- `diffthg/cascade.py` — SHG crystal → inter-stage propagation → SFG crystal
- `diffthg/optimize/` — gradient (optax) + Bayesian/grid baselines
- `diffthg/tolerance.py` — autodiff tolerance maps
- `validation/` — analytic tests + SNLO benchmark fixtures
