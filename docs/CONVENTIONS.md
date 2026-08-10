# Physics conventions and validation policy

Reference document for the DiffTHG package: the conventions every module
follows, the coupled-wave equations as implemented, and the validation
gates the test suite enforces. Read this before extending the solvers or
interpreting the numbers in `notebook_log.md`.

## Units and field conventions

Uniform across the codebase; unit conversions happen only at I/O boundaries.

- **SI throughout**: length m, intensity W/m², `d_eff` in m/V (the literature
  usually quotes pm/V — factor 1e-12), angles rad, temperature K. Where a
  Sellmeier or thermo-optic formula is °C-based, the conversion is documented
  and performed inside that function.
- **Field convention**: E = A·exp(i(kz − ωt)) + c.c., intensity
  I = 2 n ε₀ c |A|².
- **Phase mismatch**: Δk ≡ k₃ − k₁ − k₂ with ω₃ = ω₁ + ω₂. The SHG and SFG
  stages use the same sign convention; `cascade.py` is where a sign error
  would be easiest to introduce, so its interface bookkeeping is covered by
  dedicated tests.
- **float64 is mandatory** and the package enables it on import
  (`jax.config.update("jax_enable_x64", True)`). In float32 the Manley–Rowe
  residual and gradient checks silently pass or fail for the wrong reasons.

## Three-wave coupled equations, as implemented

```
dA₁/dz = 2i(ω₁ d_eff / n₁c) · A₃ A₂* · exp(iΔkz)
dA₂/dz = 2i(ω₂ d_eff / n₂c) · A₃ A₁* · exp(iΔkz)
dA₃/dz = 2i(ω₃ d_eff / n₃c) · A₁ A₂ · exp(−iΔkz)
```

**The factor 2 is not optional.** `d_eff` as tabulated by SNLO and by every
pm/V table is defined as χ⁽²⁾/2, and under the field convention above the
slowly-varying-envelope derivation carries that 2 into each coupling
(Boyd, *Nonlinear Optics*, §2.2).

This is worth stating explicitly because it is empirically decisive. An
earlier revision of this code omitted the factor: every self-consistent
analytic test stayed green — such tests are structurally blind to absolute
normalization — while the absolute conversion efficiency was exactly 4×
low. The discrepancy was caught by the absolute SNLO benchmark
(`tests/test_snlo_benchmark.py`), whose signature was unmistakable:
η_ours(4 MW) = η_SNLO(1 MW). Any future question about this normalization
should be settled by that benchmark rather than by textbook comparison.

**SHG degeneracy factor.** SHG is the ω₁ = ω₂ degenerate case, and the
factor of 1/2 that appears in some treatments is a convention, not a
derivable constant. It is pinned here by absolute oracle values across the
full conversion range: writing Type I SHG as a formal red1 = red2 pair with
I_total = I₁ + I₂ and Γ² = 8π²d²I_total/(ε₀cn³λ₁²) matches SNLO with **no**
extra 1/2 — the nine-point PW-mix-LP scan agrees to <0.036% up to
η = 0.944 (ΓL = 2.12) with no √2 or 2× systematic anywhere, and the
convention was independently confirmed analytically at 41% and 96%
depletion (fixture: `validation/snlo_fixtures/pwmixlp_lbo_shg1064.json`).

**Numerics.** Fixed-step RK4 with the z loop under `jax.lax.scan`
(jit-friendly, memory-lean reverse mode). Long scans (the pulsed solver's
time grids) wrap the scan body in `jax.checkpoint` so the reverse pass
rematerializes instead of storing every intermediate.

## Validation policy

Two rules govern how numbers enter this repository.

1. **Physical constants and formulas are never adjusted to make a test
   pass.** A failing test is reported and diagnosed, not tuned to green.
   The factor-2 episode above is the case that justifies the rule.
2. **Every physical constant carries a source annotation** in the code:
   a refractiveindex.info entry, an SNLO QMIX readout archived under
   `validation/snlo_fixtures/`, a handbook page, or a paper DOI. Unsourced
   numbers do not enter the code.

Additionally, propagation code states its discretized update equations in a
comment that maps term-by-term onto the implementation, and every
validation run appends a row to `notebook_log.md` (date, what, parameters,
result, conclusion) — that log is the provenance trail for the published
results.

## Validation gates enforced by the test suite

1. **Analytic.** Undepleted η(Δk) ∝ sinc²(ΔkL/2) compared pointwise in the
   complex field; the depleted tanh solution at perfect phase matching;
   Manley–Rowe residual < 1e-10; energy conservation at machine precision;
   dz-halving changes < 0.1%; second-order Richardson convergence for the
   split-step pulsed solver.
2. **SNLO absolute benchmark.** Absolute numbers within a few percent — not
   "similar shape". Achieved: ≤0.04% on efficiency across four decades of
   conversion, ≤1e-4 on z-resolved profiles. Cases are stored as JSON
   fixtures with the raw oracle output under `validation/snlo_fixtures/`
   and run as regressions.
3. **Literature benchmark.** Primary case arXiv:2508.02395 (Yb:YAG
   1030→515→343 nm in LBO: SHG 75%, 1.33 mrad, 2.61 K; THG 56%,
   1.19 mrad, 1.35 K), in `validation/literature/`.
4. **Gradient check.** Autodiff versus central differences, relative error
   < 1e-6 for every design parameter, with non-vacuity guards so a variable
   that has dropped out of the computation cannot pass trivially.

## Repository conventions

- Constants live only in `diffthg/constants.py`; material data only in
  `diffthg/materials/lbo.py`.
- Tests use pytest. Analytic-solution tests live in
  `validation/analytic_tests/`; oracle benchmarks and unit tests in
  `tests/`.
- Documentation, comments, and docstrings are written in English.

## A note on framing

This package makes *the physics* differentiable — automatic differentiation
runs directly through the discretized coupled-wave equations. That is a
different thing from making a *surrogate* differentiable (LSTM or neural-
operator fits of a solver's input–output map, as in recent χ⁽²⁾ machine-
learning work): there is no training set, no out-of-distribution
degradation, and the gradients are exact and verifiable against finite
differences. Claims in documentation and papers should be stated that way
rather than as priority claims.
