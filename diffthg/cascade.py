"""Cascaded frequency tripling: SHG crystal -> inter-stage -> SFG crystal.

Standard polarization configuration (waveplate-free THG; matches the QMIX
fixtures in validation/snlo_fixtures/):

- Stage 1 (SHG): LBO Type I ooe in the XY plane (phi = 11.6 deg at 293 K).
  The 1064 pump is o-polarized (along crystal-1 z); the generated 532 is
  e-polarized (in the crystal-1 XY plane) -- orthogonal to the residual pump.
- Stage 2 (SFG): LBO Type II oeo in the YZ plane (theta = 42.2 deg):
  1064(o) + 532(e) -> 355(o).  Crystal 2 is oriented so the residual-pump
  polarization lands on its o axis and the 532 on its e axis; the two stage-1
  outputs are already orthogonal, so no waveplate is needed between stages.

SHG degeneracy bookkeeping (locked against SNLO; see pw_cw.py docstring and
validation/snlo_fixtures/pwmixlp_lbo_shg1064.json):
the degenerate Type I stage is solved as a formal red1 = red2 pair with
A_f = A_pump / sqrt(2) each (so I_f1 + I_f2 = I_pump).  The residual pump
recombines as A_res = sqrt(2) * A_f1_out (I_res = I_f1 + I_f2; phase of the
formal field).  This convention reproduced SNLO PW-mix-LP absolute efficiency
to 0.017% in the undepleted limit.

Relative input phases: both stages start their generated wave from zero, so
stage conversion is independent of the absolute input phases (the generated
field locks itself to phi1 + phi2 + pi/2).  For pulses the inter-stage delay
tau is the only temporal knob that matters; for CW envelopes a delay is a
no-op, as expected.

Reference frames (pulsed): supply each stage's dbeta1 referenced to the SAME
carrier -- conventionally the 1064 group velocity in both crystals -- so the
co-moving frame is continuous across the interface.  tau is then the
additional controllable 532-vs-1064 delay contributed by inter-stage optics.

Interface index adaptation: the two crystals present different refractive
indices to the same wave (e.g. 1064: n = 1.605 in the XY-cut SHG crystal vs
1.565 in the YZ-cut SFG crystal).  Across a lossless (AR-coated) interface it
is the INTENSITY I = 2 n eps0 c |A|^2 that is continuous, not the amplitude,
so each field is rescaled by sqrt(n_stage1 / n_stage2) on the way in.  This is
exactly the cascade-interface pitfall called out in the roadmap; skipping the
rescale silently injects a ~2.5% intensity error for this crystal pair.

End-to-end invariant used by the tests (lossless case): with photon-flux
proxies N_w = n_w |A_w|^2 / omega_w evaluated with each wave's LOCAL index,
the combination

    N_1064 + 2 N_532 + 3 N_355

is conserved through both stages and the interface (each 532 photon carries
two pump photons, each 355 photon three; N ∝ I/omega is continuous at the
interface).  Note: with omegas exactly (w, 2w, 3w) this combination equals
total energy / omega_1 -- it is the unique conserved photon combination for
THG, so tests that need photon-vs-energy discrimination must use stage-wise
Manley-Rowe checks instead (see test_cascade.py).
"""

import jax.numpy as jnp

from .solvers.pw_cw import solve_three_wave
from .solvers.pw_pulse import apply_delay, solve_three_wave_pulse

_SQRT2 = jnp.sqrt(2.0)


def _interface_scales(ns_shg, ns_sfg):
    """Amplitude rescale factors sqrt(n_out_stage1 / n_in_stage2) for
    (1064, 532) crossing the lossless interface (intensity continuity)."""
    ns_shg = jnp.asarray(ns_shg)
    ns_sfg = jnp.asarray(ns_sfg)
    s_1064 = jnp.sqrt(ns_shg[0] / ns_sfg[0])
    s_532 = jnp.sqrt(ns_shg[2] / ns_sfg[1])
    return s_1064, s_532


def cascade_cw(a_pump, L1, L2, dk1, dk2, kap_shg, kap_sfg, ns_shg, ns_sfg,
               t_1064=1.0, t_532=1.0, nz1=2000, nz2=2000):
    """CW (tier-A) cascade.

    a_pump: complex pump amplitude [V/m] at 1064.
    L1, L2 [m]; dk1, dk2 [1/m]: per-crystal phase mismatches.
    kap_shg: (3,) kappas for the degenerate pair (omega, omega, 2 omega).
    kap_sfg: (3,) kappas for (omega_1064, omega_532, omega_355).
    ns_shg, ns_sfg: (3,) per-stage phase indices (interface rescale; must be
    the same values used to build the kappas).
    t_1064, t_532: inter-stage amplitude transmissions (dichroics etc.).
    Returns (y_shg, y_sfg).  y_sfg = (A_1064, A_532, A_355) physical fields;
    y_shg = (A_f1, A_f2, A_532) where A_f1 = A_f2 are the FORMAL degenerate-
    pair fields -- the physical residual 1064 is sqrt(2)*A_f1 (module
    docstring).  Differentiable in all arguments.
    """
    a_f = jnp.asarray(a_pump, dtype=jnp.complex128) / _SQRT2
    zero = jnp.zeros_like(a_f)
    y_shg = solve_three_wave(jnp.stack([a_f, a_f, zero]), L1, dk1, kap_shg, nz=nz1)
    s_1064, s_532 = _interface_scales(ns_shg, ns_sfg)
    a_res = _SQRT2 * y_shg[0] * t_1064 * s_1064   # recombine the formal pair
    a_532 = y_shg[2] * t_532 * s_532
    y_sfg = solve_three_wave(jnp.stack([a_res, a_532, jnp.zeros_like(a_res)]),
                             L2, dk2, kap_sfg, nz=nz2)
    return y_shg, y_sfg


def cascade_pulse(a_pump_t, L1, L2, dk1, dk2, kap_shg, kap_sfg, ns_shg, ns_sfg,
                  dbeta1_shg, beta2_shg, dbeta1_sfg, beta2_sfg, dt,
                  tau=0.0, t_1064=1.0, t_532=1.0, nz1=200, nz2=200):
    """Pulsed (tier-B) cascade.

    a_pump_t: (Nt,) complex pump envelope at 1064 on a grid with spacing dt.
    ns_shg, ns_sfg: (3,) per-stage phase indices (interface rescale).
    dbeta1_*, beta2_*: (3,) per-stage dispersion (frames: see module docstring).
    tau [s]: controllable inter-stage delay applied to the 532 envelope.
    Returns (y_shg, y_sfg), each (3, Nt).  Differentiable in all arguments
    including tau.
    """
    a_f = jnp.asarray(a_pump_t, dtype=jnp.complex128) / _SQRT2
    zero = jnp.zeros_like(a_f)
    y_shg = solve_three_wave_pulse(jnp.stack([a_f, a_f, zero]), L1, dk1,
                                   kap_shg, dbeta1_shg, beta2_shg, dt, nz=nz1)
    s_1064, s_532 = _interface_scales(ns_shg, ns_sfg)
    a_res = _SQRT2 * y_shg[0] * t_1064 * s_1064
    a_532 = apply_delay(y_shg[2], tau, dt) * t_532 * s_532
    y_sfg = solve_three_wave_pulse(jnp.stack([a_res, a_532, jnp.zeros_like(a_res)]),
                                   L2, dk2, kap_sfg, dbeta1_sfg, beta2_sfg, dt, nz=nz2)
    return y_shg, y_sfg


# ---------------------------------------------------------------- metrics ----

def thg_efficiency_cw(a_pump, y_sfg, n_pump, n_355):
    """Intensity conversion efficiency I_355 / I_pump = n3|A355|^2 / (n1|Apump|^2)."""
    return (n_355 * jnp.abs(y_sfg[2]) ** 2) / (n_pump * jnp.abs(a_pump) ** 2)


def thg_efficiency_pulse(a_pump_t, y_sfg, n_pump, n_355):
    """Energy conversion efficiency: n3 ∫|A355|^2 dt / (n1 ∫|Apump|^2 dt).
    (dt cancels in the ratio.)"""
    e_355 = n_355 * jnp.sum(jnp.abs(y_sfg[2]) ** 2)
    e_pump = n_pump * jnp.sum(jnp.abs(a_pump_t) ** 2)
    return e_355 / e_pump


def cascade_photon_invariant(a_1064, a_532, a_355, ns, omegas):
    """N_1064 + 2 N_532 + 3 N_355 with N_w = n_w |A_w|^2 / omega_w.

    Accepts scalars (CW) or (Nt,) arrays (pulsed; sums over the grid).
    Conserved end-to-end in the lossless cascade -- see module docstring.
    """
    ns = jnp.asarray(ns)
    om = jnp.asarray(omegas)
    n = [jnp.sum(ns[j] * jnp.abs(a) ** 2) / om[j]
         for j, a in enumerate((a_1064, a_532, a_355))]
    return n[0] + 2.0 * n[1] + 3.0 * n[2]
