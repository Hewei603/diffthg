"""Cascade (SHG -> interface -> SFG) acceptance tests.

Stage physics is already pinned by the tier-A/B suites; these tests target
what the cascade adds: degenerate-pair bookkeeping, the index-adapting
interface, cross-stage conservation, frame consistency, the inter-stage
delay knob, and end-to-end differentiability.

Stage parameters come from the QMIX fixtures (Type I SHG in XY, Type II SFG
in YZ).  Assertion margins were calibrated against measured values on
2026-08-08 (see notebook_log.md).
"""

import jax
import jax.numpy as jnp
import pytest

from diffthg.cascade import (
    cascade_cw,
    cascade_photon_invariant,
    cascade_pulse,
    thg_efficiency_cw,
    thg_efficiency_pulse,
)
from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.solvers.pw_cw import kappas
from diffthg.solvers.pw_pulse import gaussian_pulse, time_grid

OM1 = TWO_PI * C_LIGHT / 1064e-9
OMEGAS = jnp.array([OM1, 2 * OM1, 3 * OM1])

# QMIX fixtures: Type I SHG (XY plane), Type II SFG (YZ plane)
NS_SHG = jnp.array([1.605, 1.605, 1.605])
NS_SFG = jnp.array([1.565, 1.613, 1.597])
KAP_SHG = kappas(jnp.array([OM1, OM1, 2 * OM1]), NS_SHG, 0.831e-12)
KAP_SFG = kappas(OMEGAS, NS_SFG, 0.536e-12)
DB1_SHG = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])
B2_SHG = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])
DB1_SFG = jnp.array([0.0, (1.647 - 1.581) / C_LIGHT, (1.666 - 1.581) / C_LIGHT])
B2_SFG = jnp.array([17.8e-27, 88.5e-27, 141.6e-27])
L1, L2 = 0.01, 0.005
# Operating point: chosen when kappa lacked its factor 2 (fixed 2026-08-08,
# see pw_cw.py); halved from 2.5e7 so Gamma*L -- and hence every measured
# margin in this file (eta figures, tau contrasts, dk2 suppression) -- is
# bit-for-bit the state it was calibrated in.
A_PUMP = 1.25e7   # ~133 MW/cm2 at 1064 (I = 2 n eps0 c |A|^2, n = 1.605): eta_SHG 41%, eta_THG 12.4%


def _cw(a_pump=A_PUMP, dk1=0.0, dk2=0.0, **kw):
    return cascade_cw(a_pump, L1, L2, dk1, dk2, KAP_SHG, KAP_SFG,
                      NS_SHG, NS_SFG, **kw)


def _pulse(a0, dt, dk1=0.0, dk2=0.0, tau=0.0, nz=100, **kw):
    return cascade_pulse(a0, L1, L2, dk1, dk2, KAP_SHG, KAP_SFG, NS_SHG, NS_SFG,
                         DB1_SHG, B2_SHG, DB1_SFG, B2_SFG, dt, tau=tau,
                         nz1=nz, nz2=nz, **kw)


# ----------------------------------------------------------- bookkeeping ----

def test_degenerate_pair_stays_symmetric():
    """The formal red1 = red2 pair must remain identical through the SHG
    stage -- the premise of the sqrt(2) recombination."""
    y_shg, _ = _cw()
    assert float(jnp.abs(y_shg[0] - y_shg[1])) < 1e-14 * float(jnp.abs(y_shg[0]))


def test_photon_invariant_cw():
    """N_1064 + 2 N_532 + 3 N_355 (local indices) conserved end to end,
    including the index-adapting interface.  Sentinel: real conversion.

    Note (2026-08-08 review): with omegas = (w, 2w, 3w) exact, this (1,2,3)
    invariant is algebraically total energy / omega_1 -- the unique
    end-to-end-conserved photon combination for THG.  The independent
    photon-counting (Manley-Rowe) content therefore lives in the stage-wise
    test_sfg_stage_manley_rowe below plus the pair-symmetry test above."""
    y_shg, y_sfg = _cw()
    inv0 = float(NS_SHG[0] * A_PUMP**2 / OM1)
    invf = float(cascade_photon_invariant(y_sfg[0], y_sfg[1], y_sfg[2],
                                          NS_SFG, OMEGAS))
    assert abs(invf - inv0) / inv0 < 1e-12
    eta = float(thg_efficiency_cw(A_PUMP, y_sfg, float(NS_SHG[0]), float(NS_SFG[2])))
    assert eta > 0.10   # measured 0.1236 at this operating point


def test_energy_conservation_cw():
    """Total-intensity proxy (local n) conserved end to end (<1e-12)."""
    _, y_sfg = _cw()
    e0 = float(NS_SHG[0] * A_PUMP**2)
    ef = float(jnp.sum(NS_SFG * jnp.abs(y_sfg) ** 2))
    assert abs(ef - e0) / e0 < 1e-12


def test_photon_invariant_pulsed():
    """Pulsed invariant with detunings, dispersion, and tau all active."""
    nt = 512
    t, dt = time_grid(nt, 30e-12)
    a0 = gaussian_pulse(t, 1e-12, A_PUMP)
    _, y_sfg = _pulse(a0, dt, dk1=50.0, dk2=80.0, tau=0.3e-12)
    inv0 = float(NS_SHG[0] * jnp.sum(jnp.abs(a0) ** 2) / OM1)
    invf = float(cascade_photon_invariant(y_sfg[0], y_sfg[1], y_sfg[2],
                                          NS_SFG, OMEGAS))
    assert abs(invf - inv0) / inv0 < 1e-10


def test_zero_sfg_coupling_passthrough():
    """With kap_sfg = 0 the SFG crystal is a pure (dispersive) transport:
    no 355 appears and the 1064/532 time-integrated powers are unchanged."""
    nt = 256
    t, dt = time_grid(nt, 30e-12)
    a0 = gaussian_pulse(t, 1e-12, A_PUMP)
    y_shg, y_sfg = cascade_pulse(a0, L1, L2, 0.0, 0.0, KAP_SHG, jnp.zeros(3),
                                 NS_SHG, NS_SFG, DB1_SHG, B2_SHG, DB1_SFG, B2_SFG,
                                 dt, tau=0.4e-12, nz1=100, nz2=100)
    assert float(jnp.max(jnp.abs(y_sfg[2]))) == 0.0
    s_1064 = float(jnp.sqrt(NS_SHG[0] / NS_SFG[0]))
    s_532 = float(jnp.sqrt(NS_SHG[2] / NS_SFG[1]))
    p_res_in = float(jnp.sum(jnp.abs(jnp.sqrt(2.0) * y_shg[0] * s_1064) ** 2))
    p_res_out = float(jnp.sum(jnp.abs(y_sfg[0]) ** 2))
    p_532_in = float(jnp.sum(jnp.abs(y_shg[2] * s_532) ** 2))
    p_532_out = float(jnp.sum(jnp.abs(y_sfg[1]) ** 2))
    assert abs(p_res_out - p_res_in) / p_res_in < 1e-12
    assert abs(p_532_out - p_532_in) / p_532_in < 1e-12


def test_sfg_stage_manley_rowe():
    """Stage-wise Manley-Rowe across the SFG crystal -- the check that is NOT
    implied by energy conservation (unlike the end-to-end (1,2,3) invariant).

    Reconstruct the SFG-stage inputs from y_shg, then with N(a,n,om) = n|a|^2/om
    assert dN_1064 = dN_532 = -dN_355 across the stage.  Kills energy-conserving
    photon-miscounting mutants (e.g. permuted kappa frequencies) that pass both
    conservation tests.  Healthy residuals measured 2026-08-08: ~1e-14."""
    y_shg, y_sfg = _cw()
    s_1064 = jnp.sqrt(NS_SHG[0] / NS_SFG[0])
    s_532 = jnp.sqrt(NS_SHG[2] / NS_SFG[1])
    a_res = jnp.sqrt(2.0) * y_shg[0] * s_1064
    a_532 = y_shg[2] * s_532
    n_in = jnp.array([float(NS_SFG[0] * jnp.abs(a_res) ** 2 / OMEGAS[0]),
                      float(NS_SFG[1] * jnp.abs(a_532) ** 2 / OMEGAS[1]),
                      0.0])
    n_out = NS_SFG * jnp.abs(y_sfg) ** 2 / OMEGAS
    dn = n_out - n_in
    scale = float(dn[2])
    assert scale > 0.0                       # sentinel: 355 photons created
    assert abs(float(dn[0] - dn[1])) / scale < 1e-12
    assert abs(float(dn[0] + dn[2])) / scale < 1e-12


def test_dk2_selectivity():
    """dk2 detunes ONLY the SFG stage and is not interchangeable with dk1.

    Guards against the copy-paste mutant that wires dk1 into the SFG stage of
    both cascade functions -- which survives the rest of the suite because the
    conservation tests hold for any dk and the ns-limit test compares the two
    mutated functions against each other (2026-08-08 mutation audit).
    Measured: eta drops 4281x at the dk2 sinc null; dk1 at the same detune
    gives a 2x different 355 output."""
    from diffthg.constants import TWO_PI

    y_shg_ref, y_sfg_ref = _cw()
    y_shg_det, y_sfg_det = _cw(dk2=TWO_PI / L2)
    n1, n3 = float(NS_SHG[0]), float(NS_SFG[2])
    eta_ref = float(thg_efficiency_cw(A_PUMP, y_sfg_ref, n1, n3))
    eta_det = float(thg_efficiency_cw(A_PUMP, y_sfg_det, n1, n3))
    assert eta_det < eta_ref / 100.0, "dk2 sinc null did not suppress the 355"
    # dk2 must not touch stage 1 (bitwise: identical inputs, identical ops)
    assert float(jnp.max(jnp.abs(y_shg_det - y_shg_ref))) == 0.0
    # the same detune on dk1 must NOT reproduce the dk2-detuned output
    _, y_sfg_d1 = _cw(dk1=TWO_PI / L2)
    a_det = float(jnp.abs(y_sfg_det[2]))
    a_d1 = float(jnp.abs(y_sfg_d1[2]))
    assert abs(a_d1 - a_det) > 0.25 * max(a_d1, a_det), (
        f"dk1 and dk2 detuning produced indistinguishable 355 outputs "
        f"({a_d1:.3e} vs {a_det:.3e})"
    )


# ------------------------------------------------------ frame consistency ----

def test_ns_limit_matches_cw_cascade():
    """ns pulse through the full pulsed cascade: peak slice reproduces the CW
    cascade (measured agreement 2.8e-6; asserted at 1e-4)."""
    nt = 256
    t, dt = time_grid(nt, 20e-9)
    a0 = gaussian_pulse(t, 2e-9, A_PUMP)
    _, y2p = _pulse(a0, dt, dk1=30.0, dk2=40.0, nz=150)
    _, y2c = _cw(dk1=30.0, dk2=40.0, nz1=150, nz2=150)
    pk = nt // 2
    eta_p = float(jnp.abs(y2p[2, pk]) ** 2 / jnp.abs(a0[pk]) ** 2)
    eta_c = float(jnp.abs(y2c[2]) ** 2 / A_PUMP**2)
    assert abs(eta_p - eta_c) / eta_c < 1e-4


# ------------------------------------------------------------ tau physics ----

def test_tau_walkoff_precompensation():
    """SFG-stage GVM drags the 532 toward +t (dbeta1_532 > 0), so advancing
    it by half the total walkoff must beat tau = 0, and the same delay with
    the WRONG sign must lose to tau = 0; large |tau| kills the overlap.

    Measured 2026-08-08 (1 ps pulse, 1.1 ps walkoff over L2 = 5 mm):
    eta(-0.55 ps) = 0.0580, eta(0) = 0.0274, eta(+0.55 ps) = 0.0058,
    eta(+-3 ps) <= 6e-5.  Margins set at half the measured contrast.
    """
    nt = 512
    t, dt = time_grid(nt, 30e-12)
    a0 = gaussian_pulse(t, 1e-12, A_PUMP)
    n1, n3 = float(NS_SHG[0]), float(NS_SFG[2])
    tau_pre = -0.5 * float(DB1_SFG[1]) * L2

    def eta(tau):
        _, y2 = _pulse(a0, dt, tau=tau)
        return float(thg_efficiency_pulse(a0, y2, n1, n3))

    e_pre, e_0, e_anti = eta(tau_pre), eta(0.0), eta(-tau_pre)
    assert e_pre > 1.5 * e_0, f"precompensation {e_pre:.4f} !> 1.5 x {e_0:.4f}"
    assert e_0 > 2.0 * e_anti, f"wrong-sign delay {e_anti:.4f} not punished vs {e_0:.4f}"
    assert eta(3e-12) < e_0 / 20.0
    assert eta(-3e-12) < e_0 / 20.0


# ---------------------------------------------------------- differentiability ----

@pytest.mark.parametrize(
    "wrt,x0,h",
    [
        ("L1", L1, 1e-7),
        ("L2", L2, 1e-7),
        ("dk1", 40.0, 1e-2),
        ("dk2", 60.0, 1e-2),
        ("tau", 0.2e-12, 1e-16),
    ],
)
def test_gradient_full_cascade(wrt, x0, h):
    """End-to-end autodiff through both crystals, the interface, and the
    delay vs central differences (<1e-6) for every design variable of the
    step-3 joint optimization."""
    nt = 256
    t, dt = time_grid(nt, 30e-12)
    a0 = gaussian_pulse(t, 1e-12, A_PUMP)
    n1, n3 = float(NS_SHG[0]), float(NS_SFG[2])
    base = dict(L1=L1, L2=L2, dk1=40.0, dk2=60.0, tau=0.2e-12)

    def f(x):
        p = dict(base, **{wrt: x})
        _, y2 = cascade_pulse(a0, p["L1"], p["L2"], p["dk1"], p["dk2"],
                              KAP_SHG, KAP_SFG, NS_SHG, NS_SFG,
                              DB1_SHG, B2_SHG, DB1_SFG, B2_SFG, dt,
                              tau=p["tau"], nz1=100, nz2=100)
        return thg_efficiency_pulse(a0, y2, n1, n3)

    g_ad = float(jax.grad(f)(x0))
    g_fd = (float(f(x0 + h)) - float(f(x0 - h))) / (2.0 * h)
    # Non-vacuity guard (2026-08-08 review): a design variable that silently
    # drops out of the computation gives AD = FD = 0 and would pass the
    # relative check vacuously.
    assert abs(g_fd) > 0.0, f"{wrt} has dropped out of the computation (FD grad exactly 0)"
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-300)
    assert rel < 1e-6, f"grad wrt {wrt}: AD {g_ad:.10e} vs FD {g_fd:.10e}, rel {rel:.2e}"
