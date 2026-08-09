"""Step-4 deliverables: NCPM vs CPM, correlated angle-temperature tolerance,
and the fs-regime joint design (mechanism contrast with ps).

All asserted numbers were measured 2026-08-09 (notebook_log.md); assertion
bands sit at roughly half the measured contrast.
"""

import math

import jax
import jax.numpy as jnp

from diffthg.tolerance import (
    angular_acceptance,
    angular_acceptance_ncpm,
    dk_sfg_type2_yz,
    dk_shg_type1_xy,
    solve_ncpm_temperature,
    solve_pm_angle,
    temperature_acceptance,
    walkoff_e_xy,
)

DEG = math.pi / 180
L = 0.01


# ------------------------------------------------------------ NCPM vs CPM ----

def test_ncpm_temperature_in_extrapolation_band():
    """LBO Type I SHG NCPM (phi = 0): our linear-dn/dT solve gives 163.7 C vs
    the vendor-quoted 148 C.  The gap is the documented extrapolation limit of
    the room-temperature-pinned linear thermo-optic model (+140 K out); assert
    the solve lands in a physically sane band around the vendor value."""
    t_ncpm = solve_ncpm_temperature(dk_shg_type1_xy, lam1=1064e-9)
    assert 400.0 < t_ncpm < 460.0     # 127..187 C


def test_ncpm_vs_cpm_tolerances():
    """The advisor question, quantified: NCPM buys ~19x angular acceptance and
    exactly zero walkoff; temperature acceptance stays the same order."""
    t_ncpm = solve_ncpm_temperature(dk_shg_type1_xy, lam1=1064e-9)
    pm = solve_pm_angle(dk_shg_type1_xy, 1 * DEG, 45 * DEG, T=293.0)

    ang_cpm = float(angular_acceptance(dk_shg_type1_xy, pm, T=293.0, L=L))
    ang_ncpm = float(angular_acceptance_ncpm(dk_shg_type1_xy, T=t_ncpm, L=L))
    assert ang_ncpm > 10.0 * ang_cpm            # measured 19.2x

    tmp_cpm = float(temperature_acceptance(dk_shg_type1_xy, pm, T=293.0, L=L))
    tmp_ncpm = float(temperature_acceptance(dk_shg_type1_xy, 0.0, T=t_ncpm, L=L))
    assert 0.5 < tmp_ncpm / tmp_cpm < 2.0       # same order (measured 0.91x)

    rho_cpm = float(walkoff_e_xy(532e-9, pm, T=293.0))
    rho_ncpm = float(walkoff_e_xy(532e-9, 0.0, T=t_ncpm))
    assert rho_ncpm < 1e-3 * rho_cpm            # exact zero at phi = 0


# --------------------------------------- correlated angle-temperature ridge ----

def test_angle_temperature_compensation_ridge():
    """The (a) tolerance map's ridge: SFG angle can track temperature drift.
    The compensation slope from autodiff, s = -(dDk2/dT)/(dDk2/dtheta),
    must keep Delta_k2 ~ 0 over a +-2 K excursion (ratio >100x suppression),
    which is why the tolerance ellipse is tilted."""
    th_pm = solve_pm_angle(dk_sfg_type2_yz, 20 * DEG, 70 * DEG, T=293.0)
    g_t = float(jax.grad(lambda t: dk_sfg_type2_yz(th_pm, T=t))(293.0))
    g_a = float(jax.grad(lambda a: dk_sfg_type2_yz(a, T=293.0))(th_pm))
    slope = -g_t / g_a                          # rad per K
    assert 0.5e-3 < abs(slope) < 2.0e-3        # measured ~0.9 mrad/K

    dT = 2.0
    dk_uncomp = float(dk_sfg_type2_yz(th_pm, T=293.0 + dT))
    dk_comp = float(dk_sfg_type2_yz(th_pm + slope * dT, T=293.0 + dT))
    assert abs(dk_comp) < abs(dk_uncomp) / 100.0


# --------------------------------------------------- fs-regime joint design ----

def test_fs_joint_design_uses_detuning_mechanism():
    """100 fs regime: the optimizer beats the hand design ~15x and -- unlike
    the ps walk-through solution (dk ~ 0) -- employs LARGE detunings
    (dk1 ~ +350/m, dk2 ~ -170/m) with a -440 fs pre-delay: GVM phase-slippage
    compensation.  Two starts must agree."""
    from diffthg.cascade import cascade_pulse, thg_efficiency_pulse
    from diffthg.constants import C_LIGHT, TWO_PI
    from diffthg.optimize.gradient import adam_maximize, bounded, bounded_inv
    from diffthg.solvers.pw_cw import kappas
    from diffthg.solvers.pw_pulse import gaussian_pulse, time_grid

    om1 = TWO_PI * C_LIGHT / 1064e-9
    ns_shg = jnp.array([1.605, 1.605, 1.605])
    ns_sfg = jnp.array([1.565, 1.613, 1.597])
    kap_shg = kappas(jnp.array([om1, om1, 2 * om1]), ns_shg, 0.831e-12)
    kap_sfg = kappas(jnp.array([om1, 2 * om1, 3 * om1]), ns_sfg, 0.536e-12)
    db1_shg = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])
    b2_shg = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])
    db1_sfg = jnp.array([0.0, (1.647 - 1.581) / C_LIGHT, (1.666 - 1.581) / C_LIGHT])
    b2_sfg = jnp.array([17.8e-27, 88.5e-27, 141.6e-27])
    n1, n3 = float(ns_shg[0]), float(ns_sfg[2])
    t, dt = time_grid(512, 4e-12)
    a0 = gaussian_pulse(t, 100e-15, 5e7)
    l_max, dk_scale, tau_scale = 0.005, 2000.0, 0.5e-12

    def eta_fs(L1, L2, dk1, dk2, tau):
        _, y2 = cascade_pulse(a0, L1, L2, dk1, dk2, kap_shg, kap_sfg,
                              ns_shg, ns_sfg, db1_shg, b2_shg, db1_sfg, b2_sfg,
                              dt, tau=tau, nz1=150, nz2=150)
        return thg_efficiency_pulse(a0, y2, n1, n3)

    eta_hand = float(eta_fs(2e-3, 2e-3, 0.0, 0.0, 0.0))
    assert eta_hand < 0.005                     # measured 0.0022

    def unpack(u):
        return (bounded(u[0], l_max), bounded(u[1], l_max),
                dk_scale * u[2], dk_scale * u[3], tau_scale * u[4])

    f = lambda u: eta_fs(*unpack(u))
    results = []
    for u0 in (
        jnp.array([float(bounded_inv(jnp.asarray(1e-3), l_max)),
                   float(bounded_inv(jnp.asarray(1e-3), l_max)), 0.05, 0.05, -0.2]),
        jnp.array([float(bounded_inv(jnp.asarray(3e-3), l_max)),
                   float(bounded_inv(jnp.asarray(2e-3), l_max)), -0.1, 0.1, 0.3]),
    ):
        u_b, f_b, _ = adam_maximize(f, u0, lr=0.08, steps=250)
        results.append((f_b, [float(x) for x in unpack(u_b)]))

    etas = [r[0] for r in results]
    assert min(etas) > 0.028, f"fs optimum not reached: {etas}"   # measured 0.0322
    assert max(etas) - min(etas) < 2e-3
    assert min(etas) > 10.0 * eta_hand
    for _, (L1s, L2s, dk1s, dk2s, taus) in results:
        assert 200.0 < dk1s < 500.0, "fs mechanism should use +dk1 detuning"
        assert -300.0 < dk2s < -50.0
        assert -600e-15 < taus < -300e-15
