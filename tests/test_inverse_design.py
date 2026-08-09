"""Step-3 credibility demos: the gradient optimizer rediscovers known physics.

Two classic results, found by autodiff gradient ascent through the full
cascade (no hints, multiple starts):

1. Photon-balance optimum: eta_355(L1) is maximized where the SHG stage
   converts ~2/3 of the pump energy (equal 1064/532 photon flux into the
   SFG stage).  At finite L2 the optimum sits slightly below 2/3 and
   approaches it as L2 grows -- both facts are asserted.
2. Detuning beats perfect phase matching when the SHG crystal is overlong:
   the optimizer finds |dk1| ~ 75/m, which restores the photon balance that
   overconversion destroyed and more than doubles eta_355.

Operating point (measured 2026-08-09, exploration log in notebook_log.md):
QMIX-parameter cascade, A_pump = 1.25e7 V/m (~133 MW/cm2), L2 = 20 mm:
eta_355 peaks at L1* = 13.65 mm (0.812) with eta_SHG* = 0.607; at
L1 = 22.4 mm (1.64x optimal), dk1 = 0 gives 0.365 while dk1 ~ +-75/m
gives ~0.79.
"""

import jax.numpy as jnp
import pytest

from diffthg.cascade import cascade_cw, thg_efficiency_cw
from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.optimize.gradient import adam_maximize, bounded, bounded_inv
from diffthg.solvers.pw_cw import kappas

OM1 = TWO_PI * C_LIGHT / 1064e-9
NS_SHG = jnp.array([1.605, 1.605, 1.605])
NS_SFG = jnp.array([1.565, 1.613, 1.597])
KAP_SHG = kappas(jnp.array([OM1, OM1, 2 * OM1]), NS_SHG, 0.831e-12)
KAP_SFG = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), NS_SFG, 0.536e-12)
N1, N3 = float(NS_SHG[0]), float(NS_SFG[2])
A = 1.25e7
L2 = 0.020
L1_MAX = 0.030
NZ = 400


def _etas(L1, L2=L2, dk1=0.0, nz=NZ):
    y1, y2 = cascade_cw(A, L1, L2, dk1, 0.0, KAP_SHG, KAP_SFG, NS_SHG, NS_SFG,
                        nz1=nz, nz2=nz)
    eta_shg = NS_SHG[2] * jnp.abs(y1[2]) ** 2 / (NS_SHG[0] * A**2)
    return eta_shg, thg_efficiency_cw(A, y2, N1, N3)


def _optimize_L1(l1_start, L2=L2, steps=120):
    f = lambda u: _etas(bounded(u, L1_MAX), L2=L2)[1]
    u0 = bounded_inv(jnp.asarray(l1_start), L1_MAX)
    u_best, f_best, hist = adam_maximize(f, u0, lr=0.2, steps=steps)
    return float(bounded(u_best, L1_MAX)), f_best, hist


def test_optimizer_discovers_photon_balance():
    """Three L1 starts (4 / 10 / 24 mm) -> one optimum; eta_SHG there ~2/3;
    the optimizer matches or beats a 25-point grid scan."""
    results = [_optimize_L1(s) for s in (0.004, 0.010, 0.024)]
    l1s = [r[0] for r in results]
    assert max(l1s) - min(l1s) < 3e-4, f"starts disagree: {l1s}"
    l1_star, eta_star = l1s[0], max(r[1] for r in results)

    eta_shg_star = float(_etas(l1_star)[0])
    assert 0.55 < eta_shg_star < 0.70, (
        f"eta_SHG at optimum = {eta_shg_star:.3f}, not near the 2/3 photon balance"
    )
    # grid cross-check: gradient result must not lose to brute force
    grid = [float(_etas(l * 1e-3)[1]) for l in range(2, 27)]
    assert eta_star >= max(grid) - 1e-4, (
        f"optimizer {eta_star:.4f} lost to grid {max(grid):.4f}"
    )
    assert eta_star > 0.81       # measured 0.8116


def test_photon_balance_approaches_two_thirds_with_longer_sfg():
    """The finite-L2 optimum sits below 2/3 and moves toward it as L2 grows
    (the textbook 2/3 is the L2 -> infinity limit)."""
    l1_20, _, _ = _optimize_L1(0.012, L2=0.020)
    l1_35, _, _ = _optimize_L1(0.012, L2=0.035)
    e_20 = float(_etas(l1_20, L2=0.020)[0])
    e_35 = float(_etas(l1_35, L2=0.035)[0])
    two_thirds = 2.0 / 3.0
    assert e_20 < two_thirds
    assert abs(e_35 - two_thirds) < abs(e_20 - two_thirds), (
        f"eta_SHG* did not move toward 2/3: L2=20mm -> {e_20:.4f}, "
        f"L2=35mm -> {e_35:.4f}"
    )


def test_optimizer_rediscovers_beneficial_detuning():
    """Overlong SHG crystal (22.4 mm = 1.66x optimal): the optimizer finds
    |dk1| in the 50-100/m range, more than doubling eta_355 over dk1 = 0,
    and the detuning restores eta_SHG to the photon-balance band.
    The landscape is symmetric in +-dk1; both signs of start must work."""
    L1_over = 0.0224
    eta_pm = float(_etas(L1_over)[1])          # dk1 = 0 reference (0.365)

    found = []
    for u0 in (0.3, -0.3):                     # dk1 = 100*u -> starts +-30/m
        f = lambda u: _etas(L1_over, dk1=100.0 * u)[1]
        u_best, f_best, _ = adam_maximize(f, jnp.asarray(u0), lr=0.05, steps=120)
        found.append((100.0 * float(u_best), f_best))

    for dk_star, eta_star in found:
        assert 50.0 < abs(dk_star) < 100.0, f"dk1* = {dk_star:.1f}/m out of range"
        assert eta_star > 2.0 * eta_pm, (
            f"detuned {eta_star:.3f} vs phase-matched {eta_pm:.3f}"
        )
        eta_shg = float(_etas(L1_over, dk1=dk_star)[0])
        assert 0.50 < eta_shg < 0.70, (
            f"detuning did not restore photon balance: eta_SHG = {eta_shg:.3f}"
        )
    # symmetric optima
    assert found[0][0] > 0 and found[1][0] < 0
    assert abs(abs(found[0][0]) - abs(found[1][0])) < 2.0


def test_joint_optimization_finds_global_optimum_ps():
    """Joint {L1, L2, dk1, dk2, tau} optimization of the ps pulsed cascade.

    The WALKOFF-IGNORANT strawman (CW-optimal lengths, perfect phase
    matching, zero delay) collapses to eta = 2.6%; joint gradient ascent
    reaches eta = 17.8% from every start (walk-through configuration,
    tau* ~ -3 ps; L2 a flat direction).  HONESTY NOTE (2026-08-09,
    tests/test_fair_baseline.py): a competent hand design -- walkoff
    compensated, then sequential 1-D scans -- also reaches 0.1780, so the
    strawman ratio is NOT a design-improvement claim; it measures the cost
    of ignoring walkoff.  What this test pins is that the optimizer finds
    the global optimum from random starts, with consistent solutions.
    """
    from diffthg.cascade import cascade_pulse, thg_efficiency_pulse
    from diffthg.solvers.pw_pulse import gaussian_pulse, time_grid

    db1_shg = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])
    b2_shg = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])
    db1_sfg = jnp.array([0.0, (1.647 - 1.581) / C_LIGHT, (1.666 - 1.581) / C_LIGHT])
    b2_sfg = jnp.array([17.8e-27, 88.5e-27, 141.6e-27])
    t, dt = time_grid(256, 30e-12)
    a0 = gaussian_pulse(t, 1e-12, 1.25e7)
    l_max, dk_scale, tau_scale = 0.030, 200.0, 2e-12

    def eta_ps(L1, L2p, dk1, dk2, tau):
        _, y2 = cascade_pulse(a0, L1, L2p, dk1, dk2, KAP_SHG, KAP_SFG,
                              NS_SHG, NS_SFG, db1_shg, b2_shg, db1_sfg, b2_sfg,
                              dt, tau=tau, nz1=100, nz2=100)
        return thg_efficiency_pulse(a0, y2, N1, N3)

    eta_naive = float(eta_ps(0.01365, 0.020, 0.0, 0.0, 0.0))
    assert eta_naive < 0.05          # walkoff really does wreck the naive design

    def unpack(u):
        return (bounded(u[0], l_max), bounded(u[1], l_max),
                dk_scale * u[2], dk_scale * u[3], tau_scale * u[4])

    f = lambda u: eta_ps(*unpack(u))
    results = []
    for u0 in (
        jnp.array([float(bounded_inv(jnp.asarray(0.010), l_max)),
                   float(bounded_inv(jnp.asarray(0.010), l_max)), 0.1, 0.1, -0.2]),
        jnp.array([float(bounded_inv(jnp.asarray(0.020), l_max)),
                   float(bounded_inv(jnp.asarray(0.015), l_max)), -0.2, 0.2, 0.3]),
    ):
        u_b, f_b, _ = adam_maximize(f, u0, lr=0.08, steps=250)
        results.append((f_b, unpack(u_b)))

    etas = [r[0] for r in results]
    assert min(etas) > 0.16, f"joint optimum not reached: {etas}"
    assert max(etas) - min(etas) < 1e-3, f"starts disagree: {etas}"
    assert min(etas) > 5.0 * eta_naive
    for _, (L1s, _, _, _, taus) in results:
        assert 0.014 < float(L1s) < 0.017
        assert float(taus) < -1.5e-12, "walk-through pre-delay not found"
