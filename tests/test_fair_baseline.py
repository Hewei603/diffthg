"""The benign-landscape result (2026-08-09), pinned in CI.

For the five-parameter cascade design class studied in the paper, a
competent hand design -- walkoff compensated by the inter-stage delay,
followed by sequential one-variable-at-a-time scans at dk = 0 -- reaches
the joint gradient optimum to 1.00x (ps) / 1.02x (fs).  The earlier
"6.4x / 15x over textbook design" numbers compared against a
walkoff-ignorant strawman and are NOT design-improvement claims; they only
measure how much walkoff costs if ignored.  This test asserts both facts
so neither can silently regress into the paper again.

Joint optima referenced here (0.1782 ps / 0.0322 fs) are the multi-start
Adam + TPE-confirmed values from notebook_log 2026-08-09; the cascade
physics behind them is regression-locked by the SNLO benchmark suite.
"""

import jax.numpy as jnp

from diffthg.cascade import cascade_pulse, thg_efficiency_pulse
from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.solvers.pw_cw import kappas
from diffthg.solvers.pw_pulse import gaussian_pulse, time_grid

OM1 = TWO_PI * C_LIGHT / 1064e-9
NS_SHG = jnp.array([1.605, 1.605, 1.605])
NS_SFG = jnp.array([1.565, 1.613, 1.597])
KAP_SHG = kappas(jnp.array([OM1, OM1, 2 * OM1]), NS_SHG, 0.831e-12)
KAP_SFG = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), NS_SFG, 0.536e-12)
DB1_SHG = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])
B2_SHG = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])
DB1_SFG = jnp.array([0.0, (1.647 - 1.581) / C_LIGHT, (1.666 - 1.581) / C_LIGHT])
B2_SFG = jnp.array([17.8e-27, 88.5e-27, 141.6e-27])
N1, N3 = float(NS_SHG[0]), float(NS_SFG[2])

JOINT_PS = 0.1782
JOINT_FS = 0.0322


def _eta_factory(a0, dt, nz):
    def eta(L1, L2, tau, dk1=0.0, dk2=0.0):
        _, y2 = cascade_pulse(a0, L1, L2, dk1, dk2, KAP_SHG, KAP_SFG,
                              NS_SHG, NS_SFG, DB1_SHG, B2_SHG, DB1_SFG, B2_SFG,
                              dt, tau=tau, nz1=nz, nz2=nz)
        return float(thg_efficiency_pulse(a0, y2, N1, N3))
    return eta


def _sequential_hand(eta, L1_0, L2_0, taus, l1s, l2s):
    tau = max(taus, key=lambda tt: eta(L1_0, L2_0, tt))
    l1 = max(l1s, key=lambda l: eta(l, L2_0, tau))
    l2 = max(l2s, key=lambda l: eta(l1, l, tau))
    return eta(l1, l2, tau)


def test_hand_design_reaches_joint_optimum_ps():
    t, dt = time_grid(256, 30e-12)
    eta = _eta_factory(gaussian_pulse(t, 1e-12, 1.25e7), dt, 100)
    # strawman really does collapse (this is the only thing "6.9x" measured)
    assert eta(0.01365, 0.020, 0.0) < 0.20 * JOINT_PS
    # one textbook move recovers >95% of the optimum
    walk = float(DB1_SFG[1]) * 0.020
    assert eta(0.01365, 0.020, -0.5 * walk) > 0.95 * JOINT_PS
    # sequential 1-D hand tuning reaches the joint optimum (benign landscape)
    hand = _sequential_hand(
        eta, 0.01365, 0.020,
        [x * 1e-12 for x in (-4, -3.5, -3, -2.5, -2, -1.5, -1, 0)],
        [x * 1e-3 for x in (10, 12, 14, 15, 16, 17, 18, 20)],
        [x * 1e-3 for x in (10, 15, 20, 25, 30)])
    assert hand > 0.995 * JOINT_PS, f"hand {hand:.4f} vs joint {JOINT_PS}"


def test_hand_design_reaches_joint_optimum_fs():
    t, dt = time_grid(512, 4e-12)
    eta = _eta_factory(gaussian_pulse(t, 100e-15, 5e7), dt, 150)
    hand = _sequential_hand(
        eta, 3e-3, 3e-3,
        [x * 1e-15 for x in (-800, -600, -440, -300, -200, -100, 0)],
        [x * 1e-3 for x in (2, 3, 4, 5, 6, 8)],
        [x * 1e-3 for x in (1.5, 2, 2.6, 3, 4)])
    # within 3%: the large detunings of the joint optimum buy only ~2%
    assert hand > 0.97 * JOINT_FS, f"hand {hand:.4f} vs joint {JOINT_FS}"
