"""Paper figure: what gradient-based joint design actually buys -- an honest
staircase from a walkoff-ignorant strawman to a competent hand design to the
joint gradient optimum, in both pulse regimes.

The point of this figure is negative and we consider it a result: for this
five-parameter design class the landscape is benign -- walkoff compensation
(one textbook move) recovers ~96% of the optimum, and sequential
one-variable-at-a-time hand tuning reaches it to 1.00x (ps) / 1.02x (fs).
The optimizer's unique contribution is the PROOF of that near-optimality
(previously an assumption), the exposed flat directions, and the
derivative-based tolerance analysis -- not a headline efficiency gain.

Run:  python examples/fig_fair_baseline.py
"""

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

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

# Joint gradient optima (multi-start Adam + TPE agree; notebook_log 2026-08-09)
JOINT = {"ps": 0.1782, "fs": 0.0322}


def make_eta(a0, dt, nz):
    def eta(L1, L2, tau, dk1=0.0, dk2=0.0):
        _, y2 = cascade_pulse(a0, L1, L2, dk1, dk2, KAP_SHG, KAP_SFG,
                              NS_SHG, NS_SFG, DB1_SHG, B2_SHG, DB1_SFG, B2_SFG,
                              dt, tau=tau, nz1=nz, nz2=nz)
        return float(thg_efficiency_pulse(a0, y2, N1, N3))
    return eta


def hand_design(eta, L1_0, L2_0, tau_grid, l1_grid, l2_grid):
    """A competent engineer: compensate walkoff, then sequential 1-D scans."""
    walk = float(DB1_SFG[1]) * L2_0
    steps = [("strawman\n(tau = 0)", eta(L1_0, L2_0, 0.0))]
    steps.append((r"+ walkoff comp." + "\n" + r"($\tau=-$walkoff/2)",
                  eta(L1_0, L2_0, -0.5 * walk)))
    tau = max(tau_grid, key=lambda tt: eta(L1_0, L2_0, tt))
    l1 = max(l1_grid, key=lambda l: eta(l, L2_0, tau))
    l2 = max(l2_grid, key=lambda l: eta(l1, l, tau))
    steps.append(("+ sequential\n1-D scans", eta(l1, l2, tau)))
    return steps


# --- ps regime ---------------------------------------------------------------
t, dt = time_grid(256, 30e-12)
eta_ps = make_eta(gaussian_pulse(t, 1e-12, 1.25e7), dt, 100)
ps_steps = hand_design(eta_ps, 0.01365, 0.020,
                       [x * 1e-12 for x in (-4, -3.5, -3, -2.5, -2, -1.5, -1, 0)],
                       [x * 1e-3 for x in (10, 12, 14, 15, 16, 17, 18, 20)],
                       [x * 1e-3 for x in (10, 15, 20, 25, 30)])

# --- fs regime ---------------------------------------------------------------
t, dt = time_grid(512, 4e-12)
eta_fs = make_eta(gaussian_pulse(t, 100e-15, 5e7), dt, 150)
fs_steps = hand_design(eta_fs, 3e-3, 3e-3,
                       [x * 1e-15 for x in (-800, -600, -440, -300, -200, -100, 0)],
                       [x * 1e-3 for x in (2, 3, 4, 5, 6, 8)],
                       [x * 1e-3 for x in (1.5, 2, 2.6, 3, 4)])

# --- figure ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), constrained_layout=True)
for ax, steps, joint, title in (
        (axes[0], ps_steps, JOINT["ps"], "(a) 1 ps pump"),
        (axes[1], fs_steps, JOINT["fs"], "(b) 100 fs pump")):
    labels = [s[0] for s in steps] + ["joint gradient\noptimum (5 params)"]
    vals = [s[1] for s in steps] + [joint]
    bars = ax.bar(range(len(vals)), vals,
                  color=["C7", "C2", "C2", "C0"], width=0.62)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.4f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=8)
    ratio = joint / vals[-2]
    ax.set_title(f"{title}: joint / hand = {ratio:.2f}x", fontsize=10)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel(r"$\eta_{355}$")
    ax.set_ylim(0, 1.18 * max(vals))

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "fair_baseline.png", dpi=200)
for name, steps, joint in (("ps", ps_steps, JOINT["ps"]), ("fs", fs_steps, JOINT["fs"])):
    seq = "  ->  ".join(f"{v:.4f}" for _, v in steps)
    print(f"{name}: {seq}  ->  joint {joint:.4f}   (joint/hand = {joint/steps[-1][1]:.3f}x)")
print(f"saved {out / 'fair_baseline.png'}")
