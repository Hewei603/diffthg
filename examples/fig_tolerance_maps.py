"""Paper figure: autodiff tolerance maps around the CW joint optimum.

(a) eta_355 over (SFG crystal angle detune, common temperature drift) --
    the map SNLO cannot produce in one shot; both crystals' Delta_k(T)
    react to the temperature axis.
(b) eta_355 over (L1, L2) -- manufacturing-length tolerance.

Prints the engineering one-liners (+-X mrad, +-Y K at 90%/50% of peak).
Run:  python examples/fig_tolerance_maps.py
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from diffthg.cascade import cascade_cw, thg_efficiency_cw
from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.solvers.pw_cw import kappas
from diffthg.tolerance import dk_sfg_type2_yz, dk_shg_type1_xy, solve_pm_angle

DEG = math.pi / 180
OM1 = TWO_PI * C_LIGHT / 1064e-9
NS_SHG = jnp.array([1.605, 1.605, 1.605])
NS_SFG = jnp.array([1.565, 1.613, 1.597])
KAP_SHG = kappas(jnp.array([OM1, OM1, 2 * OM1]), NS_SHG, 0.831e-12)
KAP_SFG = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), NS_SFG, 0.536e-12)
N1, N3 = float(NS_SHG[0]), float(NS_SFG[2])
A, L1_OPT, L2_OPT, T0 = 1.25e7, 0.01365, 0.020, 293.0

PHI_PM = solve_pm_angle(dk_shg_type1_xy, 1 * DEG, 45 * DEG, T=T0)
TH_PM = solve_pm_angle(dk_sfg_type2_yz, 20 * DEG, 70 * DEG, T=T0)


def eta_of(dk1, dk2, L1=L1_OPT, L2=L2_OPT):
    _, y2 = cascade_cw(A, L1, L2, dk1, dk2, KAP_SHG, KAP_SFG, NS_SHG, NS_SFG,
                       nz1=300, nz2=300)
    return thg_efficiency_cw(A, y2, N1, N3)


# --- (a) SFG angle x common temperature -------------------------------------
dth = jnp.linspace(-2.5e-3, 2.5e-3, 41)          # rad, internal
dT = jnp.linspace(-3.0, 3.0, 41)                 # K


@jax.jit
def eta_angle_temp(dth_i, dT_j):
    t = T0 + dT_j
    return eta_of(dk_shg_type1_xy(PHI_PM, T=t), dk_sfg_type2_yz(TH_PM + dth_i, T=t))


map_at = jax.vmap(lambda a: jax.vmap(lambda b: eta_angle_temp(a, b))(dT))(dth)

# --- (b) L1 x L2 ------------------------------------------------------------
l1s = jnp.linspace(6e-3, 22e-3, 41)
l2s = jnp.linspace(8e-3, 32e-3, 41)


@jax.jit
def eta_lengths(L1, L2):
    return eta_of(0.0, 0.0, L1=L1, L2=L2)


map_ll = jax.vmap(lambda a: jax.vmap(lambda b: eta_lengths(a, b))(l2s))(l1s)

# --- engineering one-liners -------------------------------------------------
peak = float(jnp.max(map_at))
mid_T = 20                                        # dT = 0 row index
mid_th = 20


def full_width(x, y, level):
    y = np.asarray(y)
    above = np.where(y >= level * y.max())[0]
    return float(x[above[-1]] - x[above[0]]) if len(above) > 1 else 0.0


th_cut = np.asarray(map_at[:, mid_T])
t_cut = np.asarray(map_at[mid_th, :])
print(f"peak eta_355 = {peak:.4f}")
for lvl in (0.9, 0.5):
    w_th = full_width(np.asarray(dth) * 1e3, th_cut, lvl)
    w_t = full_width(np.asarray(dT), t_cut, lvl)
    print(f"at {lvl:.0%} of peak: angle full width = {w_th:.3f} mrad "
          f"(+-{w_th/2:.3f}), temperature full width = {w_t:.2f} K (+-{w_t/2:.2f})")

# --- figure -----------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
im1 = ax1.pcolormesh(np.asarray(dT), np.asarray(dth) * 1e3, np.asarray(map_at),
                     shading="auto", cmap="viridis")
ax1.set_xlabel(r"common temperature drift $\delta T$ [K]")
ax1.set_ylabel(r"SFG angle detune $\delta\theta$ [mrad]")
ax1.set_title("(a) angle x temperature", fontsize=10)
fig.colorbar(im1, ax=ax1, label=r"$\eta_{355}$")

im2 = ax2.pcolormesh(np.asarray(l2s) * 1e3, np.asarray(l1s) * 1e3,
                     np.asarray(map_ll), shading="auto", cmap="viridis")
ax2.plot([L2_OPT * 1e3], [L1_OPT * 1e3], "r+", ms=10)
ax2.set_xlabel(r"$L_2$ [mm]")
ax2.set_ylabel(r"$L_1$ [mm]")
ax2.set_title("(b) crystal lengths", fontsize=10)
fig.colorbar(im2, ax=ax2, label=r"$\eta_{355}$")

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "tolerance_maps.png", dpi=200)
print(f"saved {out / 'tolerance_maps.png'}")
