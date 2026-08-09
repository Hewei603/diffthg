"""Paper figure: gradient optimizer rediscovers the 2/3 photon-balance rule.

Left: eta_355 convergence from three L1 starts (autodiff gradient ascent
through the full cascade).  Right: the eta_355(L1) landscape with the found
optimum and eta_SHG at the optimum vs the 2/3 textbook limit.

Run:  python examples/fig_photon_balance.py   (writes examples/figures/*.png)
"""

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

from diffthg.cascade import cascade_cw, thg_efficiency_cw
from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.optimize.gradient import adam_maximize, bounded, bounded_inv
from diffthg.solvers.pw_cw import kappas

OM1 = TWO_PI * C_LIGHT / 1064e-9
NS_SHG = jnp.array([1.605, 1.605, 1.605])
NS_SFG = jnp.array([1.565, 1.613, 1.597])
KAP_SHG = kappas(jnp.array([OM1, OM1, 2 * OM1]), NS_SHG, 0.831e-12)
KAP_SFG = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), NS_SFG, 0.536e-12)
A, L2, L1_MAX = 1.25e7, 0.020, 0.030
N1, N3 = float(NS_SHG[0]), float(NS_SFG[2])   # hoisted: float() may not run under jit


def etas(L1):
    y1, y2 = cascade_cw(A, L1, L2, 0.0, 0.0, KAP_SHG, KAP_SFG, NS_SHG, NS_SFG,
                        nz1=400, nz2=400)
    return (float(NS_SHG[2] * jnp.abs(y1[2]) ** 2 / (NS_SHG[0] * A**2)),
            float(thg_efficiency_cw(A, y2, N1, N3)))


f = lambda u: thg_efficiency_cw(
    A, cascade_cw(A, bounded(u, L1_MAX), L2, 0.0, 0.0, KAP_SHG, KAP_SFG,
                  NS_SHG, NS_SFG, nz1=400, nz2=400)[1], N1, N3)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)

l1_star = None
for start_mm, color in ((4, "C0"), (10, "C1"), (24, "C2")):
    u_best, f_best, hist = adam_maximize(
        f, bounded_inv(jnp.asarray(start_mm * 1e-3), L1_MAX), lr=0.2, steps=120)
    l1_star = float(bounded(u_best, L1_MAX))
    ax1.plot(hist, color=color, label=f"start L1 = {start_mm} mm")
ax1.set_xlabel("Adam iteration")
ax1.set_ylabel(r"$\eta_{355}$")
ax1.legend(frameon=False, fontsize=8)
ax1.set_title("(a) gradient ascent, three starts", fontsize=10)

l1_grid = jnp.linspace(2e-3, 28e-3, 60)
pairs = [etas(float(l)) for l in l1_grid]
ax2.plot(l1_grid * 1e3, [p[1] for p in pairs], "C0", label=r"$\eta_{355}$")
ax2.plot(l1_grid * 1e3, [p[0] for p in pairs], "C3--", label=r"$\eta_{SHG}$")
ax2.axvline(l1_star * 1e3, color="k", lw=0.8, ls=":")
ax2.axhline(2 / 3, color="C3", lw=0.8, ls=":", alpha=0.6)
eta_shg_star = etas(l1_star)[0]
ax2.annotate(rf"$\eta_{{SHG}}^*$ = {eta_shg_star:.3f} (2/3 limit as $L_2\to\infty$)",
             (l1_star * 1e3, eta_shg_star), textcoords="offset points",
             xytext=(8, -14), fontsize=8)
ax2.set_xlabel(r"$L_1$ [mm]")
ax2.legend(frameon=False, fontsize=8)
ax2.set_title("(b) landscape and found optimum", fontsize=10)

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "photon_balance_discovery.png", dpi=200)
print(f"L1* = {l1_star*1e3:.2f} mm, eta_SHG* = {eta_shg_star:.4f}, "
      f"saved {out / 'photon_balance_discovery.png'}")
