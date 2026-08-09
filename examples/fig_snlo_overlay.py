"""Paper figure: DiffTHG vs SNLO absolute-number validation overlay.

(a) SHG efficiency vs total input irradiance: our continuous curve against
    the 9 SNLO PW-mix-LP points (eta spans 1.1e-4 ... 0.944).
(b) z-resolved intensity evolution through both cascade stages at the
    1e6 W/beam operating point: our solver (lines) against the archived
    6-digit SNLO .DAT rows (markers, subsampled).

Data provenance: validation/snlo_fixtures/pwmixlp_lbo_shg1064.json and the
two 301-row .DAT archives.  Run:  python examples/fig_snlo_overlay.py
"""

import json
import math
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from diffthg.constants import C_LIGHT, EPSILON_0, TWO_PI, intensity_to_field
from diffthg.solvers.pw_cw import kappas, solve_three_wave, solve_three_wave_trajectory

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "validation" / "snlo_fixtures"
CASE = json.loads((FIX / "pwmixlp_lbo_shg1064.json").read_text(encoding="utf-8"))

N = 1.60538
OM1 = TWO_PI * C_LIGHT / 1064e-9
KAP = kappas(jnp.array([OM1, OM1, 2 * OM1]), jnp.array([N] * 3), 1e-12)
KAP_SFG = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), jnp.array([N] * 3), 1e-12)
L = 0.010

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)

# --- (a) efficiency curve ----------------------------------------------------
pts = [p for p in CASE["scan"]["points"] if p.get("eta_snlo") is not None]
i_tot_snlo = [2 * p["I_red_in_each_W_per_cm2"] for p in pts]          # W/cm^2
ax1.loglog(i_tot_snlo, [p["eta_snlo"] for p in pts], "o", ms=6, mfc="none",
           color="C3", label="SNLO PW-mix-LP (9 runs)")

i_grid = np.logspace(math.log10(1.5e4), math.log10(7.5e8), 60)        # W/cm^2
etas = []
for i_tot in i_grid:
    a = intensity_to_field(i_tot * 1e4 / 2.0, N)
    af = solve_three_wave(jnp.array([a + 0j, a + 0j, 0j]), L, 0.0, KAP, nz=600)
    etas.append(float(jnp.abs(af[2]) ** 2 / (2 * a**2)))
ax1.loglog(i_grid, etas, "C0-", lw=1.5, label="DiffTHG")
ax1.set_xlabel(r"total input irradiance [W/cm$^2$]")
ax1.set_ylabel(r"$\eta_{SHG}$")
ax1.legend(frameon=False, fontsize=8)
ax1.set_title("(a) absolute efficiency, agreement $\\leq$0.04%", fontsize=10)

# --- (b) z-resolved two-stage evolution --------------------------------------
dat1 = np.loadtxt(FIX / "pwmixlp_lbo_shg1064_1p0E6_300z.dat")
dat2 = np.loadtxt(FIX / "pwmixlp_lbo_thg_cascade_stage2_300z.dat")

i0 = 4 * math.log(2) * 2e6 / (math.pi * 1e-6)
a = intensity_to_field(i0 / 2, N)
tr1 = solve_three_wave_trajectory(jnp.array([a + 0j, a + 0j, 0j]), L, 0.0,
                                  KAP, nz=300)
a1 = intensity_to_field(2 * 3.38515e11, N)          # stage-2 inputs (.DAT row 300)
a2 = intensity_to_field(1.08806e12, N)
tr2 = solve_three_wave_trajectory(jnp.array([a1 + 0j, a2 + 0j, 0j]), L, 0.0,
                                  KAP_SFG, nz=300)

conv = 2 * N * EPSILON_0 * C_LIGHT
z1 = dat1[:, 0]
z2 = dat2[:, 0] + 10.0                              # stage 2 offset on the z axis
sub = slice(0, 301, 15)
for (tr, dat, z, cols) in ((tr1, dat1, z1, [(0, "1064 (x2)", "C3"), (2, "532", "C2")]),
                           (tr2, dat2, z2, [(0, "1064", "C3"), (1, "532", "C2"),
                                            (2, "355", "C4")])):
    for idx, label, color in cols:
        scale = 2.0 if (dat is dat1 and idx == 0) else 1.0
        ours = scale * conv * np.abs(np.asarray(tr[:, idx])) ** 2
        ax2.plot(z, ours / 1e12, color=color, lw=1.3)
        ax2.plot(z[sub], scale * dat[sub, idx + 1] / 1e12, "o", ms=3.5,
                 mfc="none", color=color)
ax2.axvline(10.0, color="k", lw=0.7, ls=":")
ax2.text(4.0, 1.55, "SHG crystal", fontsize=8, ha="center")
ax2.text(16.0, 1.55, "SFG crystal", fontsize=8, ha="center")
ax2.set_xlabel("z [mm]  (stage 2 offset by 10 mm)")
ax2.set_ylabel(r"intensity [TW/m$^2$]")
ax2.set_title("(b) z evolution: lines DiffTHG, circles SNLO", fontsize=10)

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "snlo_overlay.png", dpi=200)
print(f"saved {out / 'snlo_overlay.png'}")
