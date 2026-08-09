"""DiffTHG vs SNLO absolute benchmark (gate-2 layer 2, first case).

Oracle data: validation/snlo_fixtures/pwmixlp_lbo_shg1064.json -- a 9-point
PW-mix-LP power scan (Type I SHG as a formal red1 = red2 pair, n = 1.60538 for
all three waves, d_eff = 1 pm/V, L = 10 mm, Dk = 0, cw), recorded from SNLO
v80 on 2026-08-07/08, plus a 301-row z-resolved .DAT archive at 1e6 W/beam.

This is a pure SOLVER benchmark: n, d_eff and Dk are direct SNLO form inputs,
so nothing here depends on material data.  SNLO's text-box numbers carry
4 significant digits (the scan's eta agrees with the analytic tanh^2 to
<0.036%, consistent with that rounding); the .DAT carries 6.
"""

import json
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from diffthg.constants import C_LIGHT, EPSILON_0, TWO_PI, intensity_to_field
from diffthg.solvers.pw_cw import kappas, solve_three_wave, solve_three_wave_trajectory

FIXTURES = Path(__file__).resolve().parent.parent / "validation" / "snlo_fixtures"
CASE = json.loads((FIXTURES / "pwmixlp_lbo_shg1064.json").read_text(encoding="utf-8"))

N_ALL = 1.60538                       # all three SNLO index inputs
D_EFF = 1.0e-12                       # 1 pm/V (solver benchmark, not LBO)
L = 0.010                             # 10 mm
D_FWHM = 1.0e-3                       # beam diameter, m
OM1 = TWO_PI * C_LIGHT / 1064e-9
KAP = kappas(jnp.array([OM1, OM1, 2 * OM1]), jnp.array([N_ALL] * 3), D_EFF)


def _solve_point(p_each_w, nz=2000):
    """Reproduce one scan point: returns (eta, A_fields)."""
    p_total = 2.0 * p_each_w
    i0_total = 4.0 * math.log(2.0) * p_total / (math.pi * D_FWHM**2)  # W/m^2
    a_each = intensity_to_field(i0_total / 2.0, N_ALL)
    a0 = jnp.array([a_each + 0j, a_each + 0j, 0j])
    af = solve_three_wave(a0, L, 0.0, KAP, nz=nz)
    eta = float(jnp.abs(af[2]) ** 2 / (2.0 * a_each**2))   # equal n cancels
    return eta, af


@pytest.mark.parametrize(
    "point", [p for p in CASE["scan"]["points"] if p.get("eta_snlo") is not None],
    ids=lambda p: f"P={p['P_each_red_W']:.0e}W",
)
def test_efficiency_vs_snlo(point):
    """Absolute efficiency vs SNLO at each of the 9 scan points.

    Gate criterion is 'a few percent'; asserted at 0.15% -- ~4x the worst
    SNLO-vs-analytic rounding deviation (0.036%), since our RK4 solves the
    same equations to <1e-6.  eta spans 1.1e-4 ... 0.944.
    """
    eta, _ = _solve_point(point["P_each_red_W"])
    ref = point["eta_snlo"]
    rel = abs(eta - ref) / ref
    assert rel < 1.5e-3, f"eta {eta:.6e} vs SNLO {ref:.6e}, rel {rel:.2e}"


def test_z_resolved_profile_vs_snlo_dat():
    """z-resolved intensity profiles vs the 6-digit SNLO .DAT archive
    (1e6 W/beam, 300 z steps, deep depletion eta = 0.616).

    Columns: z_mm, I_red1, I_red2, I_blue [W/m^2], then phases [rad].
    Compares all 301 rows of all three intensity profiles, normalized to
    the input intensity.
    """
    dat = np.loadtxt(FIXTURES / "pwmixlp_lbo_shg1064_1p0E6_300z.dat")
    assert dat.shape == (301, 7)
    z_mm = dat[:, 0]
    assert abs(z_mm[-1] - 10.0) < 1e-9

    p_each = 1.0e6
    i0_total = 4.0 * math.log(2.0) * (2 * p_each) / (math.pi * D_FWHM**2)
    a_each = intensity_to_field(i0_total / 2.0, N_ALL)
    # sanity: our input intensity matches the .DAT first row (each red beam)
    i_each_ours = 2.0 * N_ALL * EPSILON_0 * C_LIGHT * a_each**2
    assert abs(i_each_ours - dat[0, 1]) / dat[0, 1] < 1e-5

    traj = solve_three_wave_trajectory(
        jnp.array([a_each + 0j, a_each + 0j, 0j]), L, 0.0, KAP, nz=300)
    i_ours = 2.0 * N_ALL * EPSILON_0 * C_LIGHT * jnp.abs(traj) ** 2  # (301, 3)

    scale = dat[0, 1] + dat[0, 2]        # total input intensity
    for col, name in ((1, "red1"), (2, "red2"), (3, "blue")):
        dev = np.max(np.abs(np.asarray(i_ours[:, col - 1]) - dat[:, col])) / scale
        assert dev < 1e-4, f"{name}: max profile deviation {dev:.2e} of input"

    # phase convention: SNLO's blue phase column is pi/2 for z > 0 at Dk = 0,
    # matching the +i coupling factor of our equations.
    assert abs(dat[5, 6] - math.pi / 2) < 1e-4
    assert abs(float(jnp.angle(traj[5, 2])) - math.pi / 2) < 1e-9


def test_convergence_matches_snlo_pair():
    """Our solver at nz=300 vs nz=600 must be at least as converged as the
    SNLO pair (which was bitwise-identical at 6 digits)."""
    eta_300, _ = _solve_point(1.0e6, nz=300)
    eta_600, _ = _solve_point(1.0e6, nz=600)
    assert abs(eta_300 - eta_600) / eta_600 < 1e-9


# ------------------------------------------------- cascade THG case (case 2) ----

CASCADE_CASE = json.loads(
    (FIXTURES / "pwmixlp_lbo_thg_cascade.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(CASCADE_CASE["outputs"]["eta_stage2"] is None,
                    reason="awaiting SNLO stage-2 run (see fixture _how_to_run)")
def test_cascade_thg_vs_snlo():
    """Full-cascade THG efficiency vs the chained SNLO two-stage oracle.

    Our prediction (recorded in the fixture before the SNLO run):
    eta_stage2 = 0.839045, eta_thg_total = 0.83904.
    """
    from diffthg.cascade import cascade_cw

    n = jnp.array([N_ALL] * 3)
    kap_sfg = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]), n, D_EFF)
    i_pump = CASCADE_CASE["stage1_reference"]["input_total_W_per_m2"]
    a_pump = intensity_to_field(i_pump, N_ALL)
    _, y_sfg = cascade_cw(a_pump, L, L, 0.0, 0.0, KAP, kap_sfg, n, n,
                          nz1=2000, nz2=2000)
    i355 = 2.0 * N_ALL * EPSILON_0 * C_LIGHT * float(jnp.abs(y_sfg[2]) ** 2)
    eta_total = i355 / i_pump
    ref = CASCADE_CASE["outputs"]["eta_thg_total"]
    rel = abs(eta_total - ref) / ref
    assert rel < 1.5e-3, f"eta_THG {eta_total:.6f} vs SNLO-chained {ref:.6f}, rel {rel:.2e}"


@pytest.mark.skipif(CASCADE_CASE["dat_archive"]["file"] is None,
                    reason="awaiting SNLO stage-2 .DAT archive")
def test_cascade_stage2_z_profile_vs_snlo_dat():
    """z-resolved SFG-stage profiles vs the archived stage-2 .DAT.

    Nondegenerate deep-depletion case: two distinct red wavelengths, unequal
    inputs, the 532 ~91% consumed.  All 301 rows, all three fields.
    """
    dat = np.loadtxt(FIXTURES / CASCADE_CASE["dat_archive"]["file"])
    assert dat.shape == (301, 7)

    s2 = CASCADE_CASE["stage2_inputs"]
    a1 = intensity_to_field(s2["I_1064_W_per_m2"], N_ALL)
    a2 = intensity_to_field(s2["I_532_W_per_m2"], N_ALL)
    kap_sfg = kappas(jnp.array([OM1, 2 * OM1, 3 * OM1]),
                     jnp.array([N_ALL] * 3), D_EFF)
    traj = solve_three_wave_trajectory(
        jnp.array([a1 + 0j, a2 + 0j, 0j]), L, 0.0, kap_sfg, nz=300)
    i_ours = 2.0 * N_ALL * EPSILON_0 * C_LIGHT * jnp.abs(traj) ** 2

    scale = dat[0, 1] + dat[0, 2]
    for col, name in ((1, "1064"), (2, "532"), (3, "355")):
        dev = np.max(np.abs(np.asarray(i_ours[:, col - 1]) - dat[:, col])) / scale
        assert dev < 1e-4, f"{name}: max profile deviation {dev:.2e} of input"
