"""Tolerance machinery vs SNLO QMIX (oracle benchmark for the step-4 core).

Oracle data: validation/snlo_fixtures/qmix_phasematch_lbo.json (SNLO v80,
293 K).  For each of the four tabulated interactions this compares, against
QMIX's printed values:
  - the phase-matching angle           (0.1 deg printout resolution)
  - the phase indices of all waves     (3-4 printed digits)
  - the crystal angular tolerance      [mrad*cm]  (3 printed digits)
  - the temperature acceptance         [K*cm]
  - the e-wave walkoff                 [mrad]
Acceptances use the 2pi-full-width definition (tolerance.py docstring);
that this definition is SNLO's is itself established by these tests.
Assertions at 2% -- QMIX prints 3 digits and the underlying Sellmeier is
oracle-identical, so residuals are dominated by printout rounding and the
0.1-deg PM-angle quantization QMIX applies before evaluating tolerances.
"""

import math

import pytest

from diffthg.materials.lbo import n_e_xy, n_e_yz, n_o_xy, n_o_yz
from diffthg.tolerance import (
    angular_acceptance,
    dk_sfg_type1_xy,
    dk_sfg_type2_yz,
    dk_shg_type1_xy,
    dk_shg_type2_yz,
    solve_pm_angle,
    temperature_acceptance,
    walkoff_e_xy,
    walkoff_e_yz,
)

T = 293.0
DEG = math.pi / 180.0
L = 0.01                       # QMIX normalizes tolerances to 1 cm

# QMIX oracle rows (qmix_phasematch_lbo.json):
#   key: (dk_fn, bracket_lo, bracket_hi, pm_deg, ang_tol_mrad_cm,
#         temp_range_K_cm, walkoff_mrad_or_None)
CASES = {
    "shg_type1_xy": (dk_shg_type1_xy, 1 * DEG, 45 * DEG, 11.6, 4.69, 7.18,
                     ("xy", 532e-9, 7.06)),
    "sfg_type1_xy": (dk_sfg_type1_xy, 10 * DEG, 80 * DEG, 37.2, 1.20, 20.40,
                     ("xy", 1064e-9 / 3, 18.26)),
    "shg_type2_yz": (dk_shg_type2_yz, 5 * DEG, 45 * DEG, 20.5, 10.99, 7.22,
                     ("yz", 1064e-9, 6.08)),
    "sfg_type2_yz": (dk_sfg_type2_yz, 20 * DEG, 70 * DEG, 42.2, 3.54, 3.49,
                     ("yz", 532e-9, 9.30)),
}


@pytest.mark.parametrize("name", CASES)
def test_dk_sign_convention(name):
    """Pin the SIGN of each Delta_k function at angle = 0 (below every PM
    angle), where the oracle-pinned indices fix it unambiguously: all four
    interactions have Dk > 0 there (e.g. Type I SHG: n_e(532, phi=0) =
    ny(532) = 1.6065 > n_o(1064) = nz(1064) = 1.6053).  Roots, |derivative|
    acceptances, and sign-cancelling ratios used elsewhere would all survive
    a global sign flip (2026-08-09 audit)."""
    dk_fn = CASES[name][0]
    assert float(dk_fn(0.0, T=T)) > 0.0


@pytest.mark.parametrize("name", CASES)
def test_pm_angle(name):
    dk_fn, lo, hi, pm_deg, *_ = CASES[name]
    ang = solve_pm_angle(dk_fn, lo, hi, T=T) / DEG
    assert abs(ang - pm_deg) < 0.1, f"{name}: PM angle {ang:.3f} vs QMIX {pm_deg}"


def test_yz_phase_indices_match_qmix():
    """YZ-plane index functions vs the QMIX phase-index columns (3 decimals).
    Type II SHG at theta=20.5: [1.565, 1.592, 1.579]  (1064o, 1064e, 532o)
    Type II SFG at theta=42.2: [1.565, 1.613, 1.597]  (1064o, 532e, 354.7o)."""
    th1, th2 = 20.5 * DEG, 42.2 * DEG
    assert abs(float(n_o_yz(1064e-9, T=T)) - 1.565) < 5e-4
    assert abs(float(n_e_yz(1064e-9, th1, T=T)) - 1.592) < 5e-4
    assert abs(float(n_o_yz(532e-9, T=T)) - 1.579) < 5e-4
    assert abs(float(n_e_yz(532e-9, th2, T=T)) - 1.613) < 5e-4
    assert abs(float(n_o_yz(1064e-9 / 3, T=T)) - 1.597) < 5e-4


@pytest.mark.parametrize("name", CASES)
def test_angular_tolerance(name):
    dk_fn, lo, hi, _, ang_tol_ref, *_ = CASES[name]
    pm = solve_pm_angle(dk_fn, lo, hi, T=T)
    tol_mrad_cm = float(angular_acceptance(dk_fn, pm, T=T, L=L)) * 1e3
    rel = abs(tol_mrad_cm - ang_tol_ref) / ang_tol_ref
    assert rel < 0.02, f"{name}: {tol_mrad_cm:.3f} vs QMIX {ang_tol_ref} mrad*cm ({rel:.1%})"


@pytest.mark.parametrize("name", CASES)
def test_temperature_acceptance(name):
    dk_fn, lo, hi, _, _, temp_ref, _ = CASES[name]
    pm = solve_pm_angle(dk_fn, lo, hi, T=T)
    tol_K_cm = float(temperature_acceptance(dk_fn, pm, T=T, L=L))
    rel = abs(tol_K_cm - temp_ref) / temp_ref
    assert rel < 0.02, f"{name}: {tol_K_cm:.3f} vs QMIX {temp_ref} K*cm ({rel:.1%})"


@pytest.mark.parametrize("name", CASES)
def test_walkoff(name):
    dk_fn, lo, hi, _, _, _, (plane, lam_e, rho_ref) = CASES[name]
    pm = solve_pm_angle(dk_fn, lo, hi, T=T)
    rho_fn = walkoff_e_xy if plane == "xy" else walkoff_e_yz
    rho_mrad = float(rho_fn(lam_e, pm, T=T)) * 1e3
    rel = abs(rho_mrad - rho_ref) / rho_ref
    assert rel < 0.02, f"{name}: walkoff {rho_mrad:.3f} vs QMIX {rho_ref} mrad ({rel:.1%})"
