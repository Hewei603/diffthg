"""Phase-matching angles vs SNLO QMIX (oracle benchmark; the strong acceptance
test of the step-0 materials module).

QMIX readings (validation/snlo_fixtures/qmix_phasematch_lbo.json, 293 K):
  Type I SHG  1064(o)+1064(o)->532(e):   theta=90, phi=11.6 deg
  Type I SFG  1064(o)+532(o)->354.7(e):  theta=90, phi=37.2 deg
QMIX prints angles at 0.1 deg resolution; assertions use 0.1 deg tolerance.
"""

import math

from diffthg.materials.lbo import n_e_xy, n_o_xy

T_SNLO = 293.0
LAM1 = 1064e-9
LAM2 = 532e-9
LAM3 = 1064e-9 / 3.0   # 354.667 nm


def _bisect(f, lo, hi, tol=1e-12):
    flo = f(lo)
    assert flo * f(hi) < 0, "no sign change in bracket"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if flo * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
            flo = f(lo)
    return 0.5 * (lo + hi)


def test_shg_type1_pm_angle():
    """Solve n_e(532, phi) = n_o(1064) -> phi must be 11.6 +/- 0.1 deg."""
    target = float(n_o_xy(LAM1, T=T_SNLO))
    f = lambda phi: float(n_e_xy(LAM2, phi, T=T_SNLO)) - target
    phi_pm = math.degrees(_bisect(f, math.radians(1.0), math.radians(45.0)))
    assert abs(phi_pm - 11.6) < 0.1, f"SHG PM angle {phi_pm:.3f} deg vs QMIX 11.6"


def test_sfg_type1_pm_angle():
    """Solve n3(phi)/lam3 = n1/lam1 + n2/lam2 (collinear SFG wavevector
    matching) -> 37.2 +/- 0.1 deg."""
    n1 = float(n_o_xy(LAM1, T=T_SNLO))
    n2 = float(n_o_xy(LAM2, T=T_SNLO))
    target = n1 / LAM1 + n2 / LAM2   # sum of k/(2 pi)
    f = lambda phi: float(n_e_xy(LAM3, phi, T=T_SNLO)) / LAM3 - target
    phi_pm = math.degrees(_bisect(f, math.radians(10.0), math.radians(80.0)))
    assert abs(phi_pm - 37.2) < 0.1, f"SFG PM angle {phi_pm:.3f} deg vs QMIX 37.2"


def test_sfg_phase_indices_match_qmix():
    """QMIX's listed SFG phase indices [1.605, 1.622, 1.616] reproduced
    term by term (3 decimals)."""
    n1 = float(n_o_xy(LAM1, T=T_SNLO))
    n2 = float(n_o_xy(LAM2, T=T_SNLO))
    n3 = float(n_e_xy(LAM3, math.radians(37.2), T=T_SNLO))
    assert abs(n1 - 1.605) < 5e-4
    assert abs(n2 - 1.622) < 5e-4
    assert abs(n3 - 1.616) < 5e-4
