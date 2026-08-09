"""Gate-2 layer 3: literature benchmark vs arXiv:2508.02395.

Yb:YAG 1030 nm chain (SHG Type I XY -> 515, THG Type II YZ -> 343.3), both
crystals L = 20 mm at 35 C, acceptances measured in deep depletion with
large beams.  Our numbers are plane-wave small-signal sinc^2 FWHM from the
oracle-validated tolerance machinery -- systematically wider than the
depleted/spatially-averaged measurement, so the layer-3 bar applies:
order of magnitude + trends, with the deviation direction explained
(validation/literature/arxiv_2508_02395.json).

The sharp assertions are the SHG/THG acceptance RATIOS, where the common
depletion/beam systematics cancel: they match experiment to <5%.
"""

import functools
import math

import pytest

from diffthg.tolerance import (
    angular_acceptance,
    dk_sfg_type2_yz,
    dk_shg_type1_xy,
    solve_pm_angle,
    temperature_acceptance,
)

DEG = math.pi / 180
T35 = 308.15                 # 35 C
L20 = 0.020                  # both crystals 20 mm
LAM = 1030e-9
# 2pi full width -> sinc^2 FWHM: 2*pi / (4*x_h) with sinc^2(x_h) = 1/2
# at x_h = 1.391557...  (2026-08-09 audit: was quoted 1.12873; 4th-decimal fix)
SINC2 = 1.1288046

# Paper values (validation/literature/arxiv_2508_02395.json)
EXP = {
    "shg_ang_mrad": 1.33, "shg_temp_K": 2.61,
    "thg_ang_mrad": 1.19, "thg_temp_K": 1.35,
}


@functools.lru_cache(maxsize=1)
def _ours():
    """Cached and called from inside tests (not module scope) so pytest
    collection stays cheap and a failure here surfaces as a test error
    rather than a collection error (2026-08-09 audit)."""
    pm_shg = solve_pm_angle(dk_shg_type1_xy, 1 * DEG, 45 * DEG, T=T35, lam1=LAM)
    pm_thg = solve_pm_angle(dk_sfg_type2_yz, 20 * DEG, 70 * DEG, T=T35, lam1=LAM)
    return {
        "pm_shg_deg": pm_shg / DEG,
        "pm_thg_deg": pm_thg / DEG,
        "shg_ang_mrad": float(angular_acceptance(
            dk_shg_type1_xy, pm_shg, T=T35, L=L20, lam1=LAM)) / SINC2 * 1e3,
        "shg_temp_K": float(temperature_acceptance(
            dk_shg_type1_xy, pm_shg, T=T35, L=L20, lam1=LAM)) / SINC2,
        "thg_ang_mrad": float(angular_acceptance(
            dk_sfg_type2_yz, pm_thg, T=T35, L=L20, lam1=LAM)) / SINC2 * 1e3,
        "thg_temp_K": float(temperature_acceptance(
            dk_sfg_type2_yz, pm_thg, T=T35, L=L20, lam1=LAM)) / SINC2,
    }


def test_shg_pm_angle_is_small_retune_from_cut():
    """The 1064-cut SHG crystal (phi = 11.6) must phase-match the 1030 chain
    with a small internal retune -- the paper's premise for reusing it."""
    assert 12.0 < _ours()["pm_shg_deg"] < 15.0


@pytest.mark.parametrize("key", sorted(EXP))
def test_acceptance_order_and_direction(key):
    """Each acceptance within 40% of experiment AND wider than it (the
    plane-wave small-signal value must bound the depleted/averaged
    measurement from above -- direction check, not just magnitude)."""
    ours, exp = _ours()[key], EXP[key]
    assert ours > exp, f"{key}: ours {ours:.3f} narrower than measured {exp} " \
                       "-- direction of deviation inverted, investigate"
    assert (ours - exp) / exp < 0.40, f"{key}: ours {ours:.3f} vs exp {exp} (>40%)"


def test_acceptance_ratios_match_experiment():
    """SHG/THG ratios (common systematics cancel): sharp <5% assertions.
    Measured 2026-08-09: angular exp 1.118 vs ours 1.169; temperature
    exp 1.933 vs ours 1.967."""
    r_ang_exp = EXP["shg_ang_mrad"] / EXP["thg_ang_mrad"]
    r_ang_ours = _ours()["shg_ang_mrad"] / _ours()["thg_ang_mrad"]
    assert abs(r_ang_ours - r_ang_exp) / r_ang_exp < 0.05

    r_tmp_exp = EXP["shg_temp_K"] / EXP["thg_temp_K"]
    r_tmp_ours = _ours()["shg_temp_K"] / _ours()["thg_temp_K"]
    assert abs(r_tmp_ours - r_tmp_exp) / r_tmp_exp < 0.05
