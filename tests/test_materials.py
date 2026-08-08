"""Material-data sanity tests.

Step-0 acceptance: n(1064 nm, room T) matches the handbook/oracle to four
decimal places.  The oracle values below come from the user's SNLO v80 QMIX
run (validation/snlo_fixtures/qmix_refind_raw.txt, 2026-08-07).
"""

import jax.numpy as jnp
import pytest

from diffthg.materials.lbo import dn_dT, n_lbo

WAVELENGTHS = {"1064nm": 1064e-9, "532nm": 532e-9, "355nm": 355e-9}

# SNLO v80 QMIX RefInd readings @293 K.  nz at 532 nm was not measured (all
# three 532 runs used the theta=0 geometry) -- optional re-run: QMIX RefInd
# 532 nm, theta=90, phi=0 (the hi value is nz).
HANDBOOK_N = {
    "1064nm": {"x": 1.564776, "y": 1.590434, "z": 1.605344},
    "532nm": {"x": 1.578506, "y": 1.606508},
    "355nm": {"x": 1.597045, "y": 1.627438, "z": 1.642947},
}

# dn/dT [1/K] as printed by SNLO v80 QMIX (same fixture file).
SNLO_DNDT = {
    ("1064nm", "x"): -1.7006e-6, ("1064nm", "y"): -1.3005e-5, ("1064nm", "z"): -8.1040e-6,
    ("532nm", "x"): +2.9968e-7, ("532nm", "y"): -1.6203e-5,
    ("355nm", "x"): +9.6520e-7, ("355nm", "y"): -1.7266e-5, ("355nm", "z"): -9.1675e-6,
}


@pytest.mark.parametrize("name,lam", WAVELENGTHS.items())
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_sellmeier_cross_consistency(name, lam, axis):
    """Coarse cross-check between two independent literature sets (transcription
    guard).

    Measured 2026-08-07: the Kato-family and Hanson-Dick fits genuinely differ
    by 1.1e-3 (nx@1064) to 1.8e-3 (nz@355) -- literature Sellmeier fits
    disagree at the 1e-3 level.  Hence the default set had to be arbitrated by
    SNLO QMIX readings (test_against_handbook).  This test only guards at
    2.5e-3: a digit-level transcription error typically shifts n by >1e-2.
    """
    n_a = float(n_lbo(lam, axis, sellmeier="kato"))
    n_b = float(n_lbo(lam, axis, sellmeier="hanson_dick"))
    assert abs(n_a - n_b) < 2.5e-3, f"{name} n{axis}: kato={n_a:.6f} vs hanson_dick={n_b:.6f}"


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_index_ordering(axis):
    """Biaxial convention nx < ny < nz holds at 1064 nm."""
    lam = 1064e-9
    nx, ny, nz = (float(n_lbo(lam, a)) for a in "xyz")
    assert nx < ny < nz


def test_dndt_magnitude():
    """Magnitude check: |dn/dT| < 3e-5 /K.

    Measured 2026-08-07: the vendor linear formula gives a small POSITIVE
    dnx/dT for lambda < 0.61 um (+3.0e-7 @532 nm).  "All three axes negative"
    was an unsourced prior and is not asserted; sign and magnitude are pinned
    against SNLO output in test_dndt_vs_snlo.
    """
    for axis in "xyz":
        for lam in WAVELENGTHS.values():
            v = float(dn_dT(lam, axis))
            assert abs(v) < 3e-5, f"dn{axis}/dT({lam*1e9:.0f}nm) = {v}"


def test_temperature_correction_applied():
    """Linear temperature correction is active:
    n(T_REF + 100) - n(T_REF) == 100 * dn/dT."""
    lam = 1064e-9
    for axis in "xyz":
        dn = float(n_lbo(lam, axis, T=393.15) - n_lbo(lam, axis, T=293.15))
        assert abs(dn - 100.0 * float(dn_dT(lam, axis))) < 1e-12


@pytest.mark.parametrize("name", WAVELENGTHS)
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_against_handbook(name, axis):
    """Default set ("snlo") vs QMIX readings: actual agreement <6e-7 (every
    printed SNLO digit).  Asserted at 5e-6 -- an order tighter than the
    four-decimal acceptance (5e-5) -- leaving margin for SNLO output rounding.
    """
    if axis not in HANDBOOK_N[name]:
        pytest.skip("geometry not measured in QMIX run (532 nm nz)")
    n = float(n_lbo(WAVELENGTHS[name], axis, T=293.0))
    assert abs(n - HANDBOOK_N[name][axis]) < 5e-6


@pytest.mark.parametrize("key", sorted(SNLO_DNDT))
def test_dndt_vs_snlo(key):
    """dn/dT formulas vs SNLO QMIX output: must match every printed digit."""
    name, axis = key
    v = float(dn_dT(WAVELENGTHS[name], axis))
    ref = SNLO_DNDT[key]
    assert abs(v - ref) <= 5e-10, f"dn{axis}/dT({name}): formula {v:.6e} vs SNLO {ref:.6e}"
