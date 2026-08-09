"""Autodiff phase-mismatch, acceptance, and walkoff for the LBO chain.

Delta_k(angle, T) for the four QMIX-tabulated interactions, built on the
oracle-arbitrated Sellmeier.  Everything is a plain differentiable function,
so acceptances are single jax.grad calls -- this is the core machinery of the
step-4 tolerance maps, validated early against the QMIX readouts
(validation/snlo_fixtures/qmix_phasematch_lbo.json).

Conventions:
- All Delta_k in [1/m]; angles in [rad]; T in [K]; pump wavelength lam1 in [m]
  (532/355 waves are lam1/2, lam1/3 exactly).
- Acceptance definition (SNLO help Sec. 2.2, confirmed numerically 2026-08-08
  against all eight QMIX tolerance numbers to ~1%): full width over which
  L * Delta_k sweeps from -pi to +pi, i.e.

      full_width = 2*pi / (L * |d Delta_k / dx|)      (x = angle or T)

  QMIX prints it normalized to L = 1 cm (mrad*cm / K*cm).  This is ~13%
  wider than the sinc^2 FWHM (help Sec. 2.2); convert with /1.13 if a FWHM
  is needed.
- Walkoff angle of an e wave: rho = |(1/n_e) dn_e/d(angle)| [rad]; o waves
  in a principal plane have zero walkoff.
"""

import jax
import jax.numpy as jnp

from .constants import TWO_PI
from .materials.lbo import T_REF, n_e_xy, n_e_yz, n_o_xy, n_o_yz


# ---------------------------------------------------- Delta_k(angle, T) ----

def dk_shg_type1_xy(phi, T=T_REF, lam1=1064e-9):
    """1064(o) + 1064(o) -> 532(e), XY plane.
    Delta_k = (4 pi / lam1) * (n_e(lam1/2, phi) - n_o(lam1))."""
    return (2.0 * TWO_PI / lam1) * (n_e_xy(lam1 / 2.0, phi, T=T) - n_o_xy(lam1, T=T))


def dk_sfg_type1_xy(phi, T=T_REF, lam1=1064e-9):
    """1064(o) + 532(o) -> 354.7(e), XY plane.
    Delta_k = (2 pi / lam1) * (3 n_e(lam1/3, phi) - n_o(lam1) - 2 n_o(lam1/2))."""
    return (TWO_PI / lam1) * (3.0 * n_e_xy(lam1 / 3.0, phi, T=T)
                              - n_o_xy(lam1, T=T) - 2.0 * n_o_xy(lam1 / 2.0, T=T))


def dk_shg_type2_yz(theta, T=T_REF, lam1=1064e-9):
    """1064(o) + 1064(e) -> 532(o), YZ plane.
    Delta_k = (2 pi / lam1) * (2 n_o(lam1/2) - n_o(lam1) - n_e(lam1, theta))."""
    return (TWO_PI / lam1) * (2.0 * n_o_yz(lam1 / 2.0, T=T)
                              - n_o_yz(lam1, T=T) - n_e_yz(lam1, theta, T=T))


def dk_sfg_type2_yz(theta, T=T_REF, lam1=1064e-9):
    """1064(o) + 532(e) -> 354.7(o), YZ plane.
    Delta_k = (2 pi / lam1) * (3 n_o(lam1/3) - n_o(lam1) - 2 n_e(lam1/2, theta))."""
    return (TWO_PI / lam1) * (3.0 * n_o_yz(lam1 / 3.0, T=T)
                              - n_o_yz(lam1, T=T) - 2.0 * n_e_yz(lam1 / 2.0, theta, T=T))


# ------------------------------------------------------- phase matching ----

def solve_pm_angle(dk_fn, lo, hi, T=T_REF, tol=1e-13, **kw):
    """Bisect dk_fn(angle, T) = 0 in [lo, hi] rad."""
    flo = float(dk_fn(lo, T=T, **kw))
    fhi = float(dk_fn(hi, T=T, **kw))
    assert flo * fhi < 0, "no sign change in bracket"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if flo * float(dk_fn(mid, T=T, **kw)) <= 0:
            hi = mid
        else:
            lo = mid
            flo = float(dk_fn(lo, T=T, **kw))
    return 0.5 * (lo + hi)


# ------------------------------------------ acceptances (single jax.grad) ----

def angular_acceptance(dk_fn, angle_pm, T=T_REF, L=0.01, **kw):
    """Full width [rad] of the crystal-rotation acceptance for a crystal of
    length L [m]: 2 pi / (L |dDk/dangle|).

    Unit conversion to the QMIX mrad*cm normalization: multiply by
    1e5 * L  (1e3 rad->mrad, times 100*L m->cm); at L = 1 cm this is
    simply *1e3 (the conversion the oracle tests use)."""
    g = jax.grad(lambda a: dk_fn(a, T=T, **kw))(angle_pm)
    return TWO_PI / (L * jnp.abs(g))


def temperature_acceptance(dk_fn, angle_pm, T=T_REF, L=0.01, **kw):
    """Full width [K] of the temperature acceptance: 2 pi / (L |dDk/dT|)."""
    g = jax.grad(lambda t: dk_fn(angle_pm, T=t, **kw))(T)
    return TWO_PI / (L * jnp.abs(g))


def solve_ncpm_temperature(dk_fn, lo=300.0, hi=500.0, tol=1e-9, **kw):
    """Bisect dk_fn(angle=0, T) = 0 for the noncritical phase-matching
    temperature [K].

    Caveat: the linear dn/dT model is pinned by SNLO only near room
    temperature; extrapolating ~140 K to the LBO NCPM point yields 163.7 C
    vs the vendor-quoted 148 C -- a known limit of the linear thermo-optic
    model, not of the machinery (digital-twin calibration target)."""
    flo = float(dk_fn(0.0, T=lo, **kw))
    fhi = float(dk_fn(0.0, T=hi, **kw))
    assert flo * fhi < 0, "no NCPM root in bracket"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if flo * float(dk_fn(0.0, T=mid, **kw)) <= 0:
            hi = mid
        else:
            lo = mid
            flo = float(dk_fn(0.0, T=lo, **kw))
    return 0.5 * (lo + hi)


def angular_acceptance_ncpm(dk_fn, T, L=0.01, **kw):
    """Full angular width [rad] at a noncritical point where dDk/dangle = 0:
    |Dk| = |d2Dk/dangle2|/2 * dangle^2 sweeping to 2pi/L gives

        full_width = 2 * sqrt(4 pi / (L |d2Dk/dangle2|))

    The second derivative is one nested jax.grad -- no finite differencing.

    Edge-convention caveats (2026-08-09 audit): (1) the module-header "/1.13
    for FWHM" conversion applies only to the LINEAR widths; for this quadratic
    width the sinc^2-FWHM relation differs (the 2pi edge sits at the sinc
    null, i.e. 0% efficiency, vs the 40.5% points of the linear edges).
    (2) Consequently the NCPM/CPM ratio depends on the edge convention:
    2pi-edge-consistent it is 19.2x, efficiency-edge-consistent ~13.5x --
    quote either only WITH its convention."""
    g2 = jax.grad(jax.grad(lambda a: dk_fn(a, T=T, **kw)))(0.0)
    return 2.0 * jnp.sqrt(4.0 * jnp.pi / (L * jnp.abs(g2)))


# ------------------------------------------------------------- walkoff ----

def walkoff_e_xy(wavelength, phi, T=T_REF):
    """e-wave walkoff [rad] in the XY plane: |(1/n_e) dn_e/dphi|."""
    n = n_e_xy(wavelength, phi, T=T)
    g = jax.grad(lambda a: n_e_xy(wavelength, a, T=T))(phi)
    return jnp.abs(g) / n


def walkoff_e_yz(wavelength, theta, T=T_REF):
    """e-wave walkoff [rad] in the YZ plane: |(1/n_e) dn_e/dtheta|."""
    n = n_e_yz(wavelength, theta, T=T)
    g = jax.grad(lambda a: n_e_yz(wavelength, a, T=T))(theta)
    return jnp.abs(g) / n
