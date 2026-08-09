"""LBO (LiB3O5) material data: Sellmeier n(lambda, T), thermo-optic dn/dT.

Biaxial crystal, principal indices nx < ny < nz (refractiveindex.info's
alpha/beta/gamma).

Three Sellmeier sets are implemented; default is "snlo" (arbitrated against
SNLO QMIX readings, 2026-08-07):

  * "snlo" -- the classic Chen/Castech-family coefficients used internally
     by SNLO v80:
     Verification: matches SNLO v80 QMIX RefInd output (293 K,
     validation/snlo_fixtures/qmix_refind_raw.txt) at all 8 measured points
     (1064/532/355 nm x available axes) to < 6e-7, i.e. every printed SNLO
     digit -- this set is oracle-identical.
     Literature: these coefficients appear widely as the Castech/Chen data,
     e.g. in Dmitriev, Gurzadyan, Nikogosyan, Handbook of Nonlinear Optical
     Crystals (Springer), LBO chapter.  TODO(user): confirm the page number.
  A) "kato" -- Kato coefficients as reproduced on the vendor page (includes
     lambda^4 terms):
     Source: https://www.newlightphotonics.com/Nonlinear-Optical-Crystals/LBO-Crystals
     (original: K. Kato, IEEE J. Quantum Electron. 30, 2950 (1994);
      cross-check against the Dmitriev handbook -- TODO(user))
  B) "hanson_dick" -- the dispersion formula hosted on refractiveindex.info:
     Source: https://refractiveindex.info (database: main/LiB3O5/nk/Chen-{alpha,beta,gamma}.yml)
     Citation: F. Hanson, D. Dick, Opt. Lett. 16, 205-207 (1991), based on
     experimental data of C. Chen et al., J. Opt. Soc. Am. B 6, 616-621 (1989).
     Nominal validity 0.2894-1.064 um (1064 nm sits exactly on the edge).

Measured deviations (2026-08-07): "kato" differs from the SNLO readings by
~3e-4, "hanson_dick" by up to ~1.6e-3.  Distinct literature fits genuinely
disagree at the 1e-3 level -- which is why the oracle arbitration was required.

Thermo-optic coefficients dn/dT (unit 1/K, lambda in um inside the formulas):
  Source: https://www.newlightphotonics.com/Nonlinear-Optical-Crystals/LBO-Crystals
  (linear fits originally from K. Kato, IEEE JQE 30, 2950 (1994))
  dnx/dT = (-3.76*lam + 2.30) * 1e-6
  dny/dT = ( 6.01*lam - 19.40) * 1e-6
  dnz/dT = ( 1.50*lam - 9.70) * 1e-6
  Verification (2026-08-07): matches the dn/dT printed by SNLO v80 QMIX at
  all 8 measured points (1064: x,y,z; 532: x,y; 355: x,y,z) to every printed
  digit, including dnx/dT(532 nm) = +2.9968e-7 -- the positive value is real
  behavior, not a typo.
  Reference temperature: room temperature, T_REF = 293.15 K (20 C).

Nonlinear coefficients (informational; the solvers take d_eff as an input):
  Source: same vendor page.  d31 = 1.05 +/- 0.09 pm/V, d32 = -0.98 +/- 0.09 pm/V,
  d33 = 0.05 pm/V.  XY-plane Type I (ooe): d_eff = d32 * cos(phi).
  Assignments and signs of d31/d32 differ between references -- validation
  cases always use the SNLO QMIX d_eff readout (iron rule 2).
"""

import jax.numpy as jnp

# Reference temperature [K] of the Sellmeier coefficients (room temperature).
# SNLO QMIX output at 293 K matches the "snlo" set directly (no extra
# temperature correction observed).
T_REF = 293.15

# --- *) SNLO-identical set (Chen/Castech family), lambda in um ---------------
# n^2 = a + b/(lam^2 - c) - d*lam^2
_SNLO = {
    "x": (2.4542, 0.01125, 0.01135, 0.01388),
    "y": (2.5390, 0.01277, 0.01189, 0.01848),
    "z": (2.5865, 0.01310, 0.01223, 0.01861),
}

# --- A) Kato family (vendor page), lambda in um ------------------------------
# nx^2 = 2.454140 + 0.011249/(lam^2 - 0.011350) - 0.014591 lam^2 - 6.60e-5 lam^4
# ny^2 = 2.539070 + 0.012711/(lam^2 - 0.012523) - 0.018540 lam^2 + 2.00e-4 lam^4
# nz^2 = 2.586179 + 0.013099/(lam^2 - 0.011893) - 0.017968 lam^2 - 2.26e-4 lam^4
_KATO = {
    "x": (2.454140, 0.011249, 0.011350, -0.014591, -6.60e-5),
    "y": (2.539070, 0.012711, 0.012523, -0.018540, +2.00e-4),
    "z": (2.586179, 0.013099, 0.011893, -0.017968, -2.26e-4),
}

# --- B) Hanson & Dick 1991 (refractiveindex.info formula 4), lambda in um ----
# n^2 = c1 + c2/(lam^2 - c3) + c4 * lam^2
_HANSON_DICK = {
    "x": (2.45768, 0.0098877, 0.026095, -0.013847),
    "y": (2.52500, 0.017123, -0.0060517, -0.0087838),
    "z": (2.58488, 0.012737, 0.021414, -0.016293),
}

# --- Thermo-optic (linear model dn/dT, lambda in um, returns 1/K) ------------
_DNDT = {
    "x": (-3.76, 2.30),
    "y": (6.01, -19.40),
    "z": (1.50, -9.70),
}


def _n_sq_snlo(lam_um, axis):
    a, b, c, d = _SNLO[axis]
    l2 = lam_um * lam_um
    return a + b / (l2 - c) - d * l2


def _n_sq_kato(lam_um, axis):
    a, b, c, d, e = _KATO[axis]
    l2 = lam_um * lam_um
    return a + b / (l2 - c) + d * l2 + e * l2 * l2


def _n_sq_hanson_dick(lam_um, axis):
    c1, c2, c3, c4 = _HANSON_DICK[axis]
    l2 = lam_um * lam_um
    return c1 + c2 / (l2 - c3) + c4 * l2


def dn_dT(wavelength, axis):
    """Thermo-optic coefficient dn/dT [1/K].  wavelength in SI [m]."""
    lam_um = wavelength * 1e6
    p, q = _DNDT[axis]
    return (p * lam_um + q) * 1e-6


def n_lbo(wavelength, axis, T=T_REF, sellmeier="snlo"):
    """Principal refractive index of LBO.

    wavelength: SI [m] (conversion to um happens only inside -- I/O boundary).
    axis: "x" | "y" | "z".  T: [K].
    n(lambda, T) = n_sellmeier(lambda) + dn/dT(lambda) * (T - T_REF)
    (linear temperature correction).
    """
    lam_um = wavelength * 1e6
    if sellmeier == "snlo":
        n0 = jnp.sqrt(_n_sq_snlo(lam_um, axis))
    elif sellmeier == "kato":
        n0 = jnp.sqrt(_n_sq_kato(lam_um, axis))
    elif sellmeier == "hanson_dick":
        n0 = jnp.sqrt(_n_sq_hanson_dick(lam_um, axis))
    else:
        raise ValueError(f"unknown sellmeier set: {sellmeier}")
    return n0 + dn_dT(wavelength, axis) * (T - T_REF)


# --- XY-plane propagation (Type I phase matching in this project, theta=90) --
# k direction (cos phi, sin phi, 0).
# o wave polarized along z: n_o = nz.
# e wave polarized in-plane, perpendicular to k, direction (-sin phi, cos phi, 0);
# from the index ellipsoid:
#     1/n_e(phi)^2 = sin^2(phi)/nx^2 + cos^2(phi)/ny^2

def n_o_xy(wavelength, T=T_REF, sellmeier="snlo"):
    """o-wave index for XY-plane propagation (= nz).  wavelength SI [m], T [K]."""
    return n_lbo(wavelength, "z", T=T, sellmeier=sellmeier)


def n_e_xy(wavelength, phi, T=T_REF, sellmeier="snlo"):
    """e-wave index for XY-plane propagation.  phi [rad] from x toward y.
    Differentiable w.r.t. phi, T, wavelength."""
    nx = n_lbo(wavelength, "x", T=T, sellmeier=sellmeier)
    ny = n_lbo(wavelength, "y", T=T, sellmeier=sellmeier)
    s2 = jnp.sin(phi) ** 2
    c2 = jnp.cos(phi) ** 2
    return 1.0 / jnp.sqrt(s2 / nx**2 + c2 / ny**2)


# --- YZ-plane propagation (Type II interactions in this project) -------------
# k direction (0, sin theta, cos theta), theta measured from z toward y.
# o wave polarized along x: n_o = nx.
# e wave polarized in the YZ plane, perpendicular to k, direction
# (0, cos theta, -sin theta); from the index ellipsoid:
#     1/n_e(theta)^2 = cos^2(theta)/ny^2 + sin^2(theta)/nz^2

def n_o_yz(wavelength, T=T_REF, sellmeier="snlo"):
    """o-wave index for YZ-plane propagation (= nx).  wavelength SI [m], T [K]."""
    return n_lbo(wavelength, "x", T=T, sellmeier=sellmeier)


def n_e_yz(wavelength, theta, T=T_REF, sellmeier="snlo"):
    """e-wave index for YZ-plane propagation.  theta [rad] from z toward y.
    Differentiable w.r.t. theta, T, wavelength."""
    ny = n_lbo(wavelength, "y", T=T, sellmeier=sellmeier)
    nz = n_lbo(wavelength, "z", T=T, sellmeier=sellmeier)
    s2 = jnp.sin(theta) ** 2
    c2 = jnp.cos(theta) ** 2
    return 1.0 / jnp.sqrt(c2 / ny**2 + s2 / nz**2)
