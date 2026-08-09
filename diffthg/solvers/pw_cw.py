"""Tier-A solver: plane-wave long-pulse (CW limit) three-wave ODE, RK4 + lax.scan.

Continuous equations (conventions per CLAUDE.md, omega3 = omega1 + omega2,
Delta_k = k3 - k1 - k2):

    dA1/dz = i * kappa1 * A3 * conj(A2) * exp(+i Dk z)
    dA2/dz = i * kappa2 * A3 * conj(A1) * exp(+i Dk z)
    dA3/dz = i * kappa3 * A1 * A2      * exp(-i Dk z)

    kappa_j = 2 * omega_j * d_eff / (n_j * c)     [kappa_j * A has dimension 1/m]

The factor 2 in kappa is NOT optional.  With the community definition
d = chi2/2 (SNLO's d_eff, pm/V tables, Boyd) and our field convention
E = A exp(i(kz - wt)) + c.c., the SFG polarization is P(w3) = 4 eps0 d A1 A2
(cross term of E^2 contributes 2, chi2 = 2d contributes 2), and SVEA gives
dA3/dz = 2i (w3 d / n3 c) A1 A2 exp(-i Dk z) -- cf. Boyd, Nonlinear Optics,
Sec. 2.2.  Locked empirically 2026-08-08 against the SNLO PW-mix-LP absolute
scan (tests/test_snlo_benchmark.py): without the 2, our undepleted efficiency
is exactly 4x low and our eta(4 MW) equals SNLO's eta(1 MW) -- the signature
of Gamma being 2x small.  With it, all 9 points agree to <0.1% and
Gamma^2 = 8 pi^2 d^2 I_total / (eps0 c n^3 lam1^2) (the S_o formula verified
against SNLO to 0.017%) is reproduced algebraically exactly.

Conservation laws (exact properties of this ODE; the analytic tests use them
to accept the integrator):
  - Manley-Rowe: d(|A1|^2)/dz / kappa1 = d(|A2|^2)/dz / kappa2
                                       = -d(|A3|^2)/dz / kappa3
  - Energy: d( n1|A1|^2 + n2|A2|^2 + n3|A3|^2 )/dz = 0   (omega3 = omega1 + omega2)

Discretization (iron rule 3: equations before implementation).  Fixed step
dz = L/nz, z_m = m*dz, classic RK4 with the z-dependent rhs (exp(+-i Dk z)):

    y = (A1, A2, A3)
    k1 = f(z_m,          y_m)
    k2 = f(z_m + dz/2,   y_m + (dz/2) k1)
    k3 = f(z_m + dz/2,   y_m + (dz/2) k2)
    k4 = f(z_m + dz,     y_m + dz k3)
    y_{m+1} = y_m + (dz/6)(k1 + 2 k2 + 2 k3 + k4)

The z loop uses jax.lax.scan (jit-friendly; reverse-mode stores carries, not
all intermediates).

Note: the SHG degeneracy-factor convention (omega1 = omega2) is NOT resolved
in this module -- it implements the nondegenerate three-wave system only.
The absolute normalization for the degenerate case was locked against SNLO
PW-mix-LP absolute numbers (see validation/snlo_fixtures/pwmixlp_lbo_shg1064.json):
writing Type I SHG as red1 = red2 with I_total = I1 + I2 and
Gamma^2 = 8 pi^2 d^2 I_total / (eps0 c n^3 lam1^2) matches SNLO with no extra
factor of 1/2 (verified to 0.017% in the undepleted limit; saturated regime
pending the high-power fixture points).
"""

import jax
import jax.numpy as jnp

from ..constants import C_LIGHT


def kappas(omegas, ns, d_eff):
    """kappa_j = 2 omega_j d_eff / (n_j c).  omegas [rad/s], ns dimensionless,
    d_eff [m/V] in the d = chi2/2 convention (SNLO / pm/V tables).

    The factor 2 carries the chi2 = 2 d_eff conversion into the coupled
    equations; see the module docstring for the derivation and the SNLO
    absolute-scale lock (2026-08-08)."""
    omegas = jnp.asarray(omegas)
    ns = jnp.asarray(ns)
    return 2.0 * omegas * d_eff / (ns * C_LIGHT)


def _rhs(z, y, kap, delta_k):
    """Right-hand side of the continuous equations.  y = (A1, A2, A3) complex."""
    a1, a2, a3 = y
    ph = jnp.exp(1j * delta_k * z)
    d1 = 1j * kap[0] * a3 * jnp.conj(a2) * ph
    d2 = 1j * kap[1] * a3 * jnp.conj(a1) * ph
    d3 = 1j * kap[2] * a1 * a2 * jnp.conj(ph)
    return jnp.stack([d1, d2, d3])


def solve_three_wave(a0, L, delta_k, kap, nz=2000):
    """Integrate the three-wave ODE from z=0 to z=L.

    a0: (3,) complex input amplitudes [V/m]; L [m]; delta_k [1/m];
    kap: (3,) from kappas(); nz: fixed step count.
    Returns the (3,) complex A(L).  Differentiable w.r.t. a0, L, delta_k, kap.
    """
    a0 = jnp.asarray(a0, dtype=jnp.complex128)
    dz = L / nz

    def step(y, m):
        # RK4 update (equations in the module docstring)
        z = m * dz
        k1 = _rhs(z, y, kap, delta_k)
        k2 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k1, kap, delta_k)
        k3 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k2, kap, delta_k)
        k4 = _rhs(z + dz, y + dz * k3, kap, delta_k)
        y_next = y + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next, None

    y_final, _ = jax.lax.scan(step, a0, jnp.arange(nz))
    return y_final


def solve_three_wave_trajectory(a0, L, delta_k, kap, nz=2000):
    """Like solve_three_wave, but returns the full z evolution: shape
    (nz+1, 3), row m = A(m * L/nz).  Same RK4 discretization (docstring above);
    used for z-resolved benchmarks against SNLO .DAT output and for figures.
    """
    a0 = jnp.asarray(a0, dtype=jnp.complex128)
    dz = L / nz

    def step(y, m):
        z = m * dz
        k1 = _rhs(z, y, kap, delta_k)
        k2 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k1, kap, delta_k)
        k3 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k2, kap, delta_k)
        k4 = _rhs(z + dz, y + dz * k3, kap, delta_k)
        y_next = y + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next, y_next

    _, ys = jax.lax.scan(step, a0, jnp.arange(nz))
    return jnp.concatenate([a0[None, :], ys], axis=0)


def photon_flux_proxy(a, kap):
    """Manley-Rowe proxy photon flux: |A_j|^2 / kappa_j ∝ n_j |A_j|^2 / omega_j."""
    return jnp.abs(a) ** 2 / kap


def energy_proxy(a, ns):
    """Energy-conservation proxy: sum_j n_j |A_j|^2 ∝ total intensity."""
    ns = jnp.asarray(ns)
    return jnp.sum(ns * jnp.abs(a) ** 2)
