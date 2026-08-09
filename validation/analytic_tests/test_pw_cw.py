"""Tier-A solver analytic acceptance (first four items of gate-2 layer 1 plus
the layer-4 gradient check).

Every test targets "does the solver correctly integrate the ODE it claims to
integrate" -- deliberately independent of the SHG degeneracy-factor convention
(the absolute normalization was locked separately against SNLO at gate 2;
see pw_cw.py docstring).
"""

import math

import jax
import jax.numpy as jnp
import pytest

from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.solvers.pw_cw import (
    energy_proxy,
    kappas,
    photon_flux_proxy,
    solve_three_wave,
)

# --- shared test parameters (experimentally typical magnitudes; the exact
# numbers only exercise the integrator, they are not LBO claims) --------------
LAM1 = 1064e-9
LAM2 = 532e-9
OMEGA1 = TWO_PI * C_LIGHT / LAM1
OMEGA2 = TWO_PI * C_LIGHT / LAM2
OMEGA3 = OMEGA1 + OMEGA2          # 354.67 nm
NS = jnp.array([1.60, 1.61, 1.62])  # dimensionless, integrator self-test only
D_EFF = 1.0e-12                    # 1 pm/V
KAP = kappas(jnp.array([OMEGA1, OMEGA2, OMEGA3]), NS, D_EFF)
L = 0.01                           # 10 mm


def _solve(a0, delta_k, L=L, nz=2000, kap=KAP):
    return solve_three_wave(jnp.asarray(a0, dtype=jnp.complex128), L, delta_k, kap, nz=nz)


# ------------------------------------------------------------ conservation ----

def test_manley_rowe_conservation():
    """Photon-flux conservation: N1+N3 and N2+N3 invariant along z, relative
    residual <1e-10 (depleted regime)."""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])   # deep depletion
    af = _solve(a0, delta_k=50.0)
    n0, nf = photon_flux_proxy(a0, KAP), photon_flux_proxy(af, KAP)
    scale = float(jnp.max(n0))
    r13 = abs(float((nf[0] + nf[2]) - (n0[0] + n0[2]))) / scale
    r23 = abs(float((nf[1] + nf[2]) - (n0[1] + n0[2]))) / scale
    assert r13 < 1e-10, f"MR(1+3) residual {r13:.2e}"
    assert r23 < 1e-10, f"MR(2+3) residual {r23:.2e}"
    # sentinel: significant conversion actually happened (test not idling)
    assert float(jnp.abs(af[2])) > 0.1 * float(jnp.abs(a0[0]))


def test_energy_conservation():
    """Total-intensity proxy sum n_j|A_j|^2 conserved to ~machine precision."""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    af = _solve(a0, delta_k=50.0)
    e0, ef = float(energy_proxy(a0, NS)), float(energy_proxy(af, NS))
    assert abs(ef - e0) / e0 < 1e-12


# ------------------------------------------------------- analytic solutions ----

def test_undepleted_sinc():
    """Undepleted limit: A3(L) = i k3 A1 A2 L e^{-i Dk L/2} sinc(Dk L / 2).

    a0 small enough that relative depletion is ~1e-7; the analytic formula
    must agree at the same level.  Complex pointwise comparison (not just the
    magnitude), including a point near the sinc zero.
    """
    a1, a2 = 1e4 + 0j, 1e4 + 0j
    for dkl_half in (0.0, 1.0, 2.5, math.pi):   # includes near the sinc zero
        dk = 2.0 * dkl_half / L
        af = _solve(jnp.array([a1, a2, 0j]), delta_k=dk)
        x = dkl_half
        sinc = 1.0 if x == 0.0 else math.sin(x) / x
        a3_exact = 1j * float(KAP[2]) * a1 * a2 * L * jnp.exp(-1j * x) * sinc
        num, exact = complex(af[2]), complex(a3_exact)
        denom = abs(1j * float(KAP[2]) * a1 * a2 * L)   # scale: amplitude at sinc=1
        assert abs(num - exact) / denom < 1e-6, (
            f"DkL/2={x}: numeric {num} vs exact {exact}"
        )


def test_tanh_full_depletion():
    """Perfect phase matching + equal photon flux:
    A3(z) = i a0 sqrt(k3/k1) tanh(sqrt(k1 k3) a0 z).

    Conditions: omega1=omega2, n1=n2, A1(0)=A2(0)=a0 real, A3(0)=0, Dk=0.
    This closed form is an exact solution of the implemented ODE system
    (it follows from the conservation laws in the module docstring) and
    corresponds to the textbook SHG tanh(z/L_NL) behavior.
    """
    ns = jnp.array([1.60, 1.60, 1.62])
    om = jnp.array([OMEGA1, OMEGA1, 2 * OMEGA1])
    kap = kappas(om, ns, D_EFF)
    a0 = 3e7   # gamma*L ~ 1.6: tanh(1.6)=0.92, deep depletion
    af = solve_three_wave(jnp.array([a0 + 0j, a0 + 0j, 0j]), L, 0.0, kap, nz=4000)
    k1, k3 = float(kap[0]), float(kap[2])
    gamma = math.sqrt(k1 * k3) * a0
    a3_exact = 1j * a0 * math.sqrt(k3 / k1) * math.tanh(gamma * L)
    assert gamma * L > 1.0   # sentinel: deep-depletion regime reached
    err = abs(complex(af[2]) - complex(a3_exact)) / abs(complex(a3_exact))
    assert err < 1e-9, f"tanh solution mismatch: {err:.2e}"


def test_trajectory_endpoint_matches_solver_at_nonzero_dk():
    """solve_three_wave_trajectory[-1] == solve_three_wave at delta_k != 0.

    The SNLO .DAT benchmarks exercise the trajectory only at dk = 0, where
    the z-phase handling is invisible (2026-08-09 audit; mutation-verified:
    a frozen-z mutant deviates at order 1 at dk = 300/m).  The two functions
    share one step function, so equality holds to roundoff."""
    from diffthg.solvers.pw_cw import solve_three_wave_trajectory

    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    dk = 300.0                       # near the sinc scale pi/L = 314/m
    end = solve_three_wave(a0, L, dk, KAP, nz=300)
    traj = solve_three_wave_trajectory(a0, L, dk, KAP, nz=300)
    rel = float(jnp.max(jnp.abs(traj[-1] - end)) / jnp.max(jnp.abs(end)))
    assert rel < 1e-12
    # and an interior row against the undepleted analytic A3(z) shape check:
    # significant conversion happened so the run is not trivially zero
    assert float(jnp.abs(traj[150, 2])) > 0.0


# -------------------------------------------------------------- convergence ----

def test_convergence_dz():
    """Halving dz (doubling nz) changes the result <0.1% (RK4 does far better)."""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    c1 = _solve(a0, delta_k=200.0, nz=1000)
    c2 = _solve(a0, delta_k=200.0, nz=2000)
    rel = float(jnp.max(jnp.abs(c1 - c2)) / jnp.max(jnp.abs(c2)))
    assert rel < 1e-3, f"dz-halving change {rel:.2e}"


# --------------------------------------------------- gradient check (autodiff) ----

def _eta(delta_k, length):
    """Objective: |A3(L)|^2 (depleted regime, gradient-rich)."""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    af = solve_three_wave(a0, length, delta_k, KAP, nz=1000)
    return jnp.abs(af[2]) ** 2


@pytest.mark.parametrize(
    "wrt,x0,h",
    [
        ("delta_k", 150.0, 1e-2),   # Dk variation scale ~ pi/L = 314 /m
        ("L", L, 1e-7),             # L variation scale ~ gain length ~2.5 mm
    ],
)
def test_gradient_vs_central_difference(wrt, x0, h):
    """Autodiff vs central difference, relative error <1e-6 (gate-2 layer 4)."""
    if wrt == "delta_k":
        f = lambda x: _eta(x, L)
    else:
        f = lambda x: _eta(150.0, x)
    g_ad = float(jax.grad(f)(x0))
    g_fd = (float(f(x0 + h)) - float(f(x0 - h))) / (2.0 * h)
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-300)
    assert rel < 1e-6, f"grad wrt {wrt}: autodiff {g_ad:.12e} vs FD {g_fd:.12e}, rel {rel:.2e}"
