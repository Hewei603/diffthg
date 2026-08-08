"""Tier-B solver analytic acceptance tests.

The linear operator is arbitrated by complex pointwise comparison against
exact solutions (GVM shift direction, GDD chirp sign).  All three fields carry
mutually distinct dispersion parameters (including negatives): a 2026-08-08
mutation audit showed that field-0-only tests let broadcast/permutation bugs in
the (3, Nt) dispersion arrays survive the whole suite while shifting the
depleted-regime efficiency by 3.8%.  Nonlinear coupling and conservation reuse
the tier-A-verified machinery; the ns-limit reduction to tier A is the
consistency test named in the roadmap.
"""

import math

import jax
import jax.numpy as jnp
import pytest

from diffthg.constants import C_LIGHT, TWO_PI
from diffthg.solvers.pw_cw import kappas, solve_three_wave
from diffthg.solvers.pw_pulse import (
    apply_delay,
    gaussian_pulse,
    pulse_energy_proxy,
    pulse_photon_proxy,
    solve_three_wave_pulse,
    time_grid,
)

LAM1 = 1064e-9
OMEGA1 = TWO_PI * C_LIGHT / LAM1
OMEGA2 = OMEGA1
OMEGA3 = OMEGA1 + OMEGA2
NS = jnp.array([1.605, 1.605, 1.605])   # QMIX Type I SHG phase indices
D_EFF = 0.831e-12                        # QMIX Type I SHG deff
KAP = kappas(jnp.array([OMEGA1, OMEGA2, OMEGA3]), NS, D_EFF)
KAP0 = jnp.zeros(3)                      # linear-only tests: nonlinearity off
L = 0.01                                 # 10 mm

# QMIX Type I SHG group indices 1.626/1.626/1.639, GDD 16.6/16.6/87.3 fs^2/mm
DBETA1 = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])       # [s/m]
BETA2 = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])               # fs^2/mm -> s^2/m


# ------------------------------------------- linear-operator sign arbitration ----

def test_gvm_pure_shift_complex_all_fields():
    """Pure GVM: each field is exactly translated by its own +dbeta1_j*L.

    All three fields populated with distinct Gaussians; dbeta1 components
    mutually distinct and sign-mixed, so any broadcast / first-element /
    permutation bug in the (3, Nt) phase array fails at least one field
    pointwise.  Reference: apply_delay with the physically derived shift
    (independent path through the same spectral mechanism); a per-field
    centroid sentinel guards against a sign flip common to both.
    """
    nt = 512
    t, dt = time_grid(nt, 20e-12)
    db1 = jnp.array([5.0e-11, -2.0e-11, 3.1e-11])        # s/m -> shifts 0.5/-0.2/0.31 ps
    a0 = jnp.stack([gaussian_pulse(t, 1.0e-12),
                    gaussian_pulse(t, 1.3e-12),
                    gaussian_pulse(t, 0.8e-12)])
    out = solve_three_wave_pulse(a0, L, 0.0, KAP0, db1, jnp.zeros(3), dt, nz=50)
    for j in range(3):
        expected = apply_delay(a0[j], float(db1[j]) * L, dt)
        err = float(jnp.max(jnp.abs(out[j] - expected)))
        assert err < 1e-12, f"field {j}: GVM shift mismatch, max abs err {err:.2e}"
        centroid = float(jnp.sum(t * jnp.abs(out[j]) ** 2)
                         / jnp.sum(jnp.abs(out[j]) ** 2))
        assert abs(centroid - float(db1[j]) * L) < 0.02e-12, (
            f"field {j}: centroid {centroid:.2e} vs {float(db1[j])*L:.2e}"
        )


def test_gdd_closed_form_complex_all_fields():
    """Pure GDD: each field matches the complex Gaussian closed form.

    Input A(0,t) = exp(-t^2/(2 T0^2)).  Under this convention (e^{-iWt}
    components gain e^{+i beta2 W^2 z/2}):
        A(z,t) = T0/sqrt(T0^2 - i beta2 z) * exp(-t^2 / (2 (T0^2 - i beta2 z)))
    Complex pointwise comparison pins broadening AND chirp sign per field.
    Field 0 sits in the genuinely strong-broadening regime (|beta2|*L = T0^2,
    stretch factor sqrt(2)); beta2 components are distinct and sign-mixed.
    """
    nt = 1024
    t, dt = time_grid(nt, 40e-12)
    t0 = jnp.array([0.5e-12, 0.7e-12, 0.4e-12])          # T0 per field [s]
    b2 = jnp.array([2.5e-23, -1.2e-23, 0.8e-23])         # s^2/m; b2*L/T0^2 = 1.0/-0.24/0.5
    a0 = jnp.stack([jnp.exp(-t**2 / (2 * t0[j] ** 2)) + 0j for j in range(3)])
    out = solve_three_wave_pulse(a0, L, 0.0, KAP0, jnp.zeros(3), b2, dt, nz=50)
    for j in range(3):
        denom = t0[j] ** 2 - 1j * b2[j] * L
        expected = t0[j] / jnp.sqrt(denom) * jnp.exp(-t**2 / (2 * denom))
        err = float(jnp.max(jnp.abs(out[j] - expected)))
        assert err < 1e-10, f"field {j}: GDD closed-form mismatch, max abs err {err:.2e}"


# ------------------------------------------------- reduction and conservation ----

def test_zero_dispersion_reduces_to_A_tier():
    """With dbeta1 = beta2 = 0 every time sample matches tier A pointwise
    (identical RK4 sequence, fft round-trips contribute only ~1e-16 noise)."""
    nt = 64
    t, dt = time_grid(nt, 20e-12)
    a1 = gaussian_pulse(t, 5e-12, 1e7)
    a2 = gaussian_pulse(t, 5e-12, 8e6)
    a0 = jnp.stack([a1, a2, jnp.zeros(nt) + 0j])
    nz = 400
    out = solve_three_wave_pulse(a0, L, 50.0, KAP, jnp.zeros(3), jnp.zeros(3), dt, nz=nz)
    for idx in (nt // 2, nt // 2 + 5, nt // 2 + 12, 8):
        ref = solve_three_wave(jnp.array([a1[idx], a2[idx], 0j]), L, 50.0, KAP, nz=nz)
        err = float(jnp.max(jnp.abs(out[:, idx] - ref)) / jnp.max(jnp.abs(ref)))
        assert err < 1e-11, f"slice {idx}: rel err {err:.2e}"


def test_manley_rowe_and_energy_with_dispersion():
    """GVM+GDD on, deep depletion: time-integrated photon-flux / energy proxies
    conserved (<1e-10 / <1e-12), with a sentinel that conversion happened."""
    nt = 512
    t, dt = time_grid(nt, 20e-12)
    # ps scale: GVM walkoff (0.43 ps) comparable to the pulse, dispersion active
    a0 = jnp.stack([gaussian_pulse(t, 1e-12, 1e7),
                    gaussian_pulse(t, 1e-12, 8e6),
                    jnp.zeros(nt) + 0j])
    out = solve_three_wave_pulse(a0, L, 50.0, KAP, DBETA1, BETA2, dt, nz=300)
    n0 = pulse_photon_proxy(a0, KAP, dt)
    nf = pulse_photon_proxy(out, KAP, dt)
    scale = float(jnp.max(n0))
    assert abs(float((nf[0] + nf[2]) - (n0[0] + n0[2]))) / scale < 1e-10
    assert abs(float((nf[1] + nf[2]) - (n0[1] + n0[2]))) / scale < 1e-10
    e0 = float(pulse_energy_proxy(a0, NS, dt))
    ef = float(pulse_energy_proxy(out, NS, dt))
    assert abs(ef - e0) / e0 < 1e-12
    assert float(jnp.max(jnp.abs(out[2]))) > 0.1 * 1e7   # conversion sentinel


def test_ns_limit_matches_A_tier():
    """ns pulse + real LBO dispersion: GVM walkoff (0.43 ps) << pulse (2 ns),
    so the peak time sample must reproduce the tier-A CW result -- the
    consistency test named in the roadmap."""
    nt = 256
    t, dt = time_grid(nt, 20e-9)
    a1 = gaussian_pulse(t, 2e-9, 1e7)
    a2 = gaussian_pulse(t, 2e-9, 8e6)
    a0 = jnp.stack([a1, a2, jnp.zeros(nt) + 0j])
    out = solve_three_wave_pulse(a0, L, 50.0, KAP, DBETA1, BETA2, dt, nz=300)
    pk = nt // 2
    ref = solve_three_wave(jnp.array([a1[pk], a2[pk], 0j]), L, 50.0, KAP, nz=300)
    eta_b = float(jnp.abs(out[2, pk]) ** 2 / jnp.abs(a1[pk]) ** 2)
    eta_a = float(jnp.abs(ref[2]) ** 2 / jnp.abs(a1[pk]) ** 2)
    assert abs(eta_b - eta_a) / eta_a < 1e-4, f"B {eta_b:.6e} vs A {eta_a:.6e}"


# --------------------------------------------------- convergence and gradients ----

def _eta_int(delta_k, length, nz=150, nt=256):
    t, dt = time_grid(nt, 20e-12)
    a0 = jnp.stack([gaussian_pulse(t, 1e-12, 1e7),
                    gaussian_pulse(t, 1e-12, 8e6),
                    jnp.zeros(nt) + 0j])
    out = solve_three_wave_pulse(a0, length, delta_k, KAP, DBETA1, BETA2, dt, nz=nz)
    return jnp.sum(jnp.abs(out[2]) ** 2) * dt


def test_convergence_dz_and_nt():
    """Halving dz and doubling Nt each change the integrated efficiency <0.1%."""
    base = float(_eta_int(150.0, L, nz=150, nt=256))
    finer_z = float(_eta_int(150.0, L, nz=300, nt=256))
    finer_t = float(_eta_int(150.0, L, nz=150, nt=512))
    assert abs(finer_z - base) / base < 1e-3
    assert abs(finer_t - base) / base < 1e-3


def test_convergence_order_is_second():
    """Richardson ratio (eta_50 - eta_100)/(eta_100 - eta_200) ~ 2^p.

    Measured 2026-08-08 at Dk = 2000/m (Dk*dz up to 0.4, splitting error
    dominant): ratios 4.12 / 4.03 -> clean 2nd order.  A first-order Lie
    splitting regression gives ~2 and is killed by the lower bound; the
    band is wide enough to absorb parameter drift but excludes p=1 and p=4.
    """
    dk = 2000.0
    e50 = float(_eta_int(dk, L, nz=50))
    e100 = float(_eta_int(dk, L, nz=100))
    e200 = float(_eta_int(dk, L, nz=200))
    ratio = (e50 - e100) / (e100 - e200)
    assert 3.0 < ratio < 5.5, f"Richardson ratio {ratio:.3f}, expected ~4 (2nd order)"


@pytest.mark.parametrize(
    "wrt,x0,h",
    [("delta_k", 150.0, 1e-2), ("L", L, 1e-7)],
)
def test_gradient_vs_central_difference(wrt, x0, h):
    """Autodiff vs central difference <1e-6 (dispersion on, deep depletion,
    full checkpoint+scan path)."""
    if wrt == "delta_k":
        f = lambda x: _eta_int(x, L)
    else:
        f = lambda x: _eta_int(150.0, x)
    g_ad = float(jax.grad(f)(x0))
    g_fd = (float(f(x0 + h)) - float(f(x0 - h))) / (2.0 * h)
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-300)
    assert rel < 1e-6, f"grad wrt {wrt}: AD {g_ad:.12e} vs FD {g_fd:.12e}, rel {rel:.2e}"


def test_delay_gradient():
    """Gradient w.r.t. inter-stage delay tau (key cascade design variable):
    AD vs central difference <1e-6."""
    nt = 256
    t, dt = time_grid(nt, 20e-12)
    a1 = gaussian_pulse(t, 1e-12, 1e7)
    a2 = gaussian_pulse(t, 1e-12, 8e6)

    def f(tau):
        a0 = jnp.stack([a1, apply_delay(a2, tau, dt), jnp.zeros(nt) + 0j])
        out = solve_three_wave_pulse(a0, L, 0.0, KAP, DBETA1, BETA2, dt, nz=100)
        return jnp.sum(jnp.abs(out[2]) ** 2) * dt

    tau0, h = 0.2e-12, 1e-16
    g_ad = float(jax.grad(f)(tau0))
    g_fd = (float(f(tau0 + h)) - float(f(tau0 - h))) / (2.0 * h)
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-300)
    assert rel < 1e-6, f"grad wrt tau: AD {g_ad:.12e} vs FD {g_fd:.12e}, rel {rel:.2e}"
