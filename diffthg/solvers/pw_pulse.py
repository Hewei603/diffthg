"""Tier-B solver: plane-wave short-pulse three-wave mixing, Strang split-step Fourier.

Continuous model (conventions per docs/CONVENTIONS.md,
carrier E_j = A_j exp(i(k_j z - w_j t)) + c.c.):

    dA_j/dz = [linear dispersion] + [nonlinear coupling (same as tier-A pw_cw)]

Linear part, derived before implementing (iron rule 3) --
Expand k_j around the carrier: k_j(w_j + W) = k_j + beta1_j W + (beta2_j/2) W^2,
with beta1 = 1/v_g = n_g/c [s/m] and beta2 = GDD [s^2/m].
A physical frequency component has time dependence e^{-i W t} and accumulates phase

    exp( i (dbeta1_j W + (beta2_j/2) W^2) z )        (co-moving frame,
    dbeta1_j = beta1_j - beta1_ref; t is local time in the reference frame)

FFT index mapping (the single sign trap of this module, pinned here) --
Component k of jnp.fft.fft has time dependence e^{+i Wk t} with
Wk = 2*pi*fftfreq(Nt, dt), i.e. it represents physical frequency W = -Wk.
Substituting, the factor applied to fft component k must be

    H_j(Wk) = exp( i ( -dbeta1_j * Wk + (beta2_j/2) * Wk^2 ) * dz )

(The beta2 term is even in W and unaffected by the mapping; the dbeta1 term
must be negated.)  The mapping is arbitrated by analytic tests: pure-GVM
propagation must shift the pulse peak to t = +dbeta1*L (slower group velocity
-> arrives later -> positive t), compared pointwise in the complex field
against the exact translation; the complex GDD closed form pins the chirp sign.

Discretization (2nd-order Strang splitting, dz = L/nz, z_m = m*dz):

    y = (A1, A2, A3)(t)          # shape (3, Nt)
    y <- Lin(dz/2) y             # multiply fft spectrum by H_j(dz/2)
    y <- NL_RK4(z_m, dz) y       # per-time-sample three-wave RK4, z stages at
                                 # z_m, z_m+dz/2, z_m+dz (identical rhs to pw_cw,
                                 # including the exp(+-i Dk z) phases)
    y <- Lin(dz/2) y

The z loop is jax.lax.scan with the step wrapped in jax.checkpoint (reverse
pass rematerializes per-step internals instead of storing them; roadmap
pitfall 6).  Fully differentiable w.r.t. a0, L, delta_k, kap, dbeta1, beta2, tau.

Conservation (used by tests): Lin is unitary per field (|H| = 1, Parseval
preserves the time-integrated |A_j|^2), the NL step conserves Manley-Rowe per
time sample, so time-integrated photon-flux/energy proxies are conserved at
the same level as tier A.

Usage caveats (documented, not runtime-checked; both are the caller's
responsibility because runtime guards do not compose with jit):
- Periodic time boundary: the linear step is a circular convolution.  Choose
  the window so that GVM walkoff (max|dbeta1|*L) plus dispersive broadening
  stays well inside it; energy reaching the window edge wraps around silently.
- Fast Dk oscillation: the RK4 nonlinear step samples exp(+-i Dk z) at three
  points per dz, so keep |Dk|*dz well below 1 (empirically |Dk|*dz = 0.2 gives
  ~1e-4 relative accuracy at nz=100; the convergence test tracks this regime).
"""

import jax
import jax.numpy as jnp

from .pw_cw import _rhs


def solve_three_wave_pulse(a0, L, delta_k, kap, dbeta1, beta2, dt, nz=200):
    """Integrate pulsed three-wave mixing from z=0 to z=L (co-moving frame).

    a0: (3, Nt) complex input envelopes [V/m] on a time grid with spacing dt [s]
    L [m]; delta_k [1/m]; kap: (3,) from pw_cw.kappas
    dbeta1: (3,) beta1_j - beta1_ref [s/m]; beta2: (3,) [s^2/m]
    Returns (3, Nt) complex output envelopes.
    """
    a0 = jnp.asarray(a0, dtype=jnp.complex128)
    nt = a0.shape[-1]
    dz = L / nz

    wk = 2.0 * jnp.pi * jnp.fft.fftfreq(nt, dt)          # (Nt,)
    # Half-step phase H_j(Wk); dbeta1 negated, beta2 unchanged (see docstring).
    phase_half = (-jnp.asarray(dbeta1)[:, None] * wk[None, :]
                  + 0.5 * jnp.asarray(beta2)[:, None] * wk[None, :] ** 2) * (0.5 * dz)
    h_half = jnp.exp(1j * phase_half)                     # (3, Nt)

    def lin_half(y):
        return jnp.fft.ifft(jnp.fft.fft(y, axis=-1) * h_half, axis=-1)

    def step(y, m):
        z = m * dz
        y = lin_half(y)
        # Per-time-sample RK4; _rhs is elementwise, so (3, Nt) vectorizes as-is.
        k1 = _rhs(z, y, kap, delta_k)
        k2 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k1, kap, delta_k)
        k3 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k2, kap, delta_k)
        k4 = _rhs(z + dz, y + dz * k3, kap, delta_k)
        y = y + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y = lin_half(y)
        return y, None

    y_final, _ = jax.lax.scan(jax.checkpoint(step), a0, jnp.arange(nz))
    return y_final


# ---------------------------------------------------------------- helpers ----

def time_grid(nt, t_window):
    """Symmetric time grid: nt samples spanning t_window [s]; returns (t, dt)."""
    dt = t_window / nt
    t = (jnp.arange(nt) - nt // 2) * dt
    return t, dt


def gaussian_pulse(t, t_fwhm, peak_amp=1.0):
    """Gaussian envelope with intensity FWHM t_fwhm: |A|^2 ∝ exp(-4 ln2 t^2/t_fwhm^2)."""
    return peak_amp * jnp.exp(-2.0 * jnp.log(2.0) * (t / t_fwhm) ** 2) + 0j


def apply_delay(a_t, tau, dt):
    """Exact delay by tau [s] (spectral phase, differentiable in tau): A(t) -> A(t - tau).

    fft component k carries e^{+i Wk t}: A(t-tau) = sum Ã_k e^{i Wk (t-tau)}
    -> multiply the fft spectrum by exp(-i Wk tau).  Circular (see module caveats).
    """
    nt = a_t.shape[-1]
    wk = 2.0 * jnp.pi * jnp.fft.fftfreq(nt, dt)
    return jnp.fft.ifft(jnp.fft.fft(a_t, axis=-1) * jnp.exp(-1j * wk * tau), axis=-1)


def pulse_photon_proxy(a_t, kap, dt):
    """Time-integrated photon-flux proxy per field: ∫|A_j|^2 dt / kappa_j, shape (3,)."""
    return jnp.sum(jnp.abs(a_t) ** 2, axis=-1) * dt / jnp.asarray(kap)


def pulse_energy_proxy(a_t, ns, dt):
    """Time-integrated energy proxy: sum_j n_j ∫|A_j|^2 dt."""
    return jnp.sum(jnp.asarray(ns)[:, None] * jnp.abs(a_t) ** 2) * dt
