"""A 档求解器：平面波-长脉冲（CW 极限）三波耦合 ODE，RK4 + lax.scan。

连续方程（CLAUDE.md 约定，omega3 = omega1 + omega2, Delta_k = k3 - k1 - k2）:

    dA1/dz = i * kappa1 * A3 * conj(A2) * exp(+i Dk z)
    dA2/dz = i * kappa2 * A3 * conj(A1) * exp(+i Dk z)
    dA3/dz = i * kappa3 * A1 * A2      * exp(-i Dk z)

    kappa_j = omega_j * d_eff / (n_j * c)     [1/(V·m) × V = 1/m 量纲：kappa_j·A 为 1/m]

守恒律（本 ODE 的精确性质，validation/analytic_tests 用它验收积分器）:
  - Manley-Rowe: d(|A1|^2)/dz / kappa1 = d(|A2|^2)/dz / kappa2 = -d(|A3|^2)/dz / kappa3
  - 能量: d( n1|A1|^2 + n2|A2|^2 + n3|A3|^2 )/dz = 0  （因 omega3 = omega1 + omega2）

离散化（铁律三：先方程后实现）。固定步长 dz = L/nz，第 m 步 z_m = m*dz，
经典 RK4，右端函数显含 z（通过 exp(±i Dk z)）:

    y = (A1, A2, A3)
    k1 = f(z_m,          y_m)
    k2 = f(z_m + dz/2,   y_m + (dz/2) k1)
    k3 = f(z_m + dz/2,   y_m + (dz/2) k2)
    k4 = f(z_m + dz,     y_m + dz k3)
    y_{m+1} = y_m + (dz/6)(k1 + 2 k2 + 2 k3 + k4)

z 循环用 jax.lax.scan（jit 友好；反向传播存 carry 而非全部中间量）。

注意：SHG（omega1 = omega2 简并）的简并因子约定不在本模块解决——
本模块只实现上述非简并三波系统；简并情形的绝对归一化在第 2 步验证闸门
用解析绝对值 + SNLO 绝对数值锁死（见 CLAUDE.md"SHG 简并因子"）。
"""

import jax
import jax.numpy as jnp

from ..constants import C_LIGHT


def kappas(omegas, ns, d_eff):
    """kappa_j = omega_j d_eff / (n_j c)。omegas [rad/s], ns 无量纲, d_eff [m/V]。"""
    omegas = jnp.asarray(omegas)
    ns = jnp.asarray(ns)
    return omegas * d_eff / (ns * C_LIGHT)


def _rhs(z, y, kap, delta_k):
    """连续方程右端。y = (A1, A2, A3) complex。"""
    a1, a2, a3 = y
    ph = jnp.exp(1j * delta_k * z)
    d1 = 1j * kap[0] * a3 * jnp.conj(a2) * ph
    d2 = 1j * kap[1] * a3 * jnp.conj(a1) * ph
    d3 = 1j * kap[2] * a1 * a2 * jnp.conj(ph)
    return jnp.stack([d1, d2, d3])


def solve_three_wave(a0, L, delta_k, kap, nz=2000):
    """积分三波耦合 ODE 从 z=0 到 z=L。

    a0: (3,) complex 初始场幅 [V/m]； L [m]； delta_k [1/m]；
    kap: (3,) 来自 kappas()； nz: 固定步数。
    返回 (3,) complex 的 A(L)。全程可微（对 a0, L, delta_k, kap）。
    """
    a0 = jnp.asarray(a0, dtype=jnp.complex128)
    dz = L / nz

    def step(y, m):
        # RK4 更新（方程见模块 docstring）
        z = m * dz
        k1 = _rhs(z, y, kap, delta_k)
        k2 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k1, kap, delta_k)
        k3 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k2, kap, delta_k)
        k4 = _rhs(z + dz, y + dz * k3, kap, delta_k)
        y_next = y + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next, None

    y_final, _ = jax.lax.scan(step, a0, jnp.arange(nz))
    return y_final


def photon_flux_proxy(a, kap):
    """Manley-Rowe 用代理光子流：|A_j|^2 / kappa_j ∝ n_j |A_j|^2 / omega_j。"""
    return jnp.abs(a) ** 2 / kap


def energy_proxy(a, ns):
    """能量守恒用代理：sum_j n_j |A_j|^2 ∝ 总强度。"""
    ns = jnp.asarray(ns)
    return jnp.sum(ns * jnp.abs(a) ** 2)
