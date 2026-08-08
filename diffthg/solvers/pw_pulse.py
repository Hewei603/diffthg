"""B 档求解器：平面波-短脉冲三波混频，Strang 分步傅里叶。

连续模型（CLAUDE.md 约定，载波 E_j = A_j exp(i(k_j z - omega_j t)) + c.c.）：

    dA_j/dz = [线性色散] + [非线性耦合（与 A 档 pw_cw 相同）]

线性部分推导（铁律三：先方程后实现）——
k_j 在载波处展开：k_j(omega_j + W) = k_j + beta1_j W + (beta2_j/2) W^2，
其中 beta1 = 1/v_g = n_g/c [s/m]，beta2 = GDD [s^2/m]。
物理频率分量的时间依赖为 e^{-i W t}，随 z 获得相位

    exp( i (dbeta1_j W + (beta2_j/2) W^2) z )        （移动坐标系，
    dbeta1_j = beta1_j - beta1_ref，t 为随参考群速走的本地时间）

FFT 索引映射（本模块唯一的符号陷阱，写死在这里）——
jnp.fft.fft 的第 k 个分量时间依赖为 e^{+i Wk t}（Wk = 2*pi*fftfreq(Nt, dt)），
即对应物理频率 W = -Wk。代入上式，对 fft 谱第 k 个分量应乘：

    H_j(Wk) = exp( i ( -dbeta1_j * Wk + (beta2_j/2) * Wk^2 ) * dz )

（beta2 项为 W 的偶次幂，不受映射符号影响；dbeta1 项必须取负。）
该映射由解析测试仲裁：纯 GVM 传播必须把脉冲峰移到 t = +dbeta1*L
（群速更慢 -> 迟到 -> 正 t 方向），复数逐点对照精确平移解。

离散化（Strang 二阶分步，dz = L/nz，z_m = m*dz）：

    y = (A1, A2, A3)(t)          # 形状 (3, Nt)
    y <- Lin(dz/2) y             # 频域乘 H_j(dz/2)
    y <- NL_RK4(z_m, dz) y       # 逐时间点三波 RK4，z 各级取 z_m, z_m+dz/2, z_m+dz
                                 #（与 pw_cw 完全同一右端 _rhs，含 exp(+-i Dk z)）
    y <- Lin(dz/2) y

z 循环 jax.lax.scan，步函数包 jax.checkpoint（反向传播内存 O(1) 段存储，
路线图坑 6）。全程可微（对 a0, L, delta_k, kap, dbeta1, beta2, tau 等）。

守恒律（测试用）：Lin 为逐场酉算符（|H|=1，Parseval 保 ∫|A_j|^2 dt），
NL 逐时间点守 Manley-Rowe，故时间积分的光子流/能量代理守恒与 A 档同级。
"""

import jax
import jax.numpy as jnp

from .pw_cw import _rhs


def solve_three_wave_pulse(a0, L, delta_k, kap, dbeta1, beta2, dt, nz=200):
    """积分脉冲三波混频从 z=0 到 z=L（移动坐标系）。

    a0: (3, Nt) complex 输入包络 [V/m]（时间网格间距 dt [s]）
    L [m]; delta_k [1/m]; kap: (3,) 见 pw_cw.kappas
    dbeta1: (3,) beta1_j - beta1_ref [s/m]； beta2: (3,) [s^2/m]
    返回 (3, Nt) complex 输出包络。
    """
    a0 = jnp.asarray(a0, dtype=jnp.complex128)
    nt = a0.shape[-1]
    dz = L / nz

    wk = 2.0 * jnp.pi * jnp.fft.fftfreq(nt, dt)          # (Nt,)
    # H_j(Wk) 半步相位（推导见模块 docstring；dbeta1 取负，beta2 不变）
    phase_half = (-jnp.asarray(dbeta1)[:, None] * wk[None, :]
                  + 0.5 * jnp.asarray(beta2)[:, None] * wk[None, :] ** 2) * (0.5 * dz)
    h_half = jnp.exp(1j * phase_half)                     # (3, Nt)

    def lin_half(y):
        return jnp.fft.ifft(jnp.fft.fft(y, axis=-1) * h_half, axis=-1)

    def step(y, m):
        z = m * dz
        y = lin_half(y)
        # 逐时间点 RK4（_rhs 元素级运算，(3, Nt) 直接向量化）
        k1 = _rhs(z, y, kap, delta_k)
        k2 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k1, kap, delta_k)
        k3 = _rhs(z + 0.5 * dz, y + 0.5 * dz * k2, kap, delta_k)
        k4 = _rhs(z + dz, y + dz * k3, kap, delta_k)
        y = y + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y = lin_half(y)
        return y, None

    y_final, _ = jax.lax.scan(jax.checkpoint(step), a0, jnp.arange(nz))
    return y_final


# ------------------------------------------------------------- 工具函数 ----

def time_grid(nt, t_window):
    """对称时间网格：nt 点覆盖 t_window [s]，返回 (t, dt)。"""
    dt = t_window / nt
    t = (jnp.arange(nt) - nt // 2) * dt
    return t, dt


def gaussian_pulse(t, t_fwhm, peak_amp=1.0):
    """强度 FWHM 为 t_fwhm 的高斯包络：|A|^2 ∝ exp(-4 ln2 t^2/t_fwhm^2)。"""
    return peak_amp * jnp.exp(-2.0 * jnp.log(2.0) * (t / t_fwhm) ** 2) + 0j


def apply_delay(a_t, tau, dt):
    """精确延迟 tau [s]（频域相乘，对 tau 可微）：A(t) -> A(t - tau)。

    fft 第 k 分量 e^{+i Wk t}：A(t-tau) = sum Ã_k e^{i Wk (t-tau)}
    -> fft 谱乘 exp(-i Wk tau)。
    """
    nt = a_t.shape[-1]
    wk = 2.0 * jnp.pi * jnp.fft.fftfreq(nt, dt)
    return jnp.fft.ifft(jnp.fft.fft(a_t, axis=-1) * jnp.exp(-1j * wk * tau), axis=-1)


def pulse_photon_proxy(a_t, kap, dt):
    """时间积分光子流代理：∫|A_j|^2 dt / kappa_j，形状 (3,)。"""
    return jnp.sum(jnp.abs(a_t) ** 2, axis=-1) * dt / jnp.asarray(kap)


def pulse_energy_proxy(a_t, ns, dt):
    """时间积分能量代理：sum_j n_j ∫|A_j|^2 dt。"""
    return jnp.sum(jnp.asarray(ns)[:, None] * jnp.abs(a_t) ** 2) * dt
