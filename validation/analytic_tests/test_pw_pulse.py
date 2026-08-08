"""B 档求解器解析验收。

线性算符用复数逐点对照精确解仲裁符号约定（GVM 平移方向、GDD 啁啾方向）；
非线性与守恒复用 A 档已验证的机制；ns 极限退化为 A 档是路线图指定的一致性测试。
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
NS = jnp.array([1.605, 1.605, 1.605])   # QMIX Type I SHG 相速折射率
D_EFF = 0.831e-12                        # QMIX Type I SHG deff
KAP = kappas(jnp.array([OMEGA1, OMEGA2, OMEGA3]), NS, D_EFF)
KAP0 = jnp.zeros(3)                      # 线性测试用：关闭非线性
L = 0.01                                 # 10 mm

# QMIX Type I SHG 群速折射率 1.626/1.626/1.639，GDD 16.6/16.6/87.3 fs^2/mm
DBETA1 = jnp.array([0.0, 0.0, (1.639 - 1.626) / C_LIGHT])       # [s/m]
BETA2 = jnp.array([16.6e-27, 16.6e-27, 87.3e-27])               # fs^2/mm -> s^2/m


# ------------------------------------------------------- 线性算符符号仲裁 ----

def test_gvm_pure_shift_complex():
    """纯 GVM：输出 = 输入精确平移 +dbeta1*L（群速慢 -> 迟到 -> 正 t）。

    复数逐点对照 apply_delay 生成的精确平移参考（同一频域机制的独立路径：
    平移量由物理推导给定，非由求解器自身回读）。
    """
    nt = 512
    t, dt = time_grid(nt, 20e-12)
    d1 = 5.0e-11                        # s/m -> 平移 0.5 ps @ 10 mm
    a0 = jnp.stack([gaussian_pulse(t, 1e-12), jnp.zeros(nt) + 0j, jnp.zeros(nt) + 0j])
    out = solve_three_wave_pulse(a0, L, 0.0, KAP0,
                                 jnp.array([d1, 0.0, 0.0]), jnp.zeros(3), dt, nz=50)
    expected = apply_delay(a0[0], d1 * L, dt)
    err = float(jnp.max(jnp.abs(out[0] - expected)))
    assert err < 1e-12, f"GVM shift mismatch: max abs err {err:.2e}"
    # 峰值方向哨兵：质心必须落在 +t 侧（防 apply_delay 与求解器同时翻符号）
    centroid = float(jnp.sum(t * jnp.abs(out[0]) ** 2) / jnp.sum(jnp.abs(out[0]) ** 2))
    assert abs(centroid - d1 * L) < 0.02e-12, f"centroid {centroid:.2e} vs {d1*L:.2e}"


def test_gdd_closed_form_complex():
    """纯 GDD：对照高斯闭式解（含相位——同时钉死展宽量与啁啾方向）。

    输入 A(0,t) = exp(-t^2/(2 T0^2))。本约定（e^{-iWt} 分量获相位 e^{+i beta2 W^2 z/2}）下
        A(z,t) = T0/sqrt(T0^2 - i beta2 z) * exp(-t^2 / (2 (T0^2 - i beta2 z)))
    复数逐点比较；若实现把 beta2 项符号写反，相位项（啁啾）立刻不匹配。
    """
    nt = 1024
    t, dt = time_grid(nt, 40e-12)
    t0 = 0.5e-12                          # T0 [s]
    b2 = 2.0e-25                          # s^2/m：beta2*L = 2e-27 = (1.41 T0)^2 强展宽
    a0 = jnp.stack([jnp.exp(-t**2 / (2 * t0**2)) + 0j,
                    jnp.zeros(nt) + 0j, jnp.zeros(nt) + 0j])
    out = solve_three_wave_pulse(a0, L, 0.0, KAP0,
                                 jnp.zeros(3), jnp.array([b2, 0.0, 0.0]), dt, nz=50)
    denom = t0**2 - 1j * b2 * L
    expected = t0 / jnp.sqrt(denom) * jnp.exp(-t**2 / (2 * denom))
    err = float(jnp.max(jnp.abs(out[0] - expected)))
    assert err < 1e-10, f"GDD closed-form mismatch: max abs err {err:.2e}"


# --------------------------------------------------------- 退化与守恒 ----

def test_zero_dispersion_reduces_to_A_tier():
    """dbeta1 = beta2 = 0 时逐时间片与 A 档逐点一致（同一 RK4 序列）。"""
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
    """GVM+GDD 全开、深耗尽：时间积分光子流/能量代理守恒（<1e-10 / <1e-12）。"""
    nt = 512
    t, dt = time_grid(nt, 20e-12)
    # ps 量级：GVM 走离 0.43 ps 与脉宽同量级，色散真实起作用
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
    assert float(jnp.max(jnp.abs(out[2]))) > 0.1 * 1e7   # 确认显著转换


def test_ns_limit_matches_A_tier():
    """ns 脉冲 + 真实 LBO 色散：GVM 走离(0.43 ps) << 脉宽(2 ns)，
    峰值时间片效率与 A 档 CW 解一致 —— 路线图指定的一致性测试。"""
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


# ------------------------------------------------------- 收敛性与梯度 ----

def _eta_int(delta_k, length, nz=150, nt=256):
    t, dt = time_grid(nt, 20e-12)
    a0 = jnp.stack([gaussian_pulse(t, 1e-12, 1e7),
                    gaussian_pulse(t, 1e-12, 8e6),
                    jnp.zeros(nt) + 0j])
    out = solve_three_wave_pulse(a0, length, delta_k, KAP, DBETA1, BETA2, dt, nz=nz)
    return jnp.sum(jnp.abs(out[2]) ** 2) * dt


def test_convergence_dz_and_nt():
    """dz 减半与 Nt 加倍，时间积分效率变化均 < 0.1%。"""
    base = float(_eta_int(150.0, L, nz=150, nt=256))
    finer_z = float(_eta_int(150.0, L, nz=300, nt=256))
    finer_t = float(_eta_int(150.0, L, nz=150, nt=512))
    assert abs(finer_z - base) / base < 1e-3
    assert abs(finer_t - base) / base < 1e-3


@pytest.mark.parametrize(
    "wrt,x0,h",
    [("delta_k", 150.0, 1e-2), ("L", L, 1e-7)],
)
def test_gradient_vs_central_difference(wrt, x0, h):
    """autodiff 梯度 vs 中心差分 < 1e-6（含色散、深耗尽、checkpoint+scan 全路径）。"""
    if wrt == "delta_k":
        f = lambda x: _eta_int(x, L)
    else:
        f = lambda x: _eta_int(150.0, x)
    g_ad = float(jax.grad(f)(x0))
    g_fd = (float(f(x0 + h)) - float(f(x0 - h))) / (2.0 * h)
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-300)
    assert rel < 1e-6, f"grad wrt {wrt}: AD {g_ad:.12e} vs FD {g_fd:.12e}, rel {rel:.2e}"


def test_delay_gradient():
    """对级间延迟 tau 的梯度（级联的关键设计变量）：AD vs 中心差分 < 1e-6。"""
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
