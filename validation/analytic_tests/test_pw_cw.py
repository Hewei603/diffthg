"""A 档求解器解析验收（第 2 步第一层的前四项 + 第四层梯度校验）。

全部测试针对"求解器是否正确积分了它声称的 ODE"——不依赖 SHG 简并因子约定
（绝对归一化 vs 教科书/SNLO 在第 2 步闸门单独锁死）。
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

# --- 公共测试参数（量级取实验典型值；具体数字仅用于积分器自检，不代表 LBO）---
LAM1 = 1064e-9
LAM2 = 532e-9
OMEGA1 = TWO_PI * C_LIGHT / LAM1
OMEGA2 = TWO_PI * C_LIGHT / LAM2
OMEGA3 = OMEGA1 + OMEGA2          # 354.67 nm
NS = jnp.array([1.60, 1.61, 1.62])  # 无量纲，仅积分器自检用
D_EFF = 1.0e-12                    # 1 pm/V
KAP = kappas(jnp.array([OMEGA1, OMEGA2, OMEGA3]), NS, D_EFF)
L = 0.01                           # 10 mm


def _solve(a0, delta_k, L=L, nz=2000, kap=KAP):
    return solve_three_wave(jnp.asarray(a0, dtype=jnp.complex128), L, delta_k, kap, nz=nz)


# ---------------------------------------------------------------- 守恒律 ----

def test_manley_rowe_conservation():
    """光子流守恒：N1+N3 与 N2+N3 沿传播不变，相对残差 <1e-10（耗尽区）。"""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])   # ~深耗尽
    af = _solve(a0, delta_k=50.0)
    n0, nf = photon_flux_proxy(a0, KAP), photon_flux_proxy(af, KAP)
    scale = float(jnp.max(n0))
    r13 = abs(float((nf[0] + nf[2]) - (n0[0] + n0[2]))) / scale
    r23 = abs(float((nf[1] + nf[2]) - (n0[1] + n0[2]))) / scale
    assert r13 < 1e-10, f"MR(1+3) residual {r13:.2e}"
    assert r23 < 1e-10, f"MR(2+3) residual {r23:.2e}"
    # 确认确实发生了显著转换（测试不是在零转换下空转）
    assert float(jnp.abs(af[2])) > 0.1 * float(jnp.abs(a0[0]))


def test_energy_conservation():
    """总强度代理 sum n_j|A_j|^2 守恒到 ~机器精度。"""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    af = _solve(a0, delta_k=50.0)
    e0, ef = float(energy_proxy(a0, NS)), float(energy_proxy(af, NS))
    assert abs(ef - e0) / e0 < 1e-12


# ------------------------------------------------------------ 解析解对照 ----

def test_undepleted_sinc():
    """无耗尽极限：A3(L) = i k3 A1 A2 L e^{-i Dk L/2} sinc(Dk L / 2)。

    a0 取小使相对耗尽 ~1e-7，解析式应吻合到同量级。逐点比较复数值（非仅模）。
    """
    a1, a2 = 1e4 + 0j, 1e4 + 0j
    for dkl_half in (0.0, 1.0, 2.5, math.pi):   # 含 sinc 零点附近
        dk = 2.0 * dkl_half / L
        af = _solve(jnp.array([a1, a2, 0j]), delta_k=dk)
        x = dkl_half
        sinc = 1.0 if x == 0.0 else math.sin(x) / x
        a3_exact = 1j * float(KAP[2]) * a1 * a2 * L * jnp.exp(-1j * x) * sinc
        num, exact = complex(af[2]), complex(a3_exact)
        denom = abs(1j * float(KAP[2]) * a1 * a2 * L)   # 尺度：sinc=1 的幅值
        assert abs(num - exact) / denom < 1e-6, (
            f"DkL/2={x}: numeric {num} vs exact {exact}"
        )


def test_tanh_full_depletion():
    """完美相位匹配 + 等光子流：A3(z) = i a0 sqrt(k3/k1) tanh(sqrt(k1 k3) a0 z)。

    条件 omega1=omega2, n1=n2, A1(0)=A2(0)=a0 实数, A3(0)=0, Dk=0。
    该解析解是本 ODE 系统的严格解（模块 docstring 的守恒律直接给出），
    对应教科书 SHG 场幅 ∝ tanh(z/L_NL) 的行为。
    """
    ns = jnp.array([1.60, 1.60, 1.62])
    om = jnp.array([OMEGA1, OMEGA1, 2 * OMEGA1])
    kap = kappas(om, ns, D_EFF)
    a0 = 3e7   # gamma*L ~ 1.6：tanh(1.6)=0.92，深耗尽
    af = solve_three_wave(jnp.array([a0 + 0j, a0 + 0j, 0j]), L, 0.0, kap, nz=4000)
    k1, k3 = float(kap[0]), float(kap[2])
    gamma = math.sqrt(k1 * k3) * a0
    a3_exact = 1j * a0 * math.sqrt(k3 / k1) * math.tanh(gamma * L)
    assert gamma * L > 1.0   # 确认进入深耗尽区（tanh 明显偏离线性）
    err = abs(complex(af[2]) - complex(a3_exact)) / abs(complex(a3_exact))
    assert err < 1e-9, f"tanh solution mismatch: {err:.2e}"


# ---------------------------------------------------------------- 收敛性 ----

def test_convergence_dz():
    """dz 减半（nz 加倍）结果变化 < 0.1%（RK4 实际应远优于此）。"""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    c1 = _solve(a0, delta_k=200.0, nz=1000)
    c2 = _solve(a0, delta_k=200.0, nz=2000)
    rel = float(jnp.max(jnp.abs(c1 - c2)) / jnp.max(jnp.abs(c2)))
    assert rel < 1e-3, f"dz-halving change {rel:.2e}"


# -------------------------------------------------------- 梯度校验（autodiff）----

def _eta(delta_k, length):
    """目标函数：|A3(L)|^2（耗尽区，梯度信息量大）。"""
    a0 = jnp.array([1e7 + 0j, 8e6 + 0j, 0j])
    af = solve_three_wave(a0, length, delta_k, KAP, nz=1000)
    return jnp.abs(af[2]) ** 2


@pytest.mark.parametrize(
    "wrt,x0,h",
    [
        ("delta_k", 150.0, 1e-2),   # Dk 变化尺度 ~ pi/L ≈ 314 /m
        ("L", L, 1e-7),             # L 变化尺度 ~ 增益长度 ~2.5 mm
    ],
)
def test_gradient_vs_central_difference(wrt, x0, h):
    """autodiff 梯度 vs 中心差分，相对误差 < 1e-6（第 2 步第四层标准）。"""
    if wrt == "delta_k":
        f = lambda x: _eta(x, L)
    else:
        f = lambda x: _eta(150.0, x)
    g_ad = float(jax.grad(f)(x0))
    g_fd = (float(f(x0 + h)) - float(f(x0 - h))) / (2.0 * h)
    rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-300)
    assert rel < 1e-6, f"grad wrt {wrt}: autodiff {g_ad:.12e} vs FD {g_fd:.12e}, rel {rel:.2e}"
