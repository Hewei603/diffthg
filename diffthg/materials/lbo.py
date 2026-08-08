"""LBO (LiB3O5) material data: Sellmeier n(lambda, T), thermo-optic dn/dT.

双轴晶体，主轴折射率 nx < ny < nz（对应 refractiveindex.info 的 alpha/beta/gamma）。

存在两套常用 Sellmeier 系数，本模块两套都实现并注明来源；
交叉一致性由 tests/test_materials.py 检查，最终默认值以 SNLO QMIX 对标结果定夺
（见 validation/snlo_fixtures/，待用户读数）:

  A) "kato" —— 厂商页转载的 Kato 系数（含 λ^4 项）：
     来源: https://www.newlightphotonics.com/Nonlinear-Optical-Crystals/LBO-Crystals
     （原始出处 K. Kato, IEEE J. Quantum Electron. 30, 2950 (1994)，
      用户需按 Dmitriev Handbook 交叉核对 —— TODO(user)）
  B) "hanson_dick" —— refractiveindex.info 收录的 Hanson & Dick 色散公式：
     来源: https://refractiveindex.info (database: main/LiB3O5/nk/Chen-{alpha,beta,gamma}.yml)
     引文: F. Hanson, D. Dick, Opt. Lett. 16, 205-207 (1991)，
     基于 C. Chen et al., J. Opt. Soc. Am. B 6, 616-621 (1989) 的实验数据。
     标称有效范围 0.2894–1.064 um（1064 nm 恰在边界上）。

热光系数 dn/dT（单位 1/K，公式内 λ 为 um）：
  来源: https://www.newlightphotonics.com/Nonlinear-Optical-Crystals/LBO-Crystals
  dnx/dT = (-3.76*lam + 2.30) * 1e-6
  dny/dT = ( 6.01*lam - 19.40) * 1e-6
  dnz/dT = ( 1.50*lam - 9.70) * 1e-6
  厂商页以 °C 计温（与 K 计温的导数相同）；参考温度取室温 T_REF = 293.15 K (20 °C)。
  TODO(user): 与 SNLO QMIX 温度调谐输出交叉核对。

非线性系数（备注用，求解器直接以 d_eff 为输入参数）：
  来源: 同厂商页。d31 = 1.05 ± 0.09 pm/V, d32 = -0.98 ± 0.09 pm/V, d33 = 0.05 pm/V。
  XY 平面 Type I (ooe): d_eff = d32 * cos(phi)。
  注意不同文献 d31/d32 的赋值与符号约定不一致 —— 验证用例的 d_eff 一律以
  SNLO QMIX 读数为准（铁律二）。TODO(user): QMIX 读数。
"""

import jax.numpy as jnp

# 参考温度 [K]：Sellmeier 系数的标称温度（室温）。
T_REF = 293.15

# --- A) Kato 系（厂商页转载），lambda 单位 um ---------------------------------
# nx^2 = 2.454140 + 0.011249/(lam^2 - 0.011350) - 0.014591 lam^2 - 6.60e-5 lam^4
# ny^2 = 2.539070 + 0.012711/(lam^2 - 0.012523) - 0.018540 lam^2 + 2.00e-4 lam^4
# nz^2 = 2.586179 + 0.013099/(lam^2 - 0.011893) - 0.017968 lam^2 - 2.26e-4 lam^4
_KATO = {
    "x": (2.454140, 0.011249, 0.011350, -0.014591, -6.60e-5),
    "y": (2.539070, 0.012711, 0.012523, -0.018540, +2.00e-4),
    "z": (2.586179, 0.013099, 0.011893, -0.017968, -2.26e-4),
}

# --- B) Hanson & Dick 1991（refractiveindex.info formula 4），lambda 单位 um --
# n^2 = c1 + c2/(lam^2 - c3) + c4 * lam^2
_HANSON_DICK = {
    "x": (2.45768, 0.0098877, 0.026095, -0.013847),
    "y": (2.52500, 0.017123, -0.0060517, -0.0087838),
    "z": (2.58488, 0.012737, 0.021414, -0.016293),
}

# --- 热光系数（线性模型 dn/dT，lambda 单位 um，返回 1/K）----------------------
_DNDT = {
    "x": (-3.76, 2.30),
    "y": (6.01, -19.40),
    "z": (1.50, -9.70),
}


def _n_sq_kato(lam_um, axis):
    a, b, c, d, e = _KATO[axis]
    l2 = lam_um * lam_um
    return a + b / (l2 - c) + d * l2 + e * l2 * l2


def _n_sq_hanson_dick(lam_um, axis):
    c1, c2, c3, c4 = _HANSON_DICK[axis]
    l2 = lam_um * lam_um
    return c1 + c2 / (l2 - c3) + c4 * l2


def dn_dT(wavelength, axis):
    """Thermo-optic coefficient dn/dT [1/K]. wavelength in SI [m]."""
    lam_um = wavelength * 1e6
    p, q = _DNDT[axis]
    return (p * lam_um + q) * 1e-6


def n_lbo(wavelength, axis, T=T_REF, sellmeier="kato"):
    """Principal refractive index of LBO.

    wavelength: SI [m] (换算到 um 只发生在本函数内部——I/O 边界)。
    axis: "x" | "y" | "z"。 T: [K]。
    n(lambda, T) = n_sellmeier(lambda) + dn/dT(lambda) * (T - T_REF)  （线性温度修正）
    """
    lam_um = wavelength * 1e6
    if sellmeier == "kato":
        n0 = jnp.sqrt(_n_sq_kato(lam_um, axis))
    elif sellmeier == "hanson_dick":
        n0 = jnp.sqrt(_n_sq_hanson_dick(lam_um, axis))
    else:
        raise ValueError(f"unknown sellmeier set: {sellmeier}")
    return n0 + dn_dT(wavelength, axis) * (T - T_REF)
