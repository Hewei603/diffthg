"""Material-data sanity tests.

第 0 步验收: n(1064nm, 室温) 与手册值一致到小数点后四位。
手册读数（SNLO QMIX / Dmitriev）由用户提供后填入 HANDBOOK_N —— 在此之前
对应测试跳过（铁律一：不许编数字凑测试）。
先行的非循环检查：两套独立来源的 Sellmeier 在三个工作波长上互相一致。
"""

import jax.numpy as jnp
import pytest

from diffthg.materials.lbo import n_lbo, dn_dT

WAVELENGTHS = {"1064nm": 1064e-9, "532nm": 532e-9, "355nm": 355e-9}

# TODO(user): 从 SNLO QMIX（或 Dmitriev 手册）读 LBO 主轴折射率填入，
# 格式 {"1064nm": {"x": 1.xxxx, "y": ..., "z": ...}, ...}
HANDBOOK_N = None


@pytest.mark.parametrize("name,lam", WAVELENGTHS.items())
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_sellmeier_cross_consistency(name, lam, axis):
    """两套独立来源（Kato 系 vs Hanson-Dick）的粗一致性检查（防抄录错误）。

    实测发现（2026-08-07）：两套文献拟合真实差异达 1.1e-3 (nx@1064) ~
    1.8e-3 (nz@355)，即不同 Sellmeier 拟合本身在 1e-3 量级上不一致。
    结论：默认系数集必须由 SNLO QMIX 读数仲裁（test_against_handbook），
    本测试仅守 2.5e-3 —— 抄录错误（抄错一位数字）通常导致 >1e-2 的偏差。
    """
    n_a = float(n_lbo(lam, axis, sellmeier="kato"))
    n_b = float(n_lbo(lam, axis, sellmeier="hanson_dick"))
    assert abs(n_a - n_b) < 2.5e-3, f"{name} n{axis}: kato={n_a:.6f} vs hanson_dick={n_b:.6f}"


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_index_ordering(axis):
    """双轴晶体约定 nx < ny < nz 在 1064 nm 处成立。"""
    lam = 1064e-9
    nx, ny, nz = (float(n_lbo(lam, a)) for a in "xyz")
    assert nx < ny < nz


def test_dndt_magnitude():
    """dn/dT 量级检查：|dn/dT| < 3e-5 /K。

    实测发现（2026-08-07）：厂商线性公式给出 dnx/dT 在 λ < 0.61 µm 时为
    小正值（+3.0e-7 @ 532nm）。"三轴全负"是无来源的先验，不作断言；
    符号与量值的最终核对靠 SNLO QMIX 温度调谐输出（TODO(user)）。
    """
    for axis in "xyz":
        for lam in WAVELENGTHS.values():
            v = float(dn_dT(lam, axis))
            assert abs(v) < 3e-5, f"dn{axis}/dT({lam*1e9:.0f}nm) = {v}"


def test_temperature_correction_applied():
    """n(T) 线性温度修正生效：n(T_REF + 100) - n(T_REF) == 100 * dn/dT。"""
    lam = 1064e-9
    for axis in "xyz":
        dn = float(n_lbo(lam, axis, T=393.15) - n_lbo(lam, axis, T=293.15))
        assert abs(dn - 100.0 * float(dn_dT(lam, axis))) < 1e-12


@pytest.mark.skipif(HANDBOOK_N is None, reason="等待用户提供 SNLO QMIX / 手册读数")
@pytest.mark.parametrize("name", WAVELENGTHS)
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_against_handbook(name, axis):
    n = float(n_lbo(WAVELENGTHS[name], axis))
    assert abs(n - HANDBOOK_N[name][axis]) < 5e-5  # 小数点后四位
