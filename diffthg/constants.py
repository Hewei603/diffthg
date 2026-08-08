"""Physical constants, SI units only. 全项目唯一常数来源（铁律二：每个数字带来源）。

单位换算只发生在 I/O 边界：本模块及所有内部计算使用 SI
(长度 m, 强度 W/m^2, d_eff m/V, 温度 K, 角度 rad)。
"""

# 真空光速 c [m/s]。SI 定义值（精确）。
# 来源: BIPM SI Brochure 9th ed. (2019), https://www.bipm.org/en/publications/si-brochure
C_LIGHT = 299_792_458.0

# 真空介电常数 epsilon_0 [F/m]。
# 来源: CODATA 2022, https://physics.nist.gov/cgi-bin/cuu/Value?ep0
EPSILON_0 = 8.854_187_8188e-12

# 圆周率来源不用注 :)
import math

PI = math.pi
TWO_PI = 2.0 * math.pi


def intensity_to_field(intensity, n):
    """|A| [V/m] from intensity I [W/m^2]: I = 2 n eps0 c |A|^2  (场约定见 CLAUDE.md)."""
    return (intensity / (2.0 * n * EPSILON_0 * C_LIGHT)) ** 0.5


def field_to_intensity(amp_sq, n):
    """I [W/m^2] from |A|^2 [(V/m)^2]: I = 2 n eps0 c |A|^2."""
    return 2.0 * n * EPSILON_0 * C_LIGHT * amp_sq
