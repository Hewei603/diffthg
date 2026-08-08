"""DiffTHG: differentiable JAX simulator of the cascaded LBO frequency-tripling chain.

1064 -> 532 nm SHG (LBO) + 532+1064 -> 355 nm SFG (LBO), with gradients through
the physics (coupled-wave equations) for inverse design and tolerance analysis.
"""

import jax

# 铁律四：float64 强制。Manley-Rowe 残差 (<1e-10) 和梯度校验 (<1e-6 vs 中心差分)
# 在 float32 下会假失败/假通过。必须在任何 jax.numpy 数组创建之前生效。
jax.config.update("jax_enable_x64", True)

__version__ = "0.0.1"
