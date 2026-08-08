"""DiffTHG: differentiable JAX simulator of the cascaded LBO frequency-tripling chain.

1064 -> 532 nm SHG (LBO) + 532+1064 -> 355 nm SFG (LBO), with gradients through
the physics (coupled-wave equations) for inverse design and tolerance analysis.
"""

import jax

# Iron rule 4: float64 mandatory. Manley-Rowe residuals (<1e-10) and gradient
# checks (<1e-6 vs central differences) silently pass/fail wrongly in float32.
# Must run before any jax.numpy array is created.
jax.config.update("jax_enable_x64", True)

__version__ = "0.0.1"
