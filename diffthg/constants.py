"""Physical constants, SI units only.  Single source of truth for the whole
project (iron rule 2: every number carries its source).

Unit conversions happen only at I/O boundaries: this module and all internal
computation use SI (length m, intensity W/m^2, d_eff m/V, temperature K,
angles rad).
"""

# Vacuum speed of light c [m/s].  Exact by SI definition.
# Source: BIPM SI Brochure 9th ed. (2019), https://www.bipm.org/en/publications/si-brochure
C_LIGHT = 299_792_458.0

# Vacuum permittivity epsilon_0 [F/m].
# Source: CODATA 2022, https://physics.nist.gov/cgi-bin/cuu/Value?ep0
EPSILON_0 = 8.854_187_8188e-12

import math

PI = math.pi
TWO_PI = 2.0 * math.pi


def intensity_to_field(intensity, n):
    """|A| [V/m] from intensity I [W/m^2]: I = 2 n eps0 c |A|^2 (field convention
    per docs/CONVENTIONS.md)."""
    return (intensity / (2.0 * n * EPSILON_0 * C_LIGHT)) ** 0.5


def field_to_intensity(amp_sq, n):
    """I [W/m^2] from |A|^2 [(V/m)^2]: I = 2 n eps0 c |A|^2."""
    return 2.0 * n * EPSILON_0 * C_LIGHT * amp_sq
