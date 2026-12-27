"""
Physical constants shared by every script (values unchanged from the original
``global_constants.py``).

Unit conventions used throughout the code
-----------------------------------------
* energies in eV, times in s, lengths in micrometres (um) unless stated;
* ``c`` is in um/s, so ``hb*c`` is in eV*um and ``E/(hb*c)`` is omega/c in 1/um.
"""

hb = 6.58211899e-16          # reduced Planck constant hbar (eV s)
c = 2.99792458e14            # speed of light (um/s)
alpha = 1 / 137.0359         # fine-structure constant
me_c2_eV = 510998.95069      # electron rest energy (eV)
mu1, mu2 = 1, 1              # magnetic permeabilities (inside / outside the wire)
aux = hb * c                 # hbar*c (eV um)
eV_to_erg = 1.602176634e-12  # 1 eV in erg (Gaussian units, Fig. 3)


def constants():
    """Return (hb, c, alpha, me_c2_eV, mu1, mu2), the interface of the original code."""
    return hb, c, alpha, me_c2_eV, mu1, mu2


def beta_to_keV(beta, m0c2_keV=me_c2_eV * 1e-3):
    """Electron kinetic energy (keV) for v/c = beta."""
    import numpy as np
    gamma = 1.0 / np.sqrt(1.0 - np.asarray(beta, dtype=float) ** 2)
    return (gamma - 1.0) * m0c2_keV
