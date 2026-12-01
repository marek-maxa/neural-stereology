"""EBSD-like data: orientation maps, IPF coloring and EDAX/TSL ``.ang`` files.

Orientation maps are arrays of Bunge Euler angles ``(phi1, Phi, phi2)`` in radians
with shape ``(H, W, 3)``; NaN marks pixels without an orientation.  The angles use
the passive (sample-to-crystal) convention shared by orix, Neper's
``euler-bunge:passive`` descriptor and the inherited lamella code.
"""

from .ang import EbsdMap, read_ang
from .grid import hex_grid, nearest_square_grid
from .ipf import ipf_rgb
from .virtual_scan import perturb_orientations, virtual_scan

__all__ = [
    "EbsdMap",
    "hex_grid",
    "ipf_rgb",
    "nearest_square_grid",
    "perturb_orientations",
    "read_ang",
    "virtual_scan",
]
