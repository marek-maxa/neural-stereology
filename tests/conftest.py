import sys
from pathlib import Path

import pytest
from tess_helpers import l_and_box_text, write_toy_inputs

# The inherited lamella generator is not an installable package; its modules
# (``main``, ``core.*``) import each other relative to ``src/lamella``.
LAMELLA_ROOT = Path(__file__).resolve().parents[1] / "src" / "lamella"
sys.path.insert(0, str(LAMELLA_ROOT))


@pytest.fixture
def l_and_box_tess(tmp_path):
    """Two cells tiling the unit cube: the L prism plus the box filling its notch."""
    path = tmp_path / "l_and_box.tess"
    path.write_text(l_and_box_text())
    return path


@pytest.fixture
def toy_inputs(tmp_path):
    """Geometry ``.tess`` and generator file of the toy dataset."""
    return write_toy_inputs(tmp_path)
