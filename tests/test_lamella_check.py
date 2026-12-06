"""Consistency check of a lamellar tessellation against the Neper specification."""

import numpy as np
import pytest
from tess_helpers import BOX_ORIENTATION, L_ORIENTATION, l_and_box_text

from neural_stereology.dataset import (
    check_lamellar_tessellation,
    read_lamella_specification,
)


def write_case(tmp_path, parents, lam_wid, cells):
    """Two-subcell tessellation with the given parent ids, plus specification files.

    The subcells have orientations L_ORIENTATION and BOX_ORIENTATION, in this order.
    """
    scale = [" **scale", "  *general", "   2", "  *cellid"]
    scale += [f"   {index} {parent} 1" for index, parent in enumerate(parents, 1)]
    text = l_and_box_text().replace("***end\n", "\n".join(scale) + "\n***end\n")
    tess_path = tmp_path / "2scale.tess"
    tess_path.write_text(text, encoding="utf-8")
    (tmp_path / "lam_wid").write_text("\n".join(lam_wid) + "\n", encoding="utf-8")
    for identifier, rows in cells.items():
        np.savetxt(tmp_path / f"cell{identifier}", np.atleast_2d(rows))
    return tess_path


def test_matching_tessellation_is_consistent(tmp_path):
    tess_path = write_case(
        tmp_path,
        parents=[1, 1],
        lam_wid=["1 0.5:0.5"],
        cells={1: [L_ORIENTATION, BOX_ORIENTATION]},
    )

    check = check_lamellar_tessellation(tess_path, tmp_path)

    assert check.is_consistent
    assert check.subcell_count == check.specified_segment_count == 2
    assert check.summary().startswith("consistent")


def test_zero_padding_is_not_a_segment(tmp_path):
    tess_path = write_case(
        tmp_path,
        parents=[1, 2],
        lam_wid=["1 0.5:0", "2 0.5:0"],
        cells={1: [L_ORIENTATION], 2: [BOX_ORIENTATION]},
    )

    assert [len(rows) for rows in read_lamella_specification(tmp_path).values()] == [1, 1]
    assert check_lamellar_tessellation(tess_path, tmp_path).is_consistent


def test_extra_subcell_is_reported(tmp_path):
    # Neper built two lamellae in a parent specified with one segment and left
    # the second parent without any subcell.
    tess_path = write_case(
        tmp_path,
        parents=[1, 1],
        lam_wid=["1 0.5:0", "2 0.5:0"],
        cells={1: [L_ORIENTATION], 2: [BOX_ORIENTATION]},
    )

    check = check_lamellar_tessellation(tess_path, tmp_path)

    assert not check.is_consistent
    assert check.count_mismatches == {1: (2, 1), 2: (0, 1)}
    assert "parents [1, 2]" in check.summary()


def test_wrong_orientation_order_is_reported(tmp_path):
    tess_path = write_case(
        tmp_path,
        parents=[1, 1],
        lam_wid=["1 0.5:0.5"],
        cells={1: [BOX_ORIENTATION, L_ORIENTATION]},
    )

    check = check_lamellar_tessellation(tess_path, tmp_path)

    assert not check.count_mismatches
    assert check.orientation_mismatches == (1,)


def test_specification_with_unequal_widths_and_orientations_is_rejected(tmp_path):
    write_case(
        tmp_path,
        parents=[1, 1],
        lam_wid=["1 0.2:0.3:0.5"],
        cells={1: [L_ORIENTATION, BOX_ORIENTATION]},
    )

    with pytest.raises(ValueError, match="cell 1 is inconsistent"):
        read_lamella_specification(tmp_path)
