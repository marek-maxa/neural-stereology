"""Neper input files written by the lamella generator (lam_wid, cell<i>).

The cases with numbers are cells from real runs in which the previous rule
(dropping segments below 0.001) made Neper crash or create a subcell without an
orientation; see docs/agents/LAMELLA_AUDIT.md, findings N1 and N3.
"""

import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from core import tools


def neper_lamella_count(widths, extent, reps):
    """Number of lamellae Neper builds for one cell with ``pos=start``.

    Mirrors the loop of net_tess_lam_seed_set_lam (Neper 4.10): the widths are
    used cyclically, and after each lamella Neper stops if the remaining length
    is below ``reps`` times the width just used.
    """
    position, index, count = 0.0, -1, 0
    while True:
        index = (index + 1) % len(widths)
        position += widths[index]
        count += 1
        if not position < extent - reps * widths[index]:
            return count


def written_widths(segments):
    """Widths as Neper reads them from the lam_wid line of these segments."""
    text = tools.format_lam_wid_widths([width for width, _ in segments])
    return [float(value) for value in text.split(":")]


def make_cell():
    return SimpleNamespace(
        orientation=[0.1, 0.2, 0.3],
        lamella_orientation=[1.1, 1.2, 1.3],
        runtime_metadata={},
    )


def test_single_segment_cell_is_padded_with_a_zero_width(tmp_path, monkeypatch):
    # Without the padding Neper crashes in flattening as soon as the first
    # cell has lamellae and another cell has none.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    cells = [make_cell(), make_cell()]

    tools.write_additional_files_for_neper(
        cells, [[(0.4, "gap"), (0.2, "lamella"), (0.4, "gap")], [(0.6, "gap")]]
    )

    lines = (tmp_path / "data" / "lam_wid").read_text().splitlines()
    assert lines == ["1 0.4:0.2:0.4", "2 0.6:0"]
    assert neper_lamella_count([0.6, 0.0], 0.6, tools.NEPER_LAMELLA_REPS) == 1
    # The padding is not a segment: one orientation row, one recorded segment.
    assert len((tmp_path / "data" / "cell2").read_text().splitlines()) == 1
    assert [len(cell.runtime_metadata["neper_segments"]) for cell in cells] == [3, 1]


AUDIT_CASES = {
    # last gap 0.9 % of the lamella before it: Neper does not build it
    "seed1_cell16": (
        [(0.04427441927191003, "gap"), (0.13534439443890228, "lamella"),
         (0.0012648862891876944, "gap")],
        ["gap", "lamella"],
    ),
    # last gap below the absolute threshold
    "seed42_cell198": (
        [(0.01068971969197588, "gap"), (0.10561257307484917, "lamella"),
         (0.0431217698247445, "gap"), (0.126735087689819, "lamella"),
         (4.564971861144296e-05, "gap")],
        ["gap", "lamella", "gap", "lamella"],
    ),
    # first gap below the absolute threshold: dropping it left a strip at the far end
    "kappa25_cell66": (
        [(0.0003872360371428296, "gap"), (0.045727384100911705, "lamella"),
         (0.02663078377506156, "gap"), (0.05487286092109406, "lamella"),
         (0.10944567473179254, "gap"), (0.05487286092109411, "lamella"),
         (0.021525699512903174, "gap")],
        ["lamella", "gap", "lamella", "gap", "lamella", "gap"],
    ),
    # thin lamella at the end of a cell
    "seed2_cell100": (
        [(0.09877009668414427, "gap"), (0.00039090331585572846, "lamella")],
        ["gap"],
    ),
    # nothing to merge
    "regular": (
        [(0.05, "gap"), (0.1, "lamella"), (0.05, "gap")],
        ["gap", "lamella", "gap"],
    ),
}


@pytest.mark.parametrize("name", AUDIT_CASES)
def test_thin_segments_are_merged_into_neighbours(name):
    segments, expected_labels = AUDIT_CASES[name]
    extent = sum(width for width, _ in segments)

    merged = tools.merge_thin_segments(segments)

    assert [label for _, label in merged] == expected_labels
    assert sum(width for width, _ in merged) == pytest.approx(extent, rel=1e-12)
    assert neper_lamella_count(
        written_widths(merged), extent, tools.NEPER_LAMELLA_REPS
    ) == len(merged)


def test_thin_interior_segment_joins_both_neighbours():
    merged = tools.merge_thin_segments(
        [(0.2, "gap"), (0.0004, "lamella"), (0.3, "gap"), (0.1, "lamella")]
    )

    assert [label for _, label in merged] == ["gap", "lamella"]
    assert merged[0][0] == pytest.approx(0.5004)


def test_merged_segments_give_one_neper_lamella_each():
    # Random cells with widths from far below the threshold up to typical
    # sizes.  The extent seen by Neper is perturbed by the rounding error of the
    # Feret output; the number of lamellae must not depend on it.
    generator = random.Random(20261202)
    for _ in range(2000):
        count = generator.randint(1, 9)
        first = generator.choice(["gap", "lamella"])
        other = "lamella" if first == "gap" else "gap"
        segments = [
            (10 ** generator.uniform(-5, -0.5), first if i % 2 == 0 else other)
            for i in range(count)
        ]
        extent = sum(width for width, _ in segments)

        merged = tools.merge_thin_segments(segments)
        labels = [label for _, label in merged]

        assert sum(width for width, _ in merged) == pytest.approx(extent, rel=1e-12)
        assert all(a != b for a, b in zip(labels, labels[1:]))
        for factor in (1 - 1e-6, 1.0, 1 + 1e-6):
            assert neper_lamella_count(
                written_widths(merged), extent * factor, tools.NEPER_LAMELLA_REPS
            ) == len(merged)


def test_orientation_rows_follow_the_merged_segments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    cell = make_cell()
    segments, expected_labels = AUDIT_CASES["kappa25_cell66"]

    tools.write_additional_files_for_neper([cell], [segments])

    rows = (tmp_path / "data" / "cell1").read_text().splitlines()
    expected_rows = [
        "1.1 1.2 1.3" if label == "lamella" else "0.1 0.2 0.3"
        for label in expected_labels
    ]
    assert rows == expected_rows
    assert [s["label"] for s in cell.runtime_metadata["neper_segments"]] == expected_labels
    assert cell.runtime_metadata["neper_merged_segment_count"] == 1


def test_neper_gets_the_tolerance_used_for_merging(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    commands = []
    monkeypatch.setattr(tools, "_run_neper_second_tessellation", commands.append)

    tools.create_second_tessellation([make_cell()])

    morphology = commands[0][commands[0].index("-morpho") + 1]
    assert morphology.endswith(f",reps={tools.NEPER_LAMELLA_REPS})")


def test_neper_failure_is_raised_and_nothing_is_simplified(tmp_path, monkeypatch):
    # A failed lamellar tessellation must stop the run; the caller decides
    # whether to repeat the simulation.  The input files stay as written.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    cell = make_cell()
    tools.write_additional_files_for_neper([cell], [[(0.4, "gap"), (0.6, "lamella")]])
    written = (tmp_path / "data" / "lam_wid").read_text()
    attempts = []

    def run_neper(command):
        attempts.append(command)
        raise tools.subprocess.CalledProcessError(
            -11, command, stderr="Flattening 2-scale tessellation"
        )

    monkeypatch.setattr(tools, "_run_neper_second_tessellation", run_neper)

    with pytest.raises(RuntimeError, match="Neper lamellar tessellation"):
        tools.create_second_tessellation([cell])

    assert len(attempts) == 1
    assert Path.cwd() == tmp_path
    assert (tmp_path / "data" / "lam_wid").read_text() == written
    assert len(cell.runtime_metadata["neper_segments"]) == 2
