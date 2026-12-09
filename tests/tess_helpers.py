"""Builders for small Neper ``.tess`` files used in tests."""

L_FOOTPRINT = [(0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)]
L_ORIENTATION = (0.4, 0.5, 0.6)
BOX_ORIENTATION = (0.7, 0.8, 0.9)
# Generators (seeds) of the two cells of ``l_and_box_text``; the generator file of the toy
# dataset lists them among others, in another order, as the lamella generator would.
L_SEED, BOX_SEED = (0.25, 0.25, 0.5, 0.1), (0.75, 0.75, 0.5, 0.2)
GENERATOR_ROWS = [(1.5, 1.5, 1.5, 0.3), BOX_SEED, (-0.4, 0.2, 0.1, 0.0), L_SEED]


def tess_text(cell_count, vertices, faces, polyhedra, orientations=None, seeds=None):
    """Build a minimal Neper .tess text from vertex/face/polyhedron lists."""
    lines = ["***tess", " **format", "   3.5", " **general", "   3 standard"]
    lines += [" **cell", f"  {cell_count}", "  *crysym", "   cubic"]
    if seeds:
        lines += ["  *seed"]
        lines += [f"   {index} {x} {y} {z} {w}" for index, (x, y, z, w) in enumerate(seeds, 1)]
    if orientations:
        lines += ["  *ori", "   euler-bunge:passive"]
        lines += [f"   {a} {b} {c}" for a, b, c in orientations]
    lines += [" **vertex", f"  {len(vertices)}"]
    lines += [f"   {index} {x} {y} {z} 0" for index, (x, y, z) in enumerate(vertices, 1)]
    lines += [" **face", f"  {len(faces)}"]
    for index, vertex_ids in enumerate(faces, 1):
        ids = " ".join(map(str, vertex_ids))
        lines += [
            f"   {index} {len(vertex_ids)} {ids}",
            f"     {len(vertex_ids)} {ids}",  # edge ids (unused by the reader)
            "     0 0 0 1",
            "     0 -1 0 0 0",
        ]
    lines += [" **polyhedron", f"  {len(polyhedra)}"]
    for index, face_ids in enumerate(polyhedra, 1):
        lines.append(f"   {index} {len(face_ids)} {' '.join(map(str, face_ids))}")
    lines.append("***end")
    return "\n".join(lines) + "\n"


def prism_text(footprint, orientation):
    """Right prism over a polygon in the xy-plane, extruded over z in [0, 1]."""
    count = len(footprint)
    vertices = [(x, y, 0) for x, y in footprint] + [(x, y, 1) for x, y in footprint]
    bottom = tuple(range(1, count + 1))
    top = tuple(range(count + 1, 2 * count + 1))
    sides = [
        (index + 1, (index + 1) % count + 1, (index + 1) % count + 1 + count, index + 1 + count)
        for index in range(count)
    ]
    faces = [bottom, top, *sides]
    return tess_text(1, vertices, faces, [tuple(range(1, len(faces) + 1))], [orientation])


def l_and_box_text(seeds=None):
    """Two cells tiling the unit cube: an L prism (cell 1) and the box filling its notch (cell 2)."""
    footprint = L_FOOTPRINT
    vertices = [(x, y, 0) for x, y in footprint] + [(x, y, 1) for x, y in footprint]
    vertices += [(1, 1, 0), (1, 1, 1)]  # 13, 14
    l_sides = [(1, 2, 8, 7), (2, 3, 9, 8), (3, 4, 10, 9), (4, 5, 11, 10), (5, 6, 12, 11), (6, 1, 7, 12)]
    faces = [tuple(range(1, 7)), tuple(range(7, 13)), *l_sides]  # 1..8
    faces += [(3, 13, 5, 4), (9, 14, 11, 10), (3, 13, 14, 9), (13, 5, 11, 14)]  # 9..12
    polyhedra = [tuple(range(1, 9)), (9, 10, 11, 12, 5, 6)]
    return tess_text(2, vertices, faces, polyhedra, [L_ORIENTATION, BOX_ORIENTATION], seeds)


def write_toy_inputs(directory):
    """Write the toy dataset inputs (geometry ``.tess`` with seeds, generator file); return both paths."""
    tess = directory / "small.tess"
    tess.write_text(l_and_box_text(seeds=[L_SEED, BOX_SEED]))
    generators = directory / "tessellation"
    generators.write_text("".join(f"{i} {x} {y} {z} {r}\n" for i, (x, y, z, r) in enumerate(GENERATOR_ROWS, 1)))
    return tess, generators
