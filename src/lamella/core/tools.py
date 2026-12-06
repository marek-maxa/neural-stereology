"""
=========================================================
File: tools.py
---------------------------------------------------------
Description:
    Contains utility functions for the simulation, including 
    functions to set up the logger, read and write data files, 
    handle file I/O for the Neper software, and generate various 
    types of data required for the simulation, such as twinning 
    parameters and simulation results.
    
Author:
    Oleksandr Kornijcuk <oleksandr.kornijcuk@proton.me>

Created:
    03-02-2025

License:
    General Public License
=========================================================
"""


import os
import subprocess
import logging
import json
import shutil
import math
import signal
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from crystals import Crystal
from core.crystal import lattice_vec, B19p_B2_lattice_correspondence, def_gradient_stressfree, niti_twinning
from core.crystal import get_twinningdata, eu2mat
import pickle

# --- Interface to Neper's lamellar morphology (not part of the original code) ---
# Segments thinner than this (model length units) are not passed to Neper as
# separate lamellae; their width is merged into the neighbouring segment.
MIN_NEPER_SEGMENT_WIDTH = 0.001
# Neper's relative tolerance on the last lamella (argument ``reps`` of
# ``lamellar(...)``, default 1e-2): after adding a lamella of width w, Neper
# stops as soon as the remaining length of the cell is below reps * w, and the
# last lamella absorbs the rest.  It is passed to Neper explicitly so that the
# merging rule in ``merge_thin_segments`` always uses the value Neper uses.
NEPER_LAMELLA_REPS = 0.01
# A remainder is kept as its own segment only if it exceeds the tolerance above
# by this factor.  The cell extent seen by Neper differs from ours by rounding
# of the Feret output (about 1e-6), so a remainder close to the tolerance could
# be created or absorbed unpredictably.
NEPER_REPS_SAFETY_FACTOR = 2.0


def setup_logger(log_file=None, level=logging.INFO):
    """
    Function that sets up a logger to track all
    changes during twinning simulation.
    """
    # Create a custom logger
    logger = logging.getLogger("Twinning")
    logger.setLevel(level)
    logger.handlers.clear()

    # Create handlers (console and file, if specified)
    console_handler = logging.StreamHandler()
    handlers = [console_handler]

    if log_file:
        file_handler = logging.FileHandler(log_file)
        handlers.append(file_handler)

    # Set the logging format
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Attach formatter to each handler
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def normalize_log_level(level):
    """
    Normalize a string or numeric log level to a logging constant.
    """
    if isinstance(level, int):
        return level

    normalized = str(level or "INFO").upper()
    if not hasattr(logging, normalized):
        raise ValueError(f"Unsupported log level: {level}")

    return getattr(logging, normalized)


def format_duration(seconds):
    """
    Format elapsed time for concise progress logging.
    """
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"

    minutes, rem_seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem_seconds:04.1f}s"

    hours, rem_minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(rem_minutes):02d}m {math.floor(rem_seconds):02d}s"


def _clean_subprocess_output(text):
    """
    Normalize subprocess output for concise logging.
    """
    cleaned = (text or "").replace("\b", "")
    lines = []
    for raw_line in cleaned.splitlines():
        line = " ".join(raw_line.split()).strip()
        if line:
            lines.append(line)
    return lines


def summarize_subprocess_failure(error, tool_name):
    """
    Build a compact failure summary for external tool crashes.
    """
    if error.returncode < 0:
        signal_number = -error.returncode
        try:
            signal_name = signal.Signals(signal_number).name
            status = f"signal {signal_number} ({signal_name})"
        except ValueError:
            status = f"signal {signal_number}"
    else:
        status = f"exit code {error.returncode}"

    stderr_lines = _clean_subprocess_output(getattr(error, "stderr", ""))
    stdout_lines = _clean_subprocess_output(getattr(error, "stdout", ""))
    combined_lines = stderr_lines or stdout_lines

    hint = None
    preferred_markers = ("error", "failed", "flattening", "running", "loading", "parsing")
    for line in reversed(combined_lines):
        lowered = line.lower()
        if any(marker in lowered for marker in preferred_markers):
            hint = line
            break

    if hint is None and combined_lines:
        hint = combined_lines[-1]

    summary = f"{tool_name} failed ({status})"
    if hint:
        summary += f". Last output: {hint}"

    return summary, combined_lines[-10:]


def _run_neper_second_tessellation(command):
    """
    Execute the second Neper tessellation command.
    """
    subprocess.run(command, capture_output=True, text=True, check=True)


def generate_twin_parameters(epsilon, orientation_sample, strain, logger=None):
    """
    Generates twinning parameters and returns them in a DataFrame.

    Args:
        epsilon (float): Macroscopic strain.
        orientation_sample (list): List of Euler angles for orientation samples.
        logger (logging.Logger, optional): Logger instance. Defaults to None.

    Returns:
        pd.DataFrame: DataFrame containing the generated twinning parameters.
    """
    logger = logger or logging.getLogger("Twinning")
    os.makedirs("./data", exist_ok=True)

    oris = [eu2mat(eu) for eu in orientation_sample]

    logger.info("Initializing lattice parameters and computing tensors.")
    parent_params, product_params = initialize_lattice_parameters()
    l_a, lr_a = calculate_lattice_tensors(parent_params)
    l_m, lr_m = calculate_lattice_tensors(product_params)

    logger.info("Loading crystal structures.")
    b2, b19p = load_crystal_structures()

    logger.info("Computing lattice correspondence and deformation gradient.")
    c_d, ci_d, c_p, ci_p = B19p_B2_lattice_correspondence(notation='Waitz')
    _, uv, _, _, r_am = def_gradient_stressfree(c_d, l_a, l_m)

    logger.info("Generating twinning systems.")
    twin_systems = generate_twinning_systems(b2, b19p, uv, l_a, lr_a, l_m, lr_m, ci_d, ci_p, r_am)

    logger.info("Extracting twinning data.")
    twinning_data = get_twinningdata_from_orientation(oris, orientation_sample, twin_systems, epsilon, logger)
    # Save twinning data for future
    fileTD = open('./data/TwinningDataAll.pckl', 'wb')
    pickle.dump(twinning_data, fileTD)
    fileTD.close()

    # Prepare rows for the DataFrame
    data = prepare_rows(twinning_data, orientation_sample,strain)

    logger.info("Twinning parameters generated successfully.")
    return pd.DataFrame(data)


def initialize_lattice_parameters():
    """Initializes lattice parameters for parent and product phases."""
    parent_params = {'type': 'cubic', 'a': 3.015}
    product_params = {'type': 'monoclinic', 'a': 2.889, 'b': 4.12, 'c': 4.622, 'beta': np.deg2rad(96.8)}
    return parent_params, product_params


def calculate_lattice_tensors(params):
    """Calculates lattice and reciprocal tensors."""
    lattice = np.array(lattice_vec(params)).T
    reciprocal = np.linalg.inv(lattice).T
    return lattice, reciprocal


def load_crystal_structures():
    """Load crystal structures from CIF files."""
    b2 = Crystal.from_cif(Path("./model/NiTi_pm3m.cif"))
    b19p = Crystal.from_cif(Path('./model/NiTiB19p.cif'))
    return b2, b19p


def generate_twinning_systems(b2, b19p, uv, l_a, lr_a, l_m, lr_m, ci_d, ci_p, r_am):
    """Generate twinning systems using the provided parameters."""
    b2_symops = [sym[:3, :3] for sym in b2.symmetry_operations()]
    b2_recsymops = [sym[:3, :3] for sym in b2.reciprocal_symmetry_operations()]

    twin_systems = niti_twinning(
        b2, b19p, uv, l_a, lr_a, l_m, lr_m, ci_d, ci_p, r_am,
        b2_symops, b2_recsymops, miller='no'
    )
    return twin_systems


def get_twinningdata_from_orientation(orientation_sample, euangles , twin_systems, epsilon, logger=None):
    """Extract twinning data based on orientation samples and twinning systems."""

    # Select twinning system
    twt = '114'
    phase = 'a'
    eps_tw = twin_systems[twt]['s'][0]

    ldir_css = [0, 0, 1]
    twinning_data = get_twinningdata(orientation_sample, euangles, ldir_css, twin_systems, twt, phase)

    # Calculate twin volume fraction
    twinning_data['Eps_tw'] = eps_tw
    twinning_data['twin_volfrac'] = epsilon / np.array(twinning_data['StrainLdirSymGl'])
    twinning_data['twin_volfrac'][np.where(twinning_data['twin_volfrac']>1)]=1.
    twinning_data['twin_volfrac'][np.where(twinning_data['twin_volfrac']<0)]=0.

    return twinning_data


def prepare_rows(twinning_data, orientation_sample,strain):
    """Prepares rows for DataFrame creation."""
    return [
        {
            'grain_id': gi,
            'n_x': n_css[0], 'n_y': n_css[1], 'n_z': n_css[2],
            'Schmid factor': SF,
            'Twin volume fraction': volfrac,
            'phi1_g': eu[0], 'PHI_g': eu[1], 'phi2_g': eu[2],
            'phi1_l': eul[0], 'PHI_l': eul[1], 'phi2_l': eul[2],
            'twinning_strain_xx': STR[0,0],
            'twinning_strain_yy': STR[1,1],
            'twinning_strain_zz': STR[2,2],
            'twinning_strain_xy': STR[0,1],
            'twinning_strain_yz': STR[1,2],
            'twinning_strain_zx': STR[2,0]

        }
        for gi, n_css, eu, eul, volfrac, SF,STR in zip(
            range(len(twinning_data['n_css'])),
            twinning_data['n_css'],
            orientation_sample,
            twinning_data['neweus'],
            twinning_data['twin_volfrac'],
            twinning_data['SF'],
            twinning_data[strain]
        )
    ]


def prepare_for_neper(cells, logger=None):
    """
    Prepares data for Neper and generates tessellations with lamellae.
    This involves running the Feret tool, reading results, creating auxiliary files,
    and running Neper twice to generate two tessellation files.

    Args:
        cells (list): List of `Cell` objects representing the simulation data.
        logger

    Returns:
        tuple: (small_segments, small_cells) - Processed segments and cells.
    """
    # Step 1: Run Feret code to get projection data
    step_start = time.perf_counter()
    run_feret_code()
    if logger:
        logger.info("Neper prep 1/8: small-scale Feret projection finished in %s.", format_duration(time.perf_counter() - step_start))

    # Step 2: Read Feret data
    step_start = time.perf_counter()
    small_a, small_b = read_feret_data("./data/feret_small")
    if logger:
        logger.info("Neper prep 2/8: Feret data loaded in %s.", format_duration(time.perf_counter() - step_start))

    # Step 3: Process the Feret data to extract small cell details
    step_start = time.perf_counter()
    small_cells, small_generators, small_radii, new_a, new_b = process_feret_data(small_a, small_b, cells)
    if logger:
        logger.info(
            "Neper prep 3/8: selected %s surviving cells in %s.",
            len(small_cells),
            format_duration(time.perf_counter() - step_start),
        )

    # Step 4: Write auxiliary files for Neper
    step_start = time.perf_counter()
    write_auxiliary_files(small_cells, small_generators, small_radii)
    if logger:
        logger.info("Neper prep 4/8: auxiliary files written in %s.", format_duration(time.perf_counter() - step_start))

    # Step 5: Create the first tessellation using Neper
    step_start = time.perf_counter()
    create_first_tessellation(small_generators, logger)
    if logger:
        logger.info("Neper prep 5/8: first tessellation created in %s.", format_duration(time.perf_counter() - step_start))

    # Step 6: Recompute lamellae based on new Feret data
    step_start = time.perf_counter()
    small_segments = recompute_lamellae(small_cells, new_a, new_b)
    if logger:
        logger.info("Neper prep 6/8: lamellae recomputed in %s.", format_duration(time.perf_counter() - step_start))

    # Step 7: Write additional files for Neper
    step_start = time.perf_counter()
    write_additional_files_for_neper(small_cells, small_segments)
    if logger:
        logger.info("Neper prep 7/8: lamellar Neper files written in %s.", format_duration(time.perf_counter() - step_start))

    # Step 8: Create the second tessellation using Neper
    step_start = time.perf_counter()
    create_second_tessellation(small_cells, logger)
    if logger:
        logger.info("Neper prep 8/8: second tessellation created in %s.", format_duration(time.perf_counter() - step_start))

    return small_segments, small_cells


def run_feret_code():
    """Runs the Feret code to generate Feret projections."""
    executable_path = './cpp/Feret_tiny'
    try:
        subprocess.run([executable_path, "./data/tessellation", "./data/normals"],
                       capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Error running Feret C++ code: {e.stderr}") from e


def read_feret_data(feret_file_path):
    """Reads Feret projection data from a file."""
    small_a, small_b = [], []
    with open(feret_file_path, 'r', encoding='utf-8') as feret_file:
        for line_number, line in enumerate(feret_file, start=1):
            values = line.split()
            if not values:
                continue
            if len(values) < 2:
                raise RuntimeError(
                    f"Invalid Feret row {line_number}: expected two columns."
                )
            try:
                point_a, point_b = float(values[0]), float(values[1])
            except ValueError as error:
                raise RuntimeError(
                    f"Invalid numeric value in Feret row {line_number}."
                ) from error
            if not math.isfinite(point_a) or not math.isfinite(point_b):
                raise RuntimeError(
                    f"Invalid Feret row {line_number}: values must be finite."
                )
            small_a.append(point_a)
            small_b.append(point_b)
    return small_a, small_b


def process_feret_data(small_a, small_b, cells):
    """Processes Feret data to extract small cells and their details."""
    if len(small_a) != len(small_b) or len(small_a) != len(cells):
        raise RuntimeError(
            "Feret result lengths do not match the cell collection: "
            f"left={len(small_a)}, right={len(small_b)}, cells={len(cells)}."
        )

    small_cells, small_generators, small_radii, new_a, new_b = [], [], [], [], []

    for i in range(len(small_a)):
        if small_a[i] != 0 and small_b[i] != 0:
            small_generators.append(cells[i].generator)
            small_radii.append(cells[i].radius)
            small_cells.append(cells[i])
            new_a.append(small_a[i])
            new_b.append(small_b[i])

    return small_cells, small_generators, small_radii, new_a, new_b


def write_auxiliary_files(small_cells, small_generators, small_radii):
    """Write auxiliary files ('seed', 'weight', 'ori2', 'lam_pos', etc.) for Neper."""
    with open("./data/seed", "w", encoding='utf-8') as file_seed, \
         open("./data/weight", "w", encoding='utf-8') as file_weight:
        for generator, radius in zip(small_generators, small_radii):
            x, y, z = generator
            file_seed.write(f"{x} {y} {z}\n")
            file_weight.write(f"{radius}\n")

    small_ori = [cell.orientation for cell in small_cells]

    with open("./data/ori2", "w", encoding='utf-8') as file_ori2, \
         open("./data/lam_pos", "w", encoding='utf-8') as file_pos:
        for i, ori in enumerate(small_ori):
            file_pos.write(f"{i + 1} start\n")
            file_ori2.write(f"{i + 1} file(cell{i + 1},des=euler-bunge:passive)\n")

    with open("./data/ori", "w", encoding='utf-8') as file_ori_tess:
        for eu in small_ori:
            file_ori_tess.write(f"{eu[0]} {eu[1]} {eu[2]}\n")

    with open("./data/small_normals", "w", encoding='utf-8') as small_normals_file:
        for i, cell in enumerate(small_cells):
            small_normals_file.write(f"{i + 1} {cell.twinning_normal[0]} {cell.twinning_normal[1]} {cell.twinning_normal[2]}\n")


def create_first_tessellation(small_generators, logger=None):
    """Create the first tessellation using Neper."""
    command1 = [
        "neper", "-T", "-n", str(len(small_generators)), "-morphooptiini",
        "coo:file(data/seed),weight:file(data/weight)",
        "-crysym", "cubic", "-morpho", "voronoi", "-ori", "file(data/ori,des=euler-bunge:passive)",
        "-oridescriptor", "euler-bunge:passive", "-o", "small"
    ]
    try:
        subprocess.run(command1, capture_output=True, text=True, check=True)
        shutil.move('small.tess', './data/small.tess')
        if logger:
            logger.info("Successfully created the .tess file for the original tessellation.")
    except subprocess.CalledProcessError as e:
        summary, tail_lines = summarize_subprocess_failure(e, "Neper original tessellation creation")
        if logger:
            logger.error("%s", summary)
            if logger.isEnabledFor(logging.DEBUG) and tail_lines:
                logger.debug("Neper original tessellation output tail:\n%s", "\n".join(tail_lines))
        raise RuntimeError(summary) from e


def recompute_lamellae(small_cells, new_a, new_b):
    """Recompute lamellae for the new Feret data."""
    small_segments = []
    for i, cell in enumerate(small_cells):
        new_seg = segment_lengths_in_subinterval(cell.lamellae, cell.a, cell.b, new_a[i], new_b[i])
        small_segments.append(new_seg)
    return small_segments


def format_lam_wid_widths(widths):
    """
    Format the segment widths of one cell for the Neper multiscale file 'lam_wid'.

    A cell with a single segment is written as ``w:0`` (as in the original
    code).  The padding is required: Neper stores the width index of a lamella
    only when the specification holds more than one width, and its flattening
    step copies these indices for every cell once the first cell has them.  A
    cell with one width next to a first cell with several then makes Neper
    crash (net_mtess_flatten_cell).  The zero width creates no lamella, because
    Neper stops after the first one, which already spans the cell.
    """
    text = ":".join(str(width) for width in widths)
    if len(widths) == 1:
        text += ":0"
    return text


def merge_thin_segments(segments, min_width=MIN_NEPER_SEGMENT_WIDTH, reps=NEPER_LAMELLA_REPS):
    """
    Merge the segments of one cell that Neper would not build as separate lamellae.

    Neper steps through the widths w_1..w_n from one end of the cell; after
    adding lamella k it stops if the remaining length is below reps * w_k
    (net_tess_lam_seed_set_lam), and it starts the list again if the widths end
    before the cell does.  The n widths therefore give exactly n lamellae only
    if they add up to the extent of the cell and, for every k < n, the widths
    after k are clearly longer than reps * w_k.  Two rules, applied until
    neither changes anything:

    1. A segment thinner than ``min_width`` joins its neighbours.  Labels
       alternate, so an interior segment has two neighbours with the same label
       and the three become one segment.
    2. If the widths after segment k add up to less than
       NEPER_REPS_SAFETY_FACTOR * reps * w_k, they are added to segment k.

    The total length is preserved; segments are never dropped.

    Args:
        segments (list): (width, label) tuples of one cell, in order.

    Returns:
        list: Merged (width, label) tuples.
    """
    merged = [[float(width), label] for width, label in segments]

    while len(merged) > 1:
        thin = next((i for i, (width, _) in enumerate(merged) if width < min_width), None)
        if thin is not None:
            if thin == 0:
                merged[1][0] += merged[0][0]
                del merged[0]
            elif thin == len(merged) - 1 or merged[thin - 1][1] != merged[thin + 1][1]:
                merged[thin - 1][0] += merged[thin][0]
                del merged[thin]
            else:
                merged[thin - 1][0] += merged[thin][0] + merged[thin + 1][0]
                del merged[thin:thin + 2]
            continue

        # Length of the cell that lies after each segment.
        remaining = [0.0] * len(merged)
        for k in range(len(merged) - 2, -1, -1):
            remaining[k] = remaining[k + 1] + merged[k + 1][0]
        absorbing = next(
            (
                k
                for k in range(len(merged) - 1)
                if remaining[k] < NEPER_REPS_SAFETY_FACTOR * reps * merged[k][0]
            ),
            None,
        )
        if absorbing is None:
            break
        merged[absorbing][0] += remaining[absorbing]
        del merged[absorbing + 1:]

    return [(width, label) for width, label in merged]


def write_additional_files_for_neper(small_cells, small_segments):
    """Write additional files for Neper, including 'cell' and 'lam_wid'."""
    if len(small_cells) != len(small_segments):
        raise RuntimeError(
            "Cannot write Neper inputs: cell and segment counts differ "
            f"({len(small_cells)} != {len(small_segments)})."
        )

    filtered_segments_per_cell = []

    for cell_index, segments in enumerate(small_segments, start=1):
        if not segments:
            raise RuntimeError(f"Cannot write Neper inputs: cell {cell_index} has no segments.")
        for width, label in segments:
            if not math.isfinite(width) or width <= 0:
                raise RuntimeError(
                    f"Cannot write Neper inputs: cell {cell_index} has an invalid segment width."
                )
            if label not in {"gap", "lamella"}:
                raise RuntimeError(
                    f"Cannot write Neper inputs: cell {cell_index} has unknown label '{label}'."
                )
        filtered_segments_per_cell.append(merge_thin_segments(segments))

    for i, cell in enumerate(small_cells):
        cell.runtime_metadata["neper_segments"] = [
            {"width": float(width), "label": label}
            for width, label in filtered_segments_per_cell[i]
        ]
        cell.runtime_metadata["neper_merged_segment_count"] = (
            len(small_segments[i]) - len(filtered_segments_per_cell[i])
        )
        file_name = f"./data/cell{i + 1}"
        with open(file_name, "w", encoding='utf-8') as file:
            for seg in filtered_segments_per_cell[i]:
                if seg[1] == "gap":
                    file.write(f"{cell.orientation[0] } {cell.orientation[1] } {cell.orientation[2] }\n")
                else:
                    file.write(
                        f"{cell.lamella_orientation[0] } {cell.lamella_orientation[1] } {cell.lamella_orientation[2] }\n")

    with open("./data/lam_wid", "w", encoding='utf-8') as file_wid:
        for i, cell in enumerate(small_cells):
            file_wid.write(f"{i + 1} ")
            widths = [seg[0] for seg in filtered_segments_per_cell[i]]
            file_wid.write(format_lam_wid_widths(widths))

            file_wid.write("\n")


def create_second_tessellation(small_cells, logger=None):
    """Create the second tessellation using Neper."""
    data_dir = os.path.join(os.getcwd(), 'data')
    original_directory = os.getcwd()
    os.chdir(data_dir)
    '''
    command2 = [
        "neper", "-T", "-n", f"{len(small_cells)}::from_morpho",
        f"file(data/small.tess)", "-morpho", "voronoi::lamellar(w=msfile(data/lam_wid),"
        f"v=msfile(data/small_normals),pos=msfile(data/lam_pos))",
        f"-ori", f"random::file(data/ori2,des=euler-bunge:passive)", "-oridescriptor", "euler-bunge:passive", "-o", "2scale"
    ]
    '''

    command2 = [
        "neper",
        "-T","-regularization","1",
        "-n", f"{len(small_cells)}::from_morpho",
        "-morphooptiini", f"file({os.path.join(data_dir, 'small.tess')})",
        "-morpho", f"voronoi::lamellar(w=msfile({os.path.join(data_dir, 'lam_wid')}),"
                   f"v=msfile({os.path.join(data_dir, 'small_normals')}),"
                   f"pos=msfile({os.path.join(data_dir, 'lam_pos')}),"
                   f"reps={NEPER_LAMELLA_REPS})",
        "-ori", f"random::file({os.path.join(data_dir, 'ori2')},des=euler-bunge:passive)",
        "-oridescriptor", "euler-bunge:passive", "-o", "2scale"
    ]

    try:
        _run_neper_second_tessellation(command2)
        if logger:
            logger.info("Successfully created the .tess file for the tessellation with lamellae.")
    except subprocess.CalledProcessError as e:
        summary, tail_lines = summarize_subprocess_failure(e, "Neper lamellar tessellation creation")
        if logger:
            logger.error("%s", summary)
            if logger.isEnabledFor(logging.DEBUG) and tail_lines:
                logger.debug("Neper lamellar tessellation output tail:\n%s", "\n".join(tail_lines))
        raise RuntimeError(summary) from e
    finally:
        os.chdir(original_directory)


def segment_lengths_in_subinterval(lamellae, a, b, c, d):
    """
    Generate segment lengths between given boundaries, clipped to a subinterval (c, d).

    Args:
        lamellae (list): List of Lamella objects to be processed.
        a (float): Left boundary of the interval.
        b (float): Right boundary of the interval.
        c (float): Start of the clipping subinterval.
        d (float): End of the clipping subinterval.

    Returns:
        list: List of tuples (segment_length, label) where label is either 'gap' or 'lamella'.
    """
    boundaries = [a]
    labels = ["gap"]  # The first segment is always a gap before the first lamella

    # Add lamella boundaries and labels
    for L in lamellae:
        boundaries.append(L.center - L.width)
        labels.append("lamella")  # The lamella itself
        boundaries.append(L.center + L.width)
        labels.append("gap")  # The space after the lamella

    boundaries.append(b)

    # Generate segment lengths and clip them to (c, d)
    segment_lengths = []
    for i in range(len(boundaries) - 1):
        seg_start, seg_end = boundaries[i], boundaries[i + 1]
        seg_label = labels[i]  # "lamella" or "gap"

        # Clip the segment to (c, d)
        clipped_start = max(seg_start, c)
        clipped_end = min(seg_end, d)
        clipped_length = clipped_end - clipped_start

        if clipped_length > 0:
            segment_lengths.append((clipped_length, seg_label))

    return segment_lengths


def save_simulation_results(cells, file_path, logger=None):
    """
    Save the simulation results as a JSON file.

    Args:
        cells (list): List of Cell objects representing the simulation results.
        file_path (str): Path to the output JSON file.
        logger (logging.Logger, optional): Logger for logging actions. Defaults to None.
    """
    logger = logger or logging.getLogger("Twinning")

    # Convert each Cell object to a dictionary
    cells_as_dicts = [cell_to_dict(cell) for cell in cells]

    # Write the dictionary to a JSON file
    with open(file_path, 'w') as json_file:
        json.dump(cells_as_dicts, json_file, indent=4)

    if logger:
        logger.info(f"Simulation results successfully saved to {file_path}.")
    return None


def check_precision(cells, segments, logger=None):
    result_dir = Path(os.getcwd()) / 'data'

    if len(cells) != len(segments):
        raise RuntimeError(
            "Cannot assess precision: cell and segment counts differ "
            f"({len(cells)} != {len(segments)})."
        )

    try:
        # Run Neper command
        command = ['neper', '-T', '-loadtess', '2scale.tess', '-statcell', 'vol']
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            cwd=result_dir,
        )

        if logger:
            logger.info("Neper volume analysis completed successfully.")
    except subprocess.CalledProcessError as e:
        summary, tail_lines = summarize_subprocess_failure(e, "Neper volume analysis")
        if logger:
            logger.error("%s", summary)
            if logger.isEnabledFor(logging.DEBUG) and tail_lines:
                logger.debug("Neper volume analysis output tail:\n%s", "\n".join(tail_lines))
        raise RuntimeError(summary) from e
    except Exception as e:
        if logger:
            logger.error(f"Error during Neper command execution: {e}")
        raise RuntimeError(f"Error during Neper command execution: {e}")

    effective_segments = []
    for cell, original_segments in zip(cells, segments):
        neper_segments = cell.runtime_metadata.get("neper_segments")
        if neper_segments is None:
            effective_segments.append(original_segments)
        else:
            effective_segments.append(
                [(segment["width"], segment["label"]) for segment in neper_segments]
            )

    # Read the volume data from file
    volume_file = result_dir / "2scale.stcell"
    with open(volume_file, "r", encoding="utf-8") as file_handle:
        volumes = [float(line) for line in file_handle if line.strip()]

    expected_volume_count = sum(len(cell_segments) for cell_segments in effective_segments)
    if len(volumes) != expected_volume_count:
        raise RuntimeError(
            "Cannot assess precision: Neper returned "
            f"{len(volumes)} cell volumes, expected {expected_volume_count}."
        )
    if any(not math.isfinite(volume) or volume < 0 for volume in volumes):
        raise RuntimeError("Cannot assess precision: Neper returned invalid cell volumes.")

    quotients = []
    index = 0  # Tracks position in the volume list

    for cell, cell_segments in zip(cells, effective_segments):
        cell_volumes = volumes[index:index + len(cell_segments)]
        index += len(cell_segments)
        total_volume = sum(cell_volumes)
        if total_volume <= 0:
            raise RuntimeError(
                f"Cannot assess precision: Neper volume for cell {cell.cid} is zero."
            )

        lamella_volume = 0.0
        for (_, label), volume in zip(cell_segments, cell_volumes):
            if label == "lamella":
                lamella_volume += volume

        quotients.append(abs((lamella_volume / total_volume) - cell.volume_fraction))

    # Plot the histogram
    figure, axes = plt.subplots()
    axes.hist(quotients, bins=20, edgecolor='k', alpha=0.7)
    axes.set_xlabel("Deviation from Target Lamellae Volume")
    axes.set_ylabel("Frequency")
    axes.set_title("Histogram of Lamellae Volume Accuracy")
    figure.savefig(result_dir / 'dev.png')
    plt.close(figure)
    if logger:
        logger.info("Accuracy histogram saved as %s.", result_dir / 'dev.png')

    return None


def convert_ndarray_to_list(data):
    """Helper function to convert ndarray to list if necessary."""
    if isinstance(data, np.ndarray):
        return data.tolist()
    return data


def cell_to_dict(cell):
    """
    Converts a Cell object to a dictionary format for serialization.

    Args:
        cell (Cell): The cell object to convert.

    Returns:
        dict: Dictionary representation of the cell object.
    """
    cell_dict = {
        'cid': cell.cid,
        'generator': convert_ndarray_to_list(cell.generator),  # Convert ndarray if present
        'radius': convert_ndarray_to_list(cell.radius),  # Convert ndarray if present
        'a': cell.a,
        'b': cell.b,
        'volume_fraction': cell.volume_fraction,
        'twinning_normal': convert_ndarray_to_list(cell.twinning_normal),  # Convert ndarray if present
        'twinning_strain':cell.twinning_strain,
        'twinning_propensity': cell.twinning_propensity,
        'volume_function_approximation': convert_ndarray_to_list(cell.volume_function_approximation),  # Convert ndarray if present
        'volume': cell.volume,
        'is_inner': cell.is_inner,
        'twinning_threshold': cell.twinning_threshold,
        'min_distance_among_lamellae': cell.min_distance_among_lamellae,
        'min_distance_from_endpoints': cell.min_distance_from_endpoints,
        'min_lamellae_width': cell.min_lamellae_width,
        'max_lamellae_width': cell.max_lamellae_width,
        'growth_rates': convert_ndarray_to_list(cell.growth_rates),  # Convert ndarray if present
        'orientation': convert_ndarray_to_list(cell.orientation),  # Convert ndarray if present
        'lamella_orientation': convert_ndarray_to_list(cell.lamella_orientation),  # Convert ndarray if present
        'lamellae': [lamella_to_dict(lamella) for lamella in cell.lamellae],  # Assuming you also want to convert lamellae to dicts
        'runtime_metadata': cell.runtime_metadata,
    }
    return cell_dict


def lamella_to_dict(lamella):
    """
    Converts a Lamella object to a dictionary format.

    Args:
        lamella (Lamella): The lamella object to convert.

    Returns:
        dict: Dictionary representation of the lamella object.
    """
    return {
        'center': lamella.center,
        'width': lamella.width,
        'volume': lamella.volume
    }
