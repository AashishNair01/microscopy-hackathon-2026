# Push and pull single atoms of the frames at room temperature along z and record
# how the energy and the force on them change. One atom at a time is moved away from
# its position in the frame, below and above it. There are two kinds of scan, one
# per run (--mode):
#   rigid     all other atoms stay where they are, nothing relaxes. One evaluation
#             of the model per height, the default
#   relaxed   after every step of the moved atom its neighbours relax for a few
#             steps. The moved atom itself is held at its x, y and its new z, and
#             the atoms further away than RELAX_RADIUS are held too, so the sheet
#             cannot follow the atom as a whole. The scan starts at the position in
#             the frame, where the neighbours first get a longer relaxation, and
#             walks from there upwards and, from the same start, downwards, each
#             step continuing from the relaxed positions of the step before.
# The energy is given relative to the unmoved, unrelaxed frame in both scans, so the
# relaxed curve lies below the rigid one. The force is the z-component of the force
# on the moved atom, so a negative force at a positive displacement pulls the atom
# back.
#
# Scanning every atom takes far too long, an evaluation is one of the whole frame.
# So only a sample of every frame is scanned, a few atoms of every region:
#   regular C   C atoms in an intact piece of the hexagonal lattice: three C
#               neighbours at about 1.42 Å and 120°, and no edge, no Si and no
#               defect within REGULAR_RADIUS. ATOMS_PER_REGION of them
#   edge C      C atoms with only one or two bonds, the rims of the holes.
#               ATOMS_PER_REGION of them
#   Si          all Si atoms
# The C atoms of a region are spread over the frame, so every hole and every intact
# patch has some. No atom is taken within FUSED_VICINITY of a fused atom, one that
# is closer than DISTANCE_TOLERANCE to another atom: no two atoms can be that
# close, the model has a false minimum there. Two atoms closer than
# UNPHYSICAL_DISTANCE are an unphysical pair: they are inside the barrier of that
# false minimum, far closer than any bond. No atom is taken within
# UNPHYSICAL_VICINITY of an atom of such a pair, the pair itself included: its curve
# would show the way out of the pair instead of the sheet.
# Both kinds of scan take the same atoms.
#
# Input is data/simulation/thermal_equilibration_s0/frames_all.xyz. Output goes to
# data/simulation/atom_pulling/, one file per scan: frame_<number>_rigid.npz and
# frame_<number>_relaxed.npz, with one row per atom, in the atom order of the frame.
# The rows of the atoms that are not scanned hold NaN:
#   displacement      (heights,)         Å, relative to the position in the frame
#   energy            (atoms, heights)   eV, relative to the unmoved frame
#   force             (atoms, heights)   eV/Å, along z, on the moved atom
#   energy_reference  ()                 eV, energy of the unmoved frame
#   numbers, positions, cell             the frame itself
#   candidate         (atoms,)           region of every atom: 0 none, 1 regular C, 2 edge C, 3 Si
#   region            (atoms,)           the same for the sampled atoms, 0 for all others
#   fused             (atoms,)           atoms closer than DISTANCE_TOLERANCE to another atom
#   unphysical        (atoms,)           atoms closer than UNPHYSICAL_DISTANCE to another atom, the unphysical pairs
#   done              (atoms,)           atoms whose curve is there
# and only in the relaxed file:
#   residual_force    (atoms, heights)   eV/Å, largest force left on a relaxing atom
#   relax_steps, relax_start_steps, relax_fmax, relax_radius    the settings
# The plots go to plots/scans/: curve_<number>.png with the curves of every region,
# both kinds of scan together if both are there, and sample_<number>.png with the
# regions and the sampled atoms in the frame. The terminal lists where the energy
# minima are.
# The model works in single precision, so the total energy of a frame, and with it
# every point of an energy curve, is only exact to about 1 meV. The forces are not
# affected.
#
# An evaluation takes about 30 ms for 2000 atoms. The rigid scan needs one per
# height, about 3 s per atom and 2 min per frame. The relaxed scan needs up to
# RELAX_STEPS + 1 per height, about 19 s per atom and 12 min per frame. The files
# are written every few minutes and when the script is stopped, and the next run
# continues after the last finished atom. A finished scan is only plotted again. A
# larger --atoms-per-region adds atoms to a scan. Delete a file to scan it again.
#
# Example:
#   python scripts/run_scans.py
#   python scripts/run_scans.py --mode relaxed
#   python scripts/run_scans.py --frame 3 --atoms-per-region 20
#   python scripts/run_scans.py --frame 3 --range 2 --step 0.2 --output data/simulation/atom_pulling_short
#   python scripts/run_scans.py --plot-only
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")           # the plots are only saved, so no display is needed
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.data import chemical_symbols, covalent_radii
from ase.geometry import find_mic
from ase.io import read
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from tqdm import tqdm

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from utils.models import load_flashcart

INPUT = ROOT / "data" / "simulation" / "thermal_equilibration_s0" / "frames_all.xyz"
OUTPUT = ROOT / "data" / "simulation" / "atom_pulling"
PLOTS = ROOT / "plots" / "scans"

# the model the frames were relaxed and equilibrated with
FLASHCART_MODEL = ROOT / "models" / "flashcart_mad-pet" / "i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s0"

# the model only sees atoms within 5 Å, so at the ends of the scan an atom of a flat
# sheet has left all its neighbours behind
SCAN_RANGE = 5.0                # Å, the atom is moved this far below and above its position
SCAN_STEP = 0.1                 # Å
# a height that would put the moved atom this close to another atom is left out: at
# zero distance the direction between two atoms is undefined, which trips a
# device-side assert in the model
MIN_DISTANCE = 0.01             # Å
SKIN = 0.5                      # Å, the neighbour list is kept until an atom has moved SKIN / 2
SAVE_INTERVAL = 300             # s between two writes of the file of a scan

# the regions the scanned atoms are taken from
DISTANCE_TOLERANCE = 0.3        # Å, two atoms closer than this in 3D are fused
FUSED_VICINITY = 5.0            # Å, no atom is scanned this close to a fused atom
# the model has its barrier towards the false minimum of two C atoms at about 0.7 Å:
# closer than that it pulls them together. The fused atoms are among these pairs
UNPHYSICAL_DISTANCE = 0.7       # Å, two atoms closer than this in 3D are an unphysical pair
UNPHYSICAL_VICINITY = 1.5       # Å, no atom is scanned this close to an atom of an unphysical pair
# two atoms closer than this are bonded. 1.9 Å lies in the gap between first and
# second neighbours of C, as in analyze_statistics.py. Bonds to Si are longer
BOND_CUTOFFS = {("C", "C"): 1.9, ("C", "Si"): 2.2, ("Si", "Si"): 2.6}      # Å
IDEAL_LENGTH = 1.42             # Å, C-C bond of flat graphene
LENGTH_TOLERANCE = 0.1          # Å, the bonds of a regular C atom are this close to IDEAL_LENGTH
IDEAL_ANGLE = 120.0             # degrees
ANGLE_TOLERANCE = 10.0          # degrees, the bond angles of a regular C atom are this close to IDEAL_ANGLE
REGULAR_RADIUS = 5.0            # Å, around a regular C atom all atoms are C with three C neighbours
ATOMS_PER_REGION = 10           # C atoms scanned per region and frame
REGULAR, EDGE, SI = 1, 2, 3     # the regions as they are written to the files, 0 is none
REGIONS = {REGULAR: "regular C", EDGE: "edge C", SI: "Si"}

# the relaxed scan. A step of the moved atom is small, so a few steps let the
# neighbours follow it. The frames are mean positions at 300 K and not a minimum of
# the energy, so the neighbours first get a longer relaxation around the unmoved atom.
# Without it they would keep relaxing towards that minimum during the scan, which
# tilts the curve
RELAX_STEPS = 5                 # optimizer steps after every step of the moved atom
RELAX_START_STEPS = 30          # optimizer steps before the scan, with the atom at its position in the frame
RELAX_FMAX = 0.05               # eV/Å, a relaxation ends early below this force on every relaxing atom
RELAX_RADIUS = 5.0              # Å, the atoms within this distance of the moved atom relax

# the two kinds of scan, their name in the plots and their colour in curve_<number>.png
MODES = {"rigid": "without relaxation", "relaxed": "with relaxation"}
MODE_COLORS = {"rigid": "#257de0", "relaxed": "#f47230"}
# the regions have their colours in sample_<number>.png, where there are no scans
REGION_COLORS = {REGULAR: "#257de0", EDGE: "#f47230", SI: "#00b894"}
GRAY = "#666666"                # legend entries that stand for both scans
REFERENCE = "#c2c2c2"           # reference lines
NEUTRAL = "#efefef"             # atoms of no region
OUTLINE = "#555555"             # thin outline, keeps the pale atoms visible on white
SAMPLED_OUTLINE = "#191919"     # heavy outline marks the sampled atoms


class EnergyAndForces(Calculator):
    """Wraps a FlashCart calculator so that every evaluation gives energy and forces.
    FlashCart only keeps the properties of its last call, and an ASE optimizer asks
    for forces and energy one after the other, which would evaluate the model twice
    for every step."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, calc):
        super().__init__()
        self.calc = calc

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calc.calculate(atoms, ["energy", "forces"], system_changes)
        self.results = dict(self.calc.results)


def scan_heights(scan_range, step):
    """Displacements in Å from -scan_range to +scan_range, in ascending order. Zero
    is one of them. The range is rounded to a whole number of steps."""
    n = round(scan_range / step)
    return np.arange(-n, n + 1) * step


def close_atoms(atoms, distance):
    """Return which atoms have another atom closer than distance in Å in 3D, as a
    bool array."""
    i = neighbor_list("i", atoms, distance)
    close = np.zeros(len(atoms), dtype=bool)
    close[i] = True
    return close


def within(atoms, marked, radius):
    """Return which atoms are closer than radius in Å to one of the atoms marked in
    a bool array, or are marked themselves. As a bool array."""
    i, j = neighbor_list("ij", atoms, radius)
    near = marked.copy()
    near[i[marked[j]]] = True
    return near


def find_regions(atoms):
    """Return the region of every atom as an int array: REGULAR for the C atoms of
    an intact piece of the hexagonal lattice, EDGE for the C atoms with one or two
    bonds, SI for the Si atoms and 0 for all others. The atoms within FUSED_VICINITY
    of a fused atom are of no region."""
    is_c = atoms.numbers == 6
    i, j, length, vector = neighbor_list("ijdD", atoms, BOND_CUTOFFS)
    # the bonds of one atom next to each other
    order = np.argsort(i, kind="stable")
    i, j, length, vector = i[order], j[order], length[order], vector[order]
    bonds = np.bincount(i, minlength=len(atoms))
    # a C atom of the lattice has three neighbours, all of them C
    lattice = is_c & (bonds == 3) & (np.bincount(i[is_c[j]], minlength=len(atoms)) == 3)

    # regular: the three bonds have the length and the angles of graphene
    regular = lattice.copy()
    centers = np.flatnonzero(lattice)
    first = np.searchsorted(i, centers)
    three = first[:, None] + np.arange(3)
    unit = vector[three] / length[three][:, :, None]
    cosine = np.stack([(unit[:, a] * unit[:, b]).sum(axis=1) for a, b in ((0, 1), (0, 2), (1, 2))], axis=1)
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    regular[centers] = (
        (np.abs(length[three] - IDEAL_LENGTH) <= LENGTH_TOLERANCE).all(axis=1)
        & (np.abs(angle - IDEAL_ANGLE) <= ANGLE_TOLERANCE).all(axis=1)
    )
    # and the lattice goes on around them: no edge, no Si, no other defect nearby
    regular &= ~within(atoms, ~lattice, REGULAR_RADIUS)

    regions = np.zeros(len(atoms), dtype=np.int8)
    regions[is_c & (bonds >= 1) & (bonds <= 2)] = EDGE
    regions[regular] = REGULAR
    regions[atoms.numbers == 14] = SI
    regions[within(atoms, close_atoms(atoms, DISTANCE_TOLERANCE), FUSED_VICINITY)] = 0
    return regions


def sample_atoms(atoms, candidates, n, seed):
    """Choose the atoms to scan from the regions of find_regions: all Si atoms, and n
    C atoms of each of the other regions, or all if there are fewer. No atom within
    UNPHYSICAL_VICINITY of an atom of an unphysical pair is among them, Si or C.
    Returns the region of the chosen atoms as an int array, 0 for all others.

    The C atoms of a region are spread over the frame: the first one is drawn at
    random, from seed, a list of ints, and every further one is the candidate
    furthest in x and y from those already chosen. So the same seed gives the same
    atoms, and a larger n the same atoms and some more."""
    excluded = within(atoms, close_atoms(atoms, UNPHYSICAL_DISTANCE), UNPHYSICAL_VICINITY)
    sampled = np.zeros_like(candidates)
    sampled[candidates == SI] = SI
    for region in (REGULAR, EDGE):
        pool = np.flatnonzero(candidates == region)
        usable = ~excluded[pool]
        if np.count_nonzero(usable) > n:
            in_plane = atoms.positions[pool].copy()
            in_plane[:, 2] = 0.0
            distance = lambda k: find_mic(in_plane - in_plane[k], atoms.cell, atoms.pbc)[1]
            chosen = [int(np.random.default_rng([*seed, region]).integers(len(pool)))]
            nearest = distance(chosen[0])
            # an atom that is too close to an unphysical pair keeps its place among
            # the chosen but does not count. So all other atoms are the same as
            # without it, and one more is chosen in its place
            while np.count_nonzero(usable[chosen]) < n:
                chosen.append(int(np.argmax(nearest)))
                nearest = np.minimum(nearest, distance(chosen[-1]))
            pool = pool[chosen]
        sampled[pool] = region
    sampled[excluded] = 0
    return sampled


def blocked_heights(atoms, displacement):
    """Return which displacements would put an atom closer than MIN_DISTANCE to
    another atom, as a bool array of shape (atoms, heights). That only happens to
    two atoms that lie exactly above each other."""
    blocked = np.zeros((len(atoms), len(displacement)), dtype=bool)
    # only an atom at the same x and y can be met on the way along z
    projected = atoms.copy()
    projected.positions[:, 2] = 0.0
    i, j, in_plane = neighbor_list("ijd", projected, MIN_DISTANCE)
    if len(i) > 0:
        height = find_mic(atoms.positions[j] - atoms.positions[i], atoms.cell, atoms.pbc)[0][:, 2]
        for atom, distance, dz in zip(i, in_plane, height):
            blocked[atom] |= np.hypot(distance, dz - displacement) < MIN_DISTANCE
    return blocked


def calculate_curve(atoms, calc, atom_idx, displacement, blocked=None):
    """Move one atom along z by each of the displacements in Å while all other atoms
    stay fixed. Return the total energy in eV and the z-component of the force on
    the moved atom in eV/Å, two arrays with one value per displacement. Displacements
    marked in the bool array blocked are not evaluated and give NaN. The atoms are
    left as they were."""
    energy = np.full(len(displacement), np.nan)
    force = np.full(len(displacement), np.nan)
    z = atoms.positions[atom_idx, 2]
    # the first evaluation builds the neighbour list for these atoms. After that
    # only positions change, so the calculator may keep the list while the atom is
    # within SKIN / 2 of where the list was built
    changes = None
    try:
        for n, dz in enumerate(displacement):
            if blocked is not None and blocked[n]:
                continue
            atoms.positions[atom_idx, 2] = z + dz
            # FlashCart only keeps the properties of its last call, so ask for
            # energy and forces together
            if changes is None:
                calc.calculate(atoms, ["energy", "forces"])
                changes = ["positions"]
            else:
                calc.calculate(atoms, ["energy", "forces"], changes)
            energy[n] = calc.results["energy"]
            force[n] = calc.results["forces"][atom_idx, 2]
    finally:
        atoms.positions[atom_idx, 2] = z
    return energy, force


def calculate_relaxed_curve(
    atoms, calc, atom_idx, displacement, blocked=None,
    relax_steps=RELAX_STEPS, relax_start_steps=RELAX_START_STEPS, relax_fmax=RELAX_FMAX, relax_radius=RELAX_RADIUS,
):
    """Move one atom along z by each of the displacements in Å and let its neighbours
    relax after every step. The moved atom is held where it is put, and so are the
    atoms further than relax_radius in Å from its position in the given structure.
    The others relax for relax_start_steps optimizer steps around the unmoved atom,
    and then for relax_steps after every step of the atom, or until no force on them
    is above relax_fmax in eV/Å. The atom walks from zero upwards and, from the same
    relaxed start, downwards, and every step continues from the positions of the step
    before. Return the total energy in eV, the z-component of the force on the moved
    atom in eV/Å and the largest force left on a relaxing atom in eV/Å, three arrays
    with one value per displacement. Displacements marked in the bool array blocked
    are not evaluated and give NaN. The given atoms are not changed."""
    energy = np.full(len(displacement), np.nan)
    force = np.full(len(displacement), np.nan)
    residual = np.full(len(displacement), np.nan)

    relaxed = atoms.copy()
    distance = find_mic(atoms.positions - atoms.positions[atom_idx], atoms.cell, atoms.pbc)[1]
    free = distance <= relax_radius
    free[atom_idx] = False
    relaxed.set_constraint(FixAtoms(mask=~free))
    relaxed.calc = EnergyAndForces(calc)
    z = atoms.positions[atom_idx, 2]

    def relax(steps):
        # a new optimizer every time: the atom has moved since the last one, so
        # what that one learned about the last steps does not hold any more
        FIRE(relaxed, logfile=None).run(fmax=relax_fmax, steps=steps)
        # the optimizer has already evaluated the positions it ends at, so this
        # only reads the result. The forces of the calculator are the forces
        # without the constraint, which is what the held atom feels
        relaxed.get_potential_energy()
        results = relaxed.calc.results
        left = np.linalg.norm(results["forces"][free], axis=1).max() if free.any() else 0.0
        return results["energy"], results["forces"][atom_idx, 2], left

    relax(relax_start_steps)
    start = relaxed.get_positions()

    # away from zero in both directions
    up = np.flatnonzero(displacement >= 0)
    down = np.flatnonzero(displacement < 0)
    for branch in (up[np.argsort(displacement[up])], down[np.argsort(-displacement[down])]):
        relaxed.set_positions(start, apply_constraint=False)
        for n in branch:
            if blocked is not None and blocked[n]:
                continue
            relaxed.positions[atom_idx, 2] = z + displacement[n]
            energy[n], force[n], residual[n] = relax(relax_steps)
    return energy, force, residual


def load(path):
    """Return the arrays of the file of a scan as a dict."""
    with np.load(path) as file:
        return {key: file[key] for key in file.files}


def save(data, path):
    """Write the arrays of a scan. The file is written under another name first, so
    stopping the script in the middle of a write leaves the last complete file."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        # most rows are NaN, the atoms that are not scanned
        np.savez_compressed(file, **data)
    temporary.replace(path)


def read_scan(path, atoms, displacement, settings):
    """Return the arrays of the file of a scan as a dict, or None if there is no
    file yet. A file of another structure, with other heights or with other
    settings of the relaxation is an error, it cannot be continued."""
    if not path.is_file():
        return None
    data = load(path)
    same = (
        data["displacement"].shape == displacement.shape and np.allclose(data["displacement"], displacement)
        and np.array_equal(data["numbers"], atoms.numbers) and np.allclose(data["positions"], atoms.positions)
        and all(key in data and np.isclose(data[key], value) for key, value in settings.items())
    )
    if not same:
        raise SystemExit(f"{path} holds a scan with other heights, with other settings or of another structure. Delete it or choose another --output")
    return data


def scan_frame(atoms, calc, displacement, path, mode, settings, candidates, sampled, data=None):
    """Scan the sampled atoms of a frame and write the curves to path. mode is
    "rigid" or "relaxed", settings are the keyword arguments of
    calculate_relaxed_curve for the relaxed scan. candidates and sampled are the
    regions of the atoms as find_regions and sample_atoms return them. data are the
    arrays of an unfinished scan of this frame, as read_scan returns them, to
    continue it. Returns the arrays of the file as a dict."""
    atoms = atoms.copy()
    atoms.set_constraint()
    # the moved atom must not come near the periodic images of the sheet along z
    reach = np.ptp(atoms.positions[:, 2]) + 2 * np.abs(displacement).max() + calc.model.r_max
    if atoms.pbc[2] and reach >= atoms.cell[2, 2]:
        raise ValueError(f"a scan over ±{np.abs(displacement).max():.1f} Å does not fit into the box height of {atoms.cell[2, 2]:.1f} Å")

    if data is None:
        # both kinds of scan refer to the frame as it is, without any relaxation
        calc.calculate(atoms, ["energy", "forces"])
        data = {
            "displacement": displacement,
            "energy": np.full((len(atoms), len(displacement)), np.nan),
            "force": np.full((len(atoms), len(displacement)), np.nan),
            "energy_reference": np.array(calc.results["energy"]),
            "numbers": atoms.numbers.copy(),
            "positions": atoms.positions.copy(),
            "cell": np.array(atoms.cell),
            "done": np.zeros(len(atoms), dtype=bool),
        }
        if mode == "relaxed":
            data["residual_force"] = np.full((len(atoms), len(displacement)), np.nan)
            data.update({key: np.array(value) for key, value in settings.items()})
    # the sample of this run. The curves of atoms of an earlier, other sample stay
    # in the file, but only the atoms of this one are plotted
    data["candidate"] = candidates
    data["region"] = sampled
    data["fused"] = close_atoms(atoms, DISTANCE_TOLERANCE)
    data["unphysical"] = close_atoms(atoms, UNPHYSICAL_DISTANCE)

    todo = np.flatnonzero((sampled > 0) & ~data["done"])
    n_sampled = np.count_nonzero(sampled)
    if len(todo) < n_sampled:
        print(f"  continuing {path.name}: {n_sampled - len(todo)} of {n_sampled} atoms are done")
    blocked = blocked_heights(atoms, displacement)
    if blocked[todo].any():
        print(f"  {np.count_nonzero(blocked[todo])} heights would put two atoms on top of each other, they are left out")

    start = last_save = time.perf_counter()
    try:
        with tqdm(todo, total=n_sampled, initial=n_sampled - len(todo), unit="atom", desc=f"  {mode}") as progress:
            for atom in progress:
                if mode == "rigid":
                    energy, force = calculate_curve(atoms, calc, atom, displacement, blocked[atom])
                else:
                    energy, force, data["residual_force"][atom] = calculate_relaxed_curve(atoms, calc, atom, displacement, blocked[atom], **settings)
                data["energy"][atom] = energy - data["energy_reference"]
                data["force"][atom] = force
                data["done"][atom] = True
                if time.perf_counter() - last_save > SAVE_INTERVAL:
                    save(data, path)
                    last_save = time.perf_counter()
    finally:
        # also when the script is stopped or fails: an atom is only marked as done
        # once its whole curve is there
        save(data, path)
    print(f"  {len(todo)} atoms in {(time.perf_counter() - start) / 60:.1f} min")
    return data


def scanned_atoms(data):
    """Return which atoms of the sample of a scan have a curve, as a bool array."""
    return (data["region"] > 0) & data["done"]


def mode_label(mode, data):
    """Name of a scan for a legend, with the settings of the relaxation."""
    if mode == "relaxed":
        return f"{MODES[mode]} ({int(data['relax_steps'])} steps per height, atoms within {float(data['relax_radius']):g} Å)"
    return f"{MODES[mode]} (all other atoms fixed)"


def print_sample(candidates, sampled, fused, unphysical):
    """Print how many atoms of every region are scanned, and how many atoms are fused
    and in an unphysical pair, given as two bool arrays."""
    counts = ", ".join(
        f"{np.count_nonzero(sampled == region)} of {np.count_nonzero(candidates == region)} {name}"
        for region, name in REGIONS.items()
    )
    print(f"  sample: {counts}. {np.count_nonzero(fused)} fused atoms, {np.count_nonzero(unphysical & ~fused)} more in unphysical pairs")


def print_minima(scans):
    """Print where the energy minima of the scans are, for every region. In a frame
    at equilibrium they are at zero, the position of the atom in the frame."""
    for mode, data in scans.items():
        displacement = data["displacement"]
        for region, name in REGIONS.items():
            energy = data["energy"][scanned_atoms(data) & (data["region"] == region)]
            if len(energy) == 0:
                continue
            minima = displacement[np.nanargmin(energy, axis=1)]
            # within one step of zero, with some room for the rounding of the heights
            near = np.abs(minima) <= 1.01 * np.diff(displacement).max()
            print(
                f"  {MODES[mode]:18s} {name:9s} ({len(minima):2d} atoms): minimum of the median curve at {displacement[np.nanargmin(np.nanmedian(energy, axis=0))]:+.2f} Å, "
                f"of the single atoms between {minima.min():+.2f} and {minima.max():+.2f} Å, {np.count_nonzero(near)} of them within one step of zero"
            )


def plot_curves(frame, scans, path):
    """Energy and force of every scanned atom of a frame against its displacement,
    the scans of the frame on top of each other. One column per region."""
    regions = [region for region in REGIONS if any((scanned_atoms(data) & (data["region"] == region)).any() for data in scans.values())]
    rows = (("energy", "Energy relative to the unmoved, unrelaxed frame (eV)"), ("force", "Force on the atom along z (eV/Å)"))

    fig, axes = plt.subplots(
        2, len(regions), sharex=True, sharey="row", squeeze=False,
        figsize=(1.4 + 5.2 * len(regions), 8.8), layout="constrained",
    )
    halo = [patheffects.Stroke(linewidth=4.5, foreground="white"), patheffects.Normal()]
    for row, (key, label) in enumerate(rows):
        low, high = [], []
        for ax, region in zip(axes[row], regions):
            ax.axhline(0.0, color=REFERENCE, lw=0.8, zorder=0)
            ax.axvline(0.0, color=REFERENCE, lw=0.8, zorder=0)
            curves = {mode: data[key][scanned_atoms(data) & (data["region"] == region)] for mode, data in scans.items()}
            curves = {mode: values for mode, values in curves.items() if len(values) > 0}
            # one thin line per atom
            for mode, values in curves.items():
                displacement = scans[mode]["displacement"]
                segments = np.stack([np.broadcast_to(displacement, values.shape), values], axis=-1)
                ax.add_collection(LineCollection(segments, colors=MODE_COLORS[mode], linewidths=0.7, alpha=0.45))
            # the medians on top of all atoms, with a white edge to stand out from them
            for mode, values in curves.items():
                displacement = scans[mode]["displacement"]
                median = np.nanmedian(values, axis=0)
                ax.plot(displacement, median, color=MODE_COLORS[mode], lw=2, path_effects=halo, zorder=3)
                if key == "energy":
                    lowest = np.nanargmin(median)
                    ax.plot(displacement[lowest], median[lowest], ls="", marker="o", ms=8, mfc=MODE_COLORS[mode], mec="white", mew=1.5, zorder=4)
                # the axis shows the middle 90 % of the atoms at every height. An
                # atom that runs into a neighbour on the way reaches values far
                # above all others, which would flatten the rest of the plot
                band = np.nanpercentile(values, [5, 95], axis=0)
                low.append(np.nanmin(band[0]))
                high.append(np.nanmax(band[1]))
            ax.grid(axis="y", color="#e7e7e7", lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            if key == "energy":
                counts = {mode: len(values) for mode, values in curves.items()}
                if len(set(counts.values())) == 1:
                    count = f"{next(iter(counts.values()))} atoms"
                else:
                    count = ", ".join(f"{n} {mode}" for mode, n in counts.items()) + " atoms"
                ax.set_title(f"{REGIONS[region]} ({count})", loc="left")
            else:
                ax.set_xlabel("Displacement along z (Å)")
        margin = 0.1 * (max(high) - min(low)) if max(high) > min(low) else 1.0
        axes[row, 0].set(ylim=(min(low) - margin, max(high) + margin), ylabel=label)
    heights = np.concatenate([data["displacement"] for data in scans.values()])
    axes[0, 0].set_xlim(heights.min(), heights.max())

    handles = [Line2D([], [], color=MODE_COLORS[mode], lw=2, label=mode_label(mode, data)) for mode, data in scans.items()] + [
        Line2D([], [], color=GRAY, lw=0.7, label="one atom"),
        Line2D([], [], color=GRAY, lw=2, label="median of the atoms"),
        Line2D([], [], ls="", marker="o", ms=8, mfc=GRAY, mec="white", mew=1.5, label="minimum of the median"),
    ]
    # below the plots, where no curve can run through it
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle(f"Frame {frame}: one atom moved along z", x=0.01, ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sample(frame, data, path):
    """The frame seen from above: the regions, and the atoms that are scanned."""
    numbers = data["numbers"]
    positions = data["positions"]
    candidate = data["candidate"]
    sampled = data["region"]

    fig, ax = plt.subplots(figsize=(9.2, 9.6), layout="constrained")
    # all atoms, tinted with the colour of their region. Circles in data units, so
    # they keep their size when zooming
    tint = lambda color: tuple(0.3 * np.array(to_rgb(color)) + 0.7)
    colors = np.array([to_rgb(NEUTRAL)] + [tint(REGION_COLORS[region]) for region in REGIONS])[candidate]
    size = 1.6 * covalent_radii[numbers]
    ax.add_collection(EllipseCollection(
        size, size, 0, units="xy", offsets=positions[:, :2], offset_transform=ax.transData,
        facecolors=colors, edgecolors=OUTLINE, linewidths=0.3,
    ))
    # the scanned atoms larger, in the full colour, with a heavy outline
    chosen = np.flatnonzero(sampled > 0)
    size = np.full(len(chosen), 2.4)
    ax.add_collection(EllipseCollection(
        size, size, 0, units="xy", offsets=positions[chosen, :2], offset_transform=ax.transData,
        facecolors=[REGION_COLORS[region] for region in sampled[chosen]], edgecolors=SAMPLED_OUTLINE, linewidths=1.2, zorder=3,
    ))
    # the fused atoms and the zone around them that no scanned atom is taken from
    fused = np.flatnonzero(data["fused"])
    ax.add_collection(EllipseCollection(
        np.full(len(fused), 2 * FUSED_VICINITY), np.full(len(fused), 2 * FUSED_VICINITY), 0, units="xy",
        offsets=positions[fused, :2], offset_transform=ax.transData,
        facecolors="none", edgecolors=SAMPLED_OUTLINE, linewidths=1.0, linestyles="--", zorder=4,
    ))
    ax.plot(positions[fused, 0], positions[fused, 1], ls="", marker="x", ms=7, mew=1.5, color=SAMPLED_OUTLINE, zorder=5)
    # the other unphysical pairs and their smaller zone. A file written before
    # these were left out does not list them
    unphysical = np.flatnonzero(data["unphysical"] & ~data["fused"]) if "unphysical" in data else []
    ax.add_collection(EllipseCollection(
        np.full(len(unphysical), 2 * UNPHYSICAL_VICINITY), np.full(len(unphysical), 2 * UNPHYSICAL_VICINITY), 0, units="xy",
        offsets=positions[unphysical, :2], offset_transform=ax.transData,
        facecolors="none", edgecolors=SAMPLED_OUTLINE, linewidths=1.0, linestyles="--", zorder=4,
    ))
    ax.plot(positions[unphysical, 0], positions[unphysical, 1], ls="", marker="+", ms=7, mew=1.5, color=SAMPLED_OUTLINE, zorder=5)

    cell = data["cell"].diagonal()
    ax.set(xlim=(-3, cell[0] + 3), ylim=(-3, cell[1] + 3), xlabel="x (Å)", ylabel="y (Å)", aspect="equal")
    ax.set_title(f"Frame {frame}: the regions and the atoms that are scanned", loc="left")

    marker = dict(ls="", marker="o")
    handles = []
    for region, name in REGIONS.items():
        label = f"{name}: {np.count_nonzero(sampled == region)} of {np.count_nonzero(candidate == region)} scanned"
        handles.append(Line2D([], [], ms=9, mfc=REGION_COLORS[region], mec=SAMPLED_OUTLINE, mew=1.2, label=label, **marker))
    for region, name in REGIONS.items():
        if np.any((candidate == region) & (sampled == 0)):
            handles.append(Line2D([], [], ms=6, mfc=tint(REGION_COLORS[region]), mec=OUTLINE, mew=0.3, label=f"{name}, not scanned", **marker))
    handles.append(Line2D([], [], ms=6, mfc=NEUTRAL, mec=OUTLINE, mew=0.3, label="atoms of no region", **marker))
    if len(fused) > 0:
        handles.append(Line2D([], [], ls="", marker="x", ms=7, mew=1.5, color=SAMPLED_OUTLINE, label=f"fused atoms, nothing scanned within {FUSED_VICINITY:g} Å"))
    if len(unphysical) > 0:
        handles.append(Line2D([], [], ls="", marker="+", ms=7, mew=1.5, color=SAMPLED_OUTLINE, label=f"pairs below {UNPHYSICAL_DISTANCE:g} Å, none scanned within {UNPHYSICAL_VICINITY:g} Å"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_frame(frame, scans, folder):
    """Write the plots of a frame from its scans, {mode: arrays of the file}. The
    curves of all scans go into one plot. A scan without a scanned atom is left out."""
    scans = {mode: scans[mode] for mode in MODES if mode in scans}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"sample_{frame}.png"
    plot_sample(frame, next(iter(scans.values())), path)
    print(f" > saved: {path}")

    scans = {mode: data for mode, data in scans.items() if scanned_atoms(data).any()}
    if len(scans) == 0:
        print("  no scanned atom yet, no curves")
        return
    print_minima(scans)
    path = folder / f"curve_{frame}.png"
    plot_curves(frame, scans, path)
    print(f" > saved: {path}")


def scan_path(folder, frame, mode):
    """File of one scan of a frame."""
    return folder / f"frame_{frame}_{mode}.npz"


def frame_number(path):
    """Frame number of a frame_<number>_<mode>.npz file."""
    return int(path.stem.split("_")[1])


def main():
    parser = ArgumentParser(description="Move a sample of the atoms of the frames at room temperature along z and record energy and force, without or with relaxation of the neighbours.")
    # None stands for all frames. argparse also passes the default through this
    frame_index = lambda value: None if value == "all" else int(value)
    parser.add_argument("--frame", type=frame_index, default="all", help="frame number, or 'all' for every frame (default: %(default)s)")
    parser.add_argument("--mode", choices=list(MODES), default="rigid", help="rigid: all other atoms stay fixed. relaxed: the neighbours relax after every step, about six times the evaluations (default: %(default)s)")
    parser.add_argument("--atoms-per-region", type=int, default=ATOMS_PER_REGION, help="C atoms scanned per region and frame, all Si atoms are scanned (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the choice of the atoms (default: %(default)s)")
    parser.add_argument("--range", type=float, default=SCAN_RANGE, help="largest displacement below and above the position of an atom in Å (default: %(default)s)")
    parser.add_argument("--step", type=float, default=SCAN_STEP, help="distance between two heights in Å (default: %(default)s)")
    parser.add_argument("--relax-steps", type=int, default=RELAX_STEPS, help="optimizer steps after every step of the moved atom in the relaxed scan (default: %(default)s)")
    parser.add_argument("--relax-radius", type=float, default=RELAX_RADIUS, help="the atoms within this distance of the moved atom in Å relax in the relaxed scan (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="directory of the frame_<number>_<mode>.npz files (default: %(default)s)")
    parser.add_argument("--plots", type=Path, default=PLOTS, help="directory of the plots (default: %(default)s)")
    parser.add_argument("--plot-only", action="store_true", help="only draw the plots of the files that are there, without scanning")
    args = parser.parse_args()

    if args.step <= 0 or round(args.range / args.step) < 1:
        parser.error("--range and --step have to give at least one height below and one above the atom")
    if args.relax_steps < 1 or args.relax_radius <= 0:
        parser.error("--relax-steps has to be at least 1 and --relax-radius above 0")
    if args.atoms_per_region < 1:
        parser.error("--atoms-per-region has to be at least 1")

    if args.plot_only:
        frames = sorted({frame_number(path) for mode in MODES for path in args.output.glob(f"frame_*_{mode}.npz")})
        if args.frame is not None:
            frames = [frame for frame in frames if frame == args.frame]
        if len(frames) == 0:
            parser.error(f"no frame_<number>_<mode>.npz of the chosen frames in {args.output}")
        for frame in frames:
            print(f"Frame {frame}")
            paths = {mode: scan_path(args.output, frame, mode) for mode in MODES}
            plot_frame(frame, {mode: load(path) for mode, path in paths.items() if path.is_file()}, args.plots)
        return

    # the frames carry their number, it is also their place in the file
    structures = {atoms.info.get("frame", n): atoms for n, atoms in enumerate(read(INPUT, index=":"))}
    if args.frame is None:
        frames = sorted(structures)
    elif args.frame in structures:
        frames = [args.frame]
    else:
        parser.error(f"frame {args.frame} is not in {INPUT}")

    displacement = scan_heights(args.range, args.step)
    print(f"{len(displacement)} heights from {displacement[0]:+.2f} to {displacement[-1]:+.2f} Å")
    settings = {}
    if args.mode == "relaxed":
        settings = {"relax_steps": args.relax_steps, "relax_start_steps": RELAX_START_STEPS, "relax_fmax": RELAX_FMAX, "relax_radius": args.relax_radius}

    args.output.mkdir(parents=True, exist_ok=True)
    # one calculator for all frames, loaded when the first frame needs it
    calc = None
    for n, frame in enumerate(frames, start=1):
        atoms = structures[frame]
        print(f"Frame {frame} ({n}/{len(frames)}), {len(atoms)} atoms")
        candidates = find_regions(atoms)
        sampled = sample_atoms(atoms, candidates, args.atoms_per_region, [args.seed, frame])
        marks = {
            "candidate": candidates, "region": sampled,
            "fused": close_atoms(atoms, DISTANCE_TOLERANCE), "unphysical": close_atoms(atoms, UNPHYSICAL_DISTANCE),
        }
        print_sample(candidates, sampled, marks["fused"], marks["unphysical"])

        path = scan_path(args.output, frame, args.mode)
        data = read_scan(path, atoms, displacement, settings)
        if data is not None and data["done"][sampled > 0].all():
            if any(not np.array_equal(data.get(key), value) for key, value in marks.items()):
                # all curves are there, from a larger or an older sample. Only
                # note the sample of this run, it is what the plots show
                data.update(marks)
                save(data, path)
            print(f" > reused: {path}")
        else:
            if calc is None:
                calc = load_flashcart(FLASHCART_MODEL, skin=SKIN)
            try:
                data = scan_frame(atoms, calc, displacement, path, args.mode, settings, candidates, sampled, data)
            except KeyboardInterrupt:
                raise SystemExit(f"\nStopped. The finished atoms are in {path}, run the script again to continue") from None
            print(f" > saved: {path}")

        # the plot shows both kinds of scan, also the one of an earlier run
        scans = {args.mode: data}
        for mode in MODES:
            other = scan_path(args.output, frame, mode)
            if mode not in scans and other.is_file():
                scans[mode] = load(other)
        plot_frame(frame, scans, args.plots)


if __name__ == "__main__":
    main()
