# Look at the short-range (repulsive) region of the FlashCart models, where two atoms
# are much closer than a bond. Two atoms that close must repel each other ever more
# strongly, but the models were hardly trained on such geometries and can have a
# false energy minimum there: once two atoms are close enough, the force pulls them
# together instead of apart.
#
# The three models of models/flashcart_mad-pet/ have the same architecture and
# differ only in the seed of the training. The script scans the same curves with all
# three and compares them:
#   dimer   two isolated atoms (C-Si, C-C, Si-Si) at distance r
#   sheet   one extra Si or C atom above a flat, fixed graphene sheet at height z,
#           over a C atom (ontop, the distance to that atom is z) and over the
#           middle of a C-C bond (bridge, the distance to both atoms is
#           sqrt(z^2 + 0.71^2), so never below 0.71 Å)
# For every curve and seed it finds the extrema of the energy from the zero
# crossings of the force:
#   physical minimum     the lowest minimum, the bond
#   unphysical minimum   every minimum at a shorter distance than the physical one.
#                        If the force still pulls inwards at the shortest distance of
#                        the scan, the minimum is at zero distance ("-> 0")
#   barrier              the outermost maximum inside the physical minimum. Atoms
#                        that get closer than this are pulled into an unphysical
#                        minimum
#   repulsion limit      where the curve stops being repulsive in the physical
#                        sense: coming from the physical minimum, the repulsion
#                        between two atoms must keep growing as they approach. The
#                        limit is the distance at which the repulsive force of the
#                        model is largest; closer than that it gets weaker again,
#                        and further in it changes sign at the barrier. This is the
#                        outer edge of the unphysical region, shaded in the plots
# Over a bond (bridge) the force along z also gets smaller close to the sheet for a
# geometric reason: the two C atoms push the atom more and more sideways, and these
# parts cancel. The repulsion limit is therefore found in the force along the line
# to the nearest C atom, the z-force times r / z, which for the dimers and the ontop
# site is the force itself.
# The uncertainty of the prediction is the standard deviation between the three
# seeds (with N - 1 = 2 in the denominator), of the energy and of the force, at
# every distance.
#
# The energy is given relative to the separated atoms: for the dimers the energy at
# the largest distance of the scan, just inside the cutoff of the model (5 Å), for
# the sheet the energy with the extra atom far away. The force is the component
# along the scan on the moved atom, so a positive force pushes the atoms apart.
#
# Output goes to data/simulation/repulsion/curves.npz:
#   distance   (points,)                  Å, r of the dimers and z above the sheet
#   energy     (curves, seeds, points)    eV, relative to the separated atoms
#   force      (curves, seeds, points)    eV/Å, on the moved atom, positive is repulsive
#   curves, seeds                         names of the curves and the seeds
# and the plots to plots/repulsion/, one per pair of elements: dimer_C-Si.png,
# dimer_C-C.png and dimer_Si-Si.png for the dimers, sheet_C-Si.png and sheet_C-C.png
# for the Si and the C atom above the sheet, with one column per site. The terminal
# lists the extrema and the uncertainty at them.
#
# Example:
#   python scripts/run_repulsion_investigation.py
#   python scripts/run_repulsion_investigation.py --plot-only
import sys
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")           # the plots are only saved, so no display is needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms
from flashcart.calculators import FlashCartCalculator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from tqdm import tqdm

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from utils.geometry import hexagonal_graphene_grid

MODELS = ROOT / "models" / "flashcart_mad-pet"
MODEL_NAME = "i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s{seed}"
SEEDS = [0, 1, 2]
OUTPUT = ROOT / "data" / "simulation" / "repulsion"
PLOTS = ROOT / "plots" / "repulsion"

# the scan stays inside the cutoff of the model (5 Å): beyond it a dimer has no
# neighbours at all, which the model cannot evaluate. It does not start at zero
# either, the direction between two atoms at zero distance is undefined
DISTANCE_MIN = 0.01             # Å
DISTANCE_MAX = 4.99             # Å
DISTANCE_STEP = 0.01            # Å
GRID_SIZE = (20, 20)            # cells of the graphene sheet, as in run_toy_models.py
BOND_LENGTH = 1.42              # Å, C-C bond of the sheet

# the curves: name -> (kind, moved atom, partner or site)
CURVES = {
    "dimer C-Si": ("dimer", "Si", "C"),
    "dimer C-C": ("dimer", "C", "C"),
    "dimer Si-Si": ("dimer", "Si", "Si"),
    "sheet Si ontop": ("sheet", "Si", "ontop"),
    "sheet Si bridge": ("sheet", "Si", "bridge"),
    "sheet C ontop": ("sheet", "C", "ontop"),
    "sheet C bridge": ("sheet", "C", "bridge"),
}

# an extremum only counts if the energy changes by more than this to the next one,
# so the ripples of the flat tail of a curve are left out
MIN_DEPTH = 0.05                # eV
# the repulsion has passed its largest value once it has fallen this far below it
FORCE_DROP = 1.0                # eV/Å

SEED_COLORS = ["#257de0", "#f47230", "#00b894"]
GRAY = "#666666"
MEAN = "#191919"                # mean of the seeds and the band of their deviation around it
REFERENCE = "#c2c2c2"           # reference lines
SHADE = "#efefef"               # unphysical region, inside the repulsion limit
PLOT_MAX = 3.0                  # Å, the plots end here, the curves are flat beyond


def load_models():
    """Return one calculator per seed.

    The systems are small and every model is only called a few thousand times, so
    the models are not compiled as in utils.models.load_flashcart: compiling three
    models for two system sizes takes longer than the scans.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return [FlashCartCalculator(checkpoint=MODELS / MODEL_NAME.format(seed=seed), device=device) for seed in SEEDS]


def scan(calc, atoms, distance):
    """Move the last atom of a structure along z and return energy and z-force on it."""
    atoms = atoms.copy()
    energy = np.zeros_like(distance)
    force = np.zeros_like(distance)
    for i, z in enumerate(distance):
        atoms.positions[-1, 2] = z
        # FlashCart only keeps the properties of its last call, so ask for energy
        # and forces together
        calc.calculate(atoms, ["energy", "forces"])
        energy[i] = calc.results["energy"]
        force[i] = calc.results["forces"][-1, 2]
    return energy, force


def run_scans(distance):
    """Return energy and force of every curve and seed, shape (curves, seeds, points)."""
    calcs = load_models()
    sheet = hexagonal_graphene_grid(*GRID_SIZE)
    # the sheet lies at z = 0. An atom in the middle of the sheet and the middle of
    # one of its bonds; atoms 2i and 2i + 1 are the two bonded atoms of one cell
    middle = 2 * (GRID_SIZE[0] // 2 * GRID_SIZE[1] + GRID_SIZE[1] // 2)
    sites = {"ontop": sheet.positions[middle, :2], "bridge": sheet.positions[[middle, middle + 1], :2].mean(axis=0)}

    energy = np.zeros((len(CURVES), len(SEEDS), len(distance)))
    force = np.zeros_like(energy)
    progress = tqdm(total=len(CURVES) * len(SEEDS), desc="Scans")
    for c, (name, (kind, moved, other)) in enumerate(CURVES.items()):
        if kind == "dimer":
            # the moved atom is the last one, the other sits at the origin
            atoms = Atoms([other, moved], positions=np.zeros((2, 3)))
        else:
            x, y = sites[other]
            atoms = sheet + Atoms(moved, positions=[[x, y, 0.0]])
        for s, calc in enumerate(calcs):
            energy[c, s], force[c, s] = scan(calc, atoms, distance)
            if kind == "dimer":
                # the atoms do not see each other beyond the cutoff, and the energy
                # goes smoothly to that value: at 4.99 Å it is within 1 meV of it
                energy[c, s] -= energy[c, s, -1]
            else:
                # halfway up the periodic box the atom is far beyond the cutoff
                far = atoms.copy()
                far.positions[-1, 2] = far.cell[2, 2] / 2
                calc.calculate(far, ["energy"])
                energy[c, s] -= calc.results["energy"]
            progress.update()
    progress.close()
    return energy, force


def find_extrema(distance, energy, force):
    """Return the extrema of one curve as a list of dicts, sorted by distance.

    Keys: "kind" ("min" or "max"), "distance", "energy" and "collapsed", which is
    True for a minimum at zero distance. The positions are the zero crossings of the
    force, interpolated linearly between two points of the scan.
    """
    extrema = []
    if force[0] < 0:
        # still pulled inwards at the shortest distance: the minimum is at zero
        extrema.append(dict(kind="min", distance=0.0, energy=energy[0], collapsed=True))
    for i in np.flatnonzero(force[:-1] * force[1:] < 0):
        d = distance[i] - force[i] * (distance[i + 1] - distance[i]) / (force[i + 1] - force[i])
        # repulsive inside and attractive outside is a minimum
        kind = "min" if force[i] > 0 else "max"
        extrema.append(dict(kind=kind, distance=d, energy=np.interp(d, distance, energy), collapsed=False))

    # drop the shallowest pair of neighbouring extrema until all are deeper than MIN_DEPTH
    while len(extrema) > 1:
        steps = np.abs(np.diff([e["energy"] for e in extrema]))
        i = np.argmin(steps)
        if steps[i] >= MIN_DEPTH:
            break
        del extrema[i:i + 2]
    return extrema


def classify(extrema):
    """Return the physical minimum, the unphysical minima and the barrier of one curve.

    The barrier is None if there is no unphysical minimum.
    """
    minima = [e for e in extrema if e["kind"] == "min"]
    physical = min(minima, key=lambda e: e["energy"])
    unphysical = [e for e in minima if e["distance"] < physical["distance"]]
    maxima = [e for e in extrema if e["kind"] == "max" and e["distance"] < physical["distance"]]
    barrier = maxima[-1] if unphysical else None
    return physical, unphysical, barrier


def repulsion_limit(name, distance, force, physical):
    """Return where the repulsion of one curve stops growing towards shorter distance.

    Walks inwards from the physical minimum and returns the scan distance of the
    first maximum of the force along the line to the nearest atom, or None if that
    force grows all the way in. Returns the distance to that atom as well.
    """
    offset = BOND_LENGTH / 2 if CURVES[name][2] == "bridge" else 0.0
    separation = np.hypot(distance, offset)
    repulsion = force * separation / distance
    largest = None
    for i in np.flatnonzero(distance < physical["distance"])[::-1]:
        if largest is None or repulsion[i] > repulsion[largest]:
            largest = i
        elif repulsion[largest] - repulsion[i] > FORCE_DROP:
            return distance[largest], separation[largest]
    return None, None


def position(extremum):
    """Format the position of an extremum."""
    return "-> 0" if extremum["collapsed"] else f"{extremum['distance']:.2f}"


def report(distance, energy, force):
    """Print the extrema of every curve and seed and the uncertainty at them."""
    energy_std = energy.std(axis=1, ddof=1)
    force_std = force.std(axis=1, ddof=1)
    for c, name in enumerate(CURVES):
        print(f"\n{name}")
        print("  seed   physical minimum      repulsion limit       barrier               unphysical minima")
        print("         Å       eV            Å    (atom at Å)      Å       eV            Å (eV)")
        found = []
        limits = []
        for s, seed in enumerate(SEEDS):
            physical, unphysical, barrier = classify(find_extrema(distance, energy[c, s], force[c, s]))
            found.append((physical, unphysical, barrier))
            limit, separation = repulsion_limit(name, distance, force[c, s], physical)
            if limit is not None:
                limits.append(limit)
            limit_text = f"{limit:.2f}     ({separation:.2f})   " if limit is not None else "   -              "
            barrier_text = f"{barrier['distance']:.2f}  {barrier['energy']:8.2f}" if barrier else "   -         -"
            minima_text = ", ".join(f"{position(e)} ({e['energy']:.2f})" for e in unphysical) or "none"
            print(f"  {seed}      {physical['distance']:.2f}  {physical['energy']:8.2f}      {limit_text}   {barrier_text}      {minima_text}")

        def at(d):
            i = np.argmin(np.abs(distance - d))
            return f"energy {energy_std[c, i]:7.3f} eV   force {force_std[c, i]:7.3f} eV/Å   (mean force {force[c, :, i].mean():8.2f} eV/Å)"

        print("  standard deviation between the seeds")
        print(f"    at the physical minimum ({np.mean([f[0]['distance'] for f in found]):.2f} Å):   {at(np.mean([f[0]['distance'] for f in found]))}")
        if limits:
            print(f"    at the repulsion limit ({np.mean(limits):.2f} Å):    {at(np.mean(limits))}")
            print(f"  unphysical below {max(limits):.2f} Å, where the first seed reaches its repulsion limit")
        barriers = [f[2]["distance"] for f in found if f[2]]
        if barriers:
            print(f"    at the barrier ({np.mean(barriers):.2f} Å):            {at(np.mean(barriers))}")
        for s, seed in enumerate(SEEDS):
            for e in found[s][1]:
                print(f"    at the unphysical minimum of seed {seed} ({position(e):>4} Å): {at(e['distance'])}")
        inside = distance < np.mean([f[0]["distance"] for f in found])
        i = np.argmax(np.where(inside, force_std[c], 0.0))
        print(f"    largest force deviation: {force_std[c, i]:.2f} eV/Å at {distance[i]:.2f} Å")


def plot(distance, energy, force, names, pair, path):
    """Plot the curves of one pair of elements, one column per curve.

    The rows are energy and force. Every panel has the curves of the three seeds,
    their mean and a band of one standard deviation between the seeds around it.
    """
    kind = CURVES[names[0]][0]
    shown = distance <= PLOT_MAX
    x = distance[shown]
    # a single column is made wider than a column of several, for title and legend
    height = 7.0
    figure, axes = plt.subplots(2, len(names), sharex=True, sharey="row", figsize=(max(5.5, 3.6 * len(names)), height), squeeze=False)
    for column, name in enumerate(names):
        c = list(CURVES).index(name)
        ax_energy, ax_force = axes[:, column]
        found = [classify(find_extrema(distance, energy[c, s], force[c, s])) for s in range(len(SEEDS))]

        # the unphysical region starts where the repulsion of the first model stops growing
        limits = [repulsion_limit(name, distance, force[c, s], found[s][0]) for s in range(len(SEEDS))]
        limits = [limit for limit in limits if limit[0] is not None]
        physical = np.mean([f[0]["distance"] for f in found])
        for ax in axes[:, column]:
            if limits:
                ax.axvspan(0.0, max(limits)[0], color=SHADE, zorder=0)
            ax.axvline(physical, color=REFERENCE, lw=1, ls="--", zorder=1)
            ax.grid(axis="y", color="#e7e7e7", lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)

        for s, color in enumerate(SEED_COLORS):
            ax_energy.plot(x, energy[c, s, shown], color=color, lw=1.8, zorder=3)
            ax_force.plot(x, force[c, s, shown], color=color, lw=1.8, zorder=3)
            for e in found[s][1]:
                i = np.argmin(np.abs(distance - e["distance"]))
                marker = dict(ls="", marker="o", ms=8, mfc=color, mec="white", mew=1.5, zorder=5, clip_on=False)
                ax_energy.plot(distance[i], energy[c, s, i], **marker)
                ax_force.plot(distance[i], force[c, s, i], **marker)
        for ax, values in ((ax_energy, energy[c][:, shown]), (ax_force, force[c][:, shown])):
            # the uncertainty: one standard deviation between the seeds around their mean
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1)
            ax.fill_between(x, mean - std, mean + std, color=MEAN, alpha=0.2, lw=0, zorder=2)
            ax.plot(x, mean, color=MEAN, lw=1.0, zorder=4)
            ax.axhline(0.0, color=REFERENCE, lw=1, zorder=1)

        if limits:
            # the shortest distance the models can be trusted at, written next to the
            # edge of the region. Above the sheet the height is not the distance
            # between two atoms, so that is given as well
            limit, separation = max(limits)
            text = f"unphysical below\nr = {limit:.2f} Å" if kind == "dimer" else f"unphysical below\nz = {limit:.2f} Å\n(nearest C at {separation:.2f} Å)"
            ax_energy.text(
                limit + 0.06, 0.97, text, transform=ax_energy.get_xaxis_transform(), ha="left", va="top", fontsize=8.5,
                color="#333333", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4,
            )

        if kind == "sheet":
            site = CURVES[name][2]
            ax_energy.set_title({"ontop": "over a C atom (ontop)", "bridge": "over a C-C bond (bridge)"}[site], fontsize=11)
        ax_force.set_xlabel("Distance r / Å" if kind == "dimer" else "Height z above the sheet / Å")
        ax_force.set_xlim(0.0, PLOT_MAX)
        # without the last tick, its label would run into the first one of the next panel
        ax_force.set_xticks(np.arange(0.0, PLOT_MAX, 0.5))

    axes[0, 0].set_ylabel("Energy / eV")
    axes[1, 0].set_ylabel("Force / (eV/Å)")
    handles = [Line2D([], [], color=color, lw=1.8, label=f"seed {seed}") for seed, color in zip(SEEDS, SEED_COLORS)] + [
        Line2D([], [], ls="", marker="o", ms=8, mfc=GRAY, mec="white", mew=1.5, label="unphysical minimum\n(colour of its seed)"),
        Line2D([], [], color=MEAN, lw=1.0, label="mean of the seeds"),
        Patch(color=MEAN, alpha=0.2, lw=0, label="uncertainty: mean ± std\nbetween the seeds"),
        Line2D([], [], color=REFERENCE, lw=1, ls="--", label="physical minimum"),
        Patch(color=SHADE, label="unphysical: repulsion no longer\ngrows as the atoms approach"),
    ]
    # the legend sits between the title and the panels, which leave it 1.3 inches
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.35 / height), ncol=2, frameon=False, fontsize=9)
    title = f"{pair} dimer" if kind == "dimer" else f"{pair.split('-')[1]} atom above a fixed graphene sheet"
    figure.suptitle(f"{title}: three seeds of the same model", y=1 - 0.05 / height, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 1 - 1.3 / height))
    figure.savefig(path, dpi=200)
    plt.close(figure)
    print(f" > saved: {path}")


def main():
    parser = ArgumentParser(description="Compare the short-range region of the three seeds of the FlashCart model.")
    parser.add_argument("--plot-only", action="store_true", help="read the saved curves instead of running the models")
    args = parser.parse_args()

    path = OUTPUT / "curves.npz"
    if args.plot_only:
        data = np.load(path)
        distance, energy, force = data["distance"], data["energy"], data["force"]
    else:
        n = round((DISTANCE_MAX - DISTANCE_MIN) / DISTANCE_STEP) + 1
        distance = np.linspace(DISTANCE_MIN, DISTANCE_MAX, n)
        energy, force = run_scans(distance)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez(path, distance=distance, energy=energy, force=force, curves=list(CURVES), seeds=SEEDS)
        print(f" > saved: {path}")

    report(distance, energy, force)
    PLOTS.mkdir(parents=True, exist_ok=True)
    # one plot per pair of elements: the two atoms of a dimer, or the C atoms of the
    # sheet and the atom above it
    groups = {}
    for name, (kind, moved, other) in CURVES.items():
        pair = f"{other}-{moved}" if kind == "dimer" else f"C-{moved}"
        groups.setdefault((kind, pair), []).append(name)
    for (kind, pair), names in groups.items():
        plot(distance, energy, force, names, pair, PLOTS / f"{kind}_{pair}.png")


if __name__ == "__main__":
    main()
