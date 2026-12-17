# Compare the bond statistics of the experimental STEM frames, the relaxed frames
# (run_relaxation.py, zero temperature) and the frames at room temperature
# (run_thermal_equilibrate.py, mean positions at 300 K): histograms of the C-C bond
# lengths and of the C-C-C bond angles.
#
# The experiment only gives x and y, so it can only be compared to the projection of
# the simulated structures onto the image plane. The simulated structures are
# therefore analysed twice: in 3D, and projected. The bonds of the projection are
# the bonds found in 3D, only their lengths and angles are measured in the plane.
#
# The script also looks at the atoms that are closer than 0.5 Å in the image plane,
# far closer than any bond: how many there are and where they are in every frame,
# whether the simulated ones are also that close in 3D or lie above each other, and
# whether the measured ones are still that close after the simulations. All species
# count here, not only C.
#
# Only frames that exist in all three data sets are used, so the script also runs
# while a simulation is still going.
# Output goes to plots/statistics/: bond_statistics.png, close_pairs.png for all
# frames together and close_pairs/frame_<number>.png for every frame that has such
# a pair, with a summary in the terminal.
#
# Example:
#   python scripts/analyze_statistics.py
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.geometry import find_mic
from ase.geometry.analysis import Analysis
from ase.io import read
from ase.neighborlist import neighbor_list
from matplotlib.lines import Line2D
from tqdm import tqdm

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = ROOT / "data" / "geometries" / "Graphene_Si_STEM_experimental.xyz"
RELAXATION = ROOT / "data" / "simulation" / "relaxation_s0"
THERMAL = ROOT / "data" / "simulation" / "thermal_equilibration_s0"
OUTPUT = ROOT / "plots" / "statistics"

# Two C atoms closer than this are bonded. ASE's default (the sum of the covalent
# radii, 1.52 Å, plus a skin of 0.6 Å) reaches into the second neighbours at 2.46 Å,
# and without the skin it cuts through the measured bond lengths, which scatter up
# to about 1.8 Å. 1.9 Å lies in the gap between first and second neighbours of all
# three data sets
BOND_CUTOFF = 1.9               # Å

IDEAL_LENGTH = 1.42             # Å, C-C bond of flat graphene
IDEAL_ANGLE = 120.0             # degrees
# two atoms closer than this in the image plane are looked at on their own. No two
# atoms can be this close, and it leaves out the short end of the measured bonds,
# which reaches down to about 0.6 Å
CLOSE = 0.5                     # Å
CLOSE_BINS = np.arange(0.0, CLOSE + 0.0125, 0.025)          # Å

LENGTH_BINS = np.arange(0.9, BOND_CUTOFF + 0.005, 0.01)     # Å
ANGLE_BINS = np.arange(60.0, 180.5, 1.0)                    # degrees

# one colour per data set, the same in every panel
COLORS = {"Experiment": "#666666", "Relaxation (0 K)": "#257de0", "Thermal equilibrium (300 K)": "#f47230"}
SIMULATIONS = ("Relaxation (0 K)", "Thermal equilibrium (300 K)")

# the geometry plots mark a close pair by what it is, in every data set
OVERLAPPING = "#6a4ce2"         # closer than CLOSE in 3D
STACKED = "#00b894"             # closer than CLOSE in the image plane only
APART = "#191919"               # a measured pair that is not close any more


def read_frames(folder):
    """Return the frame_<number>.xyz files of a simulation as {number: atoms}."""
    paths = folder.glob("frame_*.xyz")
    return {int(path.stem.split("_")[1]): read(path) for path in paths}


def project(atoms):
    """Return a copy of a structure with all atoms in the xy-plane, as the image shows it."""
    projected = atoms.copy()
    projected.positions[:, 2] = 0.0
    return projected


def distances(atoms, i, j):
    """Distances in Å between the atoms i and the atoms j, two index arrays, across
    the periodic boundaries of the structure."""
    return find_mic(atoms.positions[j] - atoms.positions[i], atoms.cell, atoms.pbc)[1]


def bond_statistics(atoms):
    """Return the C-C bond lengths in Å and the C-C-C bond angles in degrees of a
    structure, in 3D and projected onto the xy-plane, as a dict of arrays."""
    # Analysis takes the bonds of a list of structures from the first one, and the
    # frames differ in their atoms, so every frame gets its own
    radii = np.full(len(atoms), BOND_CUTOFF / 2)
    analysis = Analysis(atoms, cutoffs=radii, skin=0.0)
    bonds = np.array(analysis.get_bonds("C", "C", unique=True)[0])
    angles = np.array(analysis.get_angles("C", "C", "C", unique=True)[0])

    # Analysis.get_values gives the same numbers one bond at a time, this is about
    # ten times faster
    def values(structure):
        return distances(structure, bonds[:, 0], bonds[:, 1]), structure.get_angles(angles, mic=True)

    lengths, bond_angles = values(atoms)
    lengths_2d, bond_angles_2d = values(project(atoms))
    return {"length": lengths, "angle": bond_angles, "length_2d": lengths_2d, "angle_2d": bond_angles_2d}


def collect(frames, label):
    """Bond statistics of a list of structures, each quantity joined over all of them."""
    statistics = [bond_statistics(atoms) for atoms in tqdm(frames, desc=label)]
    return {key: np.concatenate([s[key] for s in statistics]) for key in statistics[0]}


def close_pairs(atoms):
    """Return the pairs of atoms of any species that are closer than CLOSE in the
    xy-plane, as two index arrays. Every pair is listed once."""
    i, j = neighbor_list("ij", project(atoms), CLOSE)
    return i[i < j], j[i < j]


def close_pair_statistics(structures):
    """Return the close pairs of the structures of one frame, {label: atoms} with the
    experiment among them, as {label: dict of arrays}. For the pairs of a structure:
    the atoms i and j, their distance in the xy-plane and in 3D in Å, their species
    and whether the experiment has the same pair. And for the pairs of the experiment:
    the distance of the same two atoms in this structure, as measured_projected and
    measured_distance, which works because the simulations keep the atom order."""
    measured_i, measured_j = close_pairs(structures["Experiment"])
    measured = set(zip(measured_i, measured_j))
    statistics = {}
    for label, atoms in structures.items():
        i, j = close_pairs(atoms)
        symbols = np.array(atoms.get_chemical_symbols())
        statistics[label] = {
            "i": i,
            "j": j,
            "projected": distances(project(atoms), i, j),
            "distance": distances(atoms, i, j),
            "species": np.array(["-".join(sorted(pair)) for pair in zip(symbols[i], symbols[j])], dtype=object),
            "measured": np.array([pair in measured for pair in zip(i, j)], dtype=bool),
            "measured_projected": distances(project(atoms), measured_i, measured_j),
            "measured_distance": distances(atoms, measured_i, measured_j),
        }
    return statistics


def print_summary(label, lengths, angles):
    print(
        f"{label:38s} {len(lengths):7d} bonds, {lengths.mean():.3f} ± {lengths.std():.3f} Å | "
        f"{len(angles):7d} angles, {angles.mean():6.2f} ± {angles.std():5.2f}°"
    )


def print_close_pairs(close):
    print(f"\nAtoms closer than {CLOSE} Å in the image plane")
    for label, pairs in close.items():
        species, counts = np.unique(pairs["species"], return_counts=True)
        text = f"{label:28s} {len(pairs['projected']):3d} pairs ({', '.join(f'{c} {s}' for s, c in zip(species, counts))})"
        if label != "Experiment":
            overlapping = pairs["distance"] < CLOSE
            text += (
                f": {np.count_nonzero(overlapping)} also closer than {CLOSE} Å in 3D, "
                f"{np.count_nonzero(~overlapping)} above each other, {np.count_nonzero(~pairs['measured'])} not a measured pair"
            )
        print(text)

    print(f"\nThe {len(close['Experiment']['projected'])} measured pairs after the simulations")
    for label in SIMULATIONS:
        for key, name in (("measured_projected", "in the image plane"), ("measured_distance", "in 3D")):
            distance = close[label][key]
            print(
                f"{label:28s} {name:18s}: {np.count_nonzero(distance < CLOSE):3d} still closer than {CLOSE} Å, "
                f"{np.count_nonzero((distance >= CLOSE) & (distance < BOND_CUTOFF)):3d} up to {BOND_CUTOFF} Å, "
                f"{np.count_nonzero(distance >= BOND_CUTOFF):3d} further apart"
            )


def plot_histogram(ax, values, bins, label, filled=False):
    # normalised by all values, also the few outside of the bins, so the curves of
    # one panel can be compared
    weights = np.full(len(values), 1 / (len(values) * (bins[1] - bins[0])))
    color = COLORS[label]
    if filled:
        ax.hist(values, bins, weights=weights, color=color, alpha=0.35, label=label)
    else:
        ax.hist(values, bins, weights=weights, histtype="step", color=color, lw=1.6, label=label)


def plot_bond_statistics(data, path):
    """Histograms of the bond lengths and angles. data: {label: result of collect}."""
    # top row: the simulated structures in 3D. Bottom row: what the microscope
    # sees of them, next to what it measured
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col", sharey="col", layout="constrained")
    columns = [
        ("length", LENGTH_BINS, IDEAL_LENGTH, "C–C bond length (Å)"),
        ("angle", ANGLE_BINS, IDEAL_ANGLE, "C–C–C bond angle (°)"),
    ]
    for column, (key, bins, ideal, xlabel) in enumerate(columns):
        top, bottom = axes[:, column]
        plot_histogram(bottom, data["Experiment"][f"{key}_2d"], bins, "Experiment", filled=True)
        for label in ("Relaxation (0 K)", "Thermal equilibrium (300 K)"):
            plot_histogram(top, data[label][key], bins, label)
            plot_histogram(bottom, data[label][f"{key}_2d"], bins, label)

        for ax in (top, bottom):
            ax.axvline(ideal, color="#b0b0b0", lw=0.8, ls="--", zorder=0)
            ax.annotate("flat graphene", (ideal, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                        textcoords="offset points", va="top", fontsize=8, color="#666666")
            ax.set_xlim(bins[0], bins[-1])
            ax.set_ylabel("probability density")
            ax.spines[["top", "right"]].set_visible(False)
        top.set_title("3D structure", loc="left")
        bottom.set_title("Projected onto the image plane", loc="left")
        bottom.set_xlabel(xlabel)

    # one legend for all panels, above them, where it does not cover the peaks
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False,
               title="Bond statistics", title_fontsize=12)
    fig.savefig(path, dpi=150)
    print(f" > saved: {path}")


def plot_close_pairs(number, structures, pairs, path):
    """Where the close pairs of one frame are: every structure from above, and below
    it from the side. structures: {label: atoms}, pairs: the result of
    close_pair_statistics for them."""
    fig, axes = plt.subplots(
        2, len(structures), figsize=(15, 7), sharex=True, sharey="row",
        height_ratios=[4, 1], layout="constrained",
    )
    for (top, side), (label, atoms) in zip(axes.T, structures.items()):
        x, y, z = atoms.positions.T
        is_si = atoms.numbers == 14
        for ax, height in ((top, y), (side, z)):
            ax.scatter(x[~is_si], height[~is_si], s=3, color="#c4c4c4", linewidths=0)
            ax.scatter(x[is_si], height[is_si], s=14, color="#666666", linewidths=0)

        # a ring around every pair of this structure. The simulations do not wrap
        # the atoms back into the cell, so the middle of a pair is between its atoms
        own = pairs[label]
        i, j = own["i"], own["j"]
        middle = (atoms.positions[i] + atoms.positions[j]) / 2
        colors = np.where(own["distance"] < CLOSE, OVERLAPPING, STACKED)
        styles = np.where(own["measured"], "-", "--")
        for ax, height in ((top, middle[:, 1]), (side, middle[:, 2])):
            ax.scatter(middle[:, 0], height, s=260, facecolors="none", edgecolors=colors, linestyles=styles, linewidths=1.6, zorder=3)

        # the measured pairs that are not close any more, as a line between the two atoms
        measured = pairs["Experiment"]
        apart = own["measured_projected"] >= CLOSE
        for a, b in zip(measured["i"][apart], measured["j"][apart]):
            ends = atoms.positions[[a, b]]
            top.plot(ends[:, 0], ends[:, 1], color=APART, lw=1.4, marker="o", ms=3, zorder=4)
            side.plot(ends[:, 0], ends[:, 2], color=APART, lw=1.4, marker="o", ms=3, zorder=4)

        overlapping = np.count_nonzero(own["distance"] < CLOSE)
        title = f"{label}: {len(i)} pairs"
        if label != "Experiment" and len(i) > 0:
            title += f", {overlapping} of them in 3D"
        top.set_title(title, loc="left")
        top.set_aspect("equal")
        side.set_xlabel("x (Å)")
        for ax in (top, side):
            ax.spines[["top", "right"]].set_visible(False)

    cell = structures["Experiment"].cell.lengths()
    axes[0, 0].set(xlim=(-2, cell[0] + 2), ylim=(-2, cell[1] + 2), ylabel="y (Å)")
    axes[1, 0].set_ylabel("z (Å)")

    ring = dict(ls="", marker="o", ms=12, mfc="none", mew=1.6)
    handles = [
        Line2D([], [], ls="", marker="o", ms=3, color="#c4c4c4", label="C"),
        Line2D([], [], ls="", marker="o", ms=5, color="#666666", label="Si"),
        Line2D([], [], mec=OVERLAPPING, label=f"closer than {CLOSE} Å in 3D", **ring),
        Line2D([], [], mec=STACKED, label="only in the image plane, above each other", **ring),
        Line2D([], [], mec="#666666", label="dashed: not a measured pair", **ring | dict(marker="$◌$", mew=0.6)),
        Line2D([], [], color=APART, lw=1.4, marker="o", ms=3, label="measured pair, not close any more"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=6, frameon=False,
               title=f"Frame {number}: atoms closer than {CLOSE} Å in the image plane", title_fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_close_pair_summary(close, path):
    """The close pairs of all frames together. close: {label: dict of arrays}, the
    result of close_pair_statistics joined over the frames."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    counts = axes[0]
    # the legends sit above the panels, with the title of the panel, so they do not
    # cover the points
    legend = dict(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, alignment="left", title_fontsize=12)

    # how many pairs there are, as counts: the data sets differ in their number
    for label, pairs in close.items():
        text = f"{label}: {len(pairs['projected'])}"
        if label == "Experiment":
            counts.hist(pairs["projected"], CLOSE_BINS, color=COLORS[label], alpha=0.35, label=text)
        else:
            counts.hist(pairs["projected"], CLOSE_BINS, histtype="step", color=COLORS[label], lw=1.6, label=text)
    counts.set_xlabel("distance in the image plane (Å)")
    counts.set_ylabel("pairs")
    counts.legend(title=f"Pairs closer than {CLOSE} Å in the image plane", **legend)

    # the same two atoms in the experiment and in a simulation
    limit = 3.0
    measured = close["Experiment"]["projected"]
    for ax, label in zip(axes[1:], SIMULATIONS):
        for key, name, filled in (("measured_projected", "in the image plane", False), ("measured_distance", "in 3D", True)):
            distance = close[label][key]
            ax.scatter(
                measured, np.minimum(distance, limit), s=30, facecolors=COLORS[label] if filled else "none", edgecolors=COLORS[label],
                linewidths=1.2, alpha=0.8, clip_on=False, zorder=3 if filled else 4,
                label=f"{name}: {np.count_nonzero(distance < CLOSE)} of {len(distance)} still closer than {CLOSE} Å",
            )
        ax.axhline(CLOSE, color="#b0b0b0", lw=0.8, ls="--", zorder=0)
        ax.axhline(IDEAL_LENGTH, color="#b0b0b0", lw=0.8, ls="--", zorder=0)
        ax.annotate("bond of flat graphene", (0, IDEAL_LENGTH), xytext=(4, 3), textcoords="offset points", fontsize=8, color="#666666")
        ax.annotate(f"{CLOSE} Å", (0, CLOSE), xytext=(4, 3), textcoords="offset points", fontsize=8, color="#666666")
        ax.set_ylim(0, limit)
        # the points above the axis are drawn on its upper edge
        ax.set_yticks(np.arange(0, limit + 0.25, 0.5), [f"{tick:.1f}" for tick in np.arange(0, limit, 0.5)] + [f"≥ {limit:.1f}"])
        ax.set_xlabel("measured distance in the image plane (Å)")
        ax.set_ylabel("distance of the same two atoms (Å)")
        ax.legend(title=f"The measured pairs in: {label}", **legend)

    for ax in axes:
        ax.set_xlim(0, CLOSE)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    print(f" > saved: {path}")


def main():
    experiment = dict(enumerate(read(EXPERIMENT, index=":")))
    relaxation = read_frames(RELAXATION)
    thermal = read_frames(THERMAL)

    numbers = sorted(experiment.keys() & relaxation.keys() & thermal.keys())
    if len(numbers) == 0:
        raise SystemExit("no frame is in all three data sets, run scripts/run_relaxation.py and scripts/run_thermal_equilibrate.py first")
    print(f"{len(numbers)} frames in all three data sets ({len(experiment)} measured, {len(relaxation)} relaxed, {len(thermal)} at 300 K)")

    data = {
        "Experiment": collect([experiment[n] for n in numbers], "Experiment"),
        "Relaxation (0 K)": collect([relaxation[n] for n in numbers], "Relaxation"),
        "Thermal equilibrium (300 K)": collect([thermal[n] for n in numbers], "Thermal equilibrium"),
    }
    structures = {n: {"Experiment": experiment[n], "Relaxation (0 K)": relaxation[n], "Thermal equilibrium (300 K)": thermal[n]} for n in numbers}
    pairs = {n: close_pair_statistics(structures[n]) for n in numbers}
    close = {label: {key: np.concatenate([pairs[n][label][key] for n in numbers]) for key in pairs[numbers[0]][label]} for label in data}

    print()
    for label, statistics in data.items():
        # the experiment is flat, so its 3D values are its projected values
        if label != "Experiment":
            print_summary(f"{label}, 3D", statistics["length"], statistics["angle"])
        print_summary(f"{label}, projected", statistics["length_2d"], statistics["angle_2d"])
    print_close_pairs(close)

    print()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_bond_statistics(data, OUTPUT / "bond_statistics.png")
    plot_close_pair_summary(close, OUTPUT / "close_pairs.png")

    # one geometry plot for every frame that has something to show
    folder = OUTPUT / "close_pairs"
    folder.mkdir(exist_ok=True)
    with_pairs = [n for n in numbers if any(len(p["i"]) > 0 for p in pairs[n].values())]
    for n in tqdm(with_pairs, desc="Close pairs"):
        plot_close_pairs(n, structures[n], pairs[n], folder / f"frame_{n}.png")
    print(f" > saved {len(with_pairs)} frames with close pairs: {folder}")


if __name__ == "__main__":
    main()
