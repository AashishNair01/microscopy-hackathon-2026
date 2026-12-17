# Compare the relaxations that differ only in the seed of run_relaxation.py,
# data/simulation/relaxation_s<seed>/. The seed sets the random starting heights of
# the C atoms, a Gaussian of 0.05 Å width. Everything else is the same: the measured
# x and y, the model, the optimizer. If the relaxation found the one structure that
# belongs to an image, all seeds would end at the same positions. This script
# measures how far apart they end.
#
# The atom order is the same in every run, so atom i of one seed is compared to
# atom i of another, for every pair of seeds:
#   - the distance between the two positions, in 3D, in the image plane and along z
#   - the correlation of the heights of the C atoms, which tells whether two seeds
#     buckle the sheet the same way
#   - the C-C bonds that only one of the two has
#   - the difference of the energies
#
# Only frames that exist for all seeds are used, so the script also runs while a
# relaxation is still going.
# Output goes to plots/relaxation/: seeds.png for all frames together and
# seeds/frame_<number>.png with the heights of every seed from above and from the
# side, with a summary in the terminal.
#
# Example:
#   python scripts/analyze_relaxation.py
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read
from ase.neighborlist import neighbor_list
from matplotlib.collections import EllipseCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.special import erfc
from tqdm import tqdm

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
SIMULATION = ROOT / "data" / "simulation"
THERMAL = SIMULATION / "thermal_equilibration_s0"
OUTPUT = ROOT / "plots" / "relaxation"

# Z_RATTLE of run_relaxation.py, the width of the starting heights of the C atoms.
# Two seeds start with heights that differ by a Gaussian of sqrt(2) times this width
Z_RATTLE = 0.05                 # Å
START = np.sqrt(2) * Z_RATTLE   # Å, rms distance of a C atom between two seeds at the start
IDEAL_LENGTH = 1.42             # Å, C-C bond of flat graphene
# two C atoms closer than this are bonded, as in analyze_statistics.py
BOND_CUTOFF = 1.9               # Å

DISTANCE_LIMITS = (0.003, 10.0)     # Å, range of the distance axis of the distribution
# colour scales of the maps, the same for every frame, so that they can be compared
HEIGHT_LIMIT = 1.0              # Å
DISTANCE_LIMIT = 1.5            # Å

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BAND = "#cce3fd"                # light blue, the quartiles around a blue line
GRAY = "#666666"                # labels and reference curves
REFERENCE = "#c2c2c2"           # reference lines
# blue (below the plane) <-> red (above), neutral gray where the sheet is flat, as
# in plot_3d_positions.py
HEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "height", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5a9a4", "#ec4647", "#8f1a20"])
# one hue, darker is further apart
DISTANCE_CMAP = LinearSegmentedColormap.from_list(
    "distance", ["#efefef", "#9dc8f7", "#257de0", "#0e3d7e"])
EDGE = "#555555"                # thin outline, keeps the pale atoms visible on white
SI_EDGE = "#191919"             # heavy outline marks the Si dopants


def read_seeds():
    """Return the relaxations as {seed: {frame number: atoms}}, one entry for every
    relaxation_s<seed> folder."""
    seeds = {}
    for folder in SIMULATION.glob("relaxation_s*"):
        paths = folder.glob("frame_*.xyz")
        seeds[int(folder.name.split("_s")[1])] = {int(path.stem.split("_")[1]): read(path) for path in paths}
    return dict(sorted(seeds.items()))


def rms(values):
    return np.sqrt(np.mean(np.square(values)))


def bonds(atoms):
    """Return the C-C bonds of a structure as a set of (i, j) with i < j."""
    i, j = neighbor_list("ij", atoms, BOND_CUTOFF)
    keep = (i < j) & (atoms.numbers[i] == 6) & (atoms.numbers[j] == 6)
    return set(zip(i[keep].tolist(), j[keep].tolist()))


def compare(a, b):
    """Compare two relaxations of the same frame. The distances are arrays with one
    value per atom, in Å."""
    # the shortest way from an atom to its partner, across the cell boundary if
    # that is closer
    vectors, _ = find_mic(b.positions - a.positions, a.cell, pbc=a.pbc)
    # a shift of the whole sheet is no difference between two structures. It is
    # about 0.002 Å along z, from the mean of the starting heights
    vectors -= vectors.mean(axis=0)

    # only the C atoms start at random heights. The Si atoms start 1 Å above the
    # sheet for every seed, so they are left out of the comparison of the heights
    is_c = a.numbers == 6
    bonds_a, bonds_b = bonds(a), bonds(b)
    return {
        "distance": np.linalg.norm(vectors, axis=1),
        "in_plane": np.linalg.norm(vectors[:, :2], axis=1),
        "height": np.abs(vectors[:, 2]),
        "height_correlation": np.corrcoef(a.positions[is_c, 2], b.positions[is_c, 2])[0, 1],
        "changed_bonds": len(bonds_a ^ bonds_b),
        "bonds": len(bonds_a | bonds_b),
        "energy": abs(a.get_potential_energy() - b.get_potential_energy()),
        "converged": bool(a.info["converged"] and b.info["converged"]),
    }


def thermal_vibration():
    """Return how far an atom is from its mean position at 300 K (rms, median over
    all atoms and frames of run_thermal_equilibrate.py), or None without such runs."""
    deviations = []
    for path in THERMAL.glob("frame_*.xyz"):
        atoms = read(path)
        if "position_std" in atoms.arrays:
            deviations.append(np.linalg.norm(atoms.arrays["position_std"], axis=1))
    return float(np.median(np.concatenate(deviations))) if deviations else None


def pooled(comparisons, key, frames=None):
    """Return the values of all atoms of all pairs of seeds in one array, of the
    given frames or of all of them."""
    frames = comparisons if frames is None else frames
    return np.concatenate([pair[key] for frame in frames for pair in comparisons[frame].values()])


def print_summary(comparisons, structures, vibration):
    seeds = list(structures)
    print(f"Seeds {', '.join(map(str, seeds))}, {len(comparisons)} frames. Distances between the same atom in two seeds, in Å, over all pairs of seeds")
    print("frame  atoms  not converged   rms  median    max  in plane  height  height corr.  changed bonds  energy range (eV)")
    for frame, pairs in comparisons.items():
        atoms = [structures[seed][frame] for seed in seeds]
        open_runs = ",".join(f"s{seed}" for seed, a in zip(seeds, atoms) if not a.info["converged"])
        distance = pooled(comparisons, "distance", [frame])
        energies = [a.get_potential_energy() for a in atoms]
        print(
            f"{frame:5d}  {len(atoms[0]):5d}  {open_runs or '-':>13}  {rms(distance):4.2f}  {np.median(distance):6.2f}  {distance.max():5.2f}"
            f"  {rms(pooled(comparisons, 'in_plane', [frame])):8.2f}  {rms(pooled(comparisons, 'height', [frame])):6.2f}"
            f"  {np.mean([pair['height_correlation'] for pair in pairs.values()]):+12.2f}"
            f"  {np.mean([pair['changed_bonds'] for pair in pairs.values()]):13.1f}  {max(energies) - min(energies):17.2f}"
        )

    converged = [frame for frame, pairs in comparisons.items() if all(pair["converged"] for pair in pairs.values())]
    for title, frames in (("All frames", list(comparisons)), (f"The {len(converged)} frames where every seed converged", converged)):
        if len(frames) == 0:
            continue
        distance = pooled(comparisons, "distance", frames)
        pairs = [pair for frame in frames for pair in comparisons[frame].values()]
        print(f"\n{title}")
        print(f"  distance: rms {rms(distance):.2f} Å, median {np.median(distance):.2f} Å, 90 % of the atoms below {np.percentile(distance, 90):.2f} Å, largest {distance.max():.2f} Å")
        print(f"  in the image plane: rms {rms(pooled(comparisons, 'in_plane', frames)):.2f} Å, along z: rms {rms(pooled(comparisons, 'height', frames)):.2f} Å")
        print(f"  at the start the C atoms are {START:.2f} Å apart (rms), all of it along z: the distance grows by a factor of {rms(distance) / START:.1f}")
        shares = ", ".join(f"{np.mean(distance > limit):.0%} above {limit} Å" for limit in (0.1, 0.5, 1.0))
        print(f"  share of the atoms: {np.mean(distance < START):.0%} closer than at the start, {shares}")
        if vibration is not None:
            print(f"  an atom vibrates by {vibration:.2f} Å at 300 K: {np.mean(distance > vibration):.0%} of the atoms are further apart than that")
        correlation = [pair["height_correlation"] for pair in pairs]
        print(f"  correlation of the C heights between two seeds: mean {np.mean(correlation):+.2f}, from {min(correlation):+.2f} to {max(correlation):+.2f}")
        changed = sum(pair["changed_bonds"] for pair in pairs) / sum(pair["bonds"] for pair in pairs)
        print(f"  C-C bonds that only one of two seeds has: {changed:.2%}")
        print(f"  energy difference between two seeds: median {np.median([pair['energy'] for pair in pairs]):.2f} eV, largest {max(pair['energy'] for pair in pairs):.2f} eV")


def plot_summary(comparisons, vibration, path):
    """Three panels for all frames together: the distance between seeds for every
    frame, the distribution of the distance, and the correlation of the heights."""
    frames = np.array(list(comparisons))
    fig, (per_frame, shares, heights) = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")

    def dots(ax, key, color):
        # one dot for every pair of seeds, open if one of the two did not converge
        for frame, pairs in comparisons.items():
            for pair in pairs.values():
                value = rms(pair[key]) if np.ndim(pair[key]) else pair[key]
                ax.plot(frame, value, ls="", marker="o", ms=5, mec=color, mew=1.0, mfc=color if pair["converged"] else "white")

    # the lengths the distances are compared to
    lengths = {"C–C bond": IDEAL_LENGTH}
    if vibration is not None:
        lengths["vibration at 300 K"] = vibration

    # distance between seeds for every frame
    quartiles = np.array([np.percentile(pooled(comparisons, "distance", [frame]), [25, 50, 75]) for frame in frames])
    per_frame.fill_between(frames, quartiles[:, 0], quartiles[:, 2], color=BAND, lw=0)
    per_frame.plot(frames, quartiles[:, 1], color=BLUE, lw=2)
    dots(per_frame, "distance", ORANGE)
    # named right of the plot
    for label, length in {**lengths, "start": START}.items():
        per_frame.axhline(length, color=REFERENCE, lw=0.8, ls="--", zorder=0)
        per_frame.text(1.01, length, f"{label.replace(' at ', chr(10) + 'at ')}\n{length:.2f} Å", transform=per_frame.get_yaxis_transform(), va="center", fontsize=8, color=GRAY)
    per_frame.set(yscale="log", ylim=(0.004, 3.0), xlabel="frame", ylabel="distance between two seeds (Å)")
    per_frame.set_title("How far apart the seeds end, for every frame", loc="left")
    per_frame.legend(handles=[
        Line2D([], [], color=BLUE, lw=2, label="atoms: median"),
        Patch(color=BAND, label="atoms: middle half"),
        Line2D([], [], ls="", marker="o", ms=5, mfc=ORANGE, mec=ORANGE, label="rms of two seeds"),
        Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=ORANGE, label="rms, a run not converged"),
    ], loc="lower right", fontsize=8, framealpha=0.9)

    # share of the atoms that are further apart than a distance
    for key, label, color in (("distance", "in 3D", BLUE), ("in_plane", "in the image plane", ORANGE), ("height", "along z", AQUA)):
        values = np.sort(pooled(comparisons, key))
        shares.plot(values, 100 * (1 - np.arange(len(values)) / len(values)), color=color, lw=2, label=label)
    # the starting heights of two seeds differ by a Gaussian of the width START
    start = np.geomspace(*DISTANCE_LIMITS, 200)
    shares.plot(start, 100 * erfc(start / (np.sqrt(2) * START)), color=GRAY, lw=1.2, ls="--", label="at the start (all along z)")
    # named along the line. The start is the dashed curve here
    for label, length in lengths.items():
        shares.axvline(length, color=REFERENCE, lw=0.8, ls="--", zorder=0)
        shares.text(length, 98, f"{label} {length:.2f} Å ", rotation=90, ha="right", va="top", fontsize=8, color=GRAY)
    shares.set(xscale="log", xlim=DISTANCE_LIMITS, ylim=(0, 100), xlabel="distance between two seeds (Å)", ylabel="atoms further apart than this (%)")
    shares.set_title("Share of the atoms that are further apart, all frames", loc="left")
    shares.legend(loc="center right", fontsize=8, framealpha=0.9)

    # correlation of the heights of the C atoms
    heights.axhline(0, color=REFERENCE, lw=0.8, zorder=0)
    mean = [np.mean([pair["height_correlation"] for pair in pairs.values()]) for pairs in comparisons.values()]
    heights.plot(frames, mean, color=BLUE, lw=2)
    dots(heights, "height_correlation", BLUE)
    heights.set(ylim=(-1.05, 1.05), xlabel="frame", ylabel="correlation of the C heights of two seeds")
    heights.set_title("Whether the seeds buckle the sheet the same way", loc="left")
    heights.legend(handles=[
        Line2D([], [], color=BLUE, lw=2, label="mean of the pairs of seeds"),
        Line2D([], [], ls="", marker="o", ms=5, mfc=BLUE, mec=BLUE, label="two seeds"),
        Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=BLUE, label="two seeds, a run not converged"),
    ], loc="lower left", fontsize=8, framealpha=0.9)
    far = heights.secondary_yaxis("right")
    far.set_yticks([1, 0, -1], ["same\nheights", "unrelated", "mirrored"])
    far.tick_params(length=0, labelsize=8, labelcolor=GRAY)
    far.spines["right"].set_visible(False)

    for ax in (per_frame, shares, heights):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e7e7e7", lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_atoms(top, side, atoms, height, values, cmap, norm):
    """Draw the atoms seen from above and, below that, from the side, coloured by one
    value per atom. The atoms with the largest values are drawn last. Returns the
    circles of the top view for the colour bar."""
    is_si = atoms.numbers == 14
    size = 1.6 * covalent_radii[atoms.numbers]
    order = np.argsort(values)
    # circles in data units, so they keep their size when zooming
    circles = EllipseCollection(
        size[order], size[order], 0, units="xy",
        offsets=atoms.positions[order, :2], offset_transform=top.transData,
        array=values[order], cmap=cmap, norm=norm,
        edgecolors=np.where(is_si[order], SI_EDGE, EDGE),
        linewidths=np.where(is_si[order], 1.6, 0.3),
    )
    top.add_collection(circles)
    top.set_aspect("equal")

    x = atoms.positions[:, 0]
    side.axhline(0, color="#b0b0b0", lw=0.8, zorder=0)
    for species, marker_size, edge, width in ((~is_si, 5, EDGE, 0.2), (is_si, 34, SI_EDGE, 1.6)):
        keep = order[species[order]]
        side.scatter(x[keep], height[keep], s=marker_size, c=values[keep], cmap=cmap, norm=norm, edgecolors=edge, linewidths=width)
    side.set_xlabel("x (Å)")
    return circles


def plot_map(frame, structures, pairs, path):
    """One frame seen from above and from the side: the heights that every seed ends
    with, and how far apart the seeds put every atom."""
    fig, axes = plt.subplots(
        2, len(structures) + 1, figsize=(5 * len(structures) + 5.6, 6.8), sharex=True, sharey="row",
        height_ratios=[4, 1], layout="constrained",
    )

    # heights around the mean height of the sheet
    heights = {seed: atoms.positions[:, 2] - atoms.positions[atoms.numbers == 6, 2].mean() for seed, atoms in structures.items()}
    for (top, side), (seed, atoms) in zip(axes.T, structures.items()):
        circles = draw_atoms(top, side, atoms, heights[seed], heights[seed], HEIGHT_CMAP, Normalize(-HEIGHT_LIMIT, HEIGHT_LIMIT))
        note = "" if atoms.info["converged"] else ", not converged"
        top.set_title(f"Seed {seed}: E = {atoms.get_potential_energy():.1f} eV{note}", loc="left")
    fig.colorbar(circles, ax=axes[:, :-1], label="height z (Å)", extend="both", shrink=0.6, pad=0.01)

    # for every atom the two seeds that put it furthest apart. The atoms are drawn
    # where the first seed has them
    seed, atoms = next(iter(structures.items()))
    furthest = np.max([pair["distance"] for pair in pairs.values()], axis=0)
    top, side = axes[:, -1]
    circles = draw_atoms(top, side, atoms, heights[seed], furthest, DISTANCE_CMAP, Normalize(0, DISTANCE_LIMIT))
    top.set_title(f"Largest distance between two seeds, at the positions of seed {seed}", loc="left")
    fig.colorbar(circles, ax=axes[:, -1], label="distance (Å)", extend="max", shrink=0.6, pad=0.02)

    cell = atoms.cell.lengths()
    axes[0, 0].set(xlim=(-2, cell[0] + 2), ylim=(-2, cell[1] + 2), ylabel="y (Å)")
    highest = max(np.abs(height).max() for height in heights.values())
    axes[1, 0].set(ylim=(-1.1 * highest, 1.1 * highest), ylabel="z (Å)")
    c = Line2D([], [], ls="", marker="o", ms=6, mfc="#efefef", mec=EDGE, mew=0.3, label="C")
    si = Line2D([], [], ls="", marker="o", ms=9, mfc="#efefef", mec=SI_EDGE, mew=1.6, label="Si")
    axes[0, 0].legend(handles=[c, si], loc="upper right", framealpha=0.9)
    fig.suptitle(f"Frame {frame}", x=0.01, ha="left")

    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    seeds = read_seeds()
    if len(seeds) < 2:
        raise SystemExit(f"Found {len(seeds)} relaxation_s<seed> folders in {SIMULATION}, two are needed. Run scripts/run_relaxation.py --seed <seed>")

    # {frame: {seed: atoms}} for the frames that every seed has
    frames = sorted(set.intersection(*(set(frames) for frames in seeds.values())))
    structures = {frame: {seed: seeds[seed][frame] for seed in seeds} for frame in frames}

    # {frame: {(seed a, seed b): comparison}}
    comparisons = {}
    for frame in tqdm(frames, desc="Comparing seeds"):
        atoms = list(structures[frame].values())
        if any(len(a) != len(atoms[0]) or (a.numbers != atoms[0].numbers).any() for a in atoms):
            print(f"Frame {frame} left out: the seeds do not have the same atoms")
            continue
        comparisons[frame] = {(a, b): compare(structures[frame][a], structures[frame][b]) for a, b in combinations(seeds, 2)}
    if len(comparisons) == 0:
        raise SystemExit("No frame that all seeds have")

    vibration = thermal_vibration()
    print_summary(comparisons, seeds, vibration)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_summary(comparisons, vibration, OUTPUT / "seeds.png")
    print(f"\n > saved: {OUTPUT / 'seeds.png'}")

    (OUTPUT / "seeds").mkdir(exist_ok=True)
    for frame, pairs in tqdm(comparisons.items(), desc="Plotting frames"):
        plot_map(frame, structures[frame], pairs, OUTPUT / "seeds" / f"frame_{frame}.png")
    print(f" > saved {len(comparisons)} frames: {OUTPUT / 'seeds'}")


if __name__ == "__main__":
    main()
