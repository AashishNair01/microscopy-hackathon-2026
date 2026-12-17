
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

import ase
from ase.data import covalent_radii
from ase.io import read
from ase.visualize import view
from ase.visualize.plot import plot_atoms

from tqdm import tqdm

# Relaxed vs. experimental vs. thermal equilibrium

# blue (below the plane) <-> red (above), neutral gray where the sheet is flat
HEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "height", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5a9a4", "#ec4647", "#8f1a20"])
EDGE = "#555555"      # thin outline, keeps the pale (flat) atoms visible on white
SI_EDGE = "#191919"   # heavy outline marks the Si dopants



def load_frame(frame):
    data = Path(__file__).parent.parent.resolve() / "data"
    return {
        "Experimental" : read( data / "geometries" / "Graphene_Si_STEM_experimental.xyz", index=frame ),
        "Relaxation (0 K)" : read( data / "simulation" / "relaxation_s0" / f"frame_{frame}.xyz" ),
        "Thermal Equilibrium (300 K)" : read( data / "simulation" / "thermal_equilibration_s0" / f"frame_{frame}.xyz" ),
    }


def plot_frame(frame, path=None, zlim=2.0, radii=0.8):
    # Top view with the atoms coloured by their height z, and below it the same
    # atoms seen from the side, so buckling shows up in both.
    # zlim: height in Å at which the colour scale saturates. It is the same for
    #       every panel and frame, so that they can be compared.
    structures = load_frame(frame)
    norm = Normalize(-zlim, zlim)

    fig, axes = plt.subplots(
        2, len(structures), figsize=(15, 6.6), sharex=True, sharey="row",
        height_ratios=[4, 1], layout="constrained",
    )

    for (top, side), (title, atoms) in zip(axes.T, structures.items()):
        x, y, z = atoms.positions.T
        is_si = atoms.numbers == 14
        size = 2 * radii * covalent_radii[atoms.numbers]
        order = np.argsort(z)  # draw the highest atoms last, as seen from above

        # circles in data units, so they keep their size when zooming
        circles = EllipseCollection(
            size[order], size[order], 0, units="xy",
            offsets=np.column_stack([x, y])[order], offset_transform=top.transData,
            array=z[order], cmap=HEIGHT_CMAP, norm=norm,
            edgecolors=np.where(is_si[order], SI_EDGE, EDGE),
            linewidths=np.where(is_si[order], 1.6, 0.3),
        )
        top.add_collection(circles)
        top.set_aspect("equal")
        top.set_title(title)

        side.axhline(0, color="#b0b0b0", lw=0.8, zorder=0)
        side.scatter(x[~is_si], z[~is_si], s=5, c=z[~is_si], cmap=HEIGHT_CMAP, norm=norm,
                     edgecolors=EDGE, linewidths=0.2)
        side.scatter(x[is_si], z[is_si], s=34, c=z[is_si], cmap=HEIGHT_CMAP, norm=norm,
                     edgecolors=SI_EDGE, linewidths=1.6)
        side.set_xlabel("x (Å)")

    cell = structures["Experimental"].cell.lengths()
    axes[0, 0].set(xlim=(-2, cell[0] + 2), ylim=(-2, cell[1] + 2), ylabel="y (Å)")
    zmax = max(np.abs(atoms.positions[:, 2]).max() for atoms in structures.values())
    axes[1, 0].set(ylim=(-1.1 * zmax, 1.1 * zmax), ylabel="z (Å)")

    fig.colorbar(circles, ax=axes, label="height z (Å)", extend="both", shrink=0.6, pad=0.01)
    c = Line2D([], [], ls="", marker="o", ms=6, mfc="#efefef", mec=EDGE, mew=0.3, label="C")
    si = Line2D([], [], ls="", marker="o", ms=9, mfc="#efefef", mec=SI_EDGE, mew=1.6, label="Si")
    axes[0, -1].legend(handles=[c, si], loc="upper right", framealpha=0.9)

    if not path is None:
        plt.savefig(path, dpi=150)
    #plt.show()


if __name__ == "__main__":
    overwrite = False
    folder = Path(__file__).parent.parent.resolve() / "plots" / "geometry"
    folder.mkdir(exist_ok=True, parents=True)
    for frame in tqdm(range(37), desc="Plotting frames"):
        path = folder / f"frame_{frame}.png"
        if not path.is_file():
            plot_frame(frame, path)