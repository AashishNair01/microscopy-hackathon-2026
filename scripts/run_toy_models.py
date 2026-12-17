# Energy of a single Si atom above a graphene sheet, and the force on it, as a
# function of its height. The Si atom sits at x = y = 0, the centre of a hexagon,
# and is moved along z while the sheet stays flat and fixed. The energy is given
# relative to the Si atom far away from the sheet. The force is the z-component of
# the force on the Si atom, so a negative force pulls it towards the sheet.
# Output goes to data/simulation/curves/: silicon_height.npz with the arrays
# "distance" (Å), "energy" (eV) and "force" (eV/Å), and silicon_height.png with
# the plot.
#
# Example:
#   python scripts/simulate_silicon.py

from pathlib import Path
import matplotlib

matplotlib.use("Agg")           # the plot is only saved, so no display is needed
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.io import read


from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.adsorption import AdsorbateSiteFinder

ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.append(str(ROOT))
from utils.models import load_flashcart
from utils.geometry import hexagonal_graphene_grid

grid_size = (20,20)
OUTPUT = ROOT / "data" / "simulation" / "toy-curves"
FLASHCART_PATH = ROOT / "models" / "flashcart_mad-pet" / "i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s0"

def main():
    graphene = hexagonal_graphene_grid(grid_size[0], grid_size[1])
    graphene.cell.pbc = True

    calc = load_flashcart(FLASHCART_PATH)


    HEIGHT_MIN = 0.0                # Å
    HEIGHT_MAX = 5.0                # Å
    HEIGHT_STEP = 0.1               # Å

    atoms = graphene.copy()
    atoms.calc = calc
    n_height = round((HEIGHT_MAX - HEIGHT_MIN) / HEIGHT_STEP) + 1
    height = np.linspace(HEIGHT_MIN, HEIGHT_MAX, n_height)
    energy = np.zeros_like(height)
    force = np.zeros_like(height)
    for i, z in enumerate(height):
            atoms.positions[-1, 2] = graphene.positions[-1,2] + z
            # FlashCart only keeps the properties of its last call, so ask for energy
            # and forces together
            calc.calculate(atoms, ["energy", "forces"])
            energy[i] = calc.results["energy"]
            force[i] = calc.results["forces"][-1, 2]

    atoms.positions[-1, 2] = 0
    e_0 = atoms.get_potential_energy()
    energy = energy - e_0

    i_min = np.argmin(energy)
    print(f"Minimum: E = {energy[i_min]:.3f} eV at z = {height[i_min]:.2f} Å")
    print(f"         F = {force[i_min]:.3f} eV/Å there")
    print(f"z = {height[-1]:.2f} Å: E = {energy[-1]:.2e} eV, F = {force[-1]:.2e} eV/Å")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"carbon_curve_{grid_size[0]}x{grid_size[1]}.npz"
    np.savez(path, distance=height, energy=energy, force=force)
    print(f" > saved: {path}")

    figure, (axis_energy, axis_force) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 7.0))
    axis_energy.set_title("Binding curve C-C (graphene)")
    axis_energy.plot(height, energy, marker=".")
    axis_energy.axhline(0.0, color="gray", linewidth=0.5)
    axis_energy.set_ylabel("Energy / eV")
    axis_force.plot(height, force, marker=".")
    axis_force.axhline(0.0, color="gray", linewidth=0.5)
    axis_force.set_ylabel("Force on C along z / (eV/Å)")
    axis_force.set_xlabel("Distance / Å")
    figure.tight_layout()
    path = OUTPUT / f"carbon_curve_{grid_size[0]}x{grid_size[1]}.png"
    figure.savefig(path, dpi=200)
    print(f" > saved: {path}")



    # adsorption sites of the sheet: on top of a C atom, on the bridge between two
    # bonded C atoms and in the hollow at the centre of a hexagon. Only x and y of a
    # site are used, the height is scanned below
    struct = AseAtomsAdaptor.get_structure(graphene)
    asf = AdsorbateSiteFinder(struct, mi_vec=[0, 0, 1])
    sites = asf.find_adsorption_sites(distance=2.0)
    site_names = ["ontop", "bridge", "hollow"]

    # the scan must not start at z = 0: on the ontop site the Si atom would then sit
    # exactly on a C atom, and the model cannot handle two atoms at zero distance
    # (the direction between them is undefined, which trips a device-side assert)
    HEIGHT_MIN = 0.1                # Å
    HEIGHT_MAX = 5.0                # Å
    HEIGHT_STEP = 0.1               # Å

    # both ends are included
    n_height = round((HEIGHT_MAX - HEIGHT_MIN) / HEIGHT_STEP) + 1
    height = np.linspace(HEIGHT_MIN, HEIGHT_MAX, n_height)

    # the Si atom is the last atom
    atoms = graphene + Atoms("Si", positions=[[0.0, 0.0, 0.0]])
    atoms.calc = calc

    # z -> infinity: the model only sees atoms within its cutoff, so the energy is
    # constant beyond it and no fit is needed. Halfway up the periodic box the Si
    # atom is as far from the sheet and its periodic image as it can get. This
    # reference is the same for every site
    atoms.positions[-1, 2] = atoms.cell[2, 2] / 2
    e_inf = atoms.get_potential_energy()
    print(f"E(z -> infinity) = {e_inf:.3f} eV")

    energies = dict()
    forces = dict()
    for s in site_names:
        atoms.positions[-1, :2] = sites[s][0][:2]

        energy = np.zeros_like(height)
        force = np.zeros_like(height)
        for i, z in enumerate(height):
            atoms.positions[-1, 2] = z
            # FlashCart only keeps the properties of its last call, so ask for energy
            # and forces together
            calc.calculate(atoms, ["energy", "forces"])
            energy[i] = calc.results["energy"]
            force[i] = calc.results["forces"][-1, 2]
        energies[s] = energy - e_inf
        forces[s] = force

        i_min = np.argmin(energies[s])
        x, y = atoms.positions[-1, :2]
        print(f"{s} (x = {x:.3f} Å, y = {y:.3f} Å)")
        print(f"  Minimum: E = {energies[s][i_min]:.3f} eV at z = {height[i_min]:.2f} Å")
        print(f"           F = {forces[s][i_min]:.3f} eV/Å there")
        print(f"  z = {height[-1]:.2f} Å: E = {energies[s][-1]:.2e} eV, F = {forces[s][-1]:.2e} eV/Å")

    path = OUTPUT / f"silicon_curve_{grid_size[0]}x{grid_size[1]}.npz"
    arrays = {"distance": height}
    for s in site_names:
        arrays[f"energy_{s}"] = energies[s]
        arrays[f"force_{s}"] = forces[s]
    np.savez(path, **arrays)
    print(f" > saved: {path}")

    figure, (axis_energy, axis_force) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 7.0))
    axis_energy.set_title("Binding curve Si-C (graphene)")
    for s in site_names:
        axis_energy.plot(height, energies[s], marker=".", label=s)
        axis_force.plot(height, forces[s], marker=".", label=s)
    axis_energy.axhline(0.0, color="gray", linewidth=0.5)
    axis_energy.set_ylabel("Energy / eV")
    axis_energy.legend()
    axis_force.axhline(0.0, color="gray", linewidth=0.5)
    axis_force.set_ylabel("Force on Si along z / (eV/Å)")
    axis_force.set_xlabel("Distance / Å")
    figure.tight_layout()
    path = OUTPUT / f"silicon_curve_{grid_size[0]}x{grid_size[1]}.png"
    figure.savefig(path, dpi=200)
    print(f" > saved: {path}")


if __name__ == "__main__":
    main()
