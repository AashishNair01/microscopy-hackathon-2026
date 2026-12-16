# Generate a periodic graphene sheet, and copies of it with a random hole that are
# relaxed with a FlashCart model. Output goes to data/simulation/graphene/.
#
# Example:
#   python scripts/generate_graphene.py
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from ase.optimize import BFGS
from flashcart.calculators import FlashCartCalculator

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "flashcart_spice" / "i3c5f32l2_s0"

LATTICE_CONSTANT = 2.46         # Å, as in data/geometries/Graphene_primitive.xyz
BOX_HEIGHT = 20.0               # Å

def load_flashcart():
    is_accelerated = torch.cuda.is_available()
    if is_accelerated :
        # compiled prediction pads the graph, so it only recompiles when a system
        # outgrows the padding (roughly once per grid size, ~20-30 s each)
        calc = FlashCartCalculator(checkpoint=MODEL_PATH, device="cuda", compile_mode="mps")
    else:
        print("Flashcart: No acceleration hardware found, using default settings.")
        calc = FlashCartCalculator(checkpoint=MODEL_PATH)
    return calc

def hexagonal_graphene_grid(n, m, a=LATTICE_CONSTANT):
    """Periodic graphene sheet of n x m primitive cells, with 2 atoms per cell."""
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a / 2, a * np.sqrt(3) / 2, 0.0])
    basis = np.array([(a1 + a2) / 3, 2 * (a1 + a2) / 3])

    N = 2 * n * m
    positions = np.zeros((N, 3))
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    shifts = i.reshape(-1, 1) * a1 + j.reshape(-1, 1) * a2
    positions[0::2] = shifts + basis[0]
    positions[1::2] = shifts + basis[1]

    return Atoms(f"C{N}", positions, cell=[n * a1, m * a2, [0, 0, BOX_HEIGHT]], pbc=True)


def remove_gaussian(atoms, calc, rng, s=1.0, k=10, fmax=0.02, steps=500):
    """Remove k atoms, picked with Gaussian weights of width s (Å) around the sheet
    centre, then relax the remaining atoms. The box is kept fixed."""
    atoms = atoms.copy()
    s = np.maximum(1e-9, s)

    # Center (new arrays, so the atoms themselves are not moved)
    x = atoms.positions[:, 0]
    y = atoms.positions[:, 1]
    x = x - (np.max(x) + np.min(x)) / 2
    y = y - (np.max(y) + np.min(y)) / 2

    w = -(x**2 + y**2) / (2.0 * s**2)
    w = w - np.max(w)
    w = np.exp(w)
    w = w / np.sum(w)

    idx = rng.choice(len(atoms), size=k, replace=False, p=w)
    del atoms[idx]

    # in a perfectly flat sheet the z forces are zero by symmetry, so it could never buckle
    atoms.positions[:, 2] += rng.normal(scale=1e-3, size=len(atoms))

    atoms.calc = calc
    converged = BFGS(atoms, logfile=None).run(fmax=fmax, steps=steps)

    # FlashCart only keeps the last computed property, so attach energy and forces explicitly
    relaxed = atoms.copy()
    relaxed.calc = SinglePointCalculator(
        relaxed,
        energy=atoms.get_potential_energy(),
        forces=atoms.get_forces(),
    )
    relaxed.info["converged"] = bool(converged)
    return relaxed


if __name__ == "__main__":
    output = ROOT / "data" / "simulation" / "graphene"
    output.mkdir(parents=True, exist_ok=True)


    n_sample = 3
    rng = np.random.default_rng(0)  # fixed seed, so a rerun gives the same holes

    calc = load_flashcart()
 
    for x in [5, 10, 20]:
        grid = hexagonal_graphene_grid(x, x)
        write(output / f"grid_{x}x{x}.xyz", grid, format="extxyz")

    for x in [5, 10, 20]:
        grid = hexagonal_graphene_grid(x, x)
        for s in [1.0, 2.5, 5.0]:             # Å, width of the hole
            path = output / f"grid_{x}x{x}_hole_{s}.xyz"
            if path.is_file(): continue

            k = min(2 * x**2, int(4 * s**2))  # number of removed atoms
            print(f"Grid size {x}; Hole radius {s}, removing {k} atoms")
        
            configurations = []
            for i in range(n_sample):
                try:
                    atoms = remove_gaussian(grid, calc, rng, s=s, k=k)
                    configurations.append(atoms)
                    print(f" sample {i}: E = {atoms.get_potential_energy():.3f} eV, converged: {atoms.info['converged']}")
                except Exception as e:
                    print(f" sample {i}: Error {e}")

            if len(configurations) > 0:
                
                write(path, configurations, format="extxyz")
                print(f" > saved {len(configurations)} configurations: {path}")
