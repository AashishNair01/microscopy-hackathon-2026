import numpy as np
from ase.atoms import Atoms

def hexagonal_graphene_grid(n, m, a=2.46, box_height=40.0):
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

    atoms = Atoms(f"C{N}", positions, cell=[n * a1, m * a2, [0, 0, box_height]], pbc=True)
    atoms.cell.pbc = True
    return atoms
