"""Shared helpers of the force-field pipeline: model loading, the committee calculator, and geometry tools.

The force field is the FlashCart MAD-PET model (Zenodo record 23159584, `scripts/download_flashcart.py mad`),
used as a committee of its 3 seeds: energy and forces are the mean of the members, and the spread of the
members' forces is a per-atom uncertainty.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODEL_DIR = REPO / "models" / "flashcart_mad-pet"
SEEDS = [f"i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s{s}" for s in range(3)]
DEFAULT_MODELS = [str(MODEL_DIR / s) for s in SEEDS]

BOND_CUT = {"CC": 1.85, "SiC": 2.2, "SiSi": 2.7}   # Å: 3D distance counted as a bond


# ----------------------------------------------------------------------------------------------- force field
def load_models(paths, device=None):
    """One FlashCartCalculator per model folder (each contains best/)."""
    import torch
    from flashcart.calculators import FlashCartCalculator
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return [FlashCartCalculator(checkpoint=str(Path(p).expanduser() / "best"), device=device) for p in paths]


def committee(paths, device=None):
    """ASE calculator with the mean energy and forces of several FlashCart models.

    After every calculation: `.energies` (each member's energy, eV) and `.forces_std` (per atom: square root of
    the members' force variance averaged over x, y, z, eV/Å). The mean force is the gradient of the mean energy.
    """
    from ase.calculators.calculator import Calculator, all_changes

    class Committee(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, members):
            super().__init__(); self.members = members; self.energies = None; self.forces_std = None

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = [], []
            for m in self.members:
                f.append(m.get_forces(self.atoms)); e.append(m.get_potential_energy(self.atoms))
            f = np.array(f)
            self.energies = [float(x) for x in e]
            self.forces_std = np.sqrt(f.var(0).mean(-1))
            self.results = {"energy": float(np.mean(e)), "forces": f.mean(0)}

    return Committee(load_models(paths, device))


def border_constraints(atoms, border_z_free=True):
    """Constraints for the open boundary: border atoms (arrays['border']) keep x, y (and z unless border_z_free)."""
    from ase.constraints import FixAtoms, FixedLine
    border = atoms.arrays.get("border", np.zeros(len(atoms), bool)).astype(bool)
    if not border.any():
        return []
    if border_z_free:
        return [FixedLine(np.flatnonzero(border), direction=[0, 0, 1])]
    return [FixAtoms(mask=border)]


# ----------------------------------------------------------------------------------------------- geometry
def bond_lists(atoms, cut=BOND_CUT):
    """For every atom the set of atoms bonded to it (3D distance below the element-pair cutoff)."""
    p, Z = atoms.positions, atoms.numbers
    out = [set() for _ in range(len(atoms))]
    for i, j in cKDTree(p).query_pairs(max(cut.values())):
        key = "SiSi" if (Z[i] == 14 and Z[j] == 14) else ("SiC" if 14 in (Z[i], Z[j]) else "CC")
        if np.linalg.norm(p[i] - p[j]) < cut[key]:
            out[i].add(j); out[j].add(i)
    return out


def local_sheet_height(atoms, r_in=2.5, r_out=6.0):
    """Height of every atom above the local sheet plane: the median height of the atoms r_in–r_out away in the plane."""
    p = atoms.positions; h = np.zeros(len(atoms))
    for i, nb in enumerate(cKDTree(p[:, :2]).query_ball_point(p[:, :2], r_out)):
        nb = np.array(nb); d = np.linalg.norm(p[nb, :2] - p[i, :2], axis=1); ring = nb[d > r_in]
        h[i] = p[i, 2] - np.median(p[ring, 2]) if len(ring) else 0.0
    return h


def kabsch_2d(P, Q):
    """Rotation R and shift t that best map P onto Q (P @ R.T + t ≈ Q)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    return R, qc - pc @ R.T


def local_shift(xy, ref, mask=None, radius=3.0):
    """In-plane distance of xy from the reference (image) positions after a best-fit rotation of the whole frame
    (on `mask`) and removal of the mean shift of the atoms within `radius` (smooth shifts: scan distortion)."""
    mask = np.ones(len(xy), bool) if mask is None else mask
    R, t = kabsch_2d(xy[mask], ref[mask]); v = xy @ R.T + t - ref
    near = cKDTree(ref).query_ball_point(ref, radius)
    return np.linalg.norm(v - np.array([v[j].mean(0) for j in near]), axis=1)


def inner_mask(xy, edge):
    """Atoms at least `edge` Å inside the bounding box of the frame."""
    lo, hi = xy.min(0), xy.max(0)
    return ~(((xy - lo) < edge).any(1) | ((hi - xy) < edge).any(1))


def align_frames(A, B, smooth=8.0):
    """Move the image positions B (a later frame) onto A: grid search of the shift, a best-fit rotation and shift on
    matched atoms, then a smooth local correction (median offset of matched atoms within `smooth` Å), because
    the scan distortion changes from frame to frame."""
    tA = cKDTree(A); best = (0, (0.0, 0.0))
    for dx in np.arange(-6, 6.01, 0.25):
        for dy in np.arange(-6, 6.01, 0.25):
            d, _ = tA.query(B + [dx, dy], distance_upper_bound=0.5); n = np.isfinite(d).sum()
            if n > best[0]:
                best = (n, (dx, dy))
    R, t = np.eye(2), np.array(best[1], float)
    for _ in range(15):
        d, j = tA.query(B @ R.T + t, distance_upper_bound=0.8); m = np.isfinite(d); R, t = kabsch_2d(B[m], A[j[m]])
    Bt = B @ R.T + t
    for _ in range(4):
        d, j = tA.query(Bt, distance_upper_bound=0.8); m = np.isfinite(d)
        v = np.zeros_like(Bt); v[m] = A[j[m]] - Bt[m]
        nb = cKDTree(Bt[m]).query_ball_point(Bt, smooth)
        Bt = Bt + np.array([np.median(v[m][n], axis=0) if len(n) >= 5 else [0.0, 0.0] for n in nb])
    return Bt


def frame_files(folder):
    return sorted(Path(folder).glob("frame_*.xyz"))


def frame_number(path):
    return int(Path(path).stem.split("_")[1])
