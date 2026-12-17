"""Step 1: starting structures for the relaxation, one file per frame.

Reads the frames written by `scripts/convert_data_to_xyz.py` (image positions in Å, all atoms at the same height)
and writes `results/inputs/frame_XX.xyz` with:

- x, y = the image positions; z = the sheet height plus a small random height (`--z-rattle`, Å). A perfectly flat
  start stays flat (by symmetry no atom feels a force along z), so the rattle lets the sheet buckle if it wants to.
- **close pairs split vertically**: some spots are detected twice, or two atoms sit almost on top of each other in
  projection. Atoms closer than `--pair-split` (C–C) or `--pair-split-si` (pairs with a Si) in the image start one
  above the other, with a 3D distance of a typical bond (1.42 Å C–C, 1.80 Å Si–C, 2.30 Å Si–Si). Nothing is merged:
  the relaxation keeps them as two atoms or pulls them back together. In a cluster of 3–4 detections the further
  atoms take the height (in the sheet, or a split height above or below a placed partner) that keeps them farthest,
  relative to the bond, from the atoms already placed. Without the split, such pairs collapse onto each other
  (0.1–0.3 Å apart): a false minimum of the models, far outside their training data.
- arrays['stem_xy'] = the image positions (Å), arrays['border'] = atoms within `--border` Å of the image edge (they
  stand in for the sheet around the image: x, y fixed in the relaxation; no periodic boundaries, because the image
  edges do not match across a periodic seam).

Example:
    python 01_prepare_frames.py                       # all 50 frames, default settings
    python 01_prepare_frames.py --frames 0 25 49
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from ase.io import read, write
from scipy.spatial import cKDTree

from common import REPO, RESULTS

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--frames-xyz", default=str(REPO / "data" / "geometries" / "Graphene_Si_STEM_experimental.xyz"),
               help="multi-frame xyz from scripts/convert_data_to_xyz.py")
p.add_argument("--out", default=str(RESULTS / "inputs"))
p.add_argument("--frames", type=int, nargs="*", default=None, help="frame numbers (default: all)")
p.add_argument("--z-rattle", type=float, default=0.1, help="Å, width of the random starting heights")
p.add_argument("--pair-split", type=float, default=0.8, help="Å, split C–C pairs closer than this in the image")
p.add_argument("--pair-split-si", type=float, default=1.2, help="Å, split pairs with a Si closer than this")
p.add_argument("--bond", type=float, nargs=3, default=[1.42, 1.80, 2.30], help="Å, starting 3D distance C–C, Si–C, Si–Si")
p.add_argument("--border", type=float, default=4.0, help="Å, border strip along the image edge")
args = p.parse_args()

frames = read(args.frames_xyz, ":")
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)


def split_close_pairs(a, xy, z0, rng):
    """Move close image pairs (and clusters) to separate heights; returns the number of pairs."""
    Z = a.numbers
    bond = lambda i, j: args.bond[int(Z[i] == 14) + int(Z[j] == 14)]
    limit = lambda i, j: args.pair_split_si if (Z[i] == 14 or Z[j] == 14) else args.pair_split
    cand = cKDTree(xy).query_pairs(max(args.pair_split, args.pair_split_si), output_type="ndarray")
    pairs = [(i, j) for i, j in cand.tolist() if np.linalg.norm(xy[i] - xy[j]) < limit(i, j)]
    nbr = {}
    for i, j in pairs:
        nbr.setdefault(i, set()).add(j); nbr.setdefault(j, set()).add(i)
    dz = lambda i, j: np.sqrt(max(bond(i, j) ** 2 - np.sum((xy[i] - xy[j]) ** 2), 0.0))
    placed = set()
    for i, j in sorted(pairs, key=lambda q: np.linalg.norm(xy[q[0]] - xy[q[1]])):      # closest pairs first
        if i in placed or j in placed:
            continue
        up, dn = (i, j) if rng.random() < 0.5 else (j, i)                              # a new cluster: one up, one down
        a.positions[up, 2] = z0 + dz(i, j) / 2; a.positions[dn, 2] = z0 - dz(i, j) / 2
        placed |= {i, j}; todo = (nbr[i] | nbr[j]) - placed
        while todo:                                                                  # further atoms of the cluster
            o = min(todo, key=lambda o: min(np.linalg.norm(xy[o] - xy[q]) for q in nbr[o] & placed))
            ps = list(nbr[o] & placed)
            options = [z0] + [a.positions[q, 2] + s * dz(o, q) for q in ps for s in (+1, -1)]
            score = lambda z: min(np.sqrt(np.sum((xy[o] - xy[q]) ** 2) + (z - a.positions[q, 2]) ** 2) / bond(o, q) for q in ps)
            a.positions[o, 2] = max(options, key=lambda z: (round(score(z), 3), -abs(z - z0)))
            placed.add(o); todo = (todo | nbr[o]) - placed
    return len(pairs)


for k, f in enumerate(frames):
    if args.frames is not None and k not in args.frames:
        continue
    a = f.copy(); xy = a.positions[:, :2].copy()
    rng = np.random.default_rng(k)                                                   # seed: frame number
    z0 = a.cell[2, 2] / 2
    a.positions[:, 2] = z0 + rng.normal(0, args.z_rattle, len(a))
    n_split = split_close_pairs(a, xy, z0, rng) if args.pair_split else 0
    lo, hi = xy.min(0), xy.max(0)
    a.arrays["border"] = ((xy - lo) < args.border).any(1) | ((hi - xy) < args.border).any(1)
    a.arrays["stem_xy"] = xy
    a.info.update(frame=k, split_rule=f"CC<{args.pair_split} Si<{args.pair_split_si}", z_rattle=args.z_rattle)
    write(out / f"frame_{k:02d}.xyz", a, format="extxyz")
    print(f"frame {k}: {len(a)} atoms, {n_split} close pairs split, {a.arrays['border'].sum()} border atoms")
