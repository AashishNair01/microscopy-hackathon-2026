"""Step 5: choose atoms for the push scans and cut a patch around each (runs on a laptop).

**Stable in the MD**: an atom counts as stable if its bonds are the same in the MD time average as at the relaxed
minimum, its average stays within `--stable-move` of the minimum in the plane, and its in-plane fluctuation is below
`--stable-fluct`. (5 ps only rules out minima that break up at room temperature within ps.)

**Which atoms**: the `--n-frames` frames with the most stable Si away from the image edge (or `--frames`); in
these, every Si at least `--edge` Å from the image edge (unstable ones flagged), plus `--c-per-class` random stable C
per frame from each region: clean lattice, bonded to a Si, hole edge (2 neighbours), 1 neighbour, out of the sheet
(> 0.8 Å from the local sheet plane).

**Patch**: all atoms within `--r-cut` Å (in the plane) of the scanned atom; atoms farther than `--r-free` Å, and
the image border, stay fixed during the scan. A scan on the patch is ~10× faster than on the whole frame; for
`--n-full-check` Si a whole-frame task is added (rigid scan only) to check that the cut does not matter.

Writes `results/scans/tasks/fXX_<El><index>.xyz` with info: scan_atom (index in the patch), z_sheet (local sheet
height, Å), modes, group, n_nb, shift (local shift of the time average from the image, Å), stable.

Example:
    python 05_scan_sites.py                      # the 3 frames with the most stable Si
    python 05_scan_sites.py --frames 4 12 49     # the frames of the scan in results/scans
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from ase.io import read, write

from common import RESULTS, bond_lists, inner_mask, local_shift, frame_files, frame_number

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--relaxed", default=str(RESULTS / "relaxed"))
p.add_argument("--average", default=str(RESULTS / "md" / "average"))
p.add_argument("--out", default=str(RESULTS / "scans" / "tasks"))
p.add_argument("--n-frames", type=int, default=3)
p.add_argument("--frames", type=int, nargs="*", default=None, help="use these frames instead of the top --n-frames")
p.add_argument("--edge", type=float, default=8.0, help="Å from the image edge")
p.add_argument("--stable-move", type=float, default=0.3, help="Å")
p.add_argument("--stable-fluct", type=float, default=0.25, help="Å")
p.add_argument("--c-per-class", type=int, default=2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--r-cut", type=float, default=12.0)
p.add_argument("--r-free", type=float, default=8.0)
p.add_argument("--n-full-check", type=int, default=2)
args = p.parse_args()


def z_sheet_at(a, i):
    d = np.linalg.norm(a.positions[:, :2] - a.positions[i, :2], axis=1)
    return float(np.median(a.positions[(d > 2.5) & (d < 6.0), 2]))


rows = []
for f in frame_files(args.average):
    k = frame_number(f); avg = read(f); s = read(Path(args.relaxed) / f.name)
    if len(avg) != len(s):
        print(f"frame {k}: MD average and relaxed structure differ, skipped"); continue
    obs = s.arrays["stem_xy"]
    shift = local_shift(avg.positions[:, :2], obs, inner_mask(obs, 4.0))
    b_min, b_avg = bond_lists(s), bond_lists(avg)
    move = np.linalg.norm(avg.positions[:, :2] - s.positions[:, :2], axis=1)
    for i in np.flatnonzero(inner_mask(obs, args.edge)):
        nb = b_min[i]; zs = z_sheet_at(s, i); h = float(s.positions[i, 2] - zs)
        if s.numbers[i] == 14:
            g = f"Si, {len(nb)} neighbours"
        elif abs(h) > 0.8:
            g = "C out of sheet"
        elif any(s.numbers[j] == 14 for j in nb):
            g = "C near Si"
        elif len(nb) == 3 and all(len(b_min[j]) == 3 and not any(s.numbers[m] == 14 for m in b_min[j]) for j in nb):
            g = "C lattice"
        elif len(nb) == 2:
            g = "C edge (2 neighbours)"
        elif len(nb) == 1:
            g = "C 1 neighbour"
        else:
            g = "C other"
        stable = b_min[i] == b_avg[i] and move[i] <= args.stable_move and avg.arrays["fluct_xy"][i] <= args.stable_fluct
        rows.append(dict(frame=k, atom=int(i), si=s.numbers[i] == 14, group=g, n_nb=len(nb), shift=float(shift[i]),
                         height=h, z_sheet=zs, stable=bool(stable)))

n_si = {}
for r in rows:
    if r["si"] and r["stable"]:
        n_si[r["frame"]] = n_si.get(r["frame"], 0) + 1
chosen = sorted(args.frames) if args.frames else sorted(sorted(n_si, key=lambda k: -n_si[k])[:args.n_frames])
print("stable Si per frame (top 8):", {k: n_si[k] for k in sorted(n_si, key=lambda k: -n_si[k])[:8]}, "-> chosen", chosen)

sel = sorted([r for r in rows if r["frame"] in chosen and r["si"]], key=lambda r: r["shift"])   # best-matching Si first
rng = np.random.default_rng(args.seed)
for g in ["C lattice", "C near Si", "C edge (2 neighbours)", "C 1 neighbour", "C out of sheet"]:
    for k in chosen:
        pool = [r for r in rows if r["group"] == g and r["frame"] == k and r["stable"]]
        sel += [pool[j] for j in rng.permutation(len(pool))[:args.c_per_class]]

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*.xyz"):
    f.unlink()
n_full = 0
for r in sel:
    s = read(Path(args.relaxed) / f"frame_{r['frame']:02d}.xyz"); i = r["atom"]
    name = f"f{r['frame']:02d}_{'Si' if r['si'] else 'C'}{i}"
    meta = dict(z_sheet=r["z_sheet"], frame=r["frame"], atom_in_frame=i, group=r["group"], n_nb=r["n_nb"],
                shift=round(r["shift"], 4), height_min=round(r["height"], 4), stable=r["stable"])
    d = np.linalg.norm(s.positions[:, :2] - s.positions[i, :2], axis=1); keep = np.flatnonzero(d < args.r_cut)
    pa = s[keep]; pa.calc = None; pa.set_constraint()
    for key in ("forces", "forces_std"):
        pa.arrays.pop(key, None)
    pa.arrays["fixed"] = (d[keep] > args.r_free) | pa.arrays["border"].astype(bool)
    pa.info.update(scan_atom=int(np.flatnonzero(keep == i)[0]), modes="rigid relaxed", **meta)
    write(out / f"{name}.xyz", pa, format="extxyz")
    if r["si"] and n_full < args.n_full_check:
        q = s.copy(); q.calc = None; q.set_constraint()
        for key in ("forces", "forces_std"):
            q.arrays.pop(key, None)
        q.arrays["fixed"] = q.arrays["border"].astype(bool)
        q.info.update(scan_atom=i, modes="rigid", **meta)
        write(out / f"{name}_full.xyz", q, format="extxyz"); n_full += 1
groups = {}
for r in sel:
    groups[r["group"]] = groups.get(r["group"], 0) + 1
print(f"{len(sel)} tasks + {n_full} whole-frame checks:", groups)
