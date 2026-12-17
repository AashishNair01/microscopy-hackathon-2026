"""Step 8: which atoms leave in the next frame: labels and per-atom features (runs on a laptop, ~1 min).

**Labels**: frame k+1 is aligned onto frame k (shift, rotation, then a smooth local correction because the scan
distortion changes between frames; matched atoms are then 0.13–0.2 Å apart). An atom of frame k is
`lost` if no atom of frame k+1 lies within `--lost-dist` Å (shorter than any bond: the site is empty), and
`lost_for_good` if also no atom of frame k+2 does (detections flicker). Only atoms at least `--edge` Å inside the
region seen in both frames count (`has_k2`: also inside the region of frame k+2).

**Features** of each atom in frame k (relaxed structure of that frame):
    nb_image     neighbours within 1.9 Å in the image (baseline, no force field)
    is_si        Si (1) or C (0)
    nb_relaxed   bonds in the relaxed 3D structure
    e_site       site energy (committee mean, eV) above the median of its element over all frames
    e_site_std   spread of the 3 models' site energies (eV)
    f_spread     spread of the 3 models' forces at the relaxed structure (eV/Å)
    height       |distance from the local sheet plane| after relaxation (Å)
    relax_shift  local in-plane shift from the image during relaxation (Å)
    fluct        in-plane MD fluctuation (Å; empty for frames without an MD average)

Writes `results/loss/atoms.csv` (one row per counted atom) and `results/loss/pairs.csv` (alignment quality and
loss rate per frame pair).

Example:
    python 08_loss_dataset.py
"""
from argparse import ArgumentParser
from pathlib import Path
import csv

import numpy as np
from ase.io import read
from scipy.spatial import cKDTree

from common import RESULTS, align_frames, bond_lists, frame_files, frame_number, local_sheet_height

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--relaxed", default=str(RESULTS / "relaxed"))
p.add_argument("--sites", default=str(RESULTS / "site_energies"))
p.add_argument("--average", default=str(RESULTS / "md" / "average"))
p.add_argument("--out", default=str(RESULTS / "loss"))
p.add_argument("--lost-dist", type=float, default=1.0)
p.add_argument("--edge", type=float, default=4.0)
args = p.parse_args()

A = {frame_number(f): read(f) for f in frame_files(args.relaxed)}
K = sorted(A)
S = {k: np.load(Path(args.sites) / f"frame_{k:02d}.npz") for k in K}
obs = {k: A[k].arrays["stem_xy"] for k in K}
E_all = np.concatenate([S[k]["site_energy"].mean(0) for k in K]); Z_all = np.concatenate([A[k].numbers for k in K])
E_ref = {z: float(np.median(E_all[Z_all == z])) for z in (6, 14)}


def overlap(a, b, edge):
    lo, hi = np.maximum(a.min(0), b.min(0)) + edge, np.minimum(a.max(0), b.max(0)) - edge
    return ((a > lo) & (a < hi)).all(1)


def local_shift_plain(xy, ref):
    v = xy - ref; near = cKDTree(ref).query_ball_point(ref, 3.0)
    return np.linalg.norm(v - np.array([v[j].mean(0) for j in near]), axis=1)


out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
rows, pairs = [], []
for k in K[:-1]:
    a = obs[k]; b = align_frames(a, obs[k + 1])
    d1 = cKDTree(b).query(a)[0]; inside = overlap(a, b, args.edge); lost = d1 > args.lost_dist
    if k + 2 in obs:
        c = align_frames(a, obs[k + 2]); d2 = cKDTree(c).query(a)[0]
        inside2 = inside & overlap(a, c, args.edge); good = lost & (d2 > args.lost_dist)
    else:
        inside2 = np.zeros(len(a), bool); good = np.zeros(len(a), bool)
    pairs.append(dict(frame=k, median_match_A=round(float(np.median(d1[d1 < 0.8])), 4), atoms=int(inside.sum()),
                      lost_pct=round(100 * lost[inside].mean(), 2),
                      lost_for_good_pct=round(100 * good[inside2].mean(), 2) if inside2.any() else ""))
    at = A[k]; E = S[k]["site_energy"]
    nb_img = np.array([len(n) - 1 for n in cKDTree(a).query_ball_point(a, 1.9)])
    e = E.mean(0) - np.array([E_ref[z] for z in at.numbers]); e_std = E.std(0)
    h = np.abs(local_sheet_height(at)); rs = local_shift_plain(at.positions[:, :2], a)
    nbr = np.array([len(x) for x in bond_lists(at)])
    fl = np.full(len(at), np.nan); fa = Path(args.average) / f"frame_{k:02d}.xyz"
    if fa.exists():
        av = read(fa)
        if len(av) == len(at):
            fl = av.arrays["fluct_xy"]
    for i in np.flatnonzero(inside):
        rows.append(dict(frame=k, atom=int(i), nb_image=int(nb_img[i]), is_si=int(at.numbers[i] == 14), nb_relaxed=int(nbr[i]),
                         e_site=round(float(e[i]), 5), e_site_std=round(float(e_std[i]), 5),
                         f_spread=round(float(S[k]["forces_std"][i]), 5), height=round(float(h[i]), 4),
                         relax_shift=round(float(rs[i]), 4), fluct="" if np.isnan(fl[i]) else round(float(fl[i]), 4),
                         lost=int(lost[i]), lost_for_good=int(good[i]), has_k2=int(inside2[i])))
    print(pairs[-1], flush=True)
for name, data in [("atoms.csv", rows), ("pairs.csv", pairs)]:
    with open(out / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
print(f"{len(rows)} atoms from {len(pairs)} frame pairs -> {out}")
