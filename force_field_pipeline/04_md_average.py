"""Step 4: time averages of the MD trajectories (runs on a laptop).

For every finished trajectory: the average position of each atom over the window after `--equil-ps`, its
fluctuation (RMS distance from the average, in 3D and in the plane), and a summary line (temperature and potential
energy in the window, and the drift of the potential energy: a large drift means the structure is still changing,
usually slow ripples growing).

Writes `results/md/average/frame_XX.xyz` (positions = time average; arrays fluct, fluct_xy in Å; the starting
structure's border and stem_xy) and `results/md/md_summary.csv`.

Example:
    python 04_md_average.py
"""
from argparse import ArgumentParser
from pathlib import Path
import csv

import numpy as np
from ase.io import read, write

from common import RESULTS

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--traj", default=str(RESULTS / "md" / "traj"))
p.add_argument("--start", default=str(RESULTS / "relaxed"), help="the relaxed structures the MD started from")
p.add_argument("--out", default=str(RESULTS / "md"))
p.add_argument("--equil-ps", type=float, default=1.0, help="ps discarded at the start")
args = p.parse_args()

out = Path(args.out); (out / "average").mkdir(parents=True, exist_ok=True)
rows = []
for d in sorted(Path(args.traj).glob("frame_*")):
    if not (d / "DONE").exists():
        continue
    T = read(d / "traj.xyz", ":")
    w = [s for s in T if s.info["time_ps"] >= args.equil_ps - 1e-9]
    P = np.array([s.positions for s in w]); mean = P.mean(0); dev = P - mean
    start = read(Path(args.start) / f"{d.name}.xyz")
    a = start.copy(); a.calc = None; a.positions = mean
    for key in ("forces", "forces_std"):
        a.arrays.pop(key, None)
    a.arrays["fluct"] = np.sqrt((dev ** 2).sum(-1).mean(0))
    a.arrays["fluct_xy"] = np.sqrt((dev[..., :2] ** 2).sum(-1).mean(0))
    a.info.update(window_ps=f"{args.equil_ps}-{T[-1].info['time_ps']}", snapshots=len(w))
    write(out / "average" / f"{d.name}.xyz", a, format="extxyz")
    t = np.array([s.info["time_ps"] for s in w]); temp = np.array([s.info["temperature"] for s in w])
    ep = np.array([s.info["epot"] for s in w]) - T[0].info["epot"]
    rows.append(dict(frame=int(d.name.split("_")[1]), n_atoms=len(a), snapshots=len(w),
                     T_mean_K=round(temp.mean(), 1), T_std_K=round(temp.std(), 1),
                     epot_rise_eV=round(ep.mean(), 2), epot_drift_eV_per_ps=round(np.polyfit(t, ep, 1)[0], 3),
                     fluct_xy_median_A=round(float(np.median(a.arrays["fluct_xy"][~a.arrays["border"].astype(bool)])), 4)))
    print(rows[-1])
with open(out / "md_summary.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print(f"{len(rows)} frames averaged")
