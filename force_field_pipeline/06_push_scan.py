"""Step 6: push scans: the energy of one atom moved perpendicular to the sheet (along z). GPU recommended.

Why along z: an electron of the beam transfers momentum almost entirely along the beam, perpendicular to the sheet.

For every task of step 5 and every height h (`--h-min` … `--h-max`, step `--h-step`) the atom sits at
z = z_sheet + h (h < 0: below the sheet):
  rigid:   only that atom moves, everything else stays at the relaxed positions (a sudden push, as by the beam).
           One energy per height.
  relaxed: that atom's height is held, its x, y and all other non-fixed atoms relax (a slow push). Every
           `--relaxed-every`-th height with |h| <= `--relaxed-max`; starts at the minimum and walks outwards both
           ways, each point starting from its neighbour.

Writes `results/scans/results/<task>.json` (heights, each member's energy and the mean z force on the atom per
height and mode, the energies at the minimum itself) and `<task>_relaxed.xyz` (relaxed structure per height).
A task whose .json exists is skipped.

Cost: ~0.09 s per committee evaluation of a ~140-atom patch (fixed overhead: the GPU is mostly idle), so ~8 s for a
rigid scan and ~2 min for a relaxed one. Run several processes on one GPU with `--shard k/n` (each takes every n-th
task): 3 processes are ~2.5× faster.

Example:
    for k in 0 1 2; do python 06_push_scan.py --shard $k/3 & done; wait
"""
from argparse import ArgumentParser
from pathlib import Path
import json, time

import numpy as np
from ase.constraints import FixAtoms, FixedPlane
from ase.io import read, write
from ase.optimize import FIRE

from common import DEFAULT_MODELS, RESULTS, committee

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--inputs", default=str(RESULTS / "scans" / "tasks"))
p.add_argument("--out", default=str(RESULTS / "scans" / "results"))
p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
p.add_argument("--h-min", type=float, default=-4.0)
p.add_argument("--h-max", type=float, default=4.0)
p.add_argument("--h-step", type=float, default=0.1)
p.add_argument("--relaxed-every", type=int, default=5)
p.add_argument("--relaxed-max", type=float, default=3.0)
p.add_argument("--fmax", type=float, default=0.05, help="eV/Å, relaxed mode")
p.add_argument("--steps", type=int, default=500, help="max optimizer steps per height, relaxed mode")
p.add_argument("--shard", default="0/1", help="k/n: take every n-th task starting at k")
args = p.parse_args()

heights = np.round(np.arange(args.h_min, args.h_max + 1e-9, args.h_step), 4)
k_mid = int(np.argmin(np.abs(heights)))
r_heights = heights[[k for k in range(len(heights)) if (k - k_mid) % args.relaxed_every == 0
                     and abs(heights[k]) <= args.relaxed_max + 1e-9]]
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
sk, sn = (int(x) for x in args.shard.split("/"))
files = sorted(Path(args.inputs).glob("*.xyz"))[sk::sn]
calc = None
print(f"{len(files)} tasks, {len(heights)} rigid / {len(r_heights)} relaxed heights", flush=True)


def point(i):
    return dict(energies=list(calc.energies), fz=float(calc.results["forces"][i, 2]))


for f in files:
    res_file = out / f"{f.stem}.json"
    if res_file.exists():
        continue
    calc = calc or committee(args.models)
    a0 = read(f)
    i = int(a0.info["scan_atom"]); z_sheet = float(a0.info["z_sheet"])
    modes = str(a0.info.get("modes", "rigid relaxed")).split()
    fixed = a0.arrays["fixed"].astype(bool)
    res = dict(task=f.stem, scan_atom=i, z_sheet=z_sheet, h_min_start=float(a0.positions[i, 2] - z_sheet),
               heights=heights.tolist(), n_atoms=len(a0), models=[Path(m).name for m in args.models])
    t0 = time.time()
    if "rigid" in modes:
        a = a0.copy(); a.calc = calc; rows = []
        for h in heights:
            a.positions[i, 2] = z_sheet + h; a.get_potential_energy(); rows.append(point(i))
        res["rigid"] = rows
        a.positions[i, 2] = a0.positions[i, 2]; a.get_potential_energy()
        res["rigid_e_min"] = list(calc.energies)
    if "relaxed" in modes:
        rows = [None] * len(r_heights); geoms = [None] * len(r_heights)
        k0 = int(np.argmin(np.abs(r_heights - res["h_min_start"])))
        for order in (range(k0, len(r_heights)), range(k0 - 1, -1, -1)):
            a = a0.copy()
            if order.start < k0:
                a.positions = geoms[k0].positions
            for k in order:
                a.set_constraint(); a.positions[i, 2] = z_sheet + r_heights[k]
                a.set_constraint([FixAtoms(mask=fixed), FixedPlane([i], [0, 0, 1])]); a.calc = calc
                opt = FIRE(a, logfile=None); conv = bool(opt.run(fmax=args.fmax, steps=args.steps))
                a.get_potential_energy()
                r = point(i); r.update(converged=conv, steps=int(opt.nsteps),
                                       xy_shift=float(np.linalg.norm(a.positions[i, :2] - a0.positions[i, :2])))
                rows[k] = r
                g = a.copy(); g.set_constraint(); g.calc = None
                g.info = dict(task=f.stem, height=float(r_heights[k]), energy=float(np.mean(r["energies"])))
                geoms[k] = g
        res["relaxed"] = rows; res["relaxed_heights"] = r_heights.tolist()
        write(out / f"{f.stem}_relaxed.xyz", geoms, format="extxyz")
    res["seconds"] = round(time.time() - t0, 1)
    res_file.write_text(json.dumps(res))
    print(f"{f.stem}: {len(a0)} atoms, {modes}, {res['seconds']} s", flush=True)
print("ALL DONE", flush=True)
