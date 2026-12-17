"""Step 2: relax every frame with the MAD-PET committee (mean force of the 3 seeds). GPU recommended.

No periodic boundaries. Border atoms keep their image x, y and can move along z (`--border-fixed`: fixed
completely); all other atoms relax freely in 3D, starting from the image x, y (step 1). FIRE until the largest
force on a free atom is below `--fmax`.

Writes `results/relaxed/frame_XX.xyz` (energy, mean forces, arrays['forces_std'] = spread of the members'
forces in eV/Å, info: converged, steps) and one line per frame in `results/relaxed/relax_log.jsonl`. A frame that
is already there is skipped, so a stopped run can be started again. ~1–2 min per 2000-atom frame on the GPU.

Example:
    python 02_relax.py
    python 02_relax.py --inputs results/inputs --out results/relaxed --models /path/s0 /path/s1 /path/s2
"""
from argparse import ArgumentParser
from pathlib import Path
import json, time

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.optimize import FIRE

from common import DEFAULT_MODELS, RESULTS, border_constraints, committee, frame_files

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--inputs", default=str(RESULTS / "inputs"))
p.add_argument("--out", default=str(RESULTS / "relaxed"))
p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="model folders (each contains best/)")
p.add_argument("--fmax", type=float, default=0.05, help="eV/Å")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--maxstep", type=float, default=0.1, help="Å, largest move per FIRE step")
p.add_argument("--border-fixed", action="store_true", help="fix border atoms completely (default: z free)")
args = p.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
calc = None
for f in frame_files(args.inputs):
    target = out / f.name
    if target.exists():
        continue
    calc = calc or committee(args.models)
    atoms = read(f)
    border = atoms.arrays["border"].astype(bool)
    atoms.set_constraint(border_constraints(atoms, border_z_free=not args.border_fixed))
    atoms.calc = calc
    t = time.time()
    opt = FIRE(atoms, maxstep=args.maxstep, logfile=None)
    converged = bool(opt.run(fmax=args.fmax, steps=args.steps))
    energy, forces = atoms.get_potential_energy(), atoms.get_forces(apply_constraint=False)
    res = atoms.copy(); res.set_constraint()
    res.calc = SinglePointCalculator(res, energy=energy, forces=forces)
    res.arrays["forces_std"] = calc.forces_std.copy()
    res.info.update(model="committee_madpet", converged=converged, steps=int(opt.nsteps))
    write(target, res, format="extxyz")
    row = dict(structure=f.stem, n_atoms=len(atoms), converged=converged, steps=int(opt.nsteps),
               seconds=round(time.time() - t, 1), energy=float(energy),
               max_force_end=float(np.linalg.norm(forces[~border], axis=1).max()),
               forces_std_max=float(calc.forces_std[~border].max()))
    with open(out / "relax_log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
print("ALL DONE", flush=True)
