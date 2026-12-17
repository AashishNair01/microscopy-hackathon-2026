"""Step 3: Langevin MD at 300 K of the relaxed frames with the MAD-PET committee. GPU recommended.

Why: a relaxation only finds the nearest minimum. A few ps at room temperature show whether that minimum is
stable or breaks up when the atoms are warm, and give each atom's thermal fluctuation and time-averaged position
(the image averages over ~130 µs per pixel, far longer than atomic vibrations).

Boundary: no periodic boundaries; border atoms fixed completely (with z free, the border strip flapped by > 1 Å
and drove large ripples into the frame). Fixing atoms removes motion and creates no forces, so the relaxed
structure is still a minimum. Seed = frame number.

Writes `results/md/traj/frame_XX/traj.xyz` (a snapshot every `--save-ps`, with time_ps, epot, ekin, temperature
and arrays['forces_std']), `DONE` and one line in `results/md/md_log.jsonl`. ~15 min per 2000-atom frame for 6 ps.

Example:
    python 03_md.py --frames 0 25 49
"""
from argparse import ArgumentParser
from pathlib import Path
import json, time

import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from common import DEFAULT_MODELS, RESULTS, border_constraints, committee, frame_files, frame_number

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--inputs", default=str(RESULTS / "relaxed"))
p.add_argument("--out", default=str(RESULTS / "md" / "traj"))
p.add_argument("--frames", type=int, nargs="*", default=None, help="frame numbers (default: all)")
p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
p.add_argument("--temperature", type=float, default=300.0, help="K")
p.add_argument("--timestep-fs", type=float, default=1.0)
p.add_argument("--time-ps", type=float, default=6.0, help="total simulated time")
p.add_argument("--save-ps", type=float, default=0.1, help="time between saved snapshots")
p.add_argument("--friction", type=float, default=0.01, help="Langevin friction, 1/fs")
p.add_argument("--border-z-free", action="store_true", help="border atoms keep x, y but move along z")
args = p.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
n_steps = int(round(args.time_ps * 1000 / args.timestep_fs))
every = int(round(args.save_ps * 1000 / args.timestep_fs))
calc = None
for f in frame_files(args.inputs):
    k = frame_number(f)
    if args.frames is not None and k not in args.frames:
        continue
    d = out / f.stem
    if (d / "DONE").exists():
        continue
    d.mkdir(parents=True, exist_ok=True)
    traj = d / "traj.xyz"; traj.unlink(missing_ok=True)
    calc = calc or committee(args.models)
    atoms = read(f)
    for key in ("forces", "forces_std"):
        atoms.arrays.pop(key, None)
    atoms.set_constraint(border_constraints(atoms, border_z_free=args.border_z_free))
    atoms.calc = calc
    rng = np.random.default_rng(k)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)
    Stationary(atoms)
    atoms.set_momenta(atoms.get_momenta())                      # applies the constraints to the velocities
    dyn = Langevin(atoms, timestep=args.timestep_fs * units.fs, temperature_K=args.temperature,
                   friction=args.friction / units.fs, rng=rng, fixcm=False)

    def save():
        s = atoms.copy(); s.set_constraint(); s.calc = None; s.arrays.pop("momenta", None)
        s.info = dict(time_ps=round(dyn.get_number_of_steps() * args.timestep_fs / 1000, 6),
                      epot=float(atoms.get_potential_energy()), ekin=float(atoms.get_kinetic_energy()),
                      temperature=float(atoms.get_temperature()))
        if calc.forces_std is not None:
            s.arrays["forces_std"] = calc.forces_std.copy()
        write(traj, s, format="extxyz", append=True)

    t0 = time.time()
    dyn.attach(save, interval=every)                            # also at step 0
    dyn.run(n_steps)
    row = dict(structure=f.stem, n_atoms=len(atoms), steps=n_steps, timestep_fs=args.timestep_fs,
               temperature=args.temperature, border_z_free=args.border_z_free, seconds=round(time.time() - t0, 1))
    (d / "DONE").write_text(json.dumps(row))
    with open(out.parent / "md_log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
print("ALL DONE", flush=True)
