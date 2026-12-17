"""Step 7: per-atom (site) energies and force spread of the relaxed frames, for each of the 3 models. GPU: ~1 min.

The model's total energy is a sum of site energies, one per atom. They are not uniquely defined, but within one
element a higher site energy means a less favourable environment (fewer or strained bonds): a per-atom measure of
how weakly the force field holds an atom, from a single evaluation per frame.

Writes `results/site_energies/frame_XX.npz` with
    site_energy  (3, n_atoms) eV, each model's site energies incl. the per-element shift (float32)
    forces_std   (n_atoms,)   eV/Å, spread of the 3 models' forces
The site energies of a frame add up to its total energy (printed as a check).

Example:
    python 07_site_energies.py
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from ase.io import read

from common import DEFAULT_MODELS, RESULTS, frame_files, load_models

p = ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--inputs", default=str(RESULTS / "relaxed"))
p.add_argument("--out", default=str(RESULTS / "site_energies"))
p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
args = p.parse_args()

calcs = load_models(args.models)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
for f in frame_files(args.inputs):
    a = read(f); a.set_constraint()
    E, F, Etot = [], [], []
    for c in calcs:
        c.calculate(a, ["energy", "forces"]); Etot.append(c.results["energy"])
        graph = c._get_graph([])
        o = c._predict(c.model, c._padder, graph, True, False)          # node_energies: one per atom
        e = o["node_energies"].detach().double().cpu().numpy().reshape(-1)
        if c.add_atomic_offsets:
            e = e + c._atomic_shifts[graph.atom_types].double().cpu().numpy().reshape(-1)
        E.append(e); F.append(o["forces"].detach().cpu().numpy())
    E, F = np.array(E), np.array(F)
    np.savez(out / f"{f.stem}.npz", site_energy=E.astype(np.float32), forces_std=np.sqrt(F.var(0).mean(-1)).astype(np.float32))
    print(f"{f.stem}: {len(a)} atoms; sum of site energies {E.sum(1).mean():.3f} eV vs total {np.mean(Etot):.3f} eV", flush=True)
