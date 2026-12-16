# Relax the experimental STEM frames (zero temperature). The image only gives x and
# y, so every frame starts from the measured x and y with a guessed z: the C atoms
# at random heights around zero, the Si atoms above them. Then all atoms relax in
# all directions, without constraints, so x and y leave the measured values.
# Output goes to data/simulation/relaxation_s<seed>/, or to --output:
# frame_<number>.xyz for each frame, and frames_all.xyz with every frame when all
# frames are relaxed.
#
# Relaxing all frames continues where an earlier run stopped: a frame that already
# has a frame_<number>.xyz is read from it. Delete the file, or name the frame with
# --frame, to relax it again.
#
# Example:
#   python scripts/run_relaxation.py
#   python scripts/run_relaxation.py --frame 3
#   python scripts/run_relaxation.py --seed 1
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.optimize import FIRE

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from utils.models import load_flashcart

XYZ_PATH = ROOT / "data" / "geometries" / "Graphene_Si_STEM_experimental.xyz"

# the frames contain Si, so the model has to be trained with Si. The SPICE models
# only know H, C, N, O, F, P, S, Cl, Br and I
FLASHCART_MODEL = ROOT / "models" / "flashcart_mad-pet" / "i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s0"

BOX_HEIGHT = 40.0               # Å, far above the model cutoff, so the sheet never sees its periodic image along z
Z_RATTLE = 0.05                 # Å, width of the random starting heights of the C atoms
SI_START_HEIGHT = 1.0           # Å, starting height of the Si atoms above the C atoms
FMAX = 0.02                     # eV/Å, largest force on an atom at convergence
STEPS = 5000                    # the sheet buckles and rebonds on the way, which takes a few thousand steps
SKIN = 0.5                      # Å, the neighbour list is kept until an atom has moved SKIN / 2
LOG_INTERVAL = 50               # steps


def starting_structure(atoms, rng):
    """Return a copy of a measured frame, ready for the relaxation: periodic, with
    guessed z-coordinates. x and y stay at the measured values. The atom order is kept."""
    atoms = atoms.copy()
    # the file has an open box of 20 Å height. Make it periodic in all directions:
    # along x and y the field of view repeats, along z the box is high enough to
    # keep the periodic images apart
    atoms.cell[2, 2] = BOX_HEIGHT
    atoms.pbc = True

    # in a perfectly flat sheet the z forces are zero by symmetry, so the sheet
    # could never buckle: start the C atoms from random heights
    is_si = atoms.numbers == 14
    atoms.positions[~is_si, 2] = rng.normal(scale=Z_RATTLE, size=np.count_nonzero(~is_si))
    atoms.positions[is_si, 2] = SI_START_HEIGHT
    return atoms


def relax(atoms, calc, fmax=FMAX, steps=STEPS, log_interval=LOG_INTERVAL):
    """Return a copy of the atoms relaxed in all directions, starting from the given
    positions. The cell is kept. The atom order is kept."""
    atoms = atoms.copy()
    atoms.set_constraint()
    atoms.calc = calc
    print(f"Relaxing {len(atoms)} atoms in all directions")

    # FIRE copes with the rough start: the measured x and y leave some atoms far too close
    optimizer = FIRE(atoms, logfile=None)

    def log():
        # the optimizer compares the largest force norm per atom to fmax
        force = np.linalg.norm(atoms.get_forces(), axis=1).max()
        print(f"  step {optimizer.nsteps:4d}: E = {atoms.get_potential_energy():.3f} eV, fmax = {force:.4f} eV/Å")

    optimizer.attach(log, interval=log_interval)
    converged = optimizer.run(fmax=fmax, steps=steps)
    if optimizer.nsteps % log_interval != 0:
        log()

    # FlashCart only keeps the properties of its last call, so ask for energy and
    # forces together and attach them explicitly
    calc.calculate(atoms, ["energy", "forces"])
    relaxed = atoms.copy()
    relaxed.calc = SinglePointCalculator(
        relaxed,
        energy=calc.results["energy"],
        forces=calc.results["forces"],
    )
    relaxed.info["converged"] = bool(converged)
    return relaxed


def print_summary(start, relaxed):
    """Compare the relaxed structure to the starting structure it came from."""
    moved_xy = np.linalg.norm((relaxed.positions - start.positions)[:, :2], axis=1)
    print(f"x, y moved by {moved_xy.mean():.2f} Å on average, at most {moved_xy.max():.2f} Å, from the measured values")

    is_si = relaxed.numbers == 14
    z = relaxed.positions[:, 2] - relaxed.positions[~is_si, 2].mean()
    print(f"C  z: {z[~is_si].min():+.2f} to {z[~is_si].max():+.2f} Å around the mean, std {z[~is_si].std():.2f} Å")
    if is_si.any():
        print(f"Si z: {z[is_si].min():+.2f} to {z[is_si].max():+.2f} Å around the mean of the C atoms")
    print(f"E = {relaxed.get_potential_energy():.3f} eV, converged: {relaxed.info['converged']}")


def main():
    parser = ArgumentParser(description="Relax all atoms of the experimental STEM frames without constraints.")
    # None stands for all frames. argparse also passes the default through this
    frame_index = lambda value: None if value == "all" else int(value)
    parser.add_argument("--frame", type=frame_index, default="all", help="frame number in the experimental .xyz file, negative counts from the end, as in --frame=-1; or 'all' for every frame (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random starting heights (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="output directory (default: data/simulation/relaxation_s<seed>)")
    args = parser.parse_args()

    if args.output is None:
        args.output = ROOT / "data" / "simulation" / f"relaxation_s{args.seed}"

    # Load the configurations. Their z-coordinates are all zero
    configurations = read(XYZ_PATH, index=":")
    relax_all = args.frame is None
    if relax_all:
        frames = range(len(configurations))
    elif -len(configurations) <= args.frame < len(configurations):
        frames = [args.frame % len(configurations)]
    else:
        parser.error(f"frame {args.frame} is out of range, {XYZ_PATH.name} has {len(configurations)} frames")

    
    calc = load_flashcart(FLASHCART_MODEL, skin=SKIN)

    args.output.mkdir(parents=True, exist_ok=True)
    relaxed_frames = []
    for n, frame in enumerate(frames, start=1):
        print(f"Frame {frame} ({n}/{len(frames)})")
        path = args.output / f"frame_{frame}.xyz"

        if relax_all and path.is_file():
            relaxed = read(path)
            print(f" > reused: {path}")
        else:
            # seeded per frame, so a frame gives the same start whether it is
            # relaxed alone or together with the others
            rng = np.random.default_rng([args.seed, frame])
            start = starting_structure(configurations[frame], rng)
            relaxed = relax(start, calc)
            print_summary(start, relaxed)
            write(path, relaxed, format="extxyz")
            print(f" > saved: {path}")
        relaxed_frames.append(relaxed)

    if relax_all:
        # all frames in one file, in the order of the experimental .xyz file
        path = args.output / "frames_all.xyz"
        write(path, relaxed_frames, format="extxyz")
        print(f" > saved {len(relaxed_frames)} frames: {path}")


if __name__ == "__main__":
    main()
