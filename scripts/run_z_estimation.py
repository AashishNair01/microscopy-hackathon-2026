# Estimate the z-coordinates of the experimental STEM frames. The image only gives
# x and y, so z is found by a relaxation along z (zero temperature), with x and y
# held at the measured values:
#   1. the C atoms alone, with the FlashCart SPICE model
#   2. the Si atoms on the relaxed sheet, with the C atoms frozen
# Output goes to data/simulation/z_estimation/: frame_<number>.xyz for each frame,
# and frames_all.xyz with every frame when all frames are relaxed.
#
# Relaxing all frames continues where an earlier run stopped: a frame that already
# has a frame_<number>.xyz is read from it. Delete the file, or name the frame with
# --frame, to relax it again.
#
# Example:
#   python scripts/run_z_estimation.py
#   python scripts/run_z_estimation.py --frame all
#   python scripts/run_z_estimation.py --frame 3
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixedLine
from ase.io import read, write
from ase.optimize import FIRE
from flashcart.calculators import FlashCartCalculator

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
XYZ_PATH = ROOT / "data" / "geometries" / "Graphene_Si_STEM_experimental.xyz"
OUTPUT = ROOT / "data" / "simulation" / "z_estimation"

# the SPICE models only know H, C, N, O, F, P, S, Cl, Br and I, so the Si step
# needs a model that was trained with Si
CARBON_MODEL = ROOT / "models" / "flashcart_spice" / "i3c5f32l2_s0"
SILICON_MODEL = ROOT / "models" / "flashcart_mad-pet" / "i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s0"

Z_RATTLE = 0.05                 # Å, width of the random starting heights of the C atoms
SI_START_HEIGHT = 1.0           # Å, starting height of a Si atom above the C atoms around it
FMAX = 0.02                     # eV/Å, largest force along z at convergence


def load_flashcart(model_path):
    if torch.cuda.is_available():
        # compiled prediction pads the graph, so it only recompiles when a system
        # outgrows the padding (~20-30 s each)
        return FlashCartCalculator(checkpoint=model_path, device="cuda")
    print("Flashcart: No acceleration hardware found, using default settings.")
    return FlashCartCalculator(checkpoint=model_path)


def relax_z(atoms, calc, movable, fmax=FMAX, steps=2000, log_interval=50):
    """Relax the z-coordinate of the movable atoms in place. Their x and y, and all
    other atoms, stay fixed. Returns whether the relaxation converged."""
    movable = np.asarray(movable)
    atoms.calc = calc
    if len(movable) == 0:
        return True

    frozen = np.setdiff1d(np.arange(len(atoms)), movable)
    constraints = [FixedLine(movable, direction=[0, 0, 1])]
    if len(frozen) > 0:
        constraints.append(FixAtoms(frozen))
    atoms.set_constraint(constraints)

    # FIRE copes with the rough start: the measured x and y leave some atoms far too close
    optimizer = FIRE(atoms, logfile=None)

    def log():
        # get_forces applies the constraints, so only the z forces of the movable atoms are left
        force = np.abs(atoms.get_forces()).max()
        print(f"  step {optimizer.nsteps:4d}: E = {atoms.get_potential_energy():.3f} eV, fmax = {force:.4f} eV/Å")

    optimizer.attach(log, interval=log_interval)
    converged = optimizer.run(fmax=fmax, steps=steps)
    if optimizer.nsteps % log_interval != 0:
        log()
    return bool(converged)


def estimate_z(atoms, carbon_calc, silicon_calc, rng):
    """Return a copy of the atoms with relaxed z-coordinates. The atom order is kept."""
    atoms = atoms.copy()
    is_si = atoms.numbers == 14
    z_centre = atoms.cell[2, 2] / 2

    # 1. C atoms alone. In a perfectly flat sheet the z forces are zero by symmetry,
    # so the sheet could never buckle: start from random heights
    carbon = atoms[~is_si]
    carbon.positions[:, 2] = z_centre + rng.normal(scale=Z_RATTLE, size=len(carbon))
    print(f"Relaxing z of {len(carbon)} C atoms")
    converged_carbon = relax_z(carbon, carbon_calc, np.arange(len(carbon)))
    atoms.positions[~is_si, 2] = carbon.positions[:, 2]

    # 2. Si atoms on the frozen sheet, each starting above its three nearest C atoms
    silicon = np.flatnonzero(is_si)
    for i in silicon:
        distance = np.linalg.norm(carbon.positions[:, :2] - atoms.positions[i, :2], axis=1)
        nearest = np.argsort(distance)[:3]
        atoms.positions[i, 2] = carbon.positions[nearest, 2].mean() + SI_START_HEIGHT
    print(f"Relaxing z of {len(silicon)} Si atoms")
    converged_silicon = relax_z(atoms, silicon_calc, silicon)

    # FlashCart only keeps the last computed property, so attach energy and forces
    # explicitly. Both come from the Si model, the forces without the constraints
    relaxed = atoms.copy()
    relaxed.set_constraint()
    relaxed.calc = SinglePointCalculator(
        relaxed,
        energy=atoms.get_potential_energy(),
        forces=atoms.get_forces(apply_constraint=False),
    )
    relaxed.info["converged_carbon"] = converged_carbon
    relaxed.info["converged_silicon"] = converged_silicon
    return relaxed


def print_summary(relaxed):
    is_si = relaxed.numbers == 14
    z = relaxed.positions[:, 2] - relaxed.positions[~is_si, 2].mean()
    print(f"C  z: {z[~is_si].min():+.2f} to {z[~is_si].max():+.2f} Å around the mean, std {z[~is_si].std():.2f} Å")
    if is_si.any():
        print(f"Si z: {z[is_si].min():+.2f} to {z[is_si].max():+.2f} Å around the mean of the C atoms")
    print(f"converged: C {relaxed.info['converged_carbon']}, Si {relaxed.info['converged_silicon']}")



def main():
    parser = ArgumentParser(description="Estimate the z-coordinates of the experimental STEM frames.")
    # None stands for all frames. argparse also passes the default through this
    frame_index = lambda value: None if value == "all" else int(value)
    parser.add_argument("--frame", type=frame_index, default="all", help="frame number in the experimental .xyz file, negative counts from the end, as in --frame=-1; or 'all' for every frame (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random starting heights (default: %(default)s)")
    args = parser.parse_args()

    # Load the configurations. Their z-coordinates are all zero
    configurations = read(XYZ_PATH, index=":")
    relax_all = args.frame is None
    if relax_all:
        frames = range(len(configurations))
    elif -len(configurations) <= args.frame < len(configurations):
        frames = [args.frame % len(configurations)]
    else:
        parser.error(f"frame {args.frame} is out of range, {XYZ_PATH.name} has {len(configurations)} frames")

    # Load flashcart models
    carbon_calc = load_flashcart(CARBON_MODEL)
    silicon_calc = load_flashcart(SILICON_MODEL)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    relaxed_frames = []
    for n, frame in enumerate(frames, start=1):
        print(f"Frame {frame} ({n}/{len(frames)})")
        path = OUTPUT / f"frame_{frame}.xyz"

        if relax_all and path.is_file():
            relaxed = read(path)
            print(f" > reused: {path}")
        else:
            # seeded per frame, so a frame starts from the same heights whether it
            # is relaxed alone or together with the others
            rng = np.random.default_rng([args.seed, frame])
            relaxed = estimate_z(configurations[frame], carbon_calc, silicon_calc, rng)
            print_summary(relaxed)
            write(path, relaxed, format="extxyz")
            print(f" > saved: {path}")
        relaxed_frames.append(relaxed)

    if relax_all:
        # all frames in one file, in the order of the experimental .xyz file
        path = OUTPUT / "frames_all.xyz"
        write(path, relaxed_frames, format="extxyz")
        print(f" > saved {len(relaxed_frames)} frames: {path}")


if __name__ == "__main__":
    main()
