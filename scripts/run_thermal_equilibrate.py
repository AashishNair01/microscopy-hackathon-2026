# Bring the relaxed frames to room temperature. run_relaxation.py gives a
# structure at zero temperature; here every atom is free to move in all directions,
# coupled to a Langevin thermostat, for a short molecular dynamics run. The run is
# then treated like a Markov chain: the start is dropped as burn-in, the rest is
# thinned, and the positions that are left are averaged.
# Input is data/simulation/relaxation_s0/frame_<number>.xyz. Output goes to
# data/simulation/thermal_equilibration_s<seed>/: frame_<number>.xyz with the mean positions
# of each run, and frames_all.xyz with every frame when all frames are run. The
# column position_std holds the standard deviation of each atom around its mean.
#
# Running all frames continues where an earlier run stopped: a frame that already
# has an output file is read from it. Delete the file, or name the frame with
# --frame, to run it again.
#
# Example:
#   python scripts/run_thermal_equilibrate.py
#   python scripts/run_thermal_equilibrate.py --frame 3
#   python scripts/run_thermal_equilibrate.py --frame 3 --time 20 --burn-in 2 --thin 20
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import thermalize_momenta

# paths relative to the repository, so the script runs from any directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from utils.models import load_flashcart

INPUT = ROOT / "data" / "simulation" / "relaxation_s0"
# the output folder is OUTPUT / thermal_equilibration_s<seed>, so runs with
# different seeds are kept next to each other
OUTPUT = ROOT / "data" / "simulation"

# the model of run_relaxation.py: the frames are only relaxed for the model they
# were relaxed with
FLASHCART_MODEL = ROOT / "models" / "flashcart_mad-pet" / "i3c3f96l2_lr2.5e-3_wd1.2e-2_fw0.1_r5.0_s0"

TEMPERATURE = 300.0             # K
TIME = 10.0                      # ps
# the C-C bond vibrates with a period of about 21 fs, so steps much above 1 fs are unstable
TIMESTEP = 1.0                  # fs
FRICTION = 0.01                 # 1/fs, the thermostat acts on a time scale of 1 / friction = 100 fs
# the mean leaves out the time the thermostat needs to bring the relaxed structure
# to the temperature, ten times its time scale
BURN_IN = 1.0                   # ps
# configurations a few steps apart are almost the same, so only every THINNING-th
# step is kept for the mean
THINNING = 10                   # steps
SKIN = 0.5                      # Å, the neighbour list is kept until an atom has moved SKIN / 2
LOG_INTERVAL = 100              # steps


def equilibrate(atoms, calc, rng, temperature=TEMPERATURE, time=TIME, timestep=TIMESTEP, friction=FRICTION, burn_in=BURN_IN, thinning=THINNING):
    """Return a copy of the atoms at their mean positions in a molecular dynamics
    run with a Langevin thermostat. Temperature in K, time and burn_in in ps,
    timestep in fs, friction in 1/fs, thinning in steps. All atoms move in all
    directions. The mean is over every thinning-th step from burn_in on. The
    array position_std holds the standard deviation around the mean in Å. The
    atom order is kept."""
    atoms = atoms.copy()
    atoms.set_constraint()
    atoms.calc = calc
    steps = round(time * 1000 / timestep)
    burn_in_steps = round(burn_in * 1000 / timestep)
    start_center = atoms.get_center_of_mass()

    # the frames are relaxed in all directions, so the starting forces are close
    # to zero
    force = np.linalg.norm(atoms.get_forces(), axis=1).max()
    print(f"  {len(atoms)} atoms, {steps} steps of {timestep} fs, largest starting force {force:.2f} eV/Å")

    thermalize_momenta(atoms, temperature, rng=rng)
    # fixcm=True is deprecated. The drift of the centre of mass is taken out of
    # the samples below instead
    dynamics = Langevin(
        atoms,
        timestep * units.fs,
        temperature_K=temperature,
        friction=friction / units.fs,
        fixcm=False,
        rng=rng,
        logfile=None,
    )

    def log():
        time_ps = dynamics.nsteps * timestep / 1000
        print(f"  step {dynamics.nsteps:5d}: t = {time_ps:.3f} ps, E = {atoms.get_potential_energy():.3f} eV, T = {atoms.get_temperature():.0f} K")

    # the run does not wrap the positions back into the cell, so an atom that
    # crosses a cell boundary does not jump and the positions can be averaged
    samples = []
    temperatures = []

    def sample():
        if dynamics.nsteps >= burn_in_steps:
            samples.append(atoms.get_positions())
            temperatures.append(atoms.get_temperature())

    dynamics.attach(log, interval=LOG_INTERVAL)
    dynamics.attach(sample, interval=thinning)
    dynamics.run(steps)
    if dynamics.nsteps % LOG_INTERVAL != 0:
        log()

    # the thermostat pushes every atom on its own, so the structure drifts as a
    # whole, about 0.1 Å in 10 ps for 2000 atoms. That is as much as the atoms
    # vibrate, so every sample is moved back to the centre of mass of the start
    samples = np.array(samples)
    centers = np.average(samples, axis=1, weights=atoms.get_masses())
    samples -= (centers - start_center)[:, None, :]

    deviation = samples.std(axis=0)
    print(f"  mean of {len(samples)} samples from {burn_in} ps on: T = {np.mean(temperatures):.0f} K, the atoms deviate by {np.sqrt((deviation ** 2).sum(axis=1).mean()):.3f} Å")

    # a mean structure has no momenta
    mean = atoms.copy()
    del mean.arrays["momenta"]
    mean.set_positions(samples.mean(axis=0))
    mean.set_array("position_std", deviation)
    mean.info["temperature_K"] = temperature
    mean.info["mean_temperature_K"] = float(np.mean(temperatures))
    mean.info["md_time_ps"] = steps * timestep / 1000
    mean.info["md_timestep_fs"] = timestep
    mean.info["burn_in_ps"] = burn_in
    mean.info["thinning_steps"] = thinning
    mean.info["samples"] = len(samples)
    return mean


def frame_number(path):
    """Frame number of a frame_<number>.xyz file."""
    return int(path.stem.split("_")[1])


def main():
    parser = ArgumentParser(description="Bring the relaxed frames to room temperature with a Langevin thermostat.")
    # None stands for all frames. argparse also passes the default through this
    frame_index = lambda value: None if value == "all" else int(value)
    parser.add_argument("--frame", type=frame_index, default="all", help="frame number of a frame_<number>.xyz file of the relaxation, or 'all' for every one (default: %(default)s)")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="temperature of the thermostat in K (default: %(default)s)")
    parser.add_argument("--time", type=float, default=TIME, help="length of the run in ps (default: %(default)s)")
    parser.add_argument("--timestep", type=float, default=TIMESTEP, help="time step in fs (default: %(default)s)")
    parser.add_argument("--friction", type=float, default=FRICTION, help="friction of the thermostat in 1/fs (default: %(default)s)")
    parser.add_argument("--burn-in", type=float, default=BURN_IN, help="time at the start of the run that is left out of the mean, in ps (default: %(default)s)")
    parser.add_argument("--thin", type=int, default=THINNING, help="number of steps between two configurations of the mean (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the starting velocities and of the thermostat (default: %(default)s)")
    args = parser.parse_args()

    if args.timestep <= 0 or round(args.time * 1000 / args.timestep) < 1:
        parser.error("--time and --timestep have to give at least one step")
    # the samples are the multiples of --thin up to the last step
    steps = round(args.time * 1000 / args.timestep)
    if args.burn_in < 0 or args.thin < 1 or steps // args.thin * args.thin < round(args.burn_in * 1000 / args.timestep):
        parser.error("--burn-in and --thin have to leave at least one configuration of the run for the mean")

    # the pattern does not match frames_all.xyz
    run_all = args.frame is None
    if run_all:
        frames = sorted(frame_number(path) for path in INPUT.glob("frame_*.xyz"))
        if len(frames) == 0:
            parser.error(f"no frame_<number>.xyz in {INPUT}, run scripts/run_relaxation.py first")
    else:
        frames = [args.frame]
        if not (INPUT / f"frame_{args.frame}.xyz").is_file():
            parser.error(f"{INPUT / f'frame_{args.frame}.xyz'} does not exist, run scripts/run_relaxation.py --frame {args.frame} first")

    calc = load_flashcart(FLASHCART_MODEL, skin=SKIN)

    output = OUTPUT / f"thermal_equilibration_s{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    equilibrated_frames = []
    for n, frame in enumerate(frames, start=1):
        print(f"Frame {frame} ({n}/{len(frames)})")
        path = output / f"frame_{frame}.xyz"

        reuse = run_all and path.is_file()
        if reuse:
            equilibrated = read(path)
            # an earlier version of this script saved the last configuration of
            # the run, such a file is run again
            reuse = "burn_in_ps" in equilibrated.info
        if reuse:
            print(f" > reused: {path}")
        else:
            # seeded per frame, so a frame gives the same run whether it is run
            # alone or together with the others
            rng = np.random.default_rng([args.seed, frame])
            equilibrated = equilibrate(
                read(INPUT / f"frame_{frame}.xyz"), calc, rng,
                temperature=args.temperature, time=args.time, timestep=args.timestep, friction=args.friction,
                burn_in=args.burn_in, thinning=args.thin,
            )
            write(path, equilibrated, format="extxyz")
            print(f" > saved: {path}")
        equilibrated_frames.append(equilibrated)

    if run_all:
        # all frames in one file, in the order of the frame numbers
        path = output / "frames_all.xyz"
        write(path, equilibrated_frames, format="extxyz")
        print(f" > saved {len(equilibrated_frames)} frames: {path}")


if __name__ == "__main__":
    main()
