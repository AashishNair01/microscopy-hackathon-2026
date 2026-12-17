# Graphene force-field discovery from STEM images

Contribution to challenge 2.2 "Graphene Force-Field Discovery" of the
[2026 ML for Microscopy hackathon](https://github.com/KalininGroup/2026_ML_for_Microscopy).

A STEM image of Si-doped graphene gives the x and y position of every atom, but not its height.
This repository takes the atom positions of 50 experimental frames (about 2000 atoms each) and uses a pretrained machine-learning interatomic potential, [FlashCart](https://github.com/inm-leibniz/flashcart), to:

1. relax each frame into a 3D structure at zero temperature,
2. bring it to room temperature with a short molecular dynamics run,
3. compare bond lengths and angles of the simulated structures with the experiment,
4. scan every atom along z to record the energy and force curve it sits in.



## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).
A CUDA GPU is used when available; without one the scripts run on the CPU, much more slowly.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Data and models

Download the experimental image stack and atom coordinates, then convert the coordinates to one extended `.xyz` file with all frames:

```bash
python scripts/download_data.py          # -> data/3DStack13-1-*.npy
python scripts/convert_data_to_xyz.py    # -> data/geometries/Graphene_Si_STEM_experimental.xyz
```

Download the pretrained FlashCart models from [Zenodo](https://zenodo.org/records/23159584):

```bash
python scripts/download_flashcart.py mad    # -> models/flashcart_mad-pet/
```

| Group   | Used for                                         | Note                                |
| ------- | ------------------------------------------------ | ----------------------------------- |
| `mad`   | everything that involves the experimental frames | knows Si                            |
| `spice` | `generate_graphene.py`                           | only H, C, N, O, F, P, S, Cl, Br, I |

### Length scale

The coordinates are in pixels.
The source paper and the hackathon notebook give the image size as 16 nm, but the data do not fit that: neighbouring C atoms are 9.06 px apart, which is the graphene bond length of 1.42 Å only for a field of view of 80 Å.
The conversion therefore uses 80 Å per 512 px.
Change `FIELD_OF_VIEW` in `scripts/convert_data_to_xyz.py` to follow the stated value instead.

## Pipeline

Run the steps in this order; each one reads the output of the step before.
All output goes to `data/simulation/` and `plots/`, which are not tracked by git.

### 1. Relaxation at zero temperature

```bash
python scripts/run_relaxation.py
```

Every frame starts from the measured x and y with a guessed z: the C atoms at small random heights (a flat sheet could never buckle), the Si atoms 1 Å above them.
All atoms then relax in all directions without constraints, so x and y leave the measured values.

Output: `data/simulation/relaxation_s<seed>/frame_<number>.xyz` and `frames_all.xyz`.

### 2. Thermal equilibration at 300 K

```bash
python scripts/run_thermal_equilibrate.py
python scripts/run_thermal_equilibrate.py --frame 3 --time 20 --burn-in 2 --thin 20
```

Runs 10 ps of Langevin dynamics from each relaxed frame of seed 0, drops the first 1 ps as burn-in and averages the positions of the rest.

Output: `data/simulation/thermal_equilibration_s<seed>/frame_<number>.xyz` with the mean positions; the column `position_std` holds the standard deviation of each atom around its mean.

### 3. Analysis

```bash
python scripts/analyze_statistics.py    # -> plots/statistics/
python scripts/analyze_relaxation.py    # -> plots/relaxation/
python scripts/plot_3d_positions.py     # -> plots/geometry/
```

| Script | What it shows |
|---|---|
| `analyze_statistics.py` | C–C bond lengths and C–C–C angles of experiment, relaxation and 300 K structures, in 3D and projected onto the image plane; atom pairs closer than 0.5 Å in the image |
| `analyze_relaxation.py` | how far the relaxations of different seeds end apart, i.e. whether an image determines one structure; needs at least two seeds from step 1 |
| `plot_3d_positions.py` | each frame from above and from the side, coloured by height: experiment, relaxed, 300 K |

### 4. Per-atom energy scans

```bash
python scripts/run_scans.py
```

Moves one atom at a time up to 5 Å below and above its position in the 300 K frame and records the energy and the z-force on it.
Each frame is scanned twice: `rigid` (all other atoms fixed) and `relaxed` (neighbours within 5 Å relax after every step).

Output: `data/simulation/atom_pulling/frame_<number>_<mode>.npz` and plots in `plots/scans/`.

## Force-field pipeline

`force_field_pipeline/` holds a second pipeline, separate from the scripts above.
It also relaxes the 50 frames and runs MD at 300 K, then adds height scans of selected Si and C atoms and a test of whether the force field predicts which atoms the beam removes in the next frame.
It uses three FlashCart models as a committee, and its results are tracked in git under `force_field_pipeline/results/`.

See [force_field_pipeline/README.md](force_field_pipeline/README.md) for the steps, main results and limits.
The figures are in [force_field_pipeline/analysis.ipynb](force_field_pipeline/analysis.ipynb).

## Toy models

Independent of the experimental data: ideal graphene sheets for testing the models.

```bash
python scripts/run_toy_models.py       # -> data/simulation/toy-curves/
```
`run_toy_models.py` computes two binding curves on the 20×20 sheet: one C atom pulled out of the plane, and one Si atom approaching the sheet above the ontop, bridge and hollow sites.

## Rendering structures

```bash
python scripts/render_image.py some-data.xyz --index all
python scripts/render_image.py folder-of-xyz-files/ -o output-folder/
python scripts/render_video.py some-data.xyz --fps 10
```

Both accept `.xyz` files; see `--help` for rotation, atom radii and output options.

## Repository layout

```
data/geometries/        converted experimental data
data/simulation/        output of the simulation scripts (not tracked)
force_field_pipeline/   second pipeline with its own README and results
models/                 FlashCart checkpoints
notebooks/              data exploration and interactive plots
plots/                  output of the analysis scripts (not tracked)
scripts/                the pipeline, toy models and rendering described above
utils/                  model loading and rendering helpers
```

## References

- Data: S. V. Kalinin, O. Dyck, S. Jesse, M. Ziatdinov, "Exploring order parameters and dynamic processes in disordered systems via variational autoencoders".
- Model: FlashCart, "Fast Cartesian Tensor Products for Equivariant Interatomic Potentials", [github.com/inm-leibniz/flashcart](https://github.com/inm-leibniz/flashcart).
