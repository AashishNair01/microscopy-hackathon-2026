# Force-field pipeline: relaxation, MD, height scans and beam losses

This folder uses a machine-learned interatomic potential (MLIP) to study the 50 HAADF-STEM frames of Si-doped graphene. Starting from the atom positions in the images, it:

1. relaxes every frame in 3D;
2. checks that the relaxed structures are stable with 6 ps of MD at 300 K;
3. measures how strongly Si and C atoms are held when moved out of the sheet, along the beam (height scans);
4. tests whether the force field predicts which atoms the beam removes in the next frame.

All results and figures are in [`analysis.ipynb`](analysis.ipynb). It explains each step, reads only `results/`, and runs on a laptop in about 15 s.

## Model

FlashCart MLIP, using the models from `python ../scripts/download_flashcart.py mad` (folder `flashcart_mad-pet`, Zenodo record 23159584). We use three copies of the same model, trained with different random seeds, as a committee. Energies and forces are their mean, and the spread between them shows where the prediction is less reliable.

## Main results

- **Relaxation.** All 50 frames converge. Clean-lattice atoms end up a median of 0.06 Å from their imaged positions, below the scatter of the detections. Si moves about 0.4 Å and C next to Si or at holes 0.25 Å; the three models also disagree most at these sites. The Si atoms stay flat in the sheet.
- **MD at 300 K.** The structures are stable. Atoms vibrate by 0.07 Å in the lattice and 0.11 Å for Si.
- **Height scans** (38 Si and 24 C in frames 4, 12, 49). With the neighbours frozen, pulling an atom 4 Å out costs about 17 eV for lattice C, 12–13 eV for C at defects and 8–10 eV for Si. With the neighbours relaxing it costs only 2–10 eV at 3 Å. 7 of the 62 sites have a lower-energy arrangement nearby.
- **Beam losses.** The force field's per-atom energies rank the atoms lost in the next frame with AUC 0.82, against 0.66 for the neighbour count in the image, on frames not used for training.

## How to run

Each script does one step and writes to `results/`. Run them in order:

| step | command | runs on | output in `results/` |
|---|---|---|---|
| 0 | `python ../scripts/convert_data_to_xyz.py` | laptop | `../data/geometries/…xyz`: image positions in Å |
| 1 | `python 01_prepare_frames.py` | laptop | `inputs/`: starting structures |
| 2 | `python 02_relax.py` | GPU, ~1.5 h | `relaxed/`: relaxed frames |
| 3 | `python 03_md.py` | GPU, ~15 min per frame | `md/traj/`: MD trajectories (not in git) |
| 4 | `python 04_md_average.py` | laptop | `md/average/`, `md/md_summary.csv` |
| 5 | `python 05_scan_sites.py --frames 4 12 49` | laptop | `scans/tasks/`: atoms to scan |
| 6 | `for k in 0 1 2; do python 06_push_scan.py --shard $k/3 & done; wait` | GPU, ~45 min | `scans/results/`: height scans |
| 7 | `python 07_site_energies.py` | GPU, ~1 min | `site_energies/` |
| 8 | `python 08_loss_dataset.py` | laptop, ~1 min | `loss/`: lost atoms and per-atom features |

Setup: `pip install -r ../requirements.txt`, then download the models as above. Each script lists its settings with `python <script> --help`. Shared code is in `common.py`; the notebook's helpers are in `analysis_tools.py`.

**Main choices** (details in the script headers):

- **Open boundary:** no periodic box, because the image edges do not match. Atoms within 4 Å of the image edge keep their x, y.
- **Overlapping detections:** pairs closer than a bond start one above the other at a bond distance; otherwise they collapse onto each other.
- **Height scans:** use a 12 Å patch around each atom. The *frozen* scan (called `rigid` in the files) moves only the chosen atom; the *relaxed* scan lets the neighbours readjust at every height.

## What is in `results/`

| path | content |
|---|---|
| `inputs/` | starting structures; `stem_xy` = image positions, `border` = edge strip |
| `relaxed/` | relaxed frames with energy, forces and `forces_std` (spread between the three models) |
| `md/` | time-averaged positions and vibration amplitudes for 39 frames, plus a summary table |
| `scans/` | scanned atoms and, per atom, the energy at each height for each model |
| `site_energies/` | per-atom energies of each model |
| `loss/` | one row per atom: features and whether it was lost in the next frame |

## Limits

- No DFT validation yet; the flat Si is the clearest point to check.
- The loss labels are noisy, because detections flicker between frames.
- The frozen scans are a static estimate of a fast, dynamic knock-on event.
- 39 of 50 frames have MD; the runs for the remaining 11 were stopped for time.
