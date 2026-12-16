from pathlib import Path
import numpy as np

from ase import Atoms
from ase.io import write

def convert_data_to_xyz():

    # Length scale. The coordinates are in pixels. The paper this stack comes from
    # (Kalinin, Dyck, Jesse, Ziatdinov, "Exploring order parameters and dynamic
    # processes in disordered systems via variational autoencoders") and the
    # hackathon notebook both give the image size as 16 nm, but the data do not fit
    # that: neighbouring C atoms are 9.06 px apart (median over all frames), which
    # is 2.83 Å at 160 Å / 512 px and 1.42 Å, the graphene bond length, at
    # 80 Å / 512 px. So 80 Å is used. Set 160.0 to follow the stated value instead.
    
    IMAGE_SIZE = 512                # pixels along each image edge
    FIELD_OF_VIEW = 80.0            # Å along each image edge
    PIXEL_SIZE = FIELD_OF_VIEW / IMAGE_SIZE    # Å per pixel
    Z_HEIGHT = 10.0                 # Å, the image carries no height information
    BOX_HEIGHT = 20.0               # Å

    # paths relative to the repository, so the script runs from any directory
    ROOT = Path(__file__).resolve().parent.parent

    lattice_path = ROOT / "data" / "3DStack13-1-coord.npy"
    lattice_raw = np.load(lattice_path, allow_pickle=True)
    lattice_coord = lattice_raw[()]                            # unwrap the 0-d object array -> dict
    frame_keys = sorted(lattice_coord.keys())

    xyz_path = ROOT / "data" / "geometries" / "Graphene_Si_STEM_experimental.xyz"
    xyz_path.parent.mkdir(exist_ok=True)

    box_length = IMAGE_SIZE * PIXEL_SIZE

    frames = []
    for frame in frame_keys:
        row, col, cls = lattice_coord[frame].T                 # each atom is [row, col, class]
        is_si = cls == 1

        # x = image column, y = flipped image row: the structure is the same way up as the image
        positions = np.column_stack([
            col * PIXEL_SIZE,
            (IMAGE_SIZE - row) * PIXEL_SIZE,
            np.zeros(len(row)),
        ])

        atoms = Atoms(
            symbols=np.where(is_si, "Si", "C"),
            positions=positions,
            cell=[box_length, box_length, BOX_HEIGHT],
            pbc=False,
        )
        atoms.info["frame"] = int(frame)
        atoms.info["pixel_size_A"] = PIXEL_SIZE
        frames.append(atoms)

    # all frames go into one extended xyz file, written once so a rerun replaces it
    write(xyz_path, frames, format="extxyz")
    print(f"saved {len(frames)} frames: {xyz_path}")


if __name__ == "__main__":
    convert_data_to_xyz()