# Render a frame of an .xyz or .traj file as one or more image(s).
# Without -o, the image is saved next to the input with the same name.
#
# The path can also be a folder: every .xyz file directly inside it is rendered
# to an image of the same name. Then -o is the folder the images are saved in
# (default: the input folder).
#
# Example: 
#   python scripts/render_image.py some-data.xyz
#   python scripts/render_image.py some-data.xyz -o some-image.png
#   python scripts/render_image.py some-data.xyz --index=-1 --rotation="-90x,20y" --radii 0.5
#   python scripts/render_image.py some-data.xyz --index all
#   python scripts/render_image.py folder-of-xyz-files/
#   python scripts/render_image.py folder-of-xyz-files/ -o output-folder/
#   python scripts/render_image.py folder-of-xyz-files/ -o output-folder/ --index 1
import sys
from argparse import ArgumentParser
from pathlib import Path

# make the repository root importable, so the script runs from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.visualize import xyz_to_image


def frame_index(value):
    return value if value == "all" else int(value)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render a frame of an .xyz or .traj file as an image.")
    parser.add_argument("path", type=Path, help="path to the .xyz or .traj file, or to a folder of .xyz files")
    parser.add_argument("-o", "--output", type=Path, help="path of the image, the suffix sets the format (default: input path with .jpg suffix); for a folder input, the folder to save the .jpg images in (default: the input folder)")
    parser.add_argument("--index", type=frame_index, default=0, help="frame number, negative counts from the end, as in --index=-1; or 'all' to save every frame with its number appended to the file name (default: %(default)s)")
    parser.add_argument("--rotation", default="0x", help="view rotation in degrees per axis, e.g. 10x,20y,0z; write negative angles with '=', as in --rotation=-90x (default: %(default)s)")
    parser.add_argument("--radii", type=float, default=0.8, help="scale factor of the atom radii (default: %(default)s)")
    args = parser.parse_args()

    # Folder of xyz files as seperate jobs
    if args.path.is_dir():
        xyz_paths = sorted(p for p in args.path.iterdir() if p.is_file() and p.suffix.lower() == ".xyz")
        if not xyz_paths:
            parser.error(f"no .xyz files found in {args.path}")
        output_dir = args.path if args.output is None else args.output
        if output_dir.exists() and not output_dir.is_dir():
            parser.error(f"the output must be a folder when the input is a folder: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        # one (input, image) pair per .xyz file
        jobs = [(p, output_dir / f"{p.stem}.jpg") for p in xyz_paths]
    else:
        jobs = [(args.path, args.output)]

    for xyz_path, img_path in jobs:
        # TODO: threaded parallelization for large render jobs 
        xyz_to_image(
            xyz_path,
            img_path=img_path,
            index=args.index,
            rotation=args.rotation,
            radii=args.radii,
        )
