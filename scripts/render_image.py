# Render a frame of an .xyz or .traj file as an image.
# Without -o, the image is saved next to the input with the same name.
#
# Example: 
#   python scripts/render_image.py some-data.xyz
#   python scripts/render_image.py some-data.xyz -o some-image.png
#   python scripts/render_image.py some-data.xyz --index=-1 --rotation=-90x,20y --radii 0.5
#   python scripts/render_image.py some-data.xyz --index all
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
    parser.add_argument("path", type=Path, help="path to the .xyz or .traj file")
    parser.add_argument("-o", "--output", type=Path, help="path of the image, the suffix sets the format (default: input path with .jpg suffix)")
    parser.add_argument("--index", type=frame_index, default=0, help="frame number, negative counts from the end, as in --index=-1; or 'all' to save every frame with its number appended to the file name (default: %(default)s)")
    parser.add_argument("--rotation", default="0x", help="view rotation in degrees per axis, e.g. 10x,20y,0z; write negative angles with '=', as in --rotation=-90x (default: %(default)s)")
    parser.add_argument("--radii", type=float, default=0.8, help="scale factor of the atom radii (default: %(default)s)")
    args = parser.parse_args()
    xyz_to_image(
        args.path,
        img_path=args.output,
        index=args.index,
        rotation=args.rotation,
        radii=args.radii,
    )
