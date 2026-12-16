# Render an .xyz or .traj file as an animated GIF, one image per frame.
# Without -o, the GIF is saved next to the input with the same name.
#
# Example: 
#   python scripts/render_video.py some-data.xyz
#   python scripts/render_video.py some-data.xyz -o some-video.gif
#   python scripts/render_video.py some-data.xyz --rotation=-90x,20y --radii 0.5 --fps 10 --end-frames 20
import sys
from argparse import ArgumentParser
from pathlib import Path

# make the repository root importable, so the script runs from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.visualize import traj_to_gif


if __name__ == "__main__":
    parser = ArgumentParser(description="Render an .xyz or .traj file as a GIF.")
    parser.add_argument("path", type=Path, help="path to the .xyz or .traj file")
    parser.add_argument("-o", "--output", type=Path, help="path of the GIF (default: input path with .gif suffix)")
    parser.add_argument("--rotation", default="0x", help="view rotation in degrees per axis, e.g. 10x,20y,0z; write negative angles with '=', as in --rotation=-90x (default: %(default)s)")
    parser.add_argument("--radii", type=float, default=0.8, help="scale factor of the atom radii (default: %(default)s)")
    parser.add_argument("--fps", type=int, default=5, help="frames per second (default: %(default)s)")
    parser.add_argument("--end-frames", type=int, default=0, help="number of extra frames to hold the last image (default: %(default)s)")
    parser.add_argument("--no-progress", action="store_false", dest="show_progress", help="hide the progress bar")
    args = parser.parse_args()
    traj_to_gif(
        args.path,
        gif_path=args.output,
        rotation=args.rotation,
        radii=args.radii,
        fps=args.fps,
        end_frames=args.end_frames,
        show_progress=args.show_progress,
    )
