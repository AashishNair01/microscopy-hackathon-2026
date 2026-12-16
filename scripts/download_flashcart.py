#!/usr/bin/env python3
"""Download the pretrained FlashCart models from Zenodo
(https://zenodo.org/records/23159584) into models/flashcart_<name>/<run>/.

Usage: uv run python scripts/download_flashcart.py [group ...]
  group: mad, spice, ablation (default: all). ablation is ~650 MB.

Example:
  uv run python scripts/download_flashcart.py mad spice
"""
import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


# dict: archive group -> output directory under models/
FlashCart_Zenodo_Names = {
    "mad": "flashcart_mad-pet",
    "spice": "flashcart_spice",
    "ablation": "flashcart_ablation",
}


def download_flashcart_zenodo_group(group):
    HERE = Path(__file__).resolve().parent.parent
    RECORD_ID = "23159584"

    output_path = HERE / "models" / FlashCart_Zenodo_Names[group]
    file_name = f"flashcart-{group}.zip"
    url = f"https://zenodo.org/records/{RECORD_ID}/files/{file_name}?download=1"

    # the temporary directory is removed even if something below fails
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        archive = tmp_dir / file_name

        print(f"Downloading {file_name} -> {output_path}")

        def show_progress(blocks, block_size, total_size):
            done = min(blocks * block_size, total_size)
            print(f"\r  {done / 1e6:.0f} / {total_size / 1e6:.0f} MB", end="", flush=True)
        urllib.request.urlretrieve(url, archive, reporthook=show_progress)
        print()

        # unpack, then move each run's best/ checkpoint to output_path/<run>/
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp_dir / group)
        for run in sorted((tmp_dir / group / "models" / group).iterdir()):
            if not run.is_dir():
                continue
            run_output = output_path / run.name
            run_output.mkdir(parents=True, exist_ok=True)
            for item in (run / "best").iterdir():
                shutil.move(item, run_output / item.name)


def main():
    parser = argparse.ArgumentParser(
        description="Download the pretrained FlashCart models from Zenodo."
    )
    parser.add_argument(
        "groups",
        nargs="*",
        metavar="group",
        help=f"one or more of: {', '.join(FlashCart_Zenodo_Names)} (default: all)",
    )
    groups = parser.parse_args().groups or list(FlashCart_Zenodo_Names)

    for group in groups:
        if group not in FlashCart_Zenodo_Names:
            parser.error(f"unknown group '{group}' (expected: {', '.join(FlashCart_Zenodo_Names)})")

    for group in groups:
        download_flashcart_zenodo_group(group)


if __name__ == "__main__":
    main()
