import os
import urllib.request
from urllib.parse import quote

# This notebook's own location in the repo -- update FOLDER if you move/rename it.
REPO = "KalininGroup/2026_ML_for_Microscopy"
BRANCH = "main"
FOLDER = "2. Physics Discovery/2.2 Graphen Force-Field Discovery/data"

FILENAMES = ["3DStack13-1-exp.npy", "3DStack13-1-coord.npy"]

def raw_url(fname):
    path = f"{FOLDER}/{fname}"
    return f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{quote(path)}"

os.makedirs("data", exist_ok=True)

for fname in FILENAMES:
    out = os.path.join("data", fname)
    if not os.path.exists(out):
        print(f"Downloading {fname} ...")
        urllib.request.urlretrieve(raw_url(fname), out)
    else:
        print(f"{fname} already present, skipping")