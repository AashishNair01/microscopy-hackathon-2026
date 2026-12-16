import os
import urllib.request
from urllib.parse import quote

def download_data():
    REPO = "KalininGroup/2026_ML_for_Microscopy"
    BRANCH = "main"
    FOLDER = "2. Physics Discovery/2.2 Graphen Force-Field Discovery/data"

    FILENAMES = ["3DStack13-1-exp.npy", "3DStack13-1-coord.npy"]

    os.makedirs("data", exist_ok=True)

    for fname in FILENAMES:
        out = os.path.join("data", fname)
        if not os.path.exists(out):
            print(f"Downloading {fname} ...")
            path = f"{FOLDER}/{fname}"
            url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{quote(path)}"
            urllib.request.urlretrieve(url, out)
        else:
            print(f"{fname} already present, skipping")

if __name__ == "__main__":
    download_data()