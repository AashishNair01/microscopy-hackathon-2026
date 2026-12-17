"""Helpers for analysis.ipynb: loading results, atom classes, scan curves, and the loss-prediction models."""
import csv, json

import numpy as np
from ase.io import read
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from common import RESULTS, frame_files, frame_number, inner_mask, local_shift

# one colour per kind of atom, used in every figure
COLORS = {"C lattice": "#257de0", "C edge": "#f47230", "C near Si": "#00b894", "C out of sheet": "#f2a600",
          "Si": "#ee7fac", "Si, 3 neighbours": "#ee7fac", "Si, 2 neighbours": "#008a17", "Si, 4 neighbours": "#6a4ce2"}
SCAN_GROUPS = ["C lattice", "C out of sheet", "C near Si", "C edge", "Si, 3 neighbours", "Si, 2 neighbours", "Si, 4 neighbours"]
GRAY, INK, MUTED, HILITE = "#9c9c9c", "#191919", "#666666", "#ec4647"
NOISE = (0.07, 0.10)   # Å, scatter of the atom detections in the images


def style(plt):
    plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "legend.frameon": False})


def load_frames(sub):
    return {frame_number(f): read(f) for f in frame_files(RESULTS / sub)}


# ---------------------------------------------------------------------------------------------- atom classes
def image_classes(a):
    """Classes from the image positions, for atoms ≥ 4 Å inside the frame: C lattice (3 neighbours, all atoms within
    5 Å also 3-coordinated, no Si nearby), C edge (< 3 neighbours), C near Si, Si."""
    obs = a.arrays["stem_xy"]; t = cKDTree(obs); inner = inner_mask(obs, 4.0)
    nbrs = t.query_ball_point(obs, 1.9); n_nb = np.array([len(n) - 1 for n in nbrs]); si = a.numbers == 14
    near_si = np.array([any(si[j] for j in n if j != i) for i, n in enumerate(nbrs)]) & ~si
    lattice = ~si & (n_nb == 3) & np.array([all(n_nb[j] == 3 for j in t.query_ball_point(p, 5.0)) for p in obs]) & ~near_si
    return {"C lattice": lattice & inner, "C edge": ~si & (n_nb < 3) & inner, "C near Si": near_si & inner, "Si": si & inner}, inner


def shift_from_image(a, positions=None):
    """Local in-plane distance from the image position (smooth scan distortion removed), Å."""
    _, inner = image_classes(a)
    xy = (a.positions if positions is None else positions)[:, :2]
    return local_shift(xy, a.arrays["stem_xy"], inner)


# ---------------------------------------------------------------------------------------------- push scans
def load_scans():
    sc = RESULTS / "scans"
    res = {f.stem: json.loads(f.read_text()) for f in sorted((sc / "results").glob("*.json"))}
    info = {n: read(sc / "tasks" / f"{n}.xyz").info for n in res}
    for n in info:   # shorter group names
        info[n]["group"] = info[n]["group"].replace(" (2 neighbours)", "")
    return res, info


def curve(r, mode):
    """Heights and committee-mean energy above the minimum of the curve (eV)."""
    h = np.array(r.get("relaxed_heights", r["heights"]) if mode == "relaxed" else r["heights"])
    E = np.array([p["energies"] for p in r[mode]]).mean(1)
    return h, E - E.min()


def scan(r, mode):
    """Heights, each model's energy relative to its own energy at the starting minimum (n_heights × 3, eV), and the
    committee's vertical force on the moved atom (eV/Å; negative = pulled down)."""
    h = np.array(r.get("relaxed_heights", r["heights"]) if mode == "relaxed" else r["heights"])
    E = np.array([p["energies"] for p in r[mode]]) - np.array(r["rigid_e_min"])
    return h, E, np.array([p["fz"] for p in r[mode]])


# ---------------------------------------------------------------------------------------------- beam losses
def load_loss():
    rows = list(csv.DictReader(open(RESULTS / "loss" / "atoms.csv")))
    return {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in rows[0]}


def auc(score, y):
    """Probability that a random lost atom scores higher than a random kept one."""
    m = np.isfinite(score); s, y = score[m], y[m].astype(bool)
    r = rankdata(s); return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def _design(D, feats, mask):
    X = []
    for f in feats:
        if f == "nb_image":                   # neighbour count as categories (the loss rate is not monotonic in it)
            X += [(D["nb_image"][mask] == c).astype(float) for c in (0, 1, 2, 3)] + [(D["nb_image"][mask] >= 4).astype(float)]
        else:
            X.append(D[f][mask])
    return np.array(X).T


def _fit(X, y, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Xs = np.c_[np.ones(len(X)), (X - mu) / sd]
    def loss(w):
        z = Xs @ w; p = 1 / (1 + np.exp(-z)); g = Xs.T @ (p - y) / len(y); g[1:] += 2 * lam * w[1:]
        return np.sum(np.logaddexp(0, z) - y * z) / len(y) + lam * np.sum(w[1:] ** 2), g
    w = minimize(loss, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda Xn: 1 / (1 + np.exp(-(np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w)))


def crossval(D, feats, target="lost", mask=None):
    """Logistic regression, trained and tested on different frames (5 blocks of consecutive frames).
    Returns the AUC and the out-of-sample risk of every atom."""
    mask = np.ones(len(D["frame"]), bool) if mask is None else mask.copy()
    if target == "lost_for_good":
        mask &= D["has_k2"] == 1
    fr, y, X = D["frame"][mask], D[target][mask], _design(D, feats, mask); risk = np.zeros(len(y))
    for block in np.array_split(np.unique(fr), 5):
        te = np.isin(fr, block); risk[te] = _fit(X[~te], y[~te])(X[te])
    return dict(auc=auc(risk, y), risk=risk, y=y, frame=fr, atom=D["atom"][mask].astype(int))
