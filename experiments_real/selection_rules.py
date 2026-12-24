"""Shared helpers of the epoch-selection studies (selection_recipes_valonly*.py).

Copied verbatim from selection_recipes_v2.py (metrics + the 17 validation-only selection
rules), with the training threshold read from the bundled dataset metadata of this
repository instead of an absolute path, so the studies run from a bare clone.

Inputs: experiments_real/Center_diag/diag_*/diag_epoch_preds.csv.gz (per-epoch validation
and test predictions of the twelve Center maximum-temperature curves) and
data/dataset_meta/Center/norm_stats_extremes_full_yNONE_v1.npz.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # <repo>/experiments_real
REPO = HERE.parent
CURVES_GLOB = "*_diag/diag_*/diag_epoch_preds.csv.gz"


def hthr(reg):
    z = np.load(REPO / "data" / "dataset_meta" / reg / "norm_stats_extremes_full_yNONE_v1.npz",
                allow_pickle=True)
    for k in ["hot_p90", "p90", "hot_thr"]:
        if k in z: return float(z[k])
    raise KeyError(list(z.keys()))


THR = {"Center": hthr("Center")}


def curve_files():
    """The twelve Center maximum-temperature per-epoch curves (diag_* runs)."""
    return sorted(str(f) for f in HERE.glob(CURVES_GLOB))


def epoch_metrics(d, thr):
    """d: one epoch's rows for one split -> (all, ext, mean) anchor MAE."""
    ae = (d["pred_m1_hot"] - d["true_m1_hot"]).abs()
    m = d["true_m1_hot"] >= thr
    a, e = ae.mean(), ae[m].mean()
    return a, e, (a + e) / 2.0


def ens_metrics(sub, thr):
    """sub: rows of several epochs (same split) -> metrics of the per-tag MEAN prediction."""
    g = sub.groupby("tag", as_index=False).agg({"pred_m1_hot": "mean", "true_m1_hot": "first"})
    return epoch_metrics(g, thr)


# ---------------- rules: return chosen epochs (list) using VAL ONLY ----------------
def r_best_val_all(c):  return [min(c["eps"], key=lambda e: c["vm"][e][0])]
def r_best_val_ext(c):  return [min(c["eps"], key=lambda e: c["vm"][e][1])]
def r_best_val_mean(c): return [min(c["eps"], key=lambda e: c["vm"][e][2])]
def r_topk(k, key=2):
    def f(c): return sorted(c["eps"], key=lambda e: c["vm"][e][key])[:k]
    return f
def r_goal(delta=0.05):
    def f(c):
        best_all = min(c["vm"][e][0] for e in c["eps"])
        cand = [e for e in c["eps"] if c["vm"][e][0] <= best_all + delta]
        return [min(cand, key=lambda e: c["vm"][e][1])]
    return f
def r_fixed(ep):
    def f(c): return [min(c["eps"], key=lambda e: abs(e - ep))]
    return f
def r_last(c): return [c["eps"][-1]]
def r_top5_window(c):
    w = [e for e in c["eps"] if 3 <= e <= 30] or c["eps"]
    return sorted(w, key=lambda e: c["vm"][e][2])[:5]
def r_ema_best(alpha=0.3):
    def f(c):
        s, best_e, best_s = None, None, None
        for e in c["eps"]:
            x = c["vm"][e][2]
            s = x if s is None else alpha * x + (1 - alpha) * s
            if best_s is None or s < best_s: best_s, best_e = s, e
        return [best_e]
    return f
def r_top5_val_all(c): return sorted(c["eps"], key=lambda e: c["vm"][e][0])[:5]

RULES = {
    "best_val_all": r_best_val_all, "best_val_ext": r_best_val_ext,
    "best_val_mean": r_best_val_mean,
    "top3_mean": r_topk(3), "top5_mean": r_topk(5), "top7_mean": r_topk(7),
    "top10_mean": r_topk(10), "top5_ext": r_topk(5, key=1), "top5_all": r_top5_val_all,
    "goal_d05": r_goal(0.05), "goal_d10": r_goal(0.10),
    "fixed_ep3": r_fixed(3), "fixed_ep5": r_fixed(5), "fixed_ep8": r_fixed(8),
    "last_ep": r_last, "top5_win3_30": r_top5_window, "ema_best": r_ema_best(),
}
