"""Selection-recipe study, VALIDATION-ONLY version (2026-12-05).

Same corpus (12 hot-Center per-epoch curves), same 17 rules, same metric (MeanMAE = mean of
all-sample and tail anchor MAE, tail threshold from training) as selection_recipes_v2.py, but
NO TEST DATA is used: the validation period is split chronologically into two halves; each
rule picks epochs on one half and is scored on the other half (2-fold, both directions).
Regret = rule's score on the scoring half - best achievable score on that half (oracle over
single epochs and the top-k sets considered), averaged over 12 curves x 2 folds.

Run from anywhere: python experiments_real/selection_recipes_valonly.py
Writes experiments_real/selection_recipes_valonly.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from selection_rules import epoch_metrics, ens_metrics, RULES, THR, curve_files  # noqa: E402

def curve_halves(path):
    df = pd.read_csv(path)
    val = df[df.split == "val"]                  # TEST ROWS ARE DROPPED HERE
    tags = sorted(val.tag.unique()); h = len(tags) // 2
    return val, set(tags[:h]), set(tags[h:]), sorted(val.ep.unique())

def make_c(val, sel_tags, eps, thr):
    """A 'curve' dict whose vm (what rules see) is computed on sel_tags only."""
    v = val[val.tag.isin(sel_tags)]
    return dict(eps=eps, vm={e: epoch_metrics(v[v.ep == e], thr) for e in eps})

def score(val, tags, eps_sel, thr):
    sub = val[val.tag.isin(tags) & val.ep.isin(eps_sel)]
    return (epoch_metrics(sub, thr) if len(eps_sel) == 1 else ens_metrics(sub, thr))[2]

rows = []
files = curve_files()
thr = THR["Center"]
for f in files:
    run = Path(f).parent.name
    val, A, B, eps = curve_halves(f)
    for fold, (S, T) in enumerate([(A, B), (B, A)]):
        c = make_c(val, S, eps, thr)
        best = min(score(val, T, [e], thr) for e in eps)
        for k in (3, 5, 7):
            for key in (0, 1, 2):
                best = min(best, score(val, T, sorted(eps, key=lambda e: c["vm"][e][key])[:k], thr))
        for name, rule in RULES.items():
            m = score(val, T, rule(c), thr)
            rows.append(dict(run=run, fold=fold, rule=name, val_mean=m, regret=m - best))
R = pd.DataFrame(rows)
print(f"curves: {R.run.nunique()}  folds per curve: 2  (validation halves; no test rows read)")
agg = R.groupby("rule").agg(regret=("regret", "mean"), regret_sd=("regret", "std"),
                            wins=("regret", lambda s: 0)).drop(columns="wins").sort_values("regret")
# how often each rule is the best rule on a curve-fold
best_per = R.loc[R.groupby(["run", "fold"]).regret.idxmin(), "rule"].value_counts()
agg["n_best"] = best_per.reindex(agg.index).fillna(0).astype(int)
print(agg.round(4).to_string())
R.to_csv(HERE / "selection_recipes_valonly.csv", index=False)
