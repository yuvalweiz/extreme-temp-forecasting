"""Validation-only check per selection currency (2026-12-05): does averaging the k best epochs beat
keeping the single best epoch, when epochs are ranked AND scored by the same validation score?
Currency 'mean' = S_val (mean of all-sample and tail anchor MAE); 'all' = plain all-sample anchor MAE.
Validation split chronologically in halves, 2-fold; no test rows are read.

Run from anywhere: python experiments_real/selection_recipes_valonly_currency.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from selection_rules import epoch_metrics, ens_metrics, THR, curve_files  # noqa: E402

thr = THR["Center"]; rows = []
for f in curve_files():
    df = pd.read_csv(f); val = df[df.split == "val"]
    tags = sorted(val.tag.unique()); h = len(tags) // 2; A, B = set(tags[:h]), set(tags[h:])
    eps = sorted(val.ep.unique())
    def sc(tagset, sel, key):
        sub = val[val.tag.isin(tagset) & val.ep.isin(sel)]
        return (epoch_metrics(sub, thr) if len(sel) == 1 else ens_metrics(sub, thr))[key]
    for fold, (S, T) in enumerate([(A, B), (B, A)]):
        for cur, key in (("mean", 2), ("all", 0)):
            vm = {e: sc(S, [e], key) for e in eps}
            ranked = sorted(eps, key=lambda e: vm[e])
            cand = {"best_single": ranked[:1], "top3": ranked[:3], "top5": ranked[:5], "top7": ranked[:7], "top10": ranked[:10]}
            res = {n: sc(T, sel, key) for n, sel in cand.items()}
            best = min(min(sc(T, [e], key) for e in eps), *res.values())
            for n, v in res.items():
                rows.append(dict(run=Path(f).parent.name, fold=fold, currency=cur, rule=n, regret=v - best))
R = pd.DataFrame(rows)
print("curves:", R.run.nunique(), "| folds: 2 | validation halves only")
t = R.groupby(["currency", "rule"]).regret.agg(["mean", "std"]).round(3)
print(t.to_string())
for cur in ("mean", "all"):
    P = R[R.currency == cur].pivot_table(index=["run", "fold"], columns="rule", values="regret")
    print(f"[{cur}] top5 better than best_single in {(P.top5 < P.best_single).sum()} of {len(P)} curve-folds")
