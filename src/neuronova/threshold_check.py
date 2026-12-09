"""
Operating-point analysis for the 0.5 threshold.

The paper's ensembles label a child ADHD at probability >= 0.5, untuned. For
screening, a missed child usually costs more than an unnecessary referral, so
this script asks what a sensitivity-oriented threshold would do. The threshold
is chosen without touching the test set: 5-fold out-of-fold predictions on the
train+validation rows (using the selected members and hyperparameters) give a
sensitivity/specificity curve, and the threshold is the highest one whose
out-of-fold sensitivity is at least the target (0.90 or 0.95). It is then
applied unchanged to the held-out test set, and to the nested leave-one-site-out
predictions from nested_loso.py (scheme "random").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from robustness import VARIANTS, cols_of, make_preproc, oof_predictions
from train import run_model_selection

OUT = Path("reports")
N_BOOT = 2000
SEED = 42
TARGETS = (0.90, 0.95)


def rates(y, p, thr):
    pred = (p >= thr).astype(int)
    tp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 1)).sum()
    tn, fp = ((pred == 0) & (y == 0)).sum(), ((pred == 1) & (y == 0)).sum()
    return dict(sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                specificity=tn / (tn + fp) if tn + fp else np.nan,
                ppv=tp / (tp + fp) if tp + fp else np.nan,
                flagged=float(pred.mean()))


def boot_ci(y, p, thr, rng):
    n, out = len(y), {k: [] for k in ("sensitivity", "specificity", "ppv")}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        r = rates(y[i], p[i], thr)
        for k in out:
            out[k].append(r[k])
    return {k: tuple(np.nanpercentile(v, [2.5, 97.5])) for k, v in out.items()}


def main():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    trv = pd.concat([train, val], ignore_index=True)
    y_trv, y_te = trv["target"].astype(int).values, test["target"].astype(int).values
    sweep_rows, rows, loso_rows = [], [], []

    for label in ("B", "A"):
        cfg, cols = VARIANTS[label], cols_of(VARIANTS[label])
        res, fitted = run_model_selection(train, val, cols, lambda c=cfg: make_preproc(c), cfg["xgb"])
        top3 = res.head(3)["model"].tolist()
        splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(trv, y_trv))
        p_oof = oof_predictions(trv, cols, top3, fitted, splits)

        grid = np.round(np.arange(0.05, 0.751, 0.05), 2)
        for t in grid:
            sweep_rows.append(dict(model=label, threshold=t, **rates(y_trv, p_oof, t)))
        sweep = pd.DataFrame([r for r in sweep_rows if r["model"] == label])

        thr_map = {"0.50 (default)": 0.5}
        for tg in TARGETS:
            ok = sweep[sweep.sensitivity >= tg]
            thr_map[f"OOF sens >= {tg:.2f}"] = float(ok.threshold.max()) if len(ok) else float(grid.min())

        model = joblib.load(f"models/model_{label.lower()}.joblib")
        p_te = model.predict_proba(test[cols])[:, 1]
        nested = pd.read_csv(f"reports/nested/oof_{label}_random.csv")
        rng = np.random.default_rng(SEED)
        for name, thr in thr_map.items():
            r, ci = rates(y_te, p_te, thr), boot_ci(y_te, p_te, thr, rng)
            rows.append(dict(model=label, rule=name, threshold=thr,
                             **{k: r[k] for k in ("sensitivity", "specificity", "ppv", "flagged")},
                             sens_lo=ci["sensitivity"][0], sens_hi=ci["sensitivity"][1],
                             spec_lo=ci["specificity"][0], spec_hi=ci["specificity"][1]))
            rl = rates(nested["target"].values, nested["p"].values, thr)
            s1 = nested[nested.site == 1]
            r1 = rates(s1["target"].values, s1["p"].values, thr)
            loso_rows.append(dict(model=label, rule=name, threshold=thr,
                                  pooled_sens=rl["sensitivity"], pooled_spec=rl["specificity"],
                                  site1_sens=r1["sensitivity"], site1_spec=r1["specificity"]))

    pd.DataFrame(sweep_rows).to_csv(OUT / "threshold_sweep_oof.csv", index=False)
    t, l = pd.DataFrame(rows), pd.DataFrame(loso_rows)
    t.to_csv(OUT / "threshold_test.csv", index=False)
    l.to_csv(OUT / "threshold_loso.csv", index=False)
    txt = ["=== Test set at each operating point ===", t.round(3).to_string(index=False), "",
           "=== Nested LOSO at the same thresholds ===", l.round(3).to_string(index=False), ""]
    (OUT / "threshold_check.txt").write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
