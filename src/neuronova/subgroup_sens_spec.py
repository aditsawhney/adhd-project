"""
Sensitivity and specificity by subgroup, with bootstrap intervals.

subgroup_ci.py reports F1 and ROC-AUC per sex and age band. F1 depends on
prevalence (22% of the girls but 48% of the boys in the test set have ADHD),
so a lower F1 for girls need not mean more missed cases. Sensitivity and
specificity do not depend on prevalence, and are reported here for the same
groups, test set and bootstrap scheme (each group resampled separately).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd

from subgroup_ci import FEATURES, age_band, interval

OUT = Path("reports")
N_BOOT = 2000
SEED = 42


def sens_spec(y, pred):
    pos, neg = y == 1, y == 0
    sens = pred[pos].mean() if pos.any() else np.nan
    spec = (1 - pred[neg]).mean() if neg.any() else np.nan
    return sens, spec


def boot(y, pred, rng):
    n, s, p = len(y), [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        a, b = sens_spec(y[i], pred[i])
        s.append(a)
        p.append(b)
    return np.array(s), np.array(p)


def main():
    test = pd.read_csv("data/processed/test.csv")
    y_all = test["target"].astype(int).values
    sex = test["Gender"].values
    bands = test["Age"].apply(age_band).values
    groups = {"Female": sex == "Female", "Male": sex == "Male",
              "under 10": bands == "under 10", "10-13": bands == "10-13",
              "14 and over": bands == "14 and over",
              "under 14 (pooled)": bands != "14 and over",
              "All": np.ones(len(test), bool)}
    gaps_def = [("sex gap (Female minus Male)", "Female", "Male"),
                ("age gap (14 and over minus under 14)", "14 and over", "under 14 (pooled)")]
    rows, gap_rows = [], []
    for label, cols in FEATURES.items():
        model = joblib.load(f"models/model_{label.lower()}.joblib")
        pred_all = (model.predict_proba(test[cols])[:, 1] >= 0.5).astype(int)
        rng = np.random.default_rng(SEED)
        draws = {}
        for g, mk in groups.items():
            y, pr = y_all[mk], pred_all[mk]
            se, sp = sens_spec(y, pr)
            bs, bp = boot(y, pr, rng)
            draws[g] = (bs, bp, se, sp)
            (sl, sh), (pl, ph) = interval(bs), interval(bp)
            rows.append(dict(model=label, group=g, n=int(mk.sum()), adhd=int(y.sum()),
                             sensitivity=se, sens_lo=sl, sens_hi=sh,
                             specificity=sp, spec_lo=pl, spec_hi=ph))
        for name, g1, g2 in gaps_def:
            for metric, k in (("sensitivity", 0), ("specificity", 1)):
                d = draws[g1][k] - draws[g2][k]
                est = draws[g1][2 + k] - draws[g2][2 + k]
                lo, hi = interval(d)
                gap_rows.append(dict(model=label, gap=name, metric=metric, estimate=est,
                                     ci_low=lo, ci_high=hi,
                                     excludes_zero=bool(lo > 0 or hi < 0)))
    sub, gaps = pd.DataFrame(rows), pd.DataFrame(gap_rows)
    sub.to_csv(OUT / "subgroup_sens_spec.csv", index=False)
    gaps.to_csv(OUT / "subgroup_sens_spec_gaps.csv", index=False)
    txt = ["=== Sensitivity and specificity by subgroup (test set) ===", "",
           sub.round(3).to_string(index=False), "",
           "=== Gaps ===", "", gaps.round(3).to_string(index=False), ""]
    (OUT / "subgroup_sens_spec.txt").write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
