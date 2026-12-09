"""
Summarise the nested LOSO runs (nested_loso.py) and put site-level intervals
on the pooled leave-one-site-out results.

The participant-level bootstrap in robustness.py resamples people and treats
them as independent, but people at one site share an instrument, a recruitment
process and a base rate. Here each draw first resamples the seven sites with
replacement and then resamples participants within every drawn site, so the
interval reflects site-to-site variation as well. With only seven sites these
intervals are wide and rough, and they should be read that way.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

IN = Path("reports/nested")
N_BOOT = 2000
SEED = 42
SCHEMES = {"fixed": "selection on locked split (as before)",
           "random": "selection nested, random inner split",
           "site": "selection nested, site-wise inner CV"}


def load(variant, inner):
    parts = sorted(IN.glob(f"oof_{variant}_{inner}*.csv"))
    d = pd.concat([pd.read_csv(f) for f in parts]).dropna(subset=["p"])
    d = d.drop_duplicates("row").sort_values("row").reset_index(drop=True)
    assert len(d) == 947, (variant, inner, len(d))
    return d


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), f1=f1_score(y, pred),
                accuracy=accuracy_score(y, pred))


def per_site(d, variant, inner):
    rows = []
    for s, g in d.groupby("site"):
        y, p = g["target"].values, g["p"].values
        pred = (p >= 0.5).astype(int)
        pos, neg = int(y.sum()), int((1 - y).sum())
        rows.append(dict(variant=variant, scheme=inner, site=int(s), n=len(g), adhd=pos,
                         recall=pred[y == 1].mean() if pos else np.nan,
                         specificity=(1 - pred[y == 0]).mean() if neg else np.nan,
                         auc=roc_auc_score(y, p) if min(pos, neg) >= 5 else np.nan))
    return pd.DataFrame(rows)


def site_bootstrap(frames, n_boot=N_BOOT, seed=SEED):
    """frames: {(variant, scheme): df}. Same site/participant draws for all."""
    rng = np.random.default_rng(seed)
    base = next(iter(frames.values()))
    sites = sorted(base["site"].unique())
    idx_by_site = {s: np.where(base["site"].values == s)[0] for s in sites}
    keys = list(frames)
    draws = {k: {"roc_auc": [], "f1": []} for k in keys}
    diffs = {}
    for _ in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        idx = np.concatenate([rng.choice(idx_by_site[s], size=len(idx_by_site[s]))
                              for s in chosen])
        y = base["target"].values[idx]
        if y.min() == y.max():
            continue
        cur = {}
        for k in keys:
            m = metrics(y, frames[k]["p"].values[idx])
            cur[k] = m
            for name in ("roc_auc", "f1"):
                draws[k][name].append(m[name])
        for sch in SCHEMES:
            if ("A", sch) in cur and ("B", sch) in cur:
                for name in ("roc_auc", "f1"):
                    diffs.setdefault((sch, name), []).append(
                        cur[("A", sch)][name] - cur[("B", sch)][name])
    rows = []
    for (v, sch), d in draws.items():
        pt = metrics(frames[(v, sch)]["target"].values, frames[(v, sch)]["p"].values)
        for name in ("roc_auc", "f1"):
            lo, hi = np.percentile(d[name], [2.5, 97.5])
            rows.append(dict(variant=v, scheme=sch, metric=name, estimate=pt[name],
                             ci_low=lo, ci_high=hi))
    drows = []
    for (sch, name), d in diffs.items():
        est = (metrics(frames[("A", sch)]["target"].values, frames[("A", sch)]["p"].values)[name]
               - metrics(frames[("B", sch)]["target"].values, frames[("B", sch)]["p"].values)[name])
        lo, hi = np.percentile(d, [2.5, 97.5])
        drows.append(dict(scheme=sch, metric=name, A_minus_B=est, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main():
    frames = {(v, s): load(v, s) for v in ("A", "B") for s in SCHEMES}
    pooled = pd.DataFrame([
        dict(variant=v, scheme=s, **metrics(d["target"].values, d["p"].values))
        for (v, s), d in frames.items()])
    sites = pd.concat([per_site(d, v, s) for (v, s), d in frames.items()])
    ci, diff = site_bootstrap(frames)

    members = pd.concat([pd.read_csv(f) for f in sorted(IN.glob("members_*.csv"))])
    top = (members[members["rank"] == 1]
           .groupby(["variant", "inner"])["model"].agg(lambda x: ", ".join(x)))

    pooled.to_csv(IN / "pooled.csv", index=False)
    sites.to_csv(IN / "per_site.csv", index=False)
    ci.to_csv(IN / "site_level_ci.csv", index=False)
    diff.to_csv(IN / "site_level_diff.csv", index=False)
    members.to_csv(IN / "members_all.csv", index=False)

    lines = ["=== Pooled LOSO by selection scheme ===", pooled.round(4).to_string(index=False), "",
             "=== Site-level cluster bootstrap 95% intervals ===", ci.round(4).to_string(index=False), "",
             "=== A minus B, site-level bootstrap ===", diff.round(4).to_string(index=False), "",
             "=== Top-ranked member chosen in each held-out fold ===", top.to_string(), "",
             "=== Per held-out site ===", sites.round(3).to_string(index=False)]
    (IN / "nested_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()
