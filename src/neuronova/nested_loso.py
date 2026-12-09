"""
Nested leave-one-site-out (LOSO) evaluation.

robustness.py picks hyperparameters and the top-three ensemble members once,
on the locked train/validation split, and reuses them in every LOSO fold. That
split contains participants from the site that is later held out, so the held
out site has influenced model selection. Here the whole selection procedure
(grid search, top-three choice, calibration, ensembling) is repeated from
scratch inside each LOSO training fold, using only the six remaining sites.

Three schemes, picked with --inner:
  fixed   selection on the locked split, reused (the robustness.py procedure,
          kept here so all three schemes share one output format)
  random  selection inside each fold on a stratified 75/25 split of the six
          training sites (same procedure as train.py)
  site    selection inside each fold by 3-fold GroupKFold over the six
          training sites, so the inner validation is itself site-wise

Usage: python nested_loso.py --variant B --inner random
       (--sites 1,2 runs a subset of held-out sites; parts are merged in nested_summary.py)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.pipeline import Pipeline

from robustness import VARIANTS, cols_of, fit_ensemble, make_preproc
from train import get_model_grid, run_model_selection

OUT = Path("reports/nested")
SEED = 42


def select_random(pool, cols, cfg):
    tr, va = train_test_split(
        pool, test_size=0.25, stratify=pool["target"], random_state=SEED
    )
    return run_model_selection(tr, va, cols, lambda: make_preproc(cfg), cfg["xgb"])


def select_site(pool, cols, cfg, n_splits=3):
    X, y, groups = pool[cols], pool["target"].astype(int), pool["Site"]
    results, fitted = [], {}
    for name, (estimator, grid) in get_model_grid(cfg["xgb"]).items():
        pipe = Pipeline([("preprocessor", make_preproc(cfg)), ("clf", estimator)])
        gs = GridSearchCV(pipe, grid, scoring="f1", cv=GroupKFold(n_splits),
                          n_jobs=-1, refit=True)
        gs.fit(X, y, groups=groups)
        results.append({"model": name, "val_f1": gs.best_score_,
                        "best_params": gs.best_params_})
        fitted[name] = gs.best_estimator_
    res = pd.DataFrame(results).sort_values("val_f1", ascending=False)
    return res.reset_index(drop=True), fitted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B"], required=True)
    ap.add_argument("--inner", choices=["fixed", "random", "site"], required=True)
    ap.add_argument("--sites", default="", help="comma-separated held-out sites to run")
    args = ap.parse_args()
    only = {int(x) for x in args.sites.split(",") if x}

    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    full = pd.concat([train, val, test], ignore_index=True)
    cfg = VARIANTS[args.variant]
    cols = cols_of(cfg)
    y = full["target"].astype(int)

    if args.inner == "fixed":
        res0, fitted0 = run_model_selection(
            train, val, cols, lambda: make_preproc(cfg), cfg["xgb"])
        top3_fixed = res0.head(3)["model"].tolist()

    p = np.full(len(full), np.nan)
    member_rows = []
    for s in sorted(full["Site"].unique()):
        if only and int(s) not in only:
            continue
        held = (full["Site"] == s).values
        pool = full[~held].reset_index(drop=True)
        print(f"\n--- Model {args.variant}, {args.inner}: holding out site {int(s)} "
              f"(train n={len(pool)}, test n={held.sum()}) ---")
        if args.inner == "fixed":
            res, fitted, top3 = res0, fitted0, top3_fixed
        else:
            res, fitted = (select_random if args.inner == "random" else select_site)(
                pool, cols, cfg)
            top3 = res.head(3)["model"].tolist()
        ens = fit_ensemble(top3, fitted, pool[cols], pool["target"].astype(int))
        p[held] = ens.predict_proba(full.loc[held, cols])[:, 1]
        for rank, (_, r) in enumerate(res.head(3).iterrows(), 1):
            member_rows.append(dict(variant=args.variant, inner=args.inner,
                                    held_out_site=int(s), rank=rank, model=r["model"],
                                    val_f1=r["val_f1"], best_params=str(r["best_params"])))

    tag = f"{args.variant}_{args.inner}" + (f"_part{'-'.join(map(str, sorted(only)))}" if only else "")
    pd.DataFrame({"row": np.arange(len(full)), "site": full["Site"].astype(int),
                  "target": y, "p": p}).to_csv(OUT / f"oof_{tag}.csv", index=False)
    pd.DataFrame(member_rows).to_csv(OUT / f"members_{tag}.csv", index=False)
    print(f"saved reports/nested/oof_{tag}.csv")


if __name__ == "__main__":
    main()
