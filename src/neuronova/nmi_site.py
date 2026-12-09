"""
How much does each field reveal about the acquisition site?

Normalized mutual information (NMI, arithmetic mean normalization) between
Site and each candidate field over all 947 participants. Categorical fields
are used as recorded; the two subscores are cut into quartiles. Missing values
count as their own category, because whether a value is recorded is itself
tied to the site.
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

OUT = Path("reports")


def as_labels(s: pd.Series) -> list:
    return s.astype(object).where(s.notna(), "missing").astype(str).tolist()


def main():
    d = pd.concat(
        [pd.read_csv(f"data/processed/{x}.csv") for x in ("train", "val", "test")],
        ignore_index=True,
    )
    site = d["Site"].astype(int).tolist()
    rows = []
    for col in ("IQ Measure", "ADHD Measure"):
        rows.append(dict(field=col, binning="as recorded", nmi_with_site=nmi(site, as_labels(d[col]))))
    for col in ("Inattentive", "Hyper/Impulsive"):
        q = pd.qcut(d[col], 4, duplicates="drop").astype(object).where(d[col].notna(), "missing")
        rows.append(dict(field=col, binning="quartiles", nmi_with_site=nmi(site, as_labels(q))))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "site_information.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()