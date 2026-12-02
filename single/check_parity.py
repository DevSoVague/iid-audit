#!/usr/bin/env python
"""Does the single-dataset audit agree with the full seven-hospital notebook?

Audits each of the seven hospitals on its own, with the other six as the reference, and compares the strongest flag per
problem type with audits/scoreboard.csv (written by iid_audit.ipynb). Different random fake datasets move a p-value
that sits near a cut-off, so a borderline flag can differ; the report lists every disagreement.

    python single/check_parity.py [--data data/hospitals] [--n-perm 300]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_one import FAMILIES, run_audit  # noqa: E402


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(root / "data" / "hospitals"))
    ap.add_argument("--n-perm", type=int, default=300)
    ap.add_argument("--board", default=str(root / "audits" / "scoreboard.csv"))
    a = ap.parse_args()
    data = Path(a.data)
    ref = pd.read_csv(a.board, index_col=0)[FAMILIES].fillna("")
    sites = sorted(p.name for p in data.iterdir() if (p / "features.parquet").exists())
    rows, diffs = [], []
    for s in sites:
        A = run_audit(data / s, [data], n_perm=a.n_perm, n_perm_model=min(100, a.n_perm))
        got = A.best.flag.reindex(FAMILIES).fillna("")
        for f in FAMILIES:
            same = got[f] == ref.loc[s, f]
            rows.append(dict(site=s, family=f, notebook=ref.loc[s, f] or "–", single=got[f] or "–", same=same))
            if not same:
                diffs.append(f"{s} / {f}: notebook '{ref.loc[s, f] or '–'}' vs single '{got[f] or '–'}'")
    t = pd.DataFrame(rows)
    both = t[(t.notebook != "–") | (t.single != "–")]
    flagged_same = int(((t.notebook != "–") & (t.single != "–")).sum())
    print(f"{len(t)} hospital × problem-type cells; identical in {int(t.same.sum())}")
    print(f"flagged in either: {len(both)}; flagged in both: {flagged_same}")
    print("any flag (strong or weak) agrees in "
          f"{int(((t.notebook != '–') == (t.single != '–')).sum())} of {len(t)} cells")
    if diffs:
        print("differences:")
        for d in diffs:
            print("  -", d)


if __name__ == "__main__":
    main()
