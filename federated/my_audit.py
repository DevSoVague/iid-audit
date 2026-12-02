"""Federated IID audit: runs inside each hospital; only summaries leave.

Two rounds, because the duplicate checks need one network-wide constant (the mean embedding):

  round 1  each node returns its summaries, including the sum of its embeddings
           -> aggregate.py --round1 writes network_constants.json (the network mean embedding)
  round 2  each node re-runs with that constant and adds the duplicate summaries:
           near-duplicate similarity histogram, people-count curve, and a Bloom-filter
           fingerprint for finding the same patient at two hospitals

run_federated.sh runs both rounds through the official harness and then aggregates.

What leaves a node (all checked by harness/harness.py):
  counts per category, crosstabs of category x AAA, histograms on FIXED shared bins,
  sums / sums of squares, low-dimensional embedding moments in a SHARED random projection,
  and one Bloom filter (a fixed-size bit array of hashed SimHash codes, base64-encoded).
Never: rows, case IDs, patient IDs, per-case values, or any list as long as the case count.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CONSTANTS = Path(__file__).with_name("network_constants.json")

# ---- shared, fixed definitions (every node must use the same ones) --------------------------
DIAM_BINS = np.arange(5, 120.5, 0.5)          # labeled diameter, mm (30 mm is a bin edge)
RESID_BINS = np.arange(-30, 30.25, 0.25)      # labeled - model diameter, mm
ERR_BINS = np.arange(0, 30.25, 0.25)          # |labeled - model|, mm
DICE_BINS = np.linspace(0, 1, 201)
HU_BINS = np.arange(-200, 801, 8)            # 125 bins (a bin count must never equal a case count)
ORGAN_BINS = {"organ_volumes_liver": np.arange(0, 6001, 25), "organ_volumes_spleen": np.arange(0, 3001, 10),
              "organ_volumes_kidney_left": np.arange(0, 1001, 5), "organ_volumes_kidney_right": np.arange(0, 1001, 5)}
CATS = ["sex", "age_band", "scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat", "aaa_size_class"]
SUBGROUPS = ["sex", "age_band", "aaa_size_class", "scanner_vendor", "contrast_phase", "slice_thickness_class"]
TEXT_COLS = ["study_description", "protocol_name"]
LEAK_TERMS = r"\baaa\b|aneurysm|surveillance|\bevar\b|endoleak|follow[- ]?up|repair|stent"

PROJ_DIM, PROJ_SEED = 32, 2026                # shared random projection for embedding moments
SPLIT_SEED = 7                                # patient-grouped split halves (within-node null)
SIM_BINS = np.round(np.arange(0.95, 1.00001, 0.0004), 4)   # near-duplicate similarity histogram
THR_GRID = np.round(np.arange(0.960, 0.9995, 0.001), 3)    # people-count curve thresholds
LSH_BANDS, LSH_BITS, BLOOM_BITS, LSH_SEED = 32, 24, 1 << 20, 2026


def _hist(x, bins):
    x = np.clip(np.asarray(x, float), bins[0], bins[-1] - 1e-9)
    return np.histogram(x[~np.isnan(x)], bins=bins)[0].tolist()


def _counts(s):
    return {str(k): int(v) for k, v in s.value_counts().items()}


def _xtab(col, y):
    """{category: [non-AAA count, AAA count]}"""
    t = pd.crosstab(col.fillna("(missing)").astype(str), y).reindex(columns=[False, True], fill_value=0)
    return {str(k): [int(a), int(b)] for k, (a, b) in zip(t.index, t.to_numpy())}


def _phase_mismatch(ph, hu):
    return ((ph == "non-contrast") & (hu > 120)) | ((ph != "non-contrast") & (hu < 90))


def _projection(d):
    return np.random.default_rng(PROJ_SEED).standard_normal((d, PROJ_DIM)) / np.sqrt(PROJ_DIM)


def _moments(z):
    return {"n": int(len(z)), "mean": z.mean(axis=0).tolist(), "cov": np.cov(z, rowvar=False).tolist()}


def _load(node: Path):
    f = pd.read_parquet(node / "features.parquet")
    df = (f.merge(pd.read_parquet(node / "labels.parquet"), on="case_id")
           .merge(pd.read_parquet(node / "predictions.parquet"), on="case_id"))
    emb = pd.read_parquet(node / "embeddings.parquet").set_index("case_id").reindex(df.case_id).to_numpy(np.float64)
    df["scanner_vendor"] = df.scanner_vendor.fillna("(missing)")
    df["kvp_cat"] = df.kvp.map(lambda v: "(missing)" if pd.isna(v) else f"{v:.0f}")
    df["aaa"] = df.aaa.astype(bool)
    return df, emb


def audit(node: Path) -> dict:
    df, emb = _load(node)
    y = df.aaa.to_numpy()
    diam = df.max_aortic_diameter_mm.to_numpy(float)
    pred = df.pred_max_diameter_mm.to_numpy(float)
    has = ~np.isnan(pred)
    out: dict = {"n_cases": int(len(df))}

    # ---- clustering: cluster sizes and ANOVA pieces (ICC), no IDs leave -----------------------
    per_pat = df.groupby("patient_id").size()
    g = df.groupby("patient_id").max_aortic_diameter_mm
    out["clusters"] = {
        "n_patient_ids": int(len(per_pat)),
        "cluster_size_counts": {str(k): int(v) for k, v in per_pat.value_counts().sort_index().items()},
        "ss_between": float((per_pat * (g.mean() - diam.mean()) ** 2).sum()),
        "ss_within": float(((df.max_aortic_diameter_mm - g.transform("mean")) ** 2).sum()),
        "sum_sizes_sq": int((per_pat ** 2).sum()),
    }

    # ---- label prior / population / acquisition marginals -------------------------------------
    out["aaa_count"] = int(y.sum())
    out["cats"] = {c: _counts(df[c].fillna("(missing)").astype(str)) for c in CATS}
    out["diameter_hist"] = {"aaa": _hist(diam[y], DIAM_BINS), "no_aaa": _hist(diam[~y], DIAM_BINS)}
    out["organs"] = {c: _hist(df[c], b) for c, b in ORGAN_BINS.items()}
    out["organ_moments"] = {c: [float(df[c].sum()), float((df[c] ** 2).sum()), int(df[c].notna().sum())] for c in ORGAN_BINS}
    out["phase_hu_mismatch"] = int(_phase_mismatch(df.contrast_phase, df.aorta_hu_mean).sum())
    out["hu_hist"] = {ph: _hist(df.aorta_hu_mean[df.contrast_phase == ph], HU_BINS) for ph in df.contrast_phase.dropna().unique()}

    # ---- labeling: residuals and the regression sums for label ~ model -----------------------
    r = (diam - pred)[has]
    out["residual_hist"] = _hist(r, RESID_BINS)
    x_, y_ = pred[has], diam[has]
    out["regression_sums"] = {"n": int(has.sum()), "sx": float(x_.sum()), "sy": float(y_.sum()), "sxx": float((x_ ** 2).sum()),
                              "sxy": float((x_ * y_).sum()), "syy": float((y_ ** 2).sum())}

    # ---- shortcut: category x AAA crosstabs, inside the node ----------------------------------
    out["xtab_aaa"] = {c: _xtab(df[c], df.aaa) for c in ["scanner_vendor", "contrast_phase", "slice_thickness_class",
                                                          "kvp_cat"] + TEXT_COLS}
    leak = df[TEXT_COLS].fillna("").agg(" ".join, axis=1).str.contains(LEAK_TERMS, flags=re.I, regex=True).to_numpy()
    out["leak_term_2x2"] = [[int((leak & y).sum()), int((leak & ~y).sum())], [int((~leak & y).sum()), int((~leak & ~y).sum())]]

    # ---- model performance, overall and per subgroup ------------------------------------------
    pa = df.pred_aaa.map({True: 1.0, False: 0.0}).astype(float).to_numpy()

    def confusion(m):
        ok = m & has
        return {"tp": int(((pa == 1) & y & ok).sum()), "fn": int(((pa == 0) & y & ok).sum()),
                "tn": int(((pa == 0) & ~y & ok).sum()), "fp": int(((pa == 1) & ~y & ok).sum()),
                "no_output": int((m & ~has).sum()), "n": int(m.sum()),
                "abs_err_sum": float(np.abs(diam - pred)[ok].sum()),
                "abs_err_non_aaa_sum": float(np.abs(diam - pred)[ok & ~y].sum()), "n_non_aaa_pred": int((ok & ~y).sum()),
                "dice_sum": float(df.pred_aorta_dice[m].sum())}

    out["model"] = confusion(np.ones(len(df), bool))
    out["model"]["abs_err_hist"] = _hist(np.abs(diam - pred)[has], ERR_BINS)
    out["model"]["dice_hist"] = _hist(df.pred_aorta_dice, DICE_BINS)
    out["model_by_subgroup"] = {c: {str(v): confusion((df[c].fillna("(missing)").astype(str) == str(v)).to_numpy())
                                    for v in df[c].fillna("(missing)").astype(str).unique()} for c in SUBGROUPS}
    # the 30 mm re-score: confusion against "labeled diameter >= 30 mm"
    y30 = diam >= 30
    out["model_30mm"] = {"tp": int(((pa == 1) & y30 & has).sum()), "fn": int(((pa == 0) & y30 & has).sum())}

    # ---- embeddings: moments in a shared projection, plus two patient-grouped halves ----------
    out["emb_sum"] = emb.sum(axis=0).tolist()          # round 1 -> network mean
    const = json.loads(CONSTANTS.read_text()) if CONSTANTS.exists() else None
    mu = np.asarray(const["emb_mean"]) if const else emb.mean(axis=0)
    z = (emb - mu) @ _projection(emb.shape[1])
    out["emb_proj"] = _moments(z)
    pats = per_pat.index.to_numpy()
    half = set(np.random.default_rng(SPLIT_SEED).permutation(pats)[: len(pats) // 2])
    h = df.patient_id.isin(half).to_numpy()
    out["emb_proj_halves"] = [_moments(z[h]), _moments(z[~h])]

    # ---- round 2 only: duplicates, using the network-centred embeddings -----------------------
    if const:
        c = emb - mu
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        S = c @ c.T
        iu = np.triu_indices(len(df), 1)
        pid = df.patient_id.to_numpy()
        same = pid[iu[0]] == pid[iu[1]]
        sims = S[iu]
        people = []
        for thr in THR_GRID:                            # how many people if we merge near-identical scans at thr
            par = np.arange(len(df))

            def root(a):
                while par[a] != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a
            for i, j in zip(*np.where(np.triu((S > thr) | (pid[:, None] == pid[None, :]), 1))):
                par[root(i)] = root(j)
            people.append(len({root(i) for i in range(len(df))}))
        out["dups"] = {
            "known_repeat_min_sim": float(sims[same].min()) if same.any() else None,
            "known_repeat_pairs": int(same.sum()),
            "sim_hist_same_id": np.histogram(sims[same], bins=SIM_BINS)[0].tolist(),
            "sim_hist_diff_id": np.histogram(sims[~same], bins=SIM_BINS)[0].tolist(),
            "people_at_threshold": people,
        }
        # Bloom filter of SimHash band codes: lets the centre count scans shared between two
        # hospitals (overlapping bits) without seeing any scan, ID or embedding.
        planes = np.random.default_rng(LSH_SEED).standard_normal((emb.shape[1], LSH_BANDS * LSH_BITS))
        bits = (c @ planes > 0).reshape(len(df), LSH_BANDS, LSH_BITS)
        bloom = np.zeros(BLOOM_BITS, bool)
        for row in bits:
            for b in range(LSH_BANDS):
                hsh = hashlib.blake2b(bytes([b]) + np.packbits(row[b]).tobytes(), digest_size=8).digest()
                bloom[int.from_bytes(hsh, "little") % BLOOM_BITS] = True
        out["bloom"] = {"bits": BLOOM_BITS, "bands": LSH_BANDS, "band_bits": LSH_BITS,
                        "b64": base64.b64encode(np.packbits(bloom).tobytes()).decode()}
    return out
