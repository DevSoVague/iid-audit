#!/usr/bin/env python
"""IID audit of ONE hospital's dataset, with or without a reference.

    python single/audit_one.py --data PATH/hospital_x                       # this dataset alone
    python single/audit_one.py --data PATH/hospital_x --reference PATH/root # against reference hospitals

--data       one folder holding features.parquet and labels.parquet (required) and, if you have them,
             predictions.parquet and embeddings.parquet (same columns as the seven hospitals in the data source).
--reference  zero or more folders: either one hospital folder, or a root with hospital_* folders inside it.
             If the dataset itself sits in the reference it is left out.

What runs
  Alone (no reference): every check that needs no other hospital.
      clustering   repeated patients, near-duplicate scans, hidden repeats under new IDs
      shortcut     AAA vs scanner / contrast phase / slice thickness / kVp, and diagnosis words in exam names
      labeling     AAA labels against the standard >= 30 mm rule, labeled-vs-model diameter shift
      model        sensitivity, specificity, diameter error, Dice, scans with no output (patient-level intervals)
  With a reference: also label prior, population, acquisition (mix, phase vs brightness, "which hospital?"
      classifiers), label-vs-model slope, performance against the reference, exam names used only here,
      and the same people found in the dataset and the reference.
Checks that could not run are listed in the report with the reason. Nothing is guessed.

The method is the one in iid_audit.ipynb: scans are first grouped into PEOPLE (same patient ID or near-identical
image, across the dataset and the reference); fake hospitals of the same number of people are drawn from the pooled
data; a two-pass exclusion of extreme reference hospitals; and a flag only if the Benjamini-Hochberg q-value over this
dataset's tests is <= 0.05 (strong) or <= 0.10 (weak) AND the effect reaches a minimum that matters clinically.
"""
import argparse
import datetime
import hashlib
import json
import platform
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, false_discovery_control, fisher_exact, poisson, wasserstein_distance

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------------- settings
OUTLIER_Z = 4
FDR_STRONG, FDR_WEAK = 0.05, 0.10
EMB_DIM = 64                 # fixed random projection for the classifier test (nothing fitted on the data)
DEFAULT_THR = 0.981          # same-person cosine threshold learned on the seven hospitals (see iid_audit.ipynb)
MIN_KNOWN_REPEATS = 5        # learn the threshold from the data only if at least this many known repeat pairs exist
LEAK_TERMS = r"\baaa\b|aneurysm|surveillance|\bevar\b|endoleak|follow[- ]?up|repair|stent"
TEXT_COLS = ["study_description", "protocol_name"]
ORGANS = ["organ_volumes_liver", "organ_volumes_spleen", "organ_volumes_kidney_left", "organ_volumes_kidney_right"]
SHORTCUT_COLS = ["scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat"]
FAMILIES = ["clustering", "label prior", "population", "acquisition", "labeling", "shortcut"]

# Minimum effect per measure (same table as the notebook): (substring of the measure name, minimum, unit)
MIN_EFFECT = [
    ("share of cases from repeat patients", 0.10, "share of cases"),
    ("near-duplicate", 1, "pairs"),
    ("patients also found at another hospital", 1, "people"),
    ("AAA rate difference", 0.05, "rate"),
    ("AAA size-class mix", 0.10, "TV"),
    ("diameter distribution", 2.0, "mm"),
    ("age-band mix", 0.20, "TV"),
    ("share female", 0.10, "rate"),
    ("organ volumes", 0.30, "SD"),
    ("phase/HU mismatch", 0.05, "rate"),
    ("site-vs-rest AUC", 0.70, "AUC"),
    ("mix (TV)", 0.20, "TV"),
    ("mean residual shift", 2.0, "mm"),
    ("slope difference", 0.10, "slope"),
    ("disagreement with ≥30 mm rule", 0.03, "share of cases"),
    ("(within site, TV)", 0.30, "TV"),
    ("exam name", 0.30, "rate"),
]
IMPACT_MIN = {"sensitivity": 0.20, "specificity": 0.05, "mae_mm": 0.5, "mae_non_aaa_mm": 0.5, "dice": 0.02,
              "no_output": 0.03}
IMPACT_FAMILY = {"sensitivity": ["labeling", "label prior"], "specificity": ["labeling", "label prior"],
                 "mae_mm": ["acquisition", "population", "labeling"],
                 "mae_non_aaa_mm": ["acquisition", "population", "labeling"],
                 "dice": ["acquisition", "population"], "no_output": ["acquisition"]}
ACTION = {
    "clustering": "Count people, not scans: deduplicate across hospitals before any train/test split, split and resample by person, report n_eff.",
    "label prior": "Report results per AAA size class; prevalence-dependent numbers (PPV, NPV) do not transfer to a hospital with a different case mix.",
    "population": "Report results by age band and sex; check the intended-use population covers this one.",
    "acquisition": "Report results by protocol; validate on this protocol before use and add it to training if it is missing.",
    "labeling": "Re-label to one definition before training or scoring; never mix conventions in one test set.",
    "shortcut": "Remove the leaking field from anything the model can see, re-test with it masked, and stratify splits by it.",
}


def min_effect(measure):
    for key, thr, unit in MIN_EFFECT:
        if key in measure:
            return thr, unit
    return np.nan, ""


def flag(p):
    """Raw-p rule (kept for comparison only)."""
    return "strong" if p <= 0.01 else "weak" if p <= 0.05 else ""


def qflag(q):
    return "strong" if q <= FDR_STRONG else "weak" if q <= FDR_WEAK else ""


def tv(a, b):
    """Total variation distance between two categorical samples (0 = same mix, 1 = no overlap)."""
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    return 0.5 * pa.subtract(pb, fill_value=0).abs().sum()


def mix(s, top=3):
    vc = s.value_counts(normalize=True).head(top)
    return ", ".join(f"{k} {v:.0%}" for k, v in vc.items())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(d, index=True):
    """A small markdown table (no extra dependency)."""
    d = d.reset_index() if index else d
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in d.itertuples(index=False):
        out.append("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in row) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------- loading
def read_site(path, name):
    path = Path(path)
    for need in ["features.parquet", "labels.parquet"]:
        if not (path / need).exists():
            raise FileNotFoundError(f"{path}: {need} not found")
    d = pd.read_parquet(path / "features.parquet").merge(pd.read_parquet(path / "labels.parquet"), on="case_id")
    for col in ["patient_id", "aaa", "max_aortic_diameter_mm"]:
        if col not in d:
            raise ValueError(f"{path}: column '{col}' is required")
    if (path / "predictions.parquet").exists():
        d = d.merge(pd.read_parquet(path / "predictions.parquet"), on="case_id", how="left")
    e = None
    if (path / "embeddings.parquet").exists():
        e = pd.read_parquet(path / "embeddings.parquet").set_index("case_id").reindex(d.case_id).to_numpy(np.float32)
    d["site"] = name
    return d, e


def find_sites(p):
    p = Path(p).expanduser()
    if (p / "features.parquet").exists():
        return [p]
    return sorted(q for q in p.iterdir() if q.is_dir() and (q / "features.parquet").exists())


# --------------------------------------------------------------------------------------------- the audit
class Audit:
    def __init__(self, data, references=(), n_perm=300, n_perm_model=100, boot=1000, seed=0, name=None,
                 n_perm_max=5000, n_perm_model_max=500):
        self.data = Path(data).expanduser().resolve()
        self.name = name or self.data.name
        self.n_perm, self.n_perm_model, self.boot, self.seed = n_perm, n_perm_model, boot, seed
        self.n_perm_max, self.n_perm_model_max = max(n_perm_max, n_perm), max(n_perm_model_max, n_perm_model)
        self.rng = np.random.default_rng(seed)
        self.rows = []              # every test lands here
        self.skipped = []           # (family, check, reason)
        self.notes = []             # facts the report should say
        self._load(references)

    # ---------------------------------------------------------------- data
    def _load(self, references):
        frames, embs = [], []
        d, e = read_site(self.data, self.name)
        frames.append(d); embs.append(e)
        self.refs, ref_paths = [], []
        for r in references:
            for p in find_sites(r):
                if p.resolve() == self.data:
                    continue                                    # the dataset itself is never its own reference
                nm = p.name if p.name != self.name and p.name not in self.refs else f"ref_{p.name}"
                while nm in self.refs or nm == self.name:
                    nm = "ref_" + nm
                d, e = read_site(p, nm)
                frames.append(d); embs.append(e); self.refs.append(nm); ref_paths.append(p)
        self.ref_paths = ref_paths
        self.T = self.name
        self.SITES = [self.T] + self.refs
        df = pd.concat(frames, ignore_index=True)
        self.has_ref = len(self.refs) > 0

        # embeddings only if every site has them
        if all(e is not None for e in embs):
            E = np.vstack(embs)
            self.E = None if np.isnan(E).any() else E
        else:
            self.E = None
        if self.E is None:
            self.notes.append("No usable embeddings for every dataset: image-fingerprint checks were skipped.")

        df["gid"] = df.site + "|" + df.patient_id.astype(str)    # IDs are only unique within a site
        if "scanner_vendor" in df:
            df["scanner_vendor"] = df.scanner_vendor.fillna("(missing)")
        if "kvp" in df:
            df["kvp_cat"] = df.kvp.map(lambda v: "(missing)" if pd.isna(v) else f"{v:.0f}")
        if "pred_max_diameter_mm" in df:
            df["residual_mm"] = df.max_aortic_diameter_mm - df.pred_max_diameter_mm
        if {"contrast_phase", "aorta_hu_mean"} <= set(df.columns):
            hu, ph = df.aorta_hu_mean, df.contrast_phase
            df["phase_hu_mismatch"] = ((ph == "non-contrast") & (hu > 120)) | ((ph != "non-contrast") & (hu < 90))
        if set(TEXT_COLS) & set(df.columns):
            txt = df[[c for c in TEXT_COLS if c in df]].fillna("").agg(" ".join, axis=1)
            df["text_leak_term"] = txt.str.contains(LEAK_TERMS, flags=re.I, regex=True)
        self.df = df
        self.tm = (df.site == self.T).to_numpy()                 # target mask
        self._people()
        self.gcode, _ = pd.factorize(df.person)                  # resampling unit: the person
        self.K_SITE = df.groupby("site").person.nunique()
        self.POOL = np.ones(len(df), bool)
        self.cases = int(self.tm.sum())
        self.patients = int(df.gid[self.tm].nunique())

    def _people(self):
        """One person per set of scans: same patient ID or near-identical image, across the dataset and the reference."""
        df = self.df
        gid_arr = df.gid.to_numpy()
        if self.E is None:
            df["person"] = df.gid
            self.S = None
            return
        Z = self.E - self.E.mean(axis=0)                         # centre on the pooled mean (own mean when alone)
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        S = Z @ Z.T
        np.fill_diagonal(S, -1)
        iu = np.triu_indices(len(df), 1)
        known = S[iu][gid_arr[iu[0]] == gid_arr[iu[1]]]
        if len(known) >= MIN_KNOWN_REPEATS:
            thr = known.min() - 0.005
            basis = f"least-similar known repeat ({known.min():.3f}, from {len(known)} same-patient pairs) − 0.005"
        else:
            thr = DEFAULT_THR
            basis = (f"default {DEFAULT_THR} (only {len(known)} known same-patient pairs here; "
                     "the default was learned on the seven hospitals)")
        self.S, self.thr, self.thr_basis, self.iu = S, thr, basis, iu
        self.notes.append(f"Same-person threshold: cosine {thr:.3f} [{basis}].")
        par = np.arange(len(df))

        def root(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for i, j in zip(*np.where(np.triu((S > thr) | (gid_arr[:, None] == gid_arr[None, :]), 1))):
            par[root(i)] = root(j)
        df["person"] = [f"p{root(i)}" for i in range(len(df))]

    def usable(self, cols, target_only=False):
        """True if every column is mostly filled in the dataset, and (when a reference is given) in the reference."""
        for c in cols:
            if c not in self.df or self.df.loc[self.tm, c].notna().mean() <= 0.5:
                return False
            if self.has_ref and not target_only and self.df.loc[~self.tm, c].notna().mean() <= 0.5:
                return False
        return True

    def skip(self, family, check, reason):
        self.skipped.append(dict(family=family, check=check, reason=reason))

    # ---------------------------------------------------------------- machinery (as in the notebook)
    def rest(self, m):
        return self.POOL & ~m

    def site_mask(self, s):
        return (self.df.site == s).to_numpy()

    def fake_site_mask(self, site):
        k = int(self.K_SITE[site])
        candidates = np.unique(self.gcode[self.POOL])
        return np.isin(self.gcode, self.rng.choice(candidates, min(k, len(candidates)), replace=False))

    def permtest(self, stat, site, n):
        obs = stat(self.site_mask(site))
        null = np.array([stat(self.fake_site_mask(site)) for _ in range(n)])
        null = null[~np.isnan(null)]
        p = (1 + (null >= obs).sum()) / (1 + len(null))
        z = (obs - null.mean()) / (null.std() + 1e-12)
        return obs, null, p, z

    def refine(self, stat, site, res, n_max):
        """If no fake dataset was as extreme, draw more (up to n_max) so the p-value is resolved."""
        obs, null, p, z = res
        if np.isnan(obs) or (null >= obs).sum() > 0 or len(null) >= n_max:
            return res
        extra = np.array([stat(self.fake_site_mask(site)) for _ in range(n_max - len(null))])
        null = np.concatenate([null, extra[~np.isnan(extra)]])
        return obs, null, (1 + (null >= obs).sum()) / (1 + len(null)), (obs - null.mean()) / (null.std() + 1e-12)

    def run(self, family, measure, stat, describe, n=None):
        """Two-pass fake-hospital test of `stat` for the dataset (pass 1 also tests the reference hospitals)."""
        n = n or self.n_perm
        n_max = self.n_perm_model_max if n == self.n_perm_model else self.n_perm_max
        df = self.df
        self.POOL = np.ones(len(df), bool)
        outliers = []
        first = {}
        if len(self.refs) >= 3:
            first = {s: self.permtest(stat, s, n) for s in self.SITES}
            outliers = [s for s, (obs, null, p, z) in first.items() if p <= 0.01 and z >= OUTLIER_Z]
        else:
            first[self.T] = self.permtest(stat, self.T, n)
        drop = [o for o in outliers if o != self.T]
        keep = [t for t in self.refs if t not in drop]
        if drop and len(keep) >= 3:
            self.POOL = df.site.isin(keep + [self.T]).to_numpy()
            obs, null, p, z = self.refine(stat, self.T, self.permtest(stat, self.T, n), n_max)
            excluded = ", ".join(drop)
        else:
            self.POOL = np.ones(len(df), bool)
            obs, null, p, z = self.refine(stat, self.T, first[self.T], n_max)
            excluded = ""
        m = self.tm
        row = dict(site=self.T, family=family, measure=measure, site_value=describe(m),
                   rest_value=describe(self.rest(m)), effect=obs, null_mean=null.mean(),
                   null_hi=np.quantile(null, .95), p=p, z=z, excluded_from_reference=excluded)
        self.POOL = np.ones(len(df), bool)
        self.rows.append(row)
        return row

    def add(self, family, measure, site_value, effect, p, rest_value="", null_mean=np.nan, null_hi=np.nan, z=np.nan):
        self.rows.append(dict(site=self.T, family=family, measure=measure, site_value=site_value,
                              rest_value=rest_value, effect=effect, null_mean=null_mean, null_hi=null_hi, p=p, z=z,
                              excluded_from_reference=""))

    def rule(self, family, measure, site_value, effect, rest_value="should be 0"):
        """A check with no chance level: the finding is the number itself (p = 0 when it reaches the minimum)."""
        thr, _ = min_effect(measure)
        self.add(family, measure, site_value, float(effect), 0.0 if effect >= thr else 1.0, rest_value, 0.0, 0.0)

    # ---------------------------------------------------------------- 1. clustering
    def clustering(self):
        df, T = self.df, self.T
        m = self.tm
        # repeated patient IDs
        stat = lambda mm: df.gid[mm].duplicated(keep=False).mean()
        if self.has_ref:
            self.run("clustering", "share of cases from repeat patients", stat,
                     lambda mm: f"{df[mm].gid.duplicated(keep=False).mean():.0%}")
        else:
            share = stat(m)
            self.rule("clustering", "share of cases from repeat patients (no reference: rule-based)",
                      f"{share:.0%}", share, "other hospitals: 0%")
        if self.E is None:
            self.skip("clustering", "near-duplicate scans, hidden repeats, same person at two datasets",
                      "no image embeddings")
            self.people = pd.Series({"scans": self.cases, "patient IDs": self.patients,
                                     "estimated real people": self.patients})
            self.partners, self.shared_people, self.matches = [], [], pd.DataFrame()
            return
        S, thr, iu = self.S, self.thr, self.iu                   # from _people()
        site_arr, gid_arr = df.site.to_numpy(), df.gid.to_numpy()
        same_site = site_arr[:, None] == site_arr[None, :]

        pairs = pd.DataFrame({"i": iu[0], "j": iu[1], "sim": S[iu]})
        within = pairs[(pairs.sim > thr) & same_site[pairs.i, pairs.j]].copy()
        within["site"] = site_arr[within.i]
        within["same_patient"] = gid_arr[within.i] == gid_arr[within.j]
        dup = (within.groupby("site").agg(near_dup_pairs=("sim", "size"), same_patient=("same_patient", "sum"))
               .reindex(self.SITES, fill_value=0))
        dup["different_patient_id"] = dup.near_dup_pairs - dup.same_patient
        for col, measure in [("near_dup_pairs", "near-duplicate scan pairs"),
                             ("different_patient_id", "near-duplicates with different patient_id (hidden repeats)")]:
            others = dup.loc[self.refs, col] if self.refs else pd.Series([0.0])
            lam = max(float(others.median()), 0.5)
            obs = int(dup.loc[T, col])
            self.add("clustering", measure, f"{obs} pairs",
                     float(obs), float(poisson.sf(obs - 1, lam)),
                     f"median {others.median():g} pairs" if self.refs else "expected ≈ 0 pairs",
                     lam, poisson.ppf(.95, lam), (obs - lam) / np.sqrt(lam))

        # how many real people? merge scans that share an ID or are near-identical
        idx = np.flatnonzero(m)
        par = list(range(len(idx)))

        def root(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        sub, g = S[np.ix_(idx, idx)], gid_arr[idx]
        ii, jj = np.where(np.triu((sub > thr) | (g[:, None] == g[None, :]), 1))
        for i, j in zip(ii, jj):
            par[root(i)] = root(j)
        n_people = len({root(i) for i in range(len(idx))})
        self.people = pd.Series({"scans": len(idx), "patient IDs": len(set(g)), "estimated real people": n_people})

        # the same people in the reference
        self.partners, self.shared_people, self.matches = [], [], pd.DataFrame()
        if not self.has_ref:
            self.skip("clustering", "same person found at another dataset", "no reference to compare with")
            return
        xp = pairs[(pairs.sim > thr) & ~same_site[pairs.i, pairs.j]]
        xp = xp[self.tm[xp.i] ^ self.tm[xp.j]].sort_values("sim", ascending=False).reset_index(drop=True)
        cols = ["site", "case_id", "gid", "sex", "age_band", "contrast_phase", "max_aortic_diameter_mm"]
        cols = [c for c in cols if c in df]

        def side(idx_, tag):
            return df.iloc[idx_][cols].reset_index(drop=True).add_suffix(f"_{tag}")
        matches = pd.concat([xp[["sim"]], side(xp.i.to_numpy(), "1"), side(xp.j.to_numpy(), "2")], axis=1)
        if not matches.empty:
            ag = sum((matches[f"{c}_1"] == matches[f"{c}_2"]).astype(int)
                     for c in ["sex", "age_band", "contrast_phase"] if f"{c}_1" in matches)
            ag = ag + ((matches.max_aortic_diameter_mm_1 - matches.max_aortic_diameter_mm_2).abs() <= 3)
            matches["agree"] = ag
            matches["confirmed"] = matches.agree >= 3
        self.matches = matches
        parent = {}

        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        if len(matches):
            for _, r in matches[matches.confirmed].iterrows():
                parent[find(r.gid_1)] = find(r.gid_2)
        people = {}
        for g in list(parent):
            people.setdefault(find(g), set()).add(g)
        self.shared_people = [sorted(v) for v in people.values() if len({x.split("|")[0] for x in v}) > 1]
        mine = [grp for grp in self.shared_people if any(x.startswith(T + "|") for x in grp)]
        self.partners = sorted({x.split("|")[0] for grp in mine for x in grp} - {T})
        self.rule("clustering", "patients also found at another hospital (rule-based)",
                  f"{len(mine)} people" + (f", shared with {', '.join(self.partners)}" if self.partners else ""),
                  len(mine))

    # ---------------------------------------------------------------- 2-4. comparisons with the reference
    def comparisons(self):
        df, rest = self.df, self.rest
        if not self.has_ref:
            for fam, what in [("label prior", "AAA rate, size-class mix, diameter distribution"),
                              ("population", "age mix, share female, organ volumes"),
                              ("acquisition", "scanner, phase, slice-thickness and kVp mix; phase vs brightness; "
                                              "'which hospital?' classifiers"),
                              ("labeling", "label-vs-model slope")]:
                self.skip(fam, what, "needs a reference to compare with: pass --reference")
            return
        W = wasserstein_distance

        def need(fam, check, cols):
            ok = self.usable(cols)
            if not ok:
                self.skip(fam, check, "column(s) missing or mostly empty in the dataset or the reference: "
                          + ", ".join(c for c in cols if not self.usable([c])))
            return ok

        if need("label prior", "AAA rate difference", ["aaa"]):
            self.run("label prior", "AAA rate difference", lambda m: abs(df.aaa[m].mean() - df.aaa[rest(m)].mean()),
                     lambda m: f"{df.aaa[m].mean():.0%} ({df.aaa[m].sum()})")
        if need("label prior", "AAA size-class mix", ["aaa_size_class"]):
            self.run("label prior", "AAA size-class mix (TV)",
                     lambda m: tv(df.aaa_size_class[m], df.aaa_size_class[rest(m)]), lambda m: mix(df.aaa_size_class[m]))
        self.run("label prior", "diameter distribution (W1, mm)",
                 lambda m: W(df.max_aortic_diameter_mm[m], df.max_aortic_diameter_mm[rest(m)]),
                 lambda m: f"median {df.max_aortic_diameter_mm[m].median():.1f} mm")

        if need("population", "age-band mix", ["age_band"]):
            self.run("population", "age-band mix (TV)", lambda m: tv(df.age_band[m], df.age_band[rest(m)]),
                     lambda m: f"{df.age_band[m].nunique()} bands; " + mix(df.age_band[m], 2))
        if need("population", "share female", ["sex"]):
            self.run("population", "share female",
                     lambda m: abs((df.sex[m] == "F").mean() - (df.sex[rest(m)] == "F").mean()),
                     lambda m: f"{(df.sex[m] == 'F').mean():.0%} F")
        if need("population", "organ volumes", ORGANS):
            sd = df[ORGANS].std()
            self.run("population", "organ volumes (mean W1 in SDs)",
                     lambda m: np.mean([W(df[c][m], df[c][rest(m)]) / sd[c] for c in ORGANS]),
                     lambda m: f"liver {df.organ_volumes_liver[m].median():.0f} mL")

        for col, title in [("scanner_vendor", "scanner vendor"), ("contrast_phase", "contrast phase"),
                           ("slice_thickness_class", "slice-thickness class"), ("kvp_cat", "tube voltage (kVp)")]:
            if need("acquisition", f"{title} mix", [col]):
                self.run("acquisition", f"{title} mix (TV)", lambda m, c=col: tv(df[c][m], df[c][rest(m)]),
                         lambda m, c=col: mix(df[c][m]))
        if need("acquisition", "phase vs aorta brightness", ["phase_hu_mismatch"]):
            self.run("acquisition", "phase/HU mismatch rate",
                     lambda m: df.phase_hu_mismatch[m].mean() - df.phase_hu_mismatch[rest(m)].mean(),
                     lambda m: f"{df.phase_hu_mismatch[m].mean():.0%} ({df.phase_hu_mismatch[m].sum()})")
        self._classifiers()

        if need("labeling", "mean residual shift", ["residual_mm"]):
            self.run("labeling", "mean residual shift (mm)",
                     lambda m: abs(df.residual_mm[m].mean() - df.residual_mm[rest(m)].mean()),
                     lambda m: f"{df.residual_mm[m].mean():+.1f} mm")

            def slope(m):
                ok = m & df.pred_max_diameter_mm.notna().to_numpy()
                return np.polyfit(df.pred_max_diameter_mm[ok], df.max_aortic_diameter_mm[ok], 1)[0]
            self.run("labeling", "label-vs-model slope difference", lambda m: abs(slope(m) - slope(rest(m))),
                     lambda m: f"slope {slope(m):.2f}")
        self.run("labeling", "AAA call disagreement with ≥30 mm rule",
                 lambda m: abs((df.aaa[m] != (df.max_aortic_diameter_mm[m] >= 30)).mean()
                               - (df.aaa[rest(m)] != (df.max_aortic_diameter_mm[rest(m)] >= 30)).mean()),
                 lambda m: f"{(df.aaa[m] != (df.max_aortic_diameter_mm[m] >= 30)).sum()} cases")

    def _classifiers(self):
        """Can a classifier tell this dataset from the reference by its scan settings, or its image fingerprints?"""
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        df, gcode = self.df, self.gcode

        def cv_auc(X, y):
            X, y, groups = X[self.POOL], y[self.POOL], gcode[self.POOL]
            if y.sum() < 5 or (~y).sum() < 5 or len(set(groups[y])) < 5 or len(set(groups[~y])) < 5:
                return np.nan
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
            p = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
            return roc_auc_score(y, p)

        if self.E is not None:
            # fixed random projection: nothing is fitted on the data outside the cross-validation folds
            X_emb = self.E @ (np.random.default_rng(self.seed).normal(size=(self.E.shape[1], EMB_DIM)) / np.sqrt(EMB_DIM))
            self.run("acquisition", "site-vs-rest AUC, image embeddings", lambda m: cv_auc(X_emb, m), lambda m: "",
                     n=self.n_perm_model)
        else:
            self.skip("acquisition", "'which hospital?' classifier on image fingerprints", "no image embeddings")
        cats = [c for c in ["scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat"] if self.usable([c])]
        nums = [c for c in ["slice_thickness_mm", "aorta_hu_mean", "aorta_hu_sd"] if self.usable([c])]
        if cats or nums:
            X_meta = pd.concat([pd.get_dummies(df[cats], prefix_sep="=") if cats else None, df[nums]],
                               axis=1).astype(float).fillna(0).to_numpy()
            self.run("acquisition", "site-vs-rest AUC, scan metadata", lambda m: cv_auc(X_meta, m), lambda m: "",
                     n=self.n_perm_model)

    # ---------------------------------------------------------------- labeling without a reference
    def labeling_alone(self):
        if self.has_ref:
            return
        df, m = self.df, self.tm
        dis = (df.aaa[m] != (df.max_aortic_diameter_mm[m] >= 30))
        self.rule("labeling", "AAA call disagreement with ≥30 mm rule (no reference: rule-based)",
                  f"{int(dis.sum())} cases", dis.mean(), "other hospitals: 0 cases")
        if self.usable(["residual_mm"], target_only=True):
            d = df[m & df.residual_mm.notna().to_numpy()]
            groups = [g.residual_mm.to_numpy() for _, g in d.groupby("gid")]
            means = []
            for _ in range(self.boot):
                pick = self.rng.integers(0, len(groups), len(groups))
                means.append(np.concatenate([groups[k] for k in pick]).mean())
            means = np.array(means)
            obs = d.residual_mm.mean()
            p = max(2 * min((means <= 0).mean(), (means >= 0).mean()), 1 / (self.boot + 1))
            self.add("labeling", "mean residual shift (mm)", f"{obs:+.1f} mm", abs(obs), p, "expected ≈ 0 mm")
        else:
            self.skip("labeling", "mean residual shift", "no model predictions")

    # ---------------------------------------------------------------- 6. shortcut
    def shortcut(self):
        df, T = self.df, self.T
        d = df[self.tm].reset_index(drop=True)
        y = d.aaa.to_numpy().astype(bool)
        if y.sum() < 2 or (~y).sum() < 2:
            self.skip("shortcut", "AAA vs scan settings", f"too few cases of one class ({int(y.sum())} AAA)")
        else:
            for col in SHORTCUT_COLS:
                if col not in d:
                    self.skip("shortcut", f"AAA vs {col}", f"column {col} missing")
                    continue
                x = d[col]
                stat = lambda yy: tv(x[yy], x[~yy])
                obs = stat(y)
                null = np.array([stat(self.rng.permutation(y)) for _ in range(self.n_perm)])
                if (null >= obs).sum() == 0:
                    null = np.concatenate([null, [stat(self.rng.permutation(y)) for _ in range(self.n_perm_max - self.n_perm)]])
                p = (1 + (null >= obs).sum()) / (1 + len(null))
                self.add("shortcut", f"AAA vs {col} (within site, TV)",
                         f"AAA: {mix(x[y], 2)} | no AAA: {mix(x[~y], 2)}", obs, p)
        if not (set(TEXT_COLS) & set(d.columns)):
            self.skip("shortcut", "diagnosis words in the exam name", "no study_description / protocol_name")
            return
        has = d.text_leak_term.to_numpy()
        table = [[int((has & y).sum()), int((has & ~y).sum())], [int((~has & y).sum()), int((~has & ~y).sum())]]
        p = fisher_exact(table, alternative="greater")[1] if has.any() else 1.0
        terms = sorted(t for c in TEXT_COLS if c in d for t in set(d[c].dropna()) if re.search(LEAK_TERMS, t, re.I))
        self.add("shortcut", "AAA vs diagnosis words in exam name (Fisher)",
                 f"{has.sum()} cases with a diagnosis word, {int((has & y).sum())} AAA"
                 f" ({(y[has].mean() if has.any() else 0):.0%}); AAA without: {y[~has].mean():.0%}"
                 + (f"; e.g. '{terms[0]}'" if terms else ""),
                 (y[has].mean() - y[~has].mean()) if has.any() else 0.0, p)
        if not self.has_ref:
            self.skip("shortcut", "exam names used only at this dataset", "needs a reference to know which names are local")
            return
        others = df[~self.tm]
        uniq = np.zeros(len(d), bool)
        for c in TEXT_COLS:
            if c in d:
                uniq |= d[c].isin(set(d[c].dropna()) - set(others[c].dropna())).to_numpy()
        table = [[int((uniq & y).sum()), int((uniq & ~y).sum())], [int((~uniq & y).sum()), int((~uniq & ~y).sum())]]
        p_u = fisher_exact(table, alternative="greater")[1] if uniq.any() else 1.0
        top = d[uniq].groupby("study_description").aaa.agg(["size", "sum"]).sort_values("sum", ascending=False).head(1)
        eg = f"; top: '{top.index[0]}' ({int(top['sum'].iloc[0])}/{int(top['size'].iloc[0])} AAA)" if len(top) else ""
        self.add("shortcut", "AAA vs exam names used only here (Fisher)",
                 f"{uniq.sum()} cases with a hospital-only name, {int((uniq & y).sum())} AAA"
                 f" ({(y[uniq].mean() if uniq.any() else 0):.0%}); AAA otherwise: {y[~uniq].mean():.0%}{eg}",
                 (y[uniq].mean() - y[~uniq].mean()) if uniq.any() else 0.0, p_u)

    # ---------------------------------------------------------------- 8. the model
    def model(self):
        df = self.df
        self.perf_tab, self.impact, self.rescore = None, pd.DataFrame(), None
        if not self.usable(["pred_max_diameter_mm", "pred_aaa"], target_only=True):
            self.skip("model", "sensitivity, specificity, diameter error, Dice", "no model predictions")
            return
        self.y_true = df.aaa.to_numpy().astype(bool)
        self.has_pred = df.pred_max_diameter_mm.notna().to_numpy()
        self.y_pred = df.pred_aaa.map({True: 1.0, False: 0.0}).astype(float).to_numpy()
        self.abs_err = (df.max_aortic_diameter_mm - df.pred_max_diameter_mm).abs().to_numpy()
        self.bias = (df.max_aortic_diameter_mm - df.pred_max_diameter_mm).to_numpy()
        self.dice = df.pred_aorta_dice.to_numpy() if "pred_aorta_dice" in df else np.full(len(df), np.nan)
        m = self.tm
        row = {"AAA cases": int(self.y_true[m].sum())}
        row.update(self.perf(m))
        rows_of = df.index[m]
        groups = [rows_of[g] for g in df.loc[rows_of].groupby("person").indices.values()]
        for k in ["sensitivity", "specificity"]:
            lo, hi = self.prop_ci(np.flatnonzero(m), k)
            row[f"{k} 95%"] = f"{lo:.2f}–{hi:.2f}" if lo == lo else ""
        for k in ["mae_mm", "dice"]:
            vals = []
            for _ in range(self.boot):
                pick = self.rng.integers(0, len(groups), len(groups))
                vals.append(self.perf(np.concatenate([groups[i] for i in pick]))[k])
            lo, hi = np.nanquantile(vals, [.025, .975])
            row[f"{k} 95%"] = f"{lo:.2f}–{hi:.2f}"
        self.perf_tab = pd.Series(row, name=self.T)

        aaa30 = (df.max_aortic_diameter_mm >= 30).to_numpy()
        small = m & self.y_true & ~aaa30 & self.has_pred
        self.rescore = {"sensitivity, hospital's label": self.perf(m)["sensitivity"],
                        "sensitivity, ≥ 30 mm rule": self.perf(m, truth=aaa30)["sensitivity"],
                        "AAA by label that the 30 mm rule calls normal": int((self.y_true[m] & ~aaa30[m]).sum()),
                        "AAA by the 30 mm rule": int(aaa30[m].sum())}
        if not self.has_ref:
            self.skip("model", "performance against the reference", "needs a reference to compare with")
            return
        if not self.usable(["pred_max_diameter_mm", "pred_aaa"]):
            self.skip("model", "performance against the reference", "the reference has no model predictions")
            return
        rows = []
        self.POOL = np.ones(len(df), bool)
        for k, thr in IMPACT_MIN.items():
            if k == "dice" and np.isnan(self.dice).all():
                continue
            stat = lambda mm, k=k: abs(self.perf(mm)[k] - self.perf(self.rest(mm))[k])
            obs, null, p, z = self.refine(stat, self.T, self.permtest(stat, self.T, self.n_perm), self.n_perm_max)
            here, there = self.perf(m)[k], self.perf(~m)[k]
            rows.append(dict(metric=k, here=here, elsewhere=there, difference=here - there, p=p, thr=thr))
        imp = pd.DataFrame(rows)
        imp["q"] = false_discovery_control(imp.p.fillna(1).to_numpy(), method="bh")
        imp["matters"] = (imp.q <= FDR_STRONG) & (imp.difference.abs() >= imp.thr)
        self.impact = imp.drop(columns="thr")

    def prop_ci(self, idx, metric, truth=None, level=0.95):
        """Exact (Clopper-Pearson) interval for a rate, with the person as the unit."""
        t = self.y_true if truth is None else truth
        idx = np.asarray(idx)
        if metric == "no_output":
            sel, hit = idx, ~self.has_pred[idx]
        else:
            ok = idx[self.has_pred[idx]]
            sel = ok[t[ok]] if metric == "sensitivity" else ok[~t[ok]]
            hit = (self.y_pred[sel] == 1) if metric == "sensitivity" else (self.y_pred[sel] == 0)
        if len(sel) == 0:
            return np.nan, np.nan
        per = pd.Series(hit.astype(float)).groupby(self.df.person.to_numpy()[sel]).mean()
        n, x, a = len(per), per.sum(), 1 - level
        return (0.0 if x <= 0 else beta.ppf(a / 2, x, n - x + 1)), (1.0 if x >= n else beta.ppf(1 - a / 2, x + 1, n - x))

    def perf(self, idx, truth=None):
        t = self.y_true if truth is None else truth
        idx = np.flatnonzero(idx) if idx.dtype == bool else idx
        ok = idx[self.has_pred[idx]]
        pos, neg = ok[t[ok]], ok[~t[ok]]
        return dict(sensitivity=self.y_pred[pos].mean() if len(pos) else np.nan,
                    specificity=(1 - self.y_pred[neg]).mean() if len(neg) else np.nan,
                    mae_mm=self.abs_err[ok].mean(), mae_non_aaa_mm=self.abs_err[neg].mean() if len(neg) else np.nan,
                    bias_mm=self.bias[ok].mean(), dice=np.nanmean(self.dice[idx]) if len(idx) else np.nan,
                    no_output=1 - self.has_pred[idx].mean())

    # ---------------------------------------------------------------- 7 + 11. flags and severity
    def finish(self):
        R = pd.DataFrame(self.rows)
        R[["min_effect", "unit"]] = R.measure.apply(lambda m: pd.Series(min_effect(m)))
        assert not R.min_effect.isna().any(), R[R.min_effect.isna()].measure.tolist()
        R["big_enough"] = R.effect >= R.min_effect
        rule_based = R.measure.str.contains("rule-based")
        tested = R.p.notna() & ~rule_based
        R["q"] = np.nan
        if tested.sum():
            R.loc[tested, "q"] = false_discovery_control(R.loc[tested, "p"].to_numpy(), method="bh")
        R.loc[rule_based, "q"] = R.loc[rule_based, "p"]
        R["p_only_flag"] = np.where(R.big_enough, R.p.map(lambda p: flag(p) if p == p else ""), "")
        R["flag"] = np.where(R.big_enough, R.q.map(lambda q: qflag(q) if q == q else ""), "")
        R["_rank"] = R.flag.map({"strong": 0, "weak": 1, "": 2})
        self.R = R
        self.best = (R.dropna(subset=["p"]).sort_values(["_rank", "p", "z"], ascending=[True, True, False])
                     .groupby("family").head(1).set_index("family"))
        rows = []
        for fam, r in self.best[self.best.flag != ""].iterrows():
            r = r.copy()
            r["family"] = fam
            sev, why = self.severity(fam, r)
            rows.append({"severity": sev, "problem type": fam, "flag": r.flag, "evidence": self.sentence(r),
                         "why this severity": why, "what to do": ACTION[fam]})
        order = {"high": 0, "medium": 1, "low": 2}
        self.sev = (pd.DataFrame(rows, columns=["severity", "problem type", "flag", "evidence", "why this severity",
                                                "what to do"])
                    .assign(_o=lambda t: t.severity.map(order)).sort_values("_o").drop(columns="_o")
                    .reset_index(drop=True))

    def severity(self, fam, r):
        people = getattr(self, "people", None)
        per_scan = people["estimated real people"] / people["scans"] if people is not None else 1.0
        if fam == "labeling":
            return "high", "changes the ground truth the model is scored against"
        if fam == "clustering" and (self.partners or per_scan <= 0.8):
            why = []
            if self.partners:
                why.append(f"same patients also at {', '.join(self.partners)}: train/test leakage across datasets")
            if per_scan <= 0.8:
                why.append(f"{int(people['scans'])} scans are only {int(people['estimated real people'])} people: "
                           "intervals too narrow if scans are counted")
            return "high", "; ".join(why)
        if fam == "shortcut" and ("exam name" in r.measure or "diagnosis" in r.measure):
            return "high", "the answer is written in the exam name: a model can read it instead of the image"
        hits = self.impact[self.impact.matters] if len(self.impact) else self.impact
        if len(hits):
            hits = hits[hits.metric.map(lambda k: fam in IMPACT_FAMILY[k])]
            lab = self.best.loc["labeling"] if "labeling" in self.best.index else None
            if lab is not None and lab.flag != "":
                hits = hits[~hits.metric.isin(["sensitivity", "specificity"])]
        if len(hits):
            return "high", "model performance differs here: " + ", ".join(
                f"{h.metric} {h.here:.2f} vs {h.elsewhere:.2f}" for h in hits.itertuples())
        if r.flag == "strong" and r.effect >= 2 * r.min_effect:
            return "medium", (f"strong and large (effect {r.effect:.3g}, ≥ 2× the {r.min_effect:g} that matters);"
                              " no measured change in the model")
        return "low", ("weak flag" if r.flag == "weak"
                       else f"effect {r.effect:.3g} only just past the {r.min_effect:g} that matters")

    @staticmethod
    def sentence(r):
        if "rule-based" in r.measure:
            base = re.sub(r" \((no reference: )?rule-based\)", "", r.measure)
            return f"{base}: {r.site_value} (rule-based: {r.rest_value})"
        if r.family == "shortcut":
            return f"{r.measure.split(' (')[0]}: {r.site_value} (p={r.p:.3f})"
        rv = f" vs {r.rest_value}" + (" elsewhere" if "expected" not in str(r.rest_value) else "") if r.rest_value else ""
        chance = f", chance ≤ {r.null_hi:.3g}" if r.null_hi == r.null_hi else ""
        return f"{r.measure}: {r.site_value}{rv} (effect {r.effect:.3g}{chance}; p={r.p:.3f})"

    # ---------------------------------------------------------------- report
    def report(self):
        R, T = self.R, self.T
        flagged = R[R.flag != ""]
        worst = self.sev.severity.iloc[0] if len(self.sev) else "none"
        mode = (f"against a reference of {len(self.refs)} dataset(s) ({', '.join(self.refs)})" if self.has_ref
                else "alone, with no reference")
        L = [f"# IID audit: {T}", "",
             f"{self.cases} cases, {self.patients} patients; audited {mode}.", "",
             f"**Worst finding: {worst}.** {len(flagged)} flagged test(s) across "
             f"{flagged.family.nunique()} of 6 problem types." if len(flagged) else
             f"**No test beat both chance and the minimum that matters.** Checks run: {len(R)}.", ""]
        if not self.has_ref:
            L += ["> **Run alone.** Only the checks that need no other hospital were run. The comparisons with other "
                  "hospitals (label prior, population, scan-type mix, classifiers) were skipped, so a clean result here "
                  "does **not** mean this dataset matches the data a model was trained on. Add `--reference` to run them.", ""]
        L += ["## Findings, most urgent first", ""]
        L += [md_table(self.sev[["severity", "problem type", "flag", "evidence", "what to do"]], index=False)
              if len(self.sev) else "_None._", ""]
        board = self.best.flag.reindex(FAMILIES).fillna("")
        ran = set(R.family)
        board = pd.Series({f: (board[f] or "–") if f in ran else "not run" for f in FAMILIES})
        L += ["## By problem type", "", md_table(board.to_frame("result").T, index=False), ""]
        L += ["## People, not scans", "", md_table(self.people.to_frame().T, index=False), ""]
        if self.perf_tab is not None:
            pt = self.perf_tab.drop(labels=["bias_mm", "mae_non_aaa_mm"], errors="ignore")
            L += ["## The model at this dataset", "",
                  md_table(pt.map(lambda v: round(v, 3) if isinstance(v, float) else v).to_frame().T, index=False), "",
                  f"Re-scored with the standard ≥ 30 mm definition: sensitivity "
                  f"{self.rescore['sensitivity, hospital\'s label']:.2f} with this dataset's own AAA labels, "
                  f"{self.rescore['sensitivity, ≥ 30 mm rule']:.2f} with the 30 mm rule "
                  f"({self.rescore['AAA by label that the 30 mm rule calls normal']} labeled AAA are under 30 mm).", ""]
            if len(self.impact):
                L += ["Against the reference:", "",
                      md_table(self.impact.round(3), index=False), ""]
        L += ["## Every test", "",
              md_table(R.sort_values(["_rank", "family", "p"])[
                  ["family", "measure", "site_value", "rest_value", "effect", "min_effect", "p", "q", "flag"]
              ].round({"effect": 3, "p": 4, "q": 4}), index=False), ""]
        if self.skipped:
            L += ["## Not evaluated", "", md_table(pd.DataFrame(self.skipped), index=False), ""]
        L += ["## How to read this", "",
              "A test flags only if it beats chance after correcting for the number of tests (Benjamini–Hochberg q ≤ 0.05 "
              "strong, ≤ 0.10 weak, over this dataset's tests; chance comes from fake datasets of the same number of "
              "**people** drawn from the pooled data, where a person is every scan sharing a patient ID or a near-identical "
              "image) **and** the effect reaches a minimum set in clinical units. Rule-based checks have no chance level "
              "and keep their 0 or 1. Rates (sensitivity, specificity) have exact Clopper–Pearson intervals with the "
              "person as the unit. With a reference of only a few "
              "hospitals the comparison is only as representative as that reference, and a single dataset of 80–100 "
              "scans has wide intervals.", ""]
        L += [*[f"- {n}" for n in self.notes], ""] if self.notes else []
        return "\n".join(L)

    def run_all(self):
        self.clustering()
        self.comparisons()
        self.labeling_alone()
        self.shortcut()
        self.model()
        self.finish()
        return self


def run_audit(data, references=(), **kw):
    return Audit(data, references, **kw).run_all()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with features.parquet + labels.parquet (+ predictions, embeddings)")
    ap.add_argument("--reference", nargs="*", default=[], help="reference hospital folder(s), or a root with hospital_* folders")
    ap.add_argument("--out", help="output folder (default single/out/<name>)")
    ap.add_argument("--name", help="name for the dataset in the report (default: folder name)")
    ap.add_argument("--n-perm", type=int, default=300, help="fake datasets per test (default 300; 100 is a quick run)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    n_model = min(100, a.n_perm)
    A = run_audit(a.data, a.reference, n_perm=a.n_perm, n_perm_model=n_model, seed=a.seed, name=a.name)
    out = Path(a.out) if a.out else Path(__file__).resolve().parent / "out" / A.name
    out.mkdir(parents=True, exist_ok=True)
    A.R.drop(columns="_rank").to_csv(out / "results.csv", index=False)
    A.sev.to_csv(out / "severity.csv", index=False)
    (out / "report.md").write_text(A.report())
    files = sorted(A.data.glob("*.parquet"))
    (out / "run_info.json").write_text(json.dumps({
        "run_at": datetime.datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0],
        "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
        "settings": {"n_perm": a.n_perm, "n_perm_model": n_model, "seed": a.seed},
        "dataset": str(A.data), "reference": [str(p) for p in A.ref_paths],
        "dataset_files": {p.name: sha256(p) for p in files}, "not_evaluated": A.skipped}, indent=1))
    print(f"{A.T}: {A.cases} cases, {A.patients} patients; {'reference: ' + ', '.join(A.refs) if A.refs else 'no reference'}")
    print(A.sev[["severity", "problem type", "flag"]].to_string(index=False) if len(A.sev) else "no flags")
    if A.skipped:
        print(f"{len(A.skipped)} check(s) not evaluated (see report.md)")
    print("wrote", out)


if __name__ == "__main__":
    main()
