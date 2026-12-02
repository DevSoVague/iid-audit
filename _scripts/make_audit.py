"""Generate iid_audit.ipynb. Usage: python make_audit.py <out.ipynb>"""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# IID audit: where does each hospital break the assumptions?

Every hospital is compared with **all the other hospitals pooled** ("rest"), one problem type at a time:

| § | Problem type | Question |
| --- | --- | --- |
| 1 | Clustering / duplication | Are scans independent, or do patients repeat and scans near-duplicate? |
| 2 | Label prior | Is AAA more or less common, or are aortas larger or smaller? |
| 3 | Population | Different ages, sex mix or body size? |
| 4 | Acquisition / scanner | Different scanners, contrast phases, slice thickness? Can you tell the site from the image? |
| 5 | Labeling convention | Does this hospital measure or call AAA differently? |
| 6 | Shortcut | Inside the hospital, does the AAA label line up with how the scan was taken? |
| 7 | Summary | One table: hospital × problem type, with plain-language evidence |
| 8 | Does it matter? | The baseline model at each hospital, with person-level intervals |
| 9 | Controls | False-alarm rate (negative control) and detection limits (planted flaws) |
| 10 | Answer key | Hits, misses, false alarms |
| 11 | Severity | Which problem to fix first, and what to do about it |
| 12 | Three customers | Regulated developer · hospital AI committee · data network (federated) |
| 13 | One-page summary | Plain-language findings, per-customer actions, how far to trust it (also saved as `SUMMARY.md`) |

**Reproduce:** see `README.md`. One command (`bash run_all.sh`) regenerates this notebook, runs the federated audit and executes everything; tables land in `audits/`.

**How to read a test.** Each measure is a distance (bigger = more different). It is only a finding if it is bigger than chance. The **null** comes from fake hospitals: random sets of the same number of **people** drawn from the pooled data. A person is every scan that shares a patient ID *or* is a near-identical image, across all hospitals (section 0), so repeat scans, hidden repeats and people seen at two hospitals always move together. `p` is the share of fake hospitals at least as different as the real one (more fake hospitals are drawn when none is as extreme, so small p-values are resolved); `z` is how many null standard deviations above the null mean it sits.

**Flags** (section 7) are set **after** correcting for the number of tests: a test is flagged when its Benjamini–Hochberg q-value is ≤ 0.05 (**strong**) or ≤ 0.10 (**weak**) **and** its effect reaches a minimum that matters clinically. Sections 1–6 colour bars by the raw p-value only, as a first look.
""")

code(r'''
import os
from pathlib import Path

# ▶ Settings
# Data: set IID_DATA_ROOT, or leave it unset and the folder data/hospitals is found next to this notebook.
# See README.md for the download command.
def _find_data():
    if os.environ.get("IID_DATA_ROOT"):
        return Path(os.environ["IID_DATA_ROOT"]).expanduser()
    for base in [Path.cwd(), *Path.cwd().parents]:
        for cand in [base / "data" / "hospitals"]:
            if (cand / "hospital_a" / "features.parquet").exists():
                return cand
    raise FileNotFoundError("hospital data not found: set IID_DATA_ROOT or download it to data/hospitals (see README.md)")

DATA_ROOT = _find_data()
OUT_DIR = Path("audits")       # tables written at the end of the run (results, severity, scorecard, run info)
N_PERM = 300          # fake hospitals per cheap test (min p = 1/(N_PERM+1))
N_PERM_MAX = 5000     # ...extended up to this when no fake hospital is as extreme (resolves p for the FDR correction)
N_PERM_MODEL = 100    # fake hospitals for the classifier tests (slower)
N_PERM_MODEL_MAX = 500  # ...extended up to this for the classifier tests
SEED = 0
FDR_STRONG, FDR_WEAK = 0.05, 0.10   # Benjamini-Hochberg q cut-offs for strong / weak flags (section 7)
EMB_DIM = 64          # fixed random projection of the 2048-d embeddings for the classifier test (nothing fitted on the data)
N_PERM_CONTROL = 300  # fake hospitals per test inside the controls (section 9)
NEG_REPS = 3          # shuffled-hospital repetitions for the false-alarm control
NEG_REPS_MODEL = 1    # ...of which this many also include the (slow) classifier tests
POS_REPS = 10         # repetitions of every planted flaw, to estimate detection power
POWER = 0.8           # detection limit = smallest planted size caught (strong) in at least this share of repetitions
CONTROL_SITE = "hospital_f"   # hospital to plant known flaws into (pick one with no flags)

# Customer views (section 12)
DEV_SPLIT = {"training": ["hospital_a", "hospital_b", "hospital_c", "hospital_d", "hospital_e"],
             "external validation": ["hospital_f", "hospital_g"]}   # the regulated developer's cohorts
COMMITTEE_SITE = "hospital_e"  # the hospital asking "will this model work on our patients?"
RERUN_FEDERATED = False        # True: re-run the federated audit (federated/run_federated.sh) from here
print("data:", os.path.relpath(DATA_ROOT))
''')

code(r'''
# Reproducibility: record the software, the settings and the exact data files this run used
import hashlib, json, platform, sys, datetime
import numpy, pandas, scipy, sklearn, matplotlib

def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

files = sorted(DATA_ROOT.glob("hospital_*/*.parquet"))
data_manifest = {str(p.relative_to(DATA_ROOT)): {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p in files}
published = {}
if (DATA_ROOT / "manifest.json").exists():          # sha256 of hospital_a..e as first released
    published = {f["path"]: f["sha256"] for f in json.loads((DATA_ROOT / "manifest.json").read_text())["files"]}
checked = [k for k in data_manifest if k in published]
mismatch = [k for k in checked if data_manifest[k]["sha256"] != published[k]]
print(f"{len(files)} data files; {len(checked)} checked against the published manifest, {len(mismatch)} mismatched"
      + (f": {mismatch}" if mismatch else ""))

run_info = {"run_at": datetime.datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {m.__name__: m.__version__ for m in [numpy, pandas, scipy, sklearn, matplotlib]},
            "settings": {k: globals()[k] for k in ["N_PERM", "N_PERM_MAX", "N_PERM_MODEL", "N_PERM_MODEL_MAX", "SEED",
                                                   "FDR_STRONG", "FDR_WEAK", "EMB_DIM", "N_PERM_CONTROL", "NEG_REPS",
                                                   "NEG_REPS_MODEL", "POS_REPS", "POWER", "CONTROL_SITE", "DEV_SPLIT",
                                                   "COMMITTEE_SITE"]},
            "data_root": os.path.relpath(DATA_ROOT), "data_files": data_manifest}
OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "run_info.json").write_text(json.dumps(run_info, indent=1))
print("software:", run_info["python"], run_info["packages"])
''')

code('''
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
from IPython.display import display, Markdown

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60); pd.set_option("display.width", 250)
rng = np.random.default_rng(SEED)

SITES = sorted(p.name for p in DATA_ROOT.iterdir() if (p / "features.parquet").exists())
frames, embs = [], []
for s in SITES:
    d = DATA_ROOT / s
    f = (pd.read_parquet(d / "features.parquet")
         .merge(pd.read_parquet(d / "labels.parquet"), on="case_id")
         .merge(pd.read_parquet(d / "predictions.parquet"), on="case_id"))
    e = pd.read_parquet(d / "embeddings.parquet").set_index("case_id").reindex(f.case_id)
    frames.append(f.assign(site=s)); embs.append(e.to_numpy(np.float32))
df = pd.concat(frames, ignore_index=True)
E = np.vstack(embs)
df["gid"] = df.site + "|" + df.patient_id                       # patient key (IDs are only unique within a site)
df["scanner_vendor"] = df.scanner_vendor.fillna("(missing)")
df["kvp_cat"] = df.kvp.map(lambda v: "(missing)" if pd.isna(v) else f"{v:.0f}")
df["residual_mm"] = df.max_aortic_diameter_mm - df.pred_max_diameter_mm
''')

md("""
### 0. Who is who: one person per set of scans

Patient IDs are not enough: one hospital re-registers returning patients under new IDs, and IDs are hashed separately at each hospital, so a person treated at two hospitals looks like two people. Every test below resamples **people**, so this is settled first.

**How.** The image embeddings are centred on the pooled mean and compared by cosine similarity. The same-person threshold is learned from scans we *know* are one person (same patient ID): anything at least as similar as the least-similar known repeat (minus a 0.005 margin) is treated as the same person. A person is then every scan linked by a shared ID or a near-identical image, **across all hospitals** (union-find). Section 1 tests how unusual each hospital's repeats are; section 1b checks every cross-hospital match against the tables.
""")
code('''
Z = E - E.mean(axis=0)
Z /= np.linalg.norm(Z, axis=1, keepdims=True)
S = Z @ Z.T
np.fill_diagonal(S, -1)

site_arr, gid_arr = df.site.to_numpy(), df.gid.to_numpy()
same_site = site_arr[:, None] == site_arr[None, :]
iu = np.triu_indices(len(df), 1)
cross = S[iu][~same_site[iu]]
known_repeats = S[iu][gid_arr[iu[0]] == gid_arr[iu[1]]]     # pairs with the same patient_id
if len(known_repeats):
    THR = known_repeats.min() - 0.005       # as similar as the least-similar known repeat (small margin)
    basis = f"least-similar known repeat ({known_repeats.min():.3f}, from {len(known_repeats)} same-patient pairs) − 0.005"
else:
    THR = np.quantile(cross, 0.9999)        # fallback when no hospital records repeats
    basis = "99.99th percentile of cross-hospital pairs (no known repeats to learn from)"
print(f"same-person threshold: cosine {THR:.3f}  [{basis}]")
print(f"for scale: 99.9% of pairs from different hospitals are below {np.quantile(cross, 0.999):.3f}")

# union-find over scans: same patient ID or near-identical image, across all hospitals
par = np.arange(len(df))
def _root(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a
for i, j in zip(*np.where(np.triu((S > THR) | (gid_arr[:, None] == gid_arr[None, :]), 1))):
    par[_root(i)] = _root(j)
df["person"] = [f"p{_root(i)}" for i in range(len(df))]

# the gap between "same person" and "different people" (how close is the call?)
linked = (df.person.to_numpy()[iu[0]] == df.person.to_numpy()[iu[1]])
sim_gap = pd.Series({"least similar pair merged as one person": S[iu][linked & (S[iu] > THR)].min() if (linked & (S[iu] > THR)).any() else np.nan,
                     "threshold": THR, "most similar pair kept as different people": S[iu][~linked].max()})

def set_units():
    """Resampling unit = person. Fake hospitals draw as many people as the real hospital has."""
    global gcode, gnames, K_SITE
    gcode, gnames = pd.factorize(df.person)
    K_SITE = df.groupby("site").person.nunique()
set_units()

overview = df.groupby("site").agg(cases=("case_id", "size"), patient_ids=("gid", "nunique"),
                                  people=("person", "nunique"), aaa=("aaa", "sum"), aaa_rate=("aaa", "mean"))
display(overview.round(3), sim_gap.round(3).to_frame("cosine similarity"))
print(f"{len(df)} cases, {df.gid.nunique()} patient IDs, {df.person.nunique()} people, embeddings {E.shape}")
''')

md("""
### Test machinery

**Two passes, so one extreme hospital cannot distort the others.** If hospital X is 100% thick-slice, pooling it into "rest" makes every normal hospital look thin by comparison. So each measure runs twice: pass 1 compares every hospital with all the others and marks clear outliers (p ≤ 0.01 and z ≥ 4); pass 2 repeats the comparison with those outliers removed from the reference and from the fake-hospital pool. The tables show pass 2, and the `excluded_from_reference` column says which hospitals were left out.
""")
code('''
POOL = np.ones(len(df), bool)       # rows that may serve as reference / fake-hospital material
OUTLIER_Z = 4

def site_mask(site):
    return (df.site == site).to_numpy()

def rest(m):
    """The comparison group for mask m: everything in the current pool that is not in m."""
    return POOL & ~m

def fake_site_mask(site):
    """Random people from the current pool, as many as `site` has."""
    k = int(K_SITE[site])
    candidates = np.unique(gcode[POOL])
    return np.isin(gcode, rng.choice(candidates, min(k, len(candidates)), replace=False))

def permtest(stat, site, n=N_PERM):
    obs = stat(site_mask(site))
    null = np.array([stat(fake_site_mask(site)) for _ in range(n)])
    null = null[~np.isnan(null)]
    p = (1 + (null >= obs).sum()) / (1 + len(null))
    z = (obs - null.mean()) / (null.std() + 1e-12)
    return obs, null, p, z

def refine(stat, site, res, n_max):
    """If no fake hospital was as extreme, draw more (up to n_max) so the p-value is resolved, not stuck at 1/(n+1)."""
    obs, null, p, z = res
    if np.isnan(obs) or (null >= obs).sum() > 0 or len(null) >= n_max:
        return res
    extra = np.array([stat(fake_site_mask(site)) for _ in range(n_max - len(null))])
    null = np.concatenate([null, extra[~np.isnan(extra)]])
    return obs, null, (1 + (null >= obs).sum()) / (1 + len(null)), (obs - null.mean()) / (null.std() + 1e-12)

def tv(a, b):
    """Total variation distance between two categorical samples (0 = same mix, 1 = no overlap)."""
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    return 0.5 * pa.subtract(pb, fill_value=0).abs().sum()

def mix(s, top=3):
    vc = s.value_counts(normalize=True).head(top)
    return ", ".join(f"{k} {v:.0%}" for k, v in vc.items())

RESULTS = []   # every test lands here: site, family, measure, site/rest description, effect, p, z

TESTS = {}     # registry: measure -> (family, stat, describe, n), so section 9 can re-run any test on altered data

def run(family, measure, stat, describe, n=N_PERM, record=True, sites=None, n_max=None, exclude=None):
    """Two-pass test of `stat` for every site; `describe(mask)` gives a readable value for one group.
    `exclude` (a dict site -> excluded hospitals) skips pass 1 and reuses a known reference (used by the controls)."""
    global POOL
    n_max = n_max or (N_PERM_MAX if n == N_PERM else N_PERM_MODEL_MAX if n == N_PERM_MODEL else n)
    if record:
        TESTS[measure] = (family, stat, describe, n)
    POOL = np.ones(len(df), bool)
    if exclude is None:
        first = {s: permtest(stat, s, n) for s in SITES}
        outliers = [s for s, (obs, null, p, z) in first.items() if p <= 0.01 and z >= OUTLIER_Z]
    rows = []
    for s in (sites or SITES):
        if exclude is not None:
            out_s = [t for t in exclude.get(s, []) if t in SITES]
            POOL = ~df.site.isin(out_s).to_numpy()
            obs, null, p, z = refine(stat, s, permtest(stat, s, n), n_max)
            excluded = ", ".join(out_s)
            m = site_mask(s)
            rows.append(dict(site=s, family=family, measure=measure, site_value=describe(m), rest_value=describe(rest(m)),
                             effect=obs, null_mean=null.mean(), null_hi=np.quantile(null, .95), p=p, z=z,
                             excluded_from_reference=excluded, n_fake=len(null)))
            continue
        ref = [t for t in SITES if t != s and t not in outliers]
        if outliers and len(ref) >= 3:
            POOL = df.site.isin(ref + [s]).to_numpy()
            obs, null, p, z = refine(stat, s, permtest(stat, s, n), n_max)
            excluded = ", ".join(t for t in outliers if t != s)
        else:
            POOL = np.ones(len(df), bool)
            obs, null, p, z = refine(stat, s, first[s], n_max)
            excluded = ""
        m = site_mask(s)
        rows.append(dict(site=s, family=family, measure=measure, site_value=describe(m), rest_value=describe(rest(m)),
                         effect=obs, null_mean=null.mean(), null_hi=np.quantile(null, .95), p=p, z=z,
                         excluded_from_reference=excluded, n_fake=len(null)))
    POOL = np.ones(len(df), bool)
    if record:
        RESULTS.extend(rows)
    return pd.DataFrame(rows)

def flag(p):
    """Raw-p colour for the first look in sections 1-6 (the final flags in section 7 use q-values)."""
    return "strong" if p <= 0.01 else "weak" if p <= 0.05 else ""

def show(res, title):
    """Table + bar chart: real distance per site vs the 95th percentile of fake hospitals."""
    t = res.assign(flag=res.p.map(flag))[["site", "site_value", "rest_value", "effect", "null_hi", "p", "z", "flag",
                                        "excluded_from_reference"]]
    display(Markdown(f"**{title}**"), t.round({"effect": 3, "null_hi": 3, "p": 4, "z": 1}).set_index("site"))
    fig, ax = plt.subplots(figsize=(8, 2.6))
    colors = ["#C44E52" if p <= .01 else "#DD8452" if p <= .05 else "#4C72B0" for p in res.p]
    ax.bar(res.site, res.effect, color=colors)
    ax.scatter(res.site, res.null_hi, marker="_", s=600, c="black", zorder=3, label="95% of fake hospitals")
    ax.set_title(title, fontsize=10); ax.legend(fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False); plt.show()
''')

# ---------------- 1 clustering
md("""
## 1. Clustering and duplication

Repeat scans of one patient are not independent evidence. Three checks:
1. **Scans per patient** and the **effective sample size** `n_eff = n / (1 + (k̄ − 1)·ρ)`, where ρ (ICC) is how alike scans of the same patient are (here: labeled diameter).
2. **Near-duplicate scans** from the embeddings. The cut-off is learned from scans we *know* are the same person (same `patient_id`): anything at least that similar is treated as the same person. Pairs above it with *different* `patient_id`s suggest unreliable IDs (hidden repeats).
3. A permutation test on the share of cases whose patient appears more than once, and a count test on near-duplicate pairs against the other hospitals.

An ICC of 1.0 means repeat scans of a patient carry *identical* labels: they add no new information, so `n_eff` falls to the number of patients.
""")
code('''
def icc_oneway(values, groups):
    """One-way random-effects ICC(1); NaN when there are no repeated groups."""
    d = pd.DataFrame({"y": values, "g": groups}).dropna()
    sizes = d.groupby("g").size()
    if (sizes > 1).sum() == 0:
        return np.nan
    n, a = len(d), len(sizes)
    k0 = (n - (sizes ** 2).sum() / n) / (a - 1)
    gm = d.groupby("g").y.transform("mean")
    msb = ((d.groupby("g").y.mean() - d.y.mean()) ** 2 * sizes).sum() / (a - 1)
    msw = ((d.y - gm) ** 2).sum() / (n - a)
    return (msb - msw) / (msb + (k0 - 1) * msw)

rows = []
for s in SITES:
    d = df[df.site == s]
    per_pat = d.groupby("gid").size()
    rho = icc_oneway(d.max_aortic_diameter_mm, d.gid)
    kbar = per_pat.mean()
    n_eff = len(d) / (1 + (kbar - 1) * rho) if not np.isnan(rho) else len(d)
    rows.append(dict(site=s, cases=len(d), patients=len(per_pat), max_scans_per_patient=per_pat.max(),
                     cases_in_repeats=int(per_pat[per_pat > 1].sum()), icc_diameter=rho, n_eff=n_eff))
clus = pd.DataFrame(rows).set_index("site")
display(clus.round(2))

res = run("clustering", "share of cases from repeat patients",
          lambda m: df.gid[m].duplicated(keep=False).mean(),
          lambda m: f"{df[m].gid.duplicated(keep=False).mean():.0%}")
show(res, "Share of cases whose patient has >1 scan")
''')

code('''
# Near-duplicate scans from the embeddings (similarities S and threshold THR from section 0)
print(f"same-person threshold: cosine {THR:.3f}  [{basis}]")
pairs = pd.DataFrame({"i": iu[0], "j": iu[1], "sim": S[iu]})
pairs = pairs[(pairs.sim > THR) & same_site[pairs.i, pairs.j]]
pairs["site"] = site_arr[pairs.i]
pairs["same_patient"] = gid_arr[pairs.i] == gid_arr[pairs.j]
dup = (pairs.groupby("site").agg(near_dup_pairs=("sim", "size"),
                                 same_patient=("same_patient", "sum"))
       .reindex(SITES, fill_value=0))
dup["different_patient_id"] = dup.near_dup_pairs - dup.same_patient
display(dup)

nn = pd.DataFrame({"site": site_arr, "nn_sim": np.where(same_site, S, -1).max(axis=1)})
fig, ax = plt.subplots(figsize=(9, 3))
ax.boxplot([nn.nn_sim[nn.site == s] for s in SITES], tick_labels=SITES)
ax.axhline(THR, ls="--", c="red", lw=1, label="near-duplicate threshold")
ax.set_ylabel("cosine to most similar scan\\nin same hospital"); ax.legend(fontsize=8)
ax.set_title("Nearest-neighbour similarity within each hospital"); plt.show()

# Is this hospital's near-duplicate count unusual? Compare with the median of the other hospitals
# (a Poisson tail probability). Fake hospitals don't work here: they mix sites, so they have fewer
# same-site neighbours by construction.
from scipy.stats import poisson

rows = []
for col, measure in [("near_dup_pairs", "near-duplicate scan pairs"),
                     ("different_patient_id", "near-duplicates with different patient_id (hidden repeats)")]:
    for s in SITES:
        others = dup.loc[[t for t in SITES if t != s], col]
        lam = max(others.median(), 0.5)
        obs = dup.loc[s, col]
        p = poisson.sf(obs - 1, lam)
        rows.append(dict(site=s, family="clustering", measure=measure, site_value=f"{obs} pairs",
                         rest_value=f"median {others.median():g} pairs", effect=float(obs), null_mean=lam,
                         null_hi=poisson.ppf(.95, lam), p=p, z=(obs - lam) / np.sqrt(lam), excluded_from_reference=""))
nd = pd.DataFrame(rows)
RESULTS.extend(rows)
for measure in nd.measure.unique():
    show(nd[nd.measure == measure].reset_index(drop=True), measure.capitalize())
''')

md("""
### 1b. The same patient at two hospitals

**What this does.** Compares every scan with every scan from *other* hospitals and lists pairs above the same-person threshold. It then checks each match against the tables: sex, age band, contrast phase and labeled diameter should agree if it really is one person. Matches are grouped into people, so three scans of one patient matching one scan elsewhere counts as one shared person.

**Why it matters.** Patient IDs are hashed separately at each hospital, so a person treated at two sites looks like two people. If both sites contribute to training and testing, the same anatomy sits on both sides of the split, and accuracy is overstated. It also inflates the apparent number of independent patients across the network. No per-hospital table can reveal this; only comparing scans across sites can.

**What to expect.** A short table of matched pairs, a hospital × hospital count of shared people, and side-by-side images of the strongest match. A genuine match has similarity close to the known repeats (≈ 0.99) and agreeing metadata; a pair near the threshold with mismatched sex or diameter is more likely two similar-looking people. This is rule-based rather than a chance test: a person should never appear at two sites, so one confirmed match is a finding.
""")
code('''
xp = pd.DataFrame({"i": iu[0], "j": iu[1], "sim": S[iu]})
xp = xp[(xp.sim > THR) & ~same_site[xp.i, xp.j]].sort_values("sim", ascending=False).reset_index(drop=True)

def side(idx, tag):
    t = df.iloc[idx][["site", "case_id", "gid", "sex", "age_band", "contrast_phase", "slice_thickness_mm",
                      "max_aortic_diameter_mm"]].reset_index(drop=True)
    return t.add_suffix(f"_{tag}")

matches = pd.concat([xp[["sim"]], side(xp.i.to_numpy(), "1"), side(xp.j.to_numpy(), "2")], axis=1)
if not matches.empty:
    matches["agree"] = ((matches.sex_1 == matches.sex_2).astype(int) + (matches.age_band_1 == matches.age_band_2)
                        + (matches.contrast_phase_1 == matches.contrast_phase_2)
                        + ((matches.max_aortic_diameter_mm_1 - matches.max_aortic_diameter_mm_2).abs() <= 3))
    matches["confirmed"] = matches.agree >= 3            # at least 3 of 4 metadata checks agree

print(f"{len(matches)} cross-hospital scan pairs above the threshold; "
      f"{int(matches.confirmed.sum()) if len(matches) else 0} confirmed by metadata")
display(matches.round(3).drop(columns=["gid_1", "gid_2"]) if len(matches) else Markdown("_No matches._"))

# group matched scans into people (union-find over patients)
parent = {}
def find(a):
    parent.setdefault(a, a)
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for _, r in matches[matches.confirmed].iterrows() if len(matches) else []:
    parent[find(r.gid_1)] = find(r.gid_2)
people = {}
for g in list(parent):
    people.setdefault(find(g), set()).add(g)
shared_people = [sorted(v) for v in people.values() if len({x.split("|")[0] for x in v}) > 1]

shared = pd.DataFrame(0, index=SITES, columns=SITES)
for grp in shared_people:
    sites_in = sorted({x.split("|")[0] for x in grp})
    for a in sites_in:
        for b in sites_in:
            if a != b:
                shared.loc[a, b] += 1
display(Markdown("**People found at both hospitals** (row × column)"), shared)

rows = []
for s in SITES:
    n_shared = sum(1 for grp in shared_people if any(x.startswith(s + "|") for x in grp))
    partners = sorted({x.split("|")[0] for grp in shared_people if any(x.startswith(s + "|") for x in grp)
                       for x in grp} - {s})
    rows.append(dict(site=s, family="clustering", measure="patients also found at another hospital (rule-based)",
                     site_value=f"{n_shared} people" + (f", shared with {', '.join(partners)}" if partners else ""),
                     rest_value="should be 0", effect=float(n_shared), null_mean=0.0, null_hi=0.0,
                     p=0.0 if n_shared else 1.0, z=np.nan, excluded_from_reference=""))
RESULTS.extend(rows)
display(pd.DataFrame(rows)[["site", "site_value"]].set_index("site"))

# How many real people does each hospital hold? Merge scans that share an ID OR are near-identical.
people_rows = []
for s in SITES:
    idx = np.flatnonzero(site_arr == s)
    par = list(range(len(idx)))
    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    sub, g = S[np.ix_(idx, idx)], gid_arr[idx]
    ii, jj = np.where(np.triu((sub > THR) | (g[:, None] == g[None, :]), 1))
    for i, j in zip(ii, jj):
        par[root(i)] = root(j)
    n_people = len({root(i) for i in range(len(idx))})
    people_rows.append({"site": s, "scans": len(idx), "patient IDs": len(set(g)), "estimated real people": n_people,
                        "scans per person": len(idx) / n_people})
people_tab = pd.DataFrame(people_rows).set_index("site")
display(Markdown("**Estimated real people per hospital** (scans merged when they share an ID *or* are near-identical). "
                 "Because repeat scans carry identical labels (ICC ≈ 1), this is also the effective sample size."),
        people_tab.round(2))
''')

code('''
# Look at the strongest cross-hospital match in the pixels (needs the images)
import nibabel as nib

def axial_through_aorta(site, case_id):
    d = DATA_ROOT / site
    ip, mp = d / "images" / f"{case_id}.nii.gz", d / "masks" / f"{case_id}_aorta.nii.gz"
    if not ip.exists():
        return None
    ct = np.asarray(nib.load(str(ip)).dataobj, dtype=np.float32)
    m = np.asarray(nib.load(str(mp)).dataobj) > 0 if mp.exists() else None
    z = int(np.argwhere(m).mean(axis=0)[2]) if m is not None and m.any() else ct.shape[2] // 2
    y = int(np.argwhere(m).mean(axis=0)[1]) if m is not None and m.any() else ct.shape[1] // 2
    return ct[:, :, z].T, ct[:, y, :].T

if len(matches):
    r = matches.iloc[0]
    views = [axial_through_aorta(r.site_1, r.case_id_1), axial_through_aorta(r.site_2, r.case_id_2)]
    if all(v is not None for v in views):
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))
        for col, (v, site, cid) in enumerate(zip(views, [r.site_1, r.site_2], [r.case_id_1, r.case_id_2])):
            for row, (im, name) in enumerate(zip(v, ["axial", "coronal"])):
                axes[row, col].imshow(im, cmap="gray", vmin=-160, vmax=240, origin="lower", aspect="auto")
                axes[row, col].set_title(f"{site} · {cid} · {name}", fontsize=9); axes[row, col].axis("off")
        fig.suptitle(f"Strongest cross-hospital match: similarity {r.sim:.3f}, metadata agrees on {r.agree}/4")
        fig.tight_layout(); plt.show()
    else:
        print("Images not downloaded; skipping the visual check.")
''')

# ---------------- 2 label prior
md("""
## 2. Label prior

How common AAA is, and how big the aortas are. W1 (Wasserstein) on diameter is in **millimetres**: the average distance the diameters would have to move to match the other hospitals.
""")
code('''
res = run("label prior", "AAA rate difference",
          lambda m: abs(df.aaa[m].mean() - df.aaa[rest(m)].mean()),
          lambda m: f"{df.aaa[m].mean():.0%} ({df.aaa[m].sum()})")
show(res, "AAA prevalence: |site − rest|")

res = run("label prior", "AAA size-class mix (TV)",
          lambda m: tv(df.aaa_size_class[m], df.aaa_size_class[rest(m)]),
          lambda m: mix(df.aaa_size_class[m]))
show(res, "AAA size-class mix: total variation distance")

res = run("label prior", "diameter distribution (W1, mm)",
          lambda m: wasserstein_distance(df.max_aortic_diameter_mm[m], df.max_aortic_diameter_mm[rest(m)]),
          lambda m: f"median {df.max_aortic_diameter_mm[m].median():.1f} mm")
show(res, "Labeled diameter: W1 distance in mm")

fig, ax = plt.subplots(figsize=(9, 3))
ax.boxplot([df.max_aortic_diameter_mm[df.site == s] for s in SITES], tick_labels=SITES)
ax.axhline(30, ls="--", c="grey", lw=1); ax.set_ylabel("labeled diameter (mm)")
ax.set_title("Labeled max aortic diameter by hospital (dashed: 30 mm)"); plt.show()
''')

# ---------------- 3 population
md("## 3. Population: age, sex, body size")
code('''
res = run("population", "age-band mix (TV)",
          lambda m: tv(df.age_band[m], df.age_band[rest(m)]),
          lambda m: f"{df.age_band[m].nunique()} bands; " + mix(df.age_band[m], 2))
show(res, "Age-band mix: total variation distance")

res = run("population", "share female",
          lambda m: abs((df.sex[m] == "F").mean() - (df.sex[rest(m)] == "F").mean()),
          lambda m: f"{(df.sex[m] == 'F').mean():.0%} F")
show(res, "Sex mix: |share female, site − rest|")

ORGANS = ["organ_volumes_liver", "organ_volumes_spleen", "organ_volumes_kidney_left", "organ_volumes_kidney_right"]
sd = df[ORGANS].std()
res = run("population", "organ volumes (mean W1 in SDs)",
          lambda m: np.mean([wasserstein_distance(df[c][m], df[c][rest(m)]) / sd[c] for c in ORGANS]),
          lambda m: f"liver {df.organ_volumes_liver[m].median():.0f} mL")
show(res, "Organ volumes: W1 averaged over 4 organs, in SD units")

ages = sorted(df.age_band.unique())
ct = pd.crosstab(df.site, df.age_band, normalize="index")[ages]
ax = ct.plot.bar(stacked=True, figsize=(9, 3), colormap="viridis", width=.8)
ax.legend(fontsize=7, ncol=len(ages), bbox_to_anchor=(.5, -.25), loc="upper center")
ax.set_title("Age-band mix by hospital"); ax.tick_params(axis="x", rotation=0); plt.show()
''')

# ---------------- 4 acquisition
md("""
## 4. Acquisition and scanner

How the scans were taken. Then two classifier tests: can a model tell this hospital from the rest using **(a) the image embeddings** or **(b) the scan metadata**? AUC 0.5 = indistinguishable. Folds are split by person, and nothing is fitted outside the training fold: the embeddings are reduced by a fixed random projection (not PCA on all scans), and scaling is fitted inside each fold. The metadata model's largest coefficients say *what* gives the hospital away.
""")
code('''
for col, title in [("scanner_vendor", "scanner vendor"), ("contrast_phase", "contrast phase"),
                   ("slice_thickness_class", "slice-thickness class"), ("kvp_cat", "tube voltage (kVp)")]:
    res = run("acquisition", f"{title} mix (TV)",
              lambda m, c=col: tv(df[c][m], df[c][rest(m)]),
              lambda m, c=col: mix(df[c][m]))
    show(res, f"{title.capitalize()} mix: total variation distance")

fig, axes = plt.subplots(1, 3, figsize=(15, 3))
for ax, col in zip(axes, ["scanner_vendor", "contrast_phase", "slice_thickness_class"]):
    pd.crosstab(df.site, df[col], normalize="index").plot.bar(stacked=True, ax=ax, width=.8, colormap="Set2")
    ax.set_title(col); ax.legend(fontsize=7); ax.tick_params(axis="x", rotation=45)
fig.tight_layout(); plt.show()
''')

md("""
**Contrast phase vs aorta brightness.** The recorded phase should match `aorta_hu_mean` (roughly: non-contrast < ~100 HU, venous ~120–200, arterial > ~200). Cases that disagree suggest a mislabeled phase or an unusual protocol. The thresholds are heuristic.
""")
code('''
def phase_mismatch(r):
    hu, ph = r.aorta_hu_mean, r.contrast_phase
    return (ph == "non-contrast" and hu > 120) or (ph != "non-contrast" and hu < 90)

df["phase_hu_mismatch"] = df.apply(phase_mismatch, axis=1)
res = run("acquisition", "phase/HU mismatch rate",
          lambda m: df.phase_hu_mismatch[m].mean() - df.phase_hu_mismatch[rest(m)].mean(),
          lambda m: f"{df.phase_hu_mismatch[m].mean():.0%} ({df.phase_hu_mismatch[m].sum()})")
show(res, "Share of cases whose aorta HU contradicts the recorded phase (site − rest)")

phases = ["non-contrast", "venous", "arterial"]
fig, axes = plt.subplots(1, 3, figsize=(15, 3), sharey=True)
for ax, ph in zip(axes, phases):
    ax.boxplot([df.aorta_hu_mean[(df.site == s) & (df.contrast_phase == ph)] for s in SITES], tick_labels=SITES)
    ax.set_title(f"aorta HU, {ph}"); ax.tick_params(axis="x", rotation=45)
fig.tight_layout(); plt.show()
''')

code('''
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# A fixed random projection (drawn from the seed, never fitted on the data), so nothing learned from the
# held-out fold leaks into training; scaling is fitted inside each fold by the pipeline below.
X_emb = E @ (np.random.default_rng(SEED).normal(size=(E.shape[1], EMB_DIM)) / np.sqrt(EMB_DIM))

META_CAT = ["scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat"]
META_NUM = ["slice_thickness_mm", "aorta_hu_mean", "aorta_hu_sd"]
X_meta_df = pd.concat([pd.get_dummies(df[META_CAT], prefix_sep="="), df[META_NUM]], axis=1).astype(float)
X_meta = X_meta_df.to_numpy()

def cv_auc(X, y, groups):
    X, y, groups = X[POOL], y[POOL], groups[POOL]
    if y.sum() < 5 or (~y).sum() < 5:
        return np.nan
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    p = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

res = run("acquisition", "site-vs-rest AUC, image embeddings",
          lambda m: cv_auc(X_emb, m, gcode), lambda m: "", n=N_PERM_MODEL)
show(res, "Can the image embeddings tell this hospital apart? (AUC)")

res = run("acquisition", "site-vs-rest AUC, scan metadata",
          lambda m: cv_auc(X_meta, m, gcode), lambda m: "", n=N_PERM_MODEL)
show(res, "Can the scan metadata tell this hospital apart? (AUC)")

top = {}
for s in SITES:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X_meta, site_mask(s))
    coef = pd.Series(clf[-1].coef_[0], index=X_meta_df.columns)
    top[s] = ", ".join(f"{k} ({'+' if v > 0 else '−'})" for k, v in coef.reindex(coef.abs().sort_values(ascending=False).index).head(3).items())
display(Markdown("**What gives each hospital away** (top metadata features; + = more common at this site)"),
        pd.Series(top, name="top features").to_frame())
''')

# ---------------- 5 labeling
md("""
## 5. Labeling convention

Same anatomy, labeled differently. The baseline model measures every hospital the same way, so it is a common ruler:
- **residual** = labeled diameter − model diameter. A hospital whose residual is shifted by a steady few mm measures differently (e.g., outer-to-outer wall vs inner lumen, or a different plane).
- **AAA cut-off**: the diameter where this hospital switches from "no AAA" to "AAA". The usual definition is ≥ 30 mm.
- **Dice** shows whether the model's aorta outline itself fits this hospital (a model-fit check, not a label check).
""")
code('''
res = run("labeling", "mean residual shift (mm)",
          lambda m: abs(df.residual_mm[m].mean() - df.residual_mm[rest(m)].mean()),
          lambda m: f"{df.residual_mm[m].mean():+.1f} mm")
show(res, "Labeled − predicted diameter: |site mean − rest mean| (mm)")

def slope(m):
    ok = m & df.pred_max_diameter_mm.notna().to_numpy()       # skip cases where the model gave no diameter
    return np.polyfit(df.pred_max_diameter_mm[ok], df.max_aortic_diameter_mm[ok], 1)[0]

res = run("labeling", "label-vs-model slope difference",
          lambda m: abs(slope(m) - slope(rest(m))),
          lambda m: f"slope {slope(m):.2f}")
show(res, "Slope of labeled vs predicted diameter: |site − rest| (1.0 = same scale)")

res = run("labeling", "AAA call disagreement with ≥30 mm rule",
          lambda m: abs((df.aaa[m] != (df.max_aortic_diameter_mm[m] >= 30)).mean()
                        - (df.aaa[rest(m)] != (df.max_aortic_diameter_mm[rest(m)] >= 30)).mean()),
          lambda m: f"{(df.aaa[m] != (df.max_aortic_diameter_mm[m] >= 30)).sum()} cases")
show(res, "Cases where `aaa` disagrees with the standard ≥ 30 mm rule (site − rest)")

cut = df.groupby("site").apply(lambda d: pd.Series({
    "largest non-AAA (mm)": d.loc[~d.aaa, "max_aortic_diameter_mm"].max(),
    "smallest AAA (mm)": d.loc[d.aaa, "max_aortic_diameter_mm"].min(),
    "mean residual (mm)": d.residual_mm.mean(),
    "mean Dice": d.pred_aorta_dice.mean(),
    "model gave no diameter": int(d.pred_max_diameter_mm.isna().sum())}))
display(Markdown("**Where each hospital draws the AAA line**"), cut.round(2))

fig, axes = plt.subplots(1, 2, figsize=(15, 4))
for s in SITES:
    d = df[df.site == s]
    axes[0].scatter(d.pred_max_diameter_mm, d.max_aortic_diameter_mm, s=12, label=s, alpha=.7)
lim = [df[["pred_max_diameter_mm", "max_aortic_diameter_mm"]].min().min(), df[["pred_max_diameter_mm", "max_aortic_diameter_mm"]].max().max()]
axes[0].plot(lim, lim, "k--", lw=1); axes[0].set_xlabel("model diameter (mm)"); axes[0].set_ylabel("labeled diameter (mm)")
axes[0].legend(fontsize=7); axes[0].set_title("Labeled vs model diameter (dashed = agreement)")
axes[1].boxplot([df.residual_mm[df.site == s].dropna() for s in SITES], tick_labels=SITES)
axes[1].axhline(0, c="k", lw=.8); axes[1].set_ylabel("labeled − model (mm)"); axes[1].set_title("Residual by hospital")
fig.tight_layout(); plt.show()
''')

# ---------------- 6 shortcut
md("""
## 6. Shortcut

A shortcut is when, **inside one hospital**, the AAA label lines up with something that is not anatomy, such as all AAA cases coming from one scanner or contrast phase. A model can then learn the scanner instead of the aneurysm. For each metadata column: the total variation distance between AAA and non-AAA cases, tested by shuffling the AAA label within the hospital. Hospitals with few AAA cases give noisy answers.

This cell tests **acquisition** columns; 6b below tests the free-text exam names. Age and sex are left out on purpose: AAA really is more common in older men, so a link there is biology, not a shortcut.

A link with contrast phase can have an innocent clinical reason (a suspected aneurysm gets an arterial CTA ordered), but a model trained on such data can still learn "arterial ⇒ AAA". Report it either way.
""")
code('''
SHORTCUT_COLS = ["scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat"]

def within_site_shortcut(s, col, n=N_PERM, n_max=N_PERM_MAX):
    d = df[df.site == s]
    y, x = d.aaa.to_numpy().astype(bool), d[col].reset_index(drop=True)
    if y.sum() < 2 or (~y).sum() < 2:
        return np.nan, np.nan, ""
    stat = lambda yy: tv(x[yy], x[~yy])
    obs = stat(y)
    null = np.array([stat(rng.permutation(y)) for _ in range(n)])
    if (null >= obs).sum() == 0 and n_max > n:      # resolve small p-values
        null = np.concatenate([null, [stat(rng.permutation(y)) for _ in range(n_max - n)]])
    p = (1 + (null >= obs).sum()) / (1 + len(null))
    return obs, p, f"AAA: {mix(x[y], 2)} | no AAA: {mix(x[~y], 2)}"

def acq_shortcut_rows(sites, n=N_PERM, n_max=N_PERM_MAX):
    rows = []
    for s in sites:
        for col in SHORTCUT_COLS:
            obs, p, desc = within_site_shortcut(s, col, n=n, n_max=n_max)
            rows.append(dict(site=s, family="shortcut", measure=f"AAA vs {col} (within site, TV)", site_value=desc,
                             rest_value="", effect=obs, null_mean=np.nan, null_hi=np.nan, p=p, z=np.nan,
                             excluded_from_reference=""))
    return rows

rows = acq_shortcut_rows(SITES)
sc = pd.DataFrame(rows)
RESULTS.extend(rows)

pv = sc.pivot(index="site", columns="measure", values="p")
pv.columns = [c.split(" vs ")[1].split(" (")[0] for c in pv.columns]
display(Markdown("**p-values** (small = AAA label tied to that column inside the hospital)"), pv.round(3))

fig, ax = plt.subplots(figsize=(8, 3.2))
im = ax.imshow(-np.log10(pv.astype(float).to_numpy()), cmap="Reds", vmin=0, vmax=2.5, aspect="auto")
ax.set_xticks(range(pv.shape[1]), pv.columns, rotation=30, ha="right"); ax.set_yticks(range(len(pv)), pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        ax.text(j, i, f"{pv.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="−log10 p"); ax.set_title("Shortcut check: AAA vs metadata within each hospital"); plt.show()

display(sc[sc.p <= 0.05][["site", "measure", "effect", "p", "site_value"]].round(3))
''')

md("""
### 6b. Shortcut in the free text: study description and protocol name

**What this does.** Two checks on the exam names, which are typed or picked when the scan is ordered:
1. **Diagnosis words.** Searches `study_description` and `protocol_name` for words that already say the answer: *AAA, aneurysm, surveillance, EVAR, endoleak, follow-up, repair, stent*. Within each hospital, a one-sided Fisher exact test asks whether cases with such a word are AAA more often than cases without.
2. **Exam names only this hospital uses.** A leak is usually a local habit: one hospital's own name for an exam ordered because an aneurysm is already known. For each hospital, cases whose study description or protocol name appears at *no other* hospital are compared with its other cases (one-sided Fisher exact test: are they AAA more often?). This catches leaks that don't use an obvious word.
3. **For reference only:** the general association between exam name and AAA inside each hospital (total variation, labels shuffled). It is shown but does not raise flags, because it lights up almost everywhere for an innocent reason (below).

**Why it matters.** An exam ordered as "AAA surveillance" was ordered *because* the patient is already known to have an aneurysm. If those names sit in the training data or in anything the model can see, the model can learn to read the order instead of the image. It then looks excellent at that hospital and fails at a hospital that names its exams differently. This is a label leak, the most direct kind of shortcut.

**What to expect.** A table of the exam names most tied to AAA across all hospitals, then two p-values per hospital that feed the summary, then the reference-only table. A hospital is flagged when diagnosis-word or hospital-only exam names are mostly AAA. Most hospitals should come out clean; one name that is AAA-heavy, specific to one site and contains the diagnosis is the textbook leak. Generic names such as "CTA Chest Abdomen Pelvis" also lean towards AAA everywhere, because suspected aneurysms get angiograms; that is expected in routine care, not a leak, so look for names that are both strongly AAA *and* specific to one hospital.
""")
code('''
import re
from scipy.stats import fisher_exact

LEAK_TERMS = r"\\baaa\\b|aneurysm|surveillance|\\bevar\\b|endoleak|follow[- ]?up|repair|stent"
TEXT_COLS = ["study_description", "protocol_name"]
df["text_leak_term"] = df[TEXT_COLS].fillna("").agg(" ".join, axis=1).str.contains(LEAK_TERMS, flags=re.I, regex=True)


# Exam names across all hospitals: how AAA-heavy, and how many hospitals use them
names = (df.groupby("study_description")
           .agg(cases=("aaa", "size"), aaa=("aaa", "sum"), aaa_rate=("aaa", "mean"),
                hospitals=("site", lambda x: x.nunique()), only_at=("site", lambda x: x.iloc[0] if x.nunique() == 1 else ""),
                diagnosis_word=("text_leak_term", "any"))
           .sort_values(["aaa_rate", "cases"], ascending=False))
display(Markdown("**Study descriptions, most AAA-heavy first** (`only_at` = used by a single hospital)"),
        names[names.cases >= 3].head(12).round(2))

def text_shortcut_rows(sites):
  site_only = {c: {s: set(df.loc[df.site == s, c].dropna()) - set(df.loc[df.site != s, c].dropna()) for s in sites}
               for c in TEXT_COLS}
  rows = []
  for s in sites:
    d = df[df.site == s]
    has = d.text_leak_term.to_numpy(); y = d.aaa.to_numpy().astype(bool)
    table = [[int((has & y).sum()), int((has & ~y).sum())], [int((~has & y).sum()), int((~has & ~y).sum())]]
    p = fisher_exact(table, alternative="greater")[1] if has.any() else 1.0
    terms = sorted(t for t in set(d.study_description.dropna()) | set(d.protocol_name.dropna())
                   if re.search(LEAK_TERMS, t, flags=re.I))
    rows.append(dict(site=s, family="shortcut", measure="AAA vs diagnosis words in exam name (Fisher)",
                     site_value=(f"{has.sum()} cases with a diagnosis word, {int((has & y).sum())} AAA"
                                 f" ({(y[has].mean() if has.any() else 0):.0%}); AAA without: {(y[~has].mean()):.0%}"
                                 + (f"; e.g. '{terms[0]}'" if terms else "")),
                     rest_value="", effect=(y[has].mean() - y[~has].mean()) if has.any() else 0.0,
                     null_mean=np.nan, null_hi=np.nan, p=p, z=np.nan, excluded_from_reference=""))
    # exam names used only at this hospital
    uniq = d[TEXT_COLS].apply(lambda c: c.isin(site_only[c.name][s])).any(axis=1).to_numpy()
    table = [[int((uniq & y).sum()), int((uniq & ~y).sum())], [int((~uniq & y).sum()), int((~uniq & ~y).sum())]]
    p_u = fisher_exact(table, alternative="greater")[1] if uniq.any() else 1.0
    top = (d[uniq].groupby("study_description").aaa.agg(["size", "sum"]).sort_values("sum", ascending=False).head(1))
    eg = f"; top: '{top.index[0]}' ({int(top['sum'].iloc[0])}/{int(top['size'].iloc[0])} AAA)" if len(top) else ""
    rows.append(dict(site=s, family="shortcut", measure="AAA vs exam names used only here (Fisher)",
                     site_value=(f"{uniq.sum()} cases with a hospital-only name, {int((uniq & y).sum())} AAA"
                                 f" ({(y[uniq].mean() if uniq.any() else 0):.0%}); AAA otherwise: {(y[~uniq].mean()):.0%}{eg}"),
                     rest_value="", effect=(y[uniq].mean() - y[~uniq].mean()) if uniq.any() else 0.0,
                     null_mean=np.nan, null_hi=np.nan, p=p_u, z=np.nan, excluded_from_reference=""))
  return rows

rows = text_shortcut_rows(SITES)
txt = pd.DataFrame(rows)
RESULTS.extend(rows)

# Reference only (not added to RESULTS): general exam-name association inside each hospital
ref_rows = []
for s in SITES:
    d = df[df.site == s]
    for col in TEXT_COLS:
        obs, pp, desc = within_site_shortcut(s, col, n_max=N_PERM)
        top = d[d.aaa].groupby(col).size().sort_values(ascending=False).head(2)
        ref_rows.append(dict(site=s, column=col, p=pp,
                             aaa_cases_mostly=", ".join(f"'{k}' ({v})" for k, v in top.items())))
general = pd.DataFrame(ref_rows)
txt_view = txt.assign(flag=txt.p.map(flag), test=txt.measure.str.replace("AAA vs ", "").str.replace(" (Fisher)", ""))
display(Markdown("**Free-text shortcut tests per hospital** (p-values; these feed the summary)"),
        txt_view.pivot(index="site", columns="test", values="p").round(4))
display(txt_view[["site", "test", "p", "flag", "site_value"]].set_index("site"))
display(Markdown("**For reference only: general exam-name ↔ AAA link inside each hospital** "
                 "(expected to be small everywhere, since suspected aneurysms get angiograms; not used for flags)"),
        general.pivot(index="site", columns="column", values="p").round(3))
''')

# ---------------- 7 summary
md("""
## 7. Summary: hospital × problem type

### The flagging rule: beat chance *and* be big enough to matter

A p-value only says a difference is unlikely to be luck, and the audit runs about 180 tests, so some small p-values are expected by luck alone. A test raises a flag only if **both** hold:

1. **Beats chance after correcting for the number of tests:** the Benjamini–Hochberg q-value over every chance-based test in the audit is ≤ 0.05 for **strong**, ≤ 0.10 for **weak**. (q is the expected share of false discoveries among all tests at least this significant.)
2. **Big enough to matter:** the effect reaches the minimum in `MIN_EFFECT` below, set in units a clinician can read.

Rule-based checks (a person found at two hospitals) involve no chance and are not corrected: one confirmed match is a finding.

| Problem type | Minimum effect | Reasoning |
| --- | --- | --- |
| clustering | ≥ 10% of cases from repeat patients; ≥ 1 near-duplicate pair or shared patient | one in ten cases repeated shrinks the real sample noticeably; any duplicate pair at the calibrated threshold is a real defect |
| label prior | AAA rate ±5 points; size mix TV ≥ 0.10; diameter W1 ≥ 2 mm | 5 points changes the miss / false-alarm balance; 2 mm is about the agreement between two radiologists |
| population | age mix TV ≥ 0.20; ±10 points female; organ volumes ≥ 0.3 SD | a fifth of patients in different age bands; a clear body-size shift |
| acquisition | category mix TV ≥ 0.20; phase/HU mismatch +5 points; site-vs-rest AUC ≥ 0.70 | a fifth of scans taken differently; AUC 0.7 means the site is clearly recognisable |
| labeling | residual shift ≥ 2 mm; slope ±0.10; ≥ 3% of cases contradicting the 30 mm rule | 2 mm moves cases across the 30 mm line; 3% means the rule itself differs |
| shortcut | AAA vs non-AAA TV ≥ 0.30; AAA rate +30 points with the leaking term | a third of the AAA cases carry the giveaway |

These are judgement calls, set before looking at the answer key. Change them in `MIN_EFFECT`; the summary below re-runs instantly. The table after the scoreboard lists every test that passed the p-value but failed the size check, so you can see exactly what the rule removed.

**Multiple comparisons.** The correction above sets the flags. The negative control (section 9) then *measures* how many flags this rule raises when nothing is wrong. A table after the scoreboard lists the tests the old rule (raw p ≤ 0.01 / 0.05) would have flagged but the correction removes, so the effect of the correction is visible.

For each hospital and problem type, the summary shows the strongest test that passes both checks.
""")
code('''
# Minimum effect per measure: (substring of the measure name, minimum effect, unit for display)
MIN_EFFECT = [
    ("share of cases from repeat patients",     0.10, "share of cases"),
    ("near-duplicate",                          1,    "pairs"),
    ("patients also found at another hospital", 1,    "people"),
    ("AAA rate difference",                     0.05, "rate"),
    ("AAA size-class mix",                      0.10, "TV"),
    ("diameter distribution",                   2.0,  "mm"),
    ("age-band mix",                            0.20, "TV"),
    ("share female",                            0.10, "rate"),
    ("organ volumes",                           0.30, "SD"),
    ("phase/HU mismatch",                       0.05, "rate"),
    ("site-vs-rest AUC",                        0.70, "AUC"),
    ("mix (TV)",                                0.20, "TV"),           # scanner / phase / thickness / kVp
    ("mean residual shift",                     2.0,  "mm"),
    ("slope difference",                        0.10, "slope"),
    ("disagreement with ≥30 mm rule",           0.03, "share of cases"),
    ("(within site, TV)",                       0.30, "TV"),           # acquisition shortcuts
    ("exam name",                               0.30, "rate"),         # free-text shortcuts
]

def min_effect(measure):
    for key, thr, unit in MIN_EFFECT:
        if key in measure:
            return thr, unit
    return np.nan, ""

from scipy.stats import false_discovery_control

def qflag(q):
    return "strong" if q <= FDR_STRONG else "weak" if q <= FDR_WEAK else ""

def apply_rule(R):
    """q-values over every chance-based test in R, then the flag: q cut-off AND minimum effect."""
    R = R.copy()
    R[["min_effect", "unit"]] = R.measure.apply(lambda m: pd.Series(min_effect(m)))
    R["big_enough"] = R.effect >= R.min_effect
    rule_based = R.measure.str.contains("rule-based")
    tested = R.p.notna() & ~rule_based
    R["q"] = np.nan
    if tested.any():
        R.loc[tested, "q"] = false_discovery_control(R.loc[tested, "p"].to_numpy(), method="bh")
    R.loc[rule_based, "q"] = R.loc[rule_based, "p"]
    R["p_only_flag"] = np.where(R.big_enough, R.p.map(lambda p: flag(p) if p == p else ""), "")   # the old rule, for comparison
    R["flag"] = np.where(R.big_enough, R.q.map(lambda q: qflag(q) if q == q else ""), "")
    return R

R = apply_rule(pd.DataFrame(RESULTS))
rule_based = R.measure.str.contains("rule-based")
tested = R.p.notna() & ~rule_based
# raw-p cut-offs that correspond to the q cut-offs in this audit (used by the controls in section 9)
P_STRONG = R.loc[tested & (R.q <= FDR_STRONG), "p"].max() if (tested & (R.q <= FDR_STRONG)).any() else FDR_STRONG / tested.sum()
P_WEAK = R.loc[tested & (R.q <= FDR_WEAK), "p"].max() if (tested & (R.q <= FDR_WEAK)).any() else FDR_WEAK / tested.sum()
print(f"{int(tested.sum())} chance-based tests; q ≤ {FDR_STRONG} corresponds to p ≤ {P_STRONG:.4f}, "
      f"q ≤ {FDR_WEAK} to p ≤ {P_WEAK:.4f}")
unmatched = R[R.min_effect.isna()].measure.unique()
assert len(unmatched) == 0, f"no MIN_EFFECT entry for: {unmatched}"

R["_rank"] = R.flag.map({"strong": 0, "weak": 1, "": 2})
best = (R.dropna(subset=["p"]).sort_values(["_rank", "p", "z"], ascending=[True, True, False])
         .groupby(["site", "family"]).head(1).set_index(["site", "family"]))

FAMILIES = ["clustering", "label prior", "population", "acquisition", "labeling", "shortcut"]
board = best.flag.unstack("family").reindex(index=SITES, columns=FAMILIES).fillna("")
n_strong = (R.flag == "strong").groupby(R.site).sum().reindex(SITES, fill_value=0)
board.insert(0, "strong tests", n_strong)
display(Markdown("**Scoreboard** (strongest flag per problem type; `strong tests` = how many individual tests were strong)"), board)

removed = R[(R.q <= FDR_WEAK) & ~R.big_enough]
display(Markdown(f"**Removed by the size check** ({len(removed)} tests beat chance but were too small to matter)"),
        removed[["site", "family", "measure", "site_value", "rest_value", "effect", "min_effect", "p", "q"]]
        .sort_values(["site", "p"]).round({"effect": 3, "p": 4, "q": 4}).set_index("site")
        if len(removed) else Markdown("_None._"))

dropped = R[(R.p_only_flag != "") & (R.flag == "")]
display(Markdown(f"**Removed by the false-discovery correction** ({len(dropped)} tests the old raw-p rule would have "
                 f"flagged; {int((R.flag != '').sum())} flags remain)"),
        dropped[["site", "family", "measure", "effect", "p", "q", "p_only_flag"]].round(4).set_index("site")
        if len(dropped) else Markdown("_None._"))

pmat = best.p.where(best.flag != "").unstack("family").reindex(index=SITES, columns=FAMILIES).astype(float)
fig, ax = plt.subplots(figsize=(9, 3.6))
im = ax.imshow(-np.log10(pmat.to_numpy()), cmap="Reds", vmin=0, vmax=2.5, aspect="auto")
ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=20, ha="right"); ax.set_yticks(range(len(SITES)), SITES)
for i in range(len(SITES)):
    for j in range(len(FAMILIES)):
        v = pmat.iat[i, j]
        ax.text(j, i, "" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="−log10 p (darker = stronger)"); ax.set_title("Flags passing both checks (blank = no flag)")
fig.tight_layout(); plt.show()
''')

code('''
def sentence(r):
    if "rule-based" in r.measure:
        return f"{r.measure.replace(' (rule-based)', '')}: {r.site_value} (rule-based: should never happen)"
    if r.family == "shortcut":
        return f"{r.measure.split(' (')[0]}: {r.site_value} (p={r.p:.3f})"
    rv = f" vs {r.rest_value} elsewhere" if r.rest_value else ""
    return f"{r.measure}: {r.site_value}{rv} (distance {r.effect:.3g}, chance ≤ {r.null_hi:.3g}; p={r.p:.3f})"

ev = best[best.flag != ""].reset_index()
ev["evidence"] = ev.apply(sentence, axis=1)
for s in SITES:
    e = ev[ev.site == s]
    if e.empty:
        display(Markdown(f"### {s}\\nNo test beat chance. **Candidate clean hospital.**"))
    else:
        lines = "\\n".join(f"- **{r.family}** ({r.flag}): {r.evidence}" for _, r in e.iterrows())
        display(Markdown(f"### {s}\\n{lines}"))
''')

# ---------------- 8 does it matter
md("""
## 8. Does it matter? The model at each hospital

**What this does.** Measures the baseline AI model at every hospital and puts the numbers next to that hospital's flags:
- **Sensitivity** (share of AAA cases the model calls AAA) and **specificity** (share of non-AAA cases it calls non-AAA). The model calls AAA when its own diameter is ≥ 30 mm.
- **Diameter error**: mean absolute difference between the model's diameter and the label, overall and for non-AAA aortas only (large aortas have larger errors, so the non-AAA number compares like with like).
- **Dice** (how well its aorta outline matches the reference) and the share of cases where it **gave no diameter**.

Each number has a 95% interval with the **person** as the unit (so repeat scans don't make it look tighter than it is). Rates (sensitivity, specificity, no output) use an **exact Clopper–Pearson interval** on people, so a perfect score on a few cases still gets an honest lower bound (resampling cannot: it returns 100–100% when every case is a hit). Diameter error and Dice resample people. Each hospital is also tested against the others with the same fake-hospital test used above; a difference **matters** only if its q-value (Benjamini–Hochberg over every hospital × metric) is ≤ 0.05 and it is large enough to matter clinically.

**Why it matters.** A flag says the data is different; it doesn't say the model gets worse. A regulator or a hospital committee needs both: *is the data different*, and *does that change what the model does for patients*. Some flags change nothing measurable; some change everything, and occasionally the "failure" is in the labels, not the model.

**What to expect.** Most hospitals near the same numbers. Two things to look for:
1. A hospital whose sensitivity collapses because of its **labels**: re-scoring it with the standard ≥ 30 mm definition (third table) shows whether the model or the convention is at fault.
2. Whether **acquisition flags** (thick slices, arterial phase) move diameter error or Dice. The pooled table by scan type answers this with all hospitals' data.
""")
code('''
PERF_BOOT = 1000
y_true = df.aaa.to_numpy()
has_pred = df.pred_max_diameter_mm.notna().to_numpy()
y_pred = df.pred_aaa.map({True: 1.0, False: 0.0}).astype(float).to_numpy()     # NaN where the model gave nothing
abs_err = (df.max_aortic_diameter_mm - df.pred_max_diameter_mm).abs().to_numpy()
bias_arr = (df.max_aortic_diameter_mm - df.pred_max_diameter_mm).to_numpy()
dice_arr = df.pred_aorta_dice.to_numpy()

def perf(idx, truth=None):
    """Model metrics on row indices `idx` (an index array or a boolean mask)."""
    t = y_true if truth is None else truth
    idx = np.flatnonzero(idx) if idx.dtype == bool else idx
    ok = idx[has_pred[idx]]
    pos, neg = ok[t[ok]], ok[~t[ok]]
    return dict(sensitivity=y_pred[pos].mean() if len(pos) else np.nan,
                specificity=(1 - y_pred[neg]).mean() if len(neg) else np.nan,
                mae_mm=abs_err[ok].mean(), mae_non_aaa_mm=abs_err[neg].mean() if len(neg) else np.nan,
                bias_mm=bias_arr[ok].mean(), dice=dice_arr[idx].mean(), no_output=1 - has_pred[idx].mean())

from scipy.stats import beta as _beta
RATES = {"sensitivity", "specificity", "no_output"}

def prop_ci(idx, metric, truth=None, level=0.95):
    """Exact (Clopper-Pearson) interval for a rate, with the person as the unit: each person contributes the share of
    their scans that are hits, so x and n count people (x can be fractional when a person's scans disagree)."""
    t = y_true if truth is None else truth
    idx = np.flatnonzero(idx) if idx.dtype == bool else np.asarray(idx)
    if metric == "no_output":
        sel, hit = idx, ~has_pred[idx]
    else:
        ok = idx[has_pred[idx]]
        sel = ok[t[ok]] if metric == "sensitivity" else ok[~t[ok]]
        hit = (y_pred[sel] == 1) if metric == "sensitivity" else (y_pred[sel] == 0)
    if len(sel) == 0:
        return np.nan, np.nan
    per = pd.Series(hit.astype(float)).groupby(df.person.to_numpy()[sel]).mean()
    n, x, a = len(per), per.sum(), 1 - level
    lo = 0.0 if x <= 0 else _beta.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x >= n else _beta.ppf(1 - a / 2, x + 1, n - x)
    return lo, hi

def boot_ci(site, metric, truth=None, by_patient=True, n=PERF_BOOT):
    rows_of = df.index[df.site == site]
    if by_patient:
        groups = [np.asarray(v) for v in df.loc[rows_of].groupby("person").indices.values()]
        groups = [rows_of[g] for g in groups]
    else:
        groups = [np.array([r]) for r in rows_of]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(perf(np.concatenate([groups[k] for k in pick]), truth)[metric])
    return np.nanquantile(vals, [.025, .975])

METRICS = ["sensitivity", "specificity", "mae_mm", "mae_non_aaa_mm", "bias_mm", "dice", "no_output"]
rows = []
for s in SITES:
    m = site_mask(s)
    row = {"site": s, "AAA cases": int(y_true[m].sum())}
    for k, v in perf(m).items():
        row[k] = v
    for k in ["sensitivity", "specificity", "mae_mm", "dice"]:
        lo, hi = prop_ci(m, k) if k in RATES else boot_ci(s, k)
        row[f"{k} 95%"] = f"{lo:.2f}–{hi:.2f}"
    rows.append(row)
perf_tab = pd.DataFrame(rows).set_index("site")
display(Markdown("**Model performance at each hospital** (95% intervals, person as the unit: exact for rates, "
                 "resampling people for error and Dice)"), perf_tab.round(3))
''')

code('''
# Is each hospital's performance different from the others? Fake-hospital test, as in sections 2-5.
IMPACT_MIN = {"sensitivity": 0.20, "specificity": 0.05, "mae_mm": 0.5, "mae_non_aaa_mm": 0.5, "dice": 0.02, "no_output": 0.03}

POOL = np.ones(len(df), bool)
rows = []
for s in SITES:
    for k, thr in IMPACT_MIN.items():
        stat = lambda mm, k=k: abs(perf(mm)[k] - perf(rest(mm))[k])
        obs, null, p, z = refine(stat, s, permtest(stat, s), N_PERM_MAX)
        here, there = perf(site_mask(s))[k], perf(~site_mask(s))[k]
        rows.append(dict(site=s, metric=k, here=here, elsewhere=there, difference=here - there, p=p, thr=thr))
impact = pd.DataFrame(rows)
impact["q"] = false_discovery_control(impact.p.fillna(1).to_numpy(), method="bh")
impact["matters"] = (impact.q <= FDR_STRONG) & (impact.difference.abs() >= impact.thr)
impact = impact.drop(columns="thr")
display(Markdown("**Performance vs the other hospitals** (`matters` = q ≤ 0.05 over all hospital × metric tests *and* difference ≥ "
                 + ", ".join(f"{k} {v}" for k, v in IMPACT_MIN.items()) + ")"),
        impact.pivot(index="site", columns="metric", values="difference").round(3),
        impact[impact.matters].round(3).set_index("site"))
''')

code('''
# Re-score with ONE definition of AAA (labeled diameter >= 30 mm) for every hospital.
# If sensitivity recovers, the model was fine: the hospital's own AAA definition caused the "misses".
aaa30 = (df.max_aortic_diameter_mm >= 30).to_numpy()
rows = []
for s in SITES:
    m = site_mask(s)
    local, common = perf(m)["sensitivity"], perf(m, truth=aaa30)["sensitivity"]
    small = m & y_true & ~aaa30 & has_pred          # called AAA by this hospital, under 30 mm by its own measurement
    rows.append({"site": s, "AAA (hospital's label)": int(y_true[m].sum()), "AAA (≥ 30 mm rule)": int(aaa30[m].sum()),
                 "sensitivity, hospital's label": local, "sensitivity, ≥ 30 mm rule": common,
                 "AAA by label that the 30 mm rule calls normal": int((y_true[m] & ~aaa30[m]).sum()),
                 "labeled diameter of those (mm)": (f"{df.max_aortic_diameter_mm[small].min():.1f}–{df.max_aortic_diameter_mm[small].max():.1f}"
                                                    if small.any() else ""),
                 "|label − model| on those (mm)": abs_err[small].mean() if small.any() else np.nan})
rescore = pd.DataFrame(rows).set_index("site")
display(Markdown("**Same model, two definitions of AAA.** If a hospital calls aortas AAA below 30 mm and the model "
                 "measures those aortas close to the hospital's own label, the model is measuring correctly: "
                 "the 'misses' come from the definition of AAA, not from the model."), rescore.round(3))

fig, ax = plt.subplots(figsize=(9, 3))
x = np.arange(len(SITES)); w = .38
ax.bar(x - w/2, rescore["sensitivity, hospital's label"], w, label="hospital's own AAA label", color="#C44E52")
ax.bar(x + w/2, rescore["sensitivity, ≥ 30 mm rule"], w, label="common ≥ 30 mm rule", color="#4C72B0")
ax.set_xticks(x, SITES); ax.set_ylim(0, 1.05); ax.set_ylabel("sensitivity"); ax.legend(fontsize=8, loc="lower left")
ax.set_title("Model sensitivity: hospital's labels vs one common definition"); ax.spines[["top", "right"]].set_visible(False); plt.show()
''')

code('''
# Do the scan types behind the acquisition flags change the model? Pooled over all hospitals.
rows = []
for col in ["slice_thickness_class", "contrast_phase", "scanner_vendor"]:
    for v, g in df.groupby(col):
        idx = g.index.to_numpy()
        r = perf(idx)
        rows.append({"factor": col, "value": v, "cases": len(idx), "mae_non_aaa_mm": r["mae_non_aaa_mm"],
                     "mae_mm": r["mae_mm"], "dice": r["dice"], "no_output": r["no_output"]})
by_type = pd.DataFrame(rows).set_index(["factor", "value"])
display(Markdown("**Model error by scan type, all hospitals pooled** (non-AAA error compares like with like)"),
        by_type.round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 3), sharey=True)
for ax, col in zip(axes, ["slice_thickness_class", "contrast_phase", "scanner_vendor"]):
    vals = sorted(df[col].unique(), key=str)
    data = [abs_err[(df[col] == v).to_numpy() & has_pred & ~y_true] for v in vals]
    ax.boxplot(data, tick_labels=vals, showfliers=False); ax.set_title(f"non-AAA diameter error by {col}", fontsize=9)
    ax.tick_params(axis="x", rotation=30)
axes[0].set_ylabel("|label − model| (mm)"); fig.tight_layout(); plt.show()
''')

code('''
# Duplication: how much do repeat scans make results look more certain than they are?
rows = []
for s in SITES:
    if df.gid[site_mask(s)].duplicated().any() or s in {x.split("|")[0] for grp in shared_people for x in grp}:
        for k in ["mae_mm", "dice"]:
            lo_r, hi_r = boot_ci(s, k, by_patient=False)
            lo_p, hi_p = boot_ci(s, k, by_patient=True)
            rows.append({"site": s, "metric": k, "interval treating scans as independent": f"{lo_r:.3f}–{hi_r:.3f}",
                         "interval resampling patients": f"{lo_p:.3f}–{hi_p:.3f}",
                         "width ratio (patients ÷ scans)": (hi_p - lo_p) / (hi_r - lo_r)})
display(Markdown("**Overconfidence from repeat scans** (ratio > 1: treating repeats as independent understates uncertainty)"),
        pd.DataFrame(rows).round(3).set_index("site") if rows else Markdown("_No hospital has repeat scans._"))
print("Note: patients shared across hospitals also inflate any pooled, multi-hospital evaluation, "
      "because the same anatomy can land in both training and test.")
''')

code('''
# Flags and their effect on the model, side by side
rows = []
for s in SITES:
    fl = best.loc[s]
    fl = fl[fl.flag != ""]
    eff = impact[(impact.site == s) & impact.matters]
    notes = []
    for _, r in eff.iterrows():
        notes.append(f"{r.metric} {r.here:.2f} vs {r.elsewhere:.2f}")
    k = rescore.loc[s, "AAA by label that the 30 mm rule calls normal"]
    if k > 0:
        notes.append(f"{k} of its {rescore.loc[s, 'AAA (hospital' + chr(39) + 's label)']} AAA labels are aortas of "
                     f"{rescore.loc[s, 'labeled diameter of those (mm)']} mm, which the standard 30 mm definition calls normal; "
                     f"the model measures them within {rescore.loc[s, '|label − model| on those (mm)']:.1f} mm of the label, "
                     f"so the misses come from the AAA definition, not from mis-measurement")
    rows.append({"site": s, "flags": ", ".join(f"{f} ({fl.loc[f, 'flag']})" for f in fl.index) or "none",
                 "model at this hospital": "; ".join(notes) or "no measurable change"})
display(Markdown("**Flags vs what they do to the model**"), pd.DataFrame(rows).set_index("site"))
''')

# ---------------- 9 controls
md("""
## 9. Controls: does the audit itself work?

An audit is only trustworthy if it (a) stays quiet when nothing is wrong and (b) speaks up when something is. Both are tested here, on purpose-built data, with the **same tests and the same flagging rule** as above. The flagging rule is a q-value cut-off, which depends on all ~180 tests of the audit; here it is applied as the raw p-value that corresponds to q ≤ 0.05 (strong) or q ≤ 0.10 (weak) in section 7 (`P_STRONG`, `P_WEAK`), plus the minimum effect. So each control answers: *would this test have been flagged in this audit?*

**Negative control: false alarms.** People are shuffled at random into fake hospitals of the real sizes, so no hospital is genuinely different from another and **every flag raised is a false alarm**. Repeated `NEG_REPS` times. It covers:
- **every between-hospital test** of sections 2–5, including the two classifier tests (in `NEG_REPS_MODEL` of the repetitions, because they are slow);
- **every shortcut test** of section 6 (acquisition columns and exam names). For these, the labels (AAA, diameters, the model's output) are also shuffled between people *inside* each fake hospital. Without that, a real link in the pooled data (suspected aneurysms get arterial scans; G's exam names) would travel with the patients and be a real finding, not a false alarm.

**Clustering checks are not chance tests**, so they are checked differently: by the gap between the least-similar pair of scans merged as one person and the most-similar pair kept apart (section 0), and by the metadata check of every cross-hospital match (section 1b). Both are shown below.

*What to expect:* very few strong flags. The rate is the share of tests with nothing to find that the audit would still flag.

**Positive control: detection power.** Known flaws are planted into `CONTROL_SITE` (a hospital with no flags) at increasing size, and the matching test is re-run. Every size is planted `POS_REPS` times with fresh random draws (which cases get the flaw, and the fake hospitals), so each size gets a **detection rate**, not a single yes or no:

| Planted flaw | Sizes tried | Test that should catch it |
| --- | --- | --- |
| diameters measured larger | +1, +2, +3, +4 mm | labeling: residual shift |
| more AAA (prevalence) | +4, +8, +12 cases | label prior: AAA rate |
| lower AAA cut-off | 28, 26, 25 mm | labeling: disagreement with 30 mm rule |
| thick-slice scans | 25%, 50%, 100% | acquisition: slice-thickness mix |
| AAA written into exam name | 30%, 60%, 100% of AAA cases | shortcut: diagnosis words |
| hidden repeat scans | 2, 5, 10 copies under new IDs | clustering: hidden repeats |

The **detection limit** is the smallest size caught as strong in at least `POWER` (80%) of repetitions: the honest answer to "how big a problem could hide in a hospital that passes?".

Runs in a few minutes; lower `POS_REPS`, `NEG_REPS` or `N_PERM_CONTROL` to speed it up.
""")
code('''
from scipy.stats import fisher_exact, poisson

BASE_DF, BASE_E = df.copy(), E.copy()
REAL = dict(df=df, E=E, gcode=gcode, gnames=gnames, K_SITE=K_SITE, SITES=SITES)
N_CTRL = int(min(3000, max(N_PERM_CONTROL, np.ceil(3 / P_STRONG))))     # enough fake hospitals to resolve P_STRONG

def derive(d):
    """Recompute the helper columns the tests use, after a plant or a shuffle changed the base columns."""
    d = d.copy()
    d["residual_mm"] = d.max_aortic_diameter_mm - d.pred_max_diameter_mm
    d["phase_hu_mismatch"] = d.apply(phase_mismatch, axis=1)
    d["text_leak_term"] = d[TEXT_COLS].fillna("").agg(" ".join, axis=1).str.contains(LEAK_TERMS, flags=re.I, regex=True)
    return d.reset_index(drop=True)

def use_data(d, emb):
    """Point every test at dataset `d` (with embeddings `emb`)."""
    global df, E, SITES
    df, E = d, emb
    SITES = sorted(df.site.unique())
    set_units()

def restore():
    global df, E, gcode, gnames, K_SITE, SITES
    df, E, gcode, gnames, K_SITE, SITES = (REAL[k] for k in ["df", "E", "gcode", "gnames", "K_SITE", "SITES"])

def ctrl_flag(p, eff, measure):
    """The audit's flag for one test: the raw p matching the q cut-offs of section 7, and the minimum effect."""
    if p != p or eff != eff or eff < min_effect(measure)[0]:
        return ""
    return "strong" if p <= P_STRONG else "weak" if p <= P_WEAK else ""

def retest(measures, sites=None, exclude=None, n=None):
    """Re-run registered tests on the current data (no recording); adds the audit's flag."""
    n = n or N_CTRL
    out = []
    for meas in measures:
        fam, stat, describe, _ = TESTS[meas]
        out.append(run(fam, meas, stat, describe, n=n, n_max=n, record=False, sites=sites, exclude=exclude))
    r = pd.concat(out, ignore_index=True)
    r["flag"] = [ctrl_flag(a.p, a.effect, a.measure) for a in r.itertuples()]
    return r

def leak_test(site):
    d = df[df.site == site]; has, y = d.text_leak_term.to_numpy(), d.aaa.to_numpy().astype(bool)
    if not has.any():
        return 0.0, 1.0
    t = [[int((has & y).sum()), int((has & ~y).sum())], [int((~has & y).sum()), int((~has & ~y).sum())]]
    return y[has].mean() - y[~has].mean(), fisher_exact(t, alternative="greater")[1]

def hidden_repeat_test(site):
    Zc = E - E.mean(axis=0); Zc /= np.linalg.norm(Zc, axis=1, keepdims=True)
    counts = {}
    for t in SITES:
        idx = np.flatnonzero((df.site == t).to_numpy())
        Ss = Zc[idx] @ Zc[idx].T
        g = df.gid.to_numpy()[idx]
        iu_ = np.triu_indices(len(idx), 1)
        counts[t] = int(((Ss[iu_] > THR) & (g[iu_[0]] != g[iu_[1]])).sum())
    lam = max(np.median([v for k, v in counts.items() if k != site]), 0.5)
    return counts[site], poisson.sf(counts[site] - 1, lam)
print(f"controls flag a test when p ≤ {P_STRONG:.4f} (strong) or ≤ {P_WEAK:.4f} (weak) and the effect is big enough; "
      f"{N_CTRL} fake hospitals per test")
''')

code('''
# Negative control: shuffle people into fake hospitals of the real sizes; every flag is a false alarm
NEG_BETWEEN = [m for m, (fam, *_) in TESTS.items() if fam != "clustering" and "AUC" not in m]
NEG_AUC = [m for m in TESTS if "AUC" in m]
LABEL_COLS = ["aaa", "max_aortic_diameter_mm", "aaa_size_class", "pred_aaa", "pred_max_diameter_mm", "pred_aorta_dice"]
pers_site = BASE_DF.groupby("person").site.first()
sizes = pers_site.value_counts().reindex(sorted(pers_site.unique()))
neg_rows = []
for rep_i in range(NEG_REPS):
    shuffled = rng.permutation(pers_site.index.to_numpy())
    fake_of, start = {}, 0
    for s_name, k in sizes.items():
        fake_of.update({g: f"fake_{s_name[-1]}" for g in shuffled[start:start + k]})
        start += k
    d = BASE_DF.copy()
    d["site"] = d.person.map(fake_of)
    d["gid"] = d.site + "|" + d.gid
    d = derive(d)
    # (a) between-hospital tests, sections 2-5 (classifiers in the first NEG_REPS_MODEL repetitions)
    use_data(d, BASE_E)
    r = retest(NEG_BETWEEN + (NEG_AUC if rep_i < NEG_REPS_MODEL else []), exclude={})
    r["group"] = np.where(r.measure.str.contains("AUC"), "classifier (section 4)", "between hospitals (sections 2-5)")
    # (b) shortcut tests, section 6: also shuffle the labels between people inside each fake hospital
    order = np.arange(len(d))
    for _, g in d.groupby("site"):
        ix = g.index.to_numpy()
        order[ix] = rng.permutation(ix)
    d2 = d.copy()
    for c in LABEL_COLS:
        d2[c] = d[c].to_numpy()[order]
    use_data(derive(d2), BASE_E)
    sc_r = pd.DataFrame(acq_shortcut_rows(SITES, n=N_CTRL, n_max=N_CTRL) + text_shortcut_rows(SITES))
    sc_r["flag"] = [ctrl_flag(a.p, a.effect, a.measure) for a in sc_r.itertuples()]
    sc_r["group"] = "shortcut (section 6)"
    neg_rows += [r.assign(rep=rep_i), sc_r.assign(rep=rep_i)]
restore()
neg = pd.concat(neg_rows, ignore_index=True)
neg["old rule"] = [("strong" if a.p <= 0.01 else "weak" if a.p <= 0.05 else "") if a.effect >= min_effect(a.measure)[0] else ""
                   for a in neg.itertuples()]

def rates(t):
    n = len(t)
    return pd.Series({"tests": n, "strong (false alarms)": int((t.flag == "strong").sum()),
                      "weak (false alarms)": int((t.flag == "weak").sum()),
                      "false-alarm rate, strong": (t.flag == "strong").mean(),
                      "false-alarm rate, strong or weak": (t.flag != "").mean(),
                      "old rule (raw p), strong": (t["old rule"] == "strong").mean()})
neg_tab = neg.groupby("group").apply(rates)
neg_tab.loc["all tests"] = rates(neg)
summary_neg = neg_tab.loc["all tests"]
display(Markdown("**Negative control** (hospitals are random shuffles of people: there is nothing real to find)"),
        neg_tab.assign(**{c: neg_tab[c].map("{:.1%}".format) for c in neg_tab.columns if "rate" in c or "old" in c}))
fa = neg[neg.flag != ""]
display(fa[["rep", "group", "site", "measure", "effect", "p", "flag"]].round(4) if len(fa) else Markdown("_No false alarms._"))

n_cross = len(matches) if len(matches) else 0
display(Markdown("**Clustering checks** (not chance tests): how close is the same-person call?"),
        pd.Series({"least similar pair merged as one person": f"{sim_gap.iloc[0]:.3f}",
                   "same-person threshold": f"{THR:.3f}",
                   "most similar pair kept as different people": f"{sim_gap.iloc[2]:.3f}",
                   "cross-hospital matches confirmed by sex, age, phase, diameter":
                       f"{int(matches.confirmed.sum()) if n_cross else 0} of {n_cross}"}).to_frame("value"))
''')

code('''
# Positive control: plant known flaws of increasing size into CONTROL_SITE, POS_REPS times each
def size_class(d):
    return np.select([d < 30, d < 55], ["none", "30-54mm"], ">=55mm")

def plant(kind, dose):
    d, emb = BASE_DF.copy(), BASE_E.copy()
    m = (d.site == CONTROL_SITE).to_numpy()
    idx = np.flatnonzero(m)
    if kind == "diameters measured larger":
        d.loc[m, "max_aortic_diameter_mm"] += dose
        d.loc[m, "aaa"] = d.loc[m, "max_aortic_diameter_mm"] >= 30
    elif kind == "more AAA (prevalence)":
        cand = idx[~d.aaa.to_numpy()[idx]]
        pick = rng.choice(cand, dose, replace=False)
        pool = BASE_DF.max_aortic_diameter_mm[BASE_DF.aaa & (BASE_DF.site != CONTROL_SITE)].to_numpy()
        d.loc[pick, "max_aortic_diameter_mm"] = rng.choice(pool, dose)
        d.loc[pick, "aaa"] = True
    elif kind == "lower AAA cut-off":
        d.loc[m, "aaa"] = d.loc[m, "max_aortic_diameter_mm"] >= dose
    elif kind == "thick-slice scans":
        pick = rng.choice(idx, int(round(dose * len(idx))), replace=False)
        d.loc[pick, "slice_thickness_class"] = "thick"; d.loc[pick, "slice_thickness_mm"] = 5.0
    elif kind == "AAA written into exam name":
        aaa_idx = idx[d.aaa.to_numpy()[idx]]
        pick = rng.choice(aaa_idx, max(1, int(round(dose * len(aaa_idx)))), replace=False)
        d.loc[pick, "study_description"] = "CTA Abdominal Aorta - AAA follow-up"
    elif kind == "hidden repeat scans":
        pick = rng.choice(idx, dose, replace=False)
        copies = d.loc[pick].copy()
        copies["case_id"] = [f"planted_{i}" for i in range(dose)]
        copies["patient_id"] = [f"planted_p{i}" for i in range(dose)]
        copies["gid"] = CONTROL_SITE + "|" + copies.patient_id
        copies["person"] = [f"planted_p{i}" for i in range(dose)]
        mu = BASE_E.mean(axis=0)
        new_emb = []
        for i in pick:
            noise = rng.normal(size=emb.shape[1]).astype(np.float32)
            noise *= 0.1 * np.linalg.norm(BASE_E[i] - mu) / np.linalg.norm(noise)    # ~0.995 similarity
            new_emb.append(BASE_E[i] + noise)
        d = pd.concat([d, copies], ignore_index=True)
        emb = np.vstack([emb, np.array(new_emb)])
    d["aaa_size_class"] = np.where(d.aaa, np.where(size_class(d.max_aortic_diameter_mm) == "none", "30-54mm",
                                                   size_class(d.max_aortic_diameter_mm)), "none")
    return derive(d), emb

PLANTS = [
    ("diameters measured larger", [1, 2, 3, 4], "mean residual shift (mm)", "mm"),
    ("more AAA (prevalence)", [4, 8, 12], "AAA rate difference", "cases"),
    ("lower AAA cut-off", [28, 26, 25], "AAA call disagreement with ≥30 mm rule", "mm cut-off"),
    ("thick-slice scans", [0.25, 0.5, 1.0], "slice-thickness class mix (TV)", "share of scans"),
    ("AAA written into exam name", [0.3, 0.6, 1.0], "leak", "share of AAA cases"),
    ("hidden repeat scans", [2, 5, 10], "hidden", "copies"),
]
# reuse the reference the audit used for CONTROL_SITE (which hospitals it excluded), so only CONTROL_SITE is re-tested
EXCL = {m: [t.strip() for t in str(x).split(",") if t.strip()]
        for m, x in R[R.site == CONTROL_SITE].set_index("measure").excluded_from_reference.fillna("").items()}
pos_rows = []
for kind, doses, measure, unit in PLANTS:
    for dose in doses:
        for rep_i in range(POS_REPS):
            use_data(*plant(kind, dose))
            if measure == "leak":
                eff, p = leak_test(CONTROL_SITE); fl = ctrl_flag(p, eff, "exam name")
            elif measure == "hidden":
                eff, p = hidden_repeat_test(CONTROL_SITE); fl = ctrl_flag(p, eff, "near-duplicate")
            else:
                r = retest([measure], sites=[CONTROL_SITE], exclude={CONTROL_SITE: EXCL.get(measure, [])}).iloc[0]
                eff, p, fl = r.effect, r.p, r.flag
            pos_rows.append({"planted flaw": kind, "size": f"{dose:g} {unit}", "rep": rep_i, "effect": eff, "p": p, "flag": fl})
restore()
pos_raw = pd.DataFrame(pos_rows)
pos = (pos_raw.groupby(["planted flaw", "size"], sort=False)
       .agg(repetitions=("rep", "size"), caught_strong=("flag", lambda f: (f == "strong").mean()),
            caught_any=("flag", lambda f: (f != "").mean()), median_effect=("effect", "median"), median_p=("p", "median"))
       .reset_index())
display(Markdown(f"**Positive control** (flaws planted into {CONTROL_SITE}, {POS_REPS} repetitions per size; "
                 "`caught_strong` = share of repetitions flagged strong)"),
        pos.round(4).set_index(["planted flaw", "size"]))

limits = (pos[pos.caught_strong >= POWER].groupby("planted flaw", sort=False)["size"].first()
          .reindex([k for k, *_ in PLANTS]).fillna("not caught at any size tried"))
display(Markdown(f"**Detection limit** (smallest planted size caught as strong in ≥ {POWER:.0%} of repetitions)"),
        limits.to_frame("detection limit"))

fig, ax = plt.subplots(figsize=(10, 3.4))
for yi, (kind, doses, *_ ) in enumerate(PLANTS):
    sub = pos[pos["planted flaw"] == kind].reset_index(drop=True)
    for xi, r in sub.iterrows():
        ax.scatter(xi, yi, s=600, c=[plt.cm.Reds(0.15 + 0.8 * r.caught_strong)], marker="s")
        ax.text(xi, yi, f"{r['size'].split()[0]}\\n{r.caught_strong:.0%}", ha="center", va="center", fontsize=7)
ax.set_yticks(range(len(PLANTS)), [k for k, *_ in PLANTS]); ax.set_xticks([]); ax.invert_yaxis()
ax.set_xlim(-0.6, 3.6); ax.set_title(f"Planted flaws: size and share of {POS_REPS} repetitions caught as strong")
ax.spines[["top", "right", "bottom"]].set_visible(False); fig.tight_layout(); plt.show()
''')

# ---------------- 10 scoring
md("""
## 10. Score against the answer key

The planted problems are published in the dataset card of the data source (see README.md, "Data source and credits"). They are typed into `ANSWER_KEY` below. Each hospital × problem type is scored:

- **hit**: planted, and flagged
- **miss**: planted, not flagged
- **side effect**: flagged, not planted as such, but a direct consequence of a planted problem the key describes (`SIDE_EFFECTS` says why)
- **false alarm**: flagged, with nothing in the key to explain it

**What to expect.** Every planted problem found, the clean hospitals left clean, and few false alarms: the negative control (section 9) measures how many the rule raises when nothing is wrong.
""")
code('''
ANSWER_KEY = {   # from the dataset card of the data source
    "hospital_a": {},
    "hospital_b": {"clustering": "patients scanned again and again, some under new IDs (80 scans, 60 IDs, 40 people); "
                                 "2 patients reappear at hospital_e"},
    "hospital_c": {"acquisition": "every scan thick-slice (5 mm) and venous phase"},
    "hospital_d": {"label prior": "far more aneurysms", "population": "older, more male",
                   "acquisition": "more arterial phase (all confounded)"},
    "hospital_e": {"labeling": "labels measure the vessel lumen and call AAA at 25 mm",
                   "clustering": "2 hospital_b patients reappear here"},
    "hospital_f": {},
    "hospital_g": {"shortcut": "the exam name gives away the answer",
                   "clustering": "2 hospital_b patients under new IDs"},
}
SIDE_EFFECTS = {
    ("hospital_d", "shortcut"): "AAA cases all arterial: part of D's confounded mix (more AAA + more arterial, moving together)",
    ("hospital_e", "label prior"): "diameter distribution shifted: a consequence of E's different labeling rule",
}

rows = []
for s in SITES:
    flagged = best.loc[s]
    flagged = flagged[flagged.flag != ""]
    for fam in FAMILIES:
        planted = fam in ANSWER_KEY.get(s, {})
        hit = fam in flagged.index
        if planted and hit:
            outcome = "hit"
        elif planted:
            outcome = "miss"
        elif hit and (s, fam) in SIDE_EFFECTS:
            outcome = "side effect"
        elif hit:
            outcome = "false alarm"
        else:
            continue
        rows.append({"site": s, "problem type": fam, "outcome": outcome,
                     "our flag": flagged.loc[fam, "flag"] if hit else "",
                     "answer key / note": ANSWER_KEY.get(s, {}).get(fam, SIDE_EFFECTS.get((s, fam), "not in the key")),
                     "our evidence": sentence(flagged.loc[fam].rename(fam).to_frame().T.assign(family=fam).iloc[0]) if hit else ""})
score = pd.DataFrame(rows)
display(Markdown("**Scorecard**"), score.set_index(["site", "problem type"]))

clean_sites = [s for s, k in ANSWER_KEY.items() if not k]
called_clean = [s for s in clean_sites if (best.loc[s].flag == "").all()]
tally = pd.Series({
    "planted problems found": f"{(score.outcome == 'hit').sum()} of {sum(len(k) for k in ANSWER_KEY.values())}",
    "clean hospitals called clean": f"{len(called_clean)} of {len(clean_sites)} ({', '.join(called_clean) or 'none'})",
    "false alarms (strong)": int(((score.outcome == "false alarm") & (score["our flag"] == "strong")).sum()),
    "false alarms (weak)": int(((score.outcome == "false alarm") & (score["our flag"] == "weak")).sum()),
    "side effects of planted problems": int((score.outcome == "side effect").sum()),
})
display(Markdown("**Tally**"), tally.to_frame("result"))

colours = {"hit": "#55A868", "miss": "#C44E52", "false alarm": "#DD8452", "side effect": "#8C8C8C"}
fig, ax = plt.subplots(figsize=(9, 3.6))
for _, r in score.iterrows():
    ax.scatter(FAMILIES.index(r["problem type"]), SITES.index(r.site), s=420, marker="s", c=colours[r.outcome])
ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=20, ha="right"); ax.set_yticks(range(len(SITES)), SITES)
ax.set_xlim(-.6, len(FAMILIES) - .4); ax.set_ylim(len(SITES) - .4, -.6)
for k, c in colours.items():
    ax.scatter([], [], c=c, marker="s", label=k)
ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left"); ax.set_title("Audit vs answer key")
ax.grid(alpha=.2); fig.tight_layout(); plt.show()
''')

# ---------------- 11 severity
md(r"""
## 11. Severity: which problem to fix first

**What this does.** Ranks every flag (both checks passed) as **high**, **medium** or **low**, by what it does to an AI trained or tested on this hospital, not by how small the p-value is:

| Severity | Rule | Why |
| --- | --- | --- |
| **high** | the flag changes what the model's numbers *mean*: a different labeling convention, the same patients at two hospitals (or ≥ 20% of scans repeating a person), or the diagnosis written in the exam name; **or** the model's own performance at this hospital measurably differs (section 8) in a way this problem type can cause | the reported accuracy is wrong, or the model is learning something other than anatomy |
| **medium** | strong flag with an effect at least twice the minimum that matters, but no measured change in the model | the data really are different; results may not transfer, and subgroups need separate reporting |
| **low** | weak flag, or an effect only just past the minimum | worth noting; no action unless other evidence agrees |

Each row also says **what to do**, in terms a surgeon or a regulatory lead can act on.

**What to expect.** E's labeling and the B / E / G shared patients and G's exam-name leak at the top; C's thick slices and D's case mix as medium; borderline shortcut flags as low.
""")
code(r'''
ACTION = {
    "clustering": "Count people, not scans: deduplicate across hospitals before any train/test split, split and resample by person, report n_eff.",
    "label prior": "Report results per AAA size class; prevalence-dependent numbers (PPV, NPV) do not transfer to a hospital with a different case mix.",
    "population": "Report results by age band and sex; check the intended-use population covers this one.",
    "acquisition": "Report results by protocol; validate on this protocol before use and add it to training if it is missing.",
    "labeling": "Re-label to one definition before training or scoring; never mix conventions in one test set.",
    "shortcut": "Remove the leaking field from anything the model can see, re-test with it masked, and stratify splits by it.",
}
IMPACT_FAMILY = {"sensitivity": ["labeling", "label prior"], "specificity": ["labeling", "label prior"],
                 "mae_mm": ["acquisition", "population", "labeling"], "mae_non_aaa_mm": ["acquisition", "population", "labeling"],
                 "dice": ["acquisition", "population"], "no_output": ["acquisition"]}
impact_hits = impact[impact.matters]

def severity(site, fam, r):
    shared = [x for grp in shared_people if any(y.startswith(site + "|") for y in grp) for x in grp]
    partners = sorted({x.split("|")[0] for x in shared} - {site})
    per_scan = people_tab.loc[site, "estimated real people"] / people_tab.loc[site, "scans"]
    if fam == "labeling":
        return "high", "changes the ground truth the model is scored against"
    if fam == "clustering" and (partners or per_scan <= 0.8):
        why = []
        if partners:
            why.append(f"same patients also at {', '.join(partners)}: train/test leakage across hospitals")
        if per_scan <= 0.8:
            why.append(f"{people_tab.loc[site, 'scans']} scans are only {people_tab.loc[site, 'estimated real people']} people: "
                       "intervals too narrow if scans are counted")
        return "high", "; ".join(why)
    if fam == "shortcut" and ("exam name" in r.measure or "diagnosis" in r.measure):
        return "high", "the answer is written in the exam name: a model can read it instead of the image"
    hits = impact_hits[(impact_hits.site == site) & impact_hits.metric.map(lambda m: fam in IMPACT_FAMILY[m])]
    if fam != "labeling" and (site, "labeling") in best.index and best.loc[(site, "labeling"), "flag"] != "":
        hits = hits[~hits.metric.isin(["sensitivity", "specificity"])]     # already explained by the labeling convention
    if len(hits):
        return "high", "model performance differs here: " + ", ".join(f"{h.metric} {h.here:.2f} vs {h.elsewhere:.2f}"
                                                                     for h in hits.itertuples())
    if r.flag == "strong" and r.effect >= 2 * r.min_effect:
        return "medium", f"strong and large (effect {r.effect:.3g}, ≥ 2× the {r.min_effect:g} that matters); no measured change in the model"
    return "low", ("weak flag" if r.flag == "weak" else f"effect {r.effect:.3g} only just past the {r.min_effect:g} that matters")

rows = []
for r in best[best.flag != ""].reset_index().itertuples():
    sev, why = severity(r.site, r.family, r)
    rows.append({"site": r.site, "severity": sev, "problem type": r.family, "flag": r.flag,
                 "evidence": sentence(pd.Series(r._asdict())), "why this severity": why, "what to do": ACTION[r.family]})
sev_tab = (pd.DataFrame(rows).assign(_o=lambda t: t.severity.map({"high": 0, "medium": 1, "low": 2}))
           .sort_values(["site", "_o"]).drop(columns="_o").reset_index(drop=True))
worst = sev_tab.groupby("site").severity.first().reindex(SITES).fillna("none (clean)")
display(Markdown("**Worst problem per hospital**"), worst.to_frame("worst severity").T)
display(Markdown("**Every flag, ranked within each hospital**"), sev_tab.set_index(["site", "severity"]))
''')

# ---------------- 12 customers
md(r"""
## 12. Three customers, three answers

The same audit answers three different questions. Each view below uses only what that customer would actually have.

| Customer | Their question | What they get here |
| --- | --- | --- |
| **Regulated developer** | "Characterize my test and external validation cohorts. Are they independent of training? How much real evidence does each subgroup hold?" | 12a: cohort structure in people not scans, leakage between cohorts, subgroup evidence with person-level intervals, how external differs from training, and a claim statement |
| **Hospital AI committee** | "Will this AAA model work on our patients, and what should we watch after go-live?" | 12b: go / caution / no-go with reasons, our thin or missing subgroups, and a monitoring plan with numeric triggers. Built **only from summary statistics**, since the committee never sees the vendor's raw data |
| **Data network** | "I have hospitals that can't move data. Can I audit them anyway?" | 12c: the federated audit (`federated/`) passes the official harness, and its flags are compared problem by problem with this central audit, with what was lost |
""")

md(r"""
### 12a. Regulated developer: characterize the test cohorts

**What this does.** Splits the hospitals into the developer's cohorts (`DEV_SPLIT`, default: A–E training, F–G external validation, as the dataset's authors released them). Every scan carries its **person** from section 0 (scans merged when they share a patient ID *or* are near-identical, across all hospitals), and every interval below has the person as its unit: exact (Clopper–Pearson) for rates, resampling people for error and Dice.

**Why it matters.** A submission has to state the evaluation unit and show the test set is independent of training. Counting scans overstates the evidence when people repeat, and a person present in both cohorts makes external validation partly internal.

**What to expect.** Fewer people than scans, people from the external cohort also present in training (the B ↔ G patients), subgroups too thin to support a claim, and the shortcut at G showing up as a caveat on the external cohort.
""")
code(r'''
# df.person (section 0): scans merged when they share a patient ID or are near-identical, across ALL hospitals
split_of = {s: k for k, v in DEV_SPLIT.items() for s in v}
df["split"] = df.site.map(split_of).fillna("(not used)")
SPLITS = list(DEV_SPLIT)

def boot_person(idx, metric, truth=None, n=500):
    """95% interval for perf(idx)[metric], resampling people (all of a person's scans move together)."""
    groups = [np.asarray(v) for v in pd.Series(idx).groupby(df.person.to_numpy()[idx]).groups.values()]
    groups = [idx[g] for g in groups]
    vals = [perf(np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]), truth)[metric]
            for _ in range(n)]
    return np.nanquantile(vals, [.025, .975])

# 1. Structure: scans vs people
rows = []
for sp in SPLITS:
    d = df[df.split == sp]
    rows.append({"cohort": sp, "hospitals": ", ".join(x[-1].upper() for x in DEV_SPLIT[sp]), "scans": len(d),
                 "patient IDs": d.gid.nunique(), "estimated people": d.person.nunique(),
                 "scans per person": len(d) / d.person.nunique(),
                 "AAA scans": int(d.aaa.sum()), "people with AAA": d[d.aaa].person.nunique()})
structure = pd.DataFrame(rows).set_index("cohort")
display(Markdown("**1. Cohort structure** (the evaluation unit is the person; repeat scans carry the same label, so "
                 "people ≈ effective sample size)"), structure.round(2))

# 2. Independence: people in more than one cohort, and hidden repeats inside each
pc = df.groupby("person").agg(cohorts=("split", lambda x: sorted(set(x))), sites=("site", lambda x: sorted(set(x))),
                              ids=("gid", "nunique"))
both = pc[pc.cohorts.map(len) > 1]
rows = [{"check": "people in more than one cohort", "result": len(both),
         "detail": "; ".join(f"{n} × {k}" for k, n in both.sites.map(lambda v: " + ".join(x[-1].upper() for x in v)).value_counts().items()) or "none"}]
for sp in SPLITS:
    sub = pc[pc.cohorts.map(lambda c: c == [sp])]
    rows.append({"check": f"people under more than one patient ID ({sp})", "result": int((sub.ids > 1).sum()),
                 "detail": f"{int(sub.ids.sum() - len(sub))} extra IDs for the same people"})
indep = pd.DataFrame(rows).set_index("check")
display(Markdown("**2. Is the external cohort independent of training?**"), indep)

# 3. Subgroup evidence in each cohort (person-level intervals)
SUBGROUPS = ["sex", "age_band", "aaa_size_class", "scanner_vendor", "contrast_phase", "slice_thickness_class"]
def grade(n_aaa_people, n_people, no_aaa_group=False):
    """Sensitivity evidence rests on people with AAA; a group with no AAA by definition can only support specificity."""
    n = n_people if no_aaa_group else n_aaa_people
    lo, hi = (20, 50) if no_aaa_group else (5, 20)
    return "adequate" if n >= hi else "limited" if n >= lo else "insufficient"
rows = []
for sp in SPLITS:
    for col in SUBGROUPS:
        for v, g in df[df.split == sp].groupby(col):
            idx = g.index.to_numpy()
            r = perf(idx)
            n_aaa = g[g.aaa].person.nunique()
            lo, hi = prop_ci(idx, "sensitivity") if n_aaa >= 1 else (np.nan, np.nan)
            rows.append({"cohort": sp, "subgroup": col, "value": v, "scans": len(g), "people": g.person.nunique(),
                         "people with AAA": n_aaa, "sensitivity": r["sensitivity"],
                         "sensitivity 95%": "" if np.isnan(lo) else f"{lo:.2f}–{hi:.2f}",
                         "specificity": r["specificity"], "MAE (mm)": r["mae_mm"],
                         "evidence": grade(n_aaa, g.person.nunique(), no_aaa_group=(col == "aaa_size_class" and v == "none"))})
subgroups = pd.DataFrame(rows).set_index(["cohort", "subgroup", "value"])
display(Markdown("**3. Subgroup coverage and evidence** (sensitivity evidence: `adequate` ≥ 20 people with AAA, `limited` ≥ 5, "
                 "else `insufficient`; for the no-AAA group, specificity evidence: ≥ 50 / ≥ 20 people)"),
        subgroups.round(3))

# 4. How does external differ from training? Person-level permutation of the cohort label
ext, trn = SPLITS[-1], SPLITS[0]
pers = df[df.split.isin([trn, ext])].groupby("person").split.first()
def cohort_diff(col, stat):
    m = (df.split == ext).to_numpy(); t = (df.split == trn).to_numpy()
    obs = stat(df[col][m], df[col][t])
    null = []
    for _ in range(300):
        lab = pd.Series(rng.permutation(pers.to_numpy()), index=pers.index)
        sp_ = df.person.map(lab).to_numpy()
        null.append(stat(df[col][sp_ == ext], df[col][sp_ == trn]))
    return obs, (1 + (np.array(null) >= obs).sum()) / 301
rows = []
for col in SUBGROUPS:
    obs, p = cohort_diff(col, tv)
    rows.append({"axis": col, "external": mix(df[col][df.split == ext]), "training": mix(df[col][df.split == trn]),
                 "distance": obs, "measure": "TV", "p": p, "material": bool(p <= 0.01 and obs >= 0.20)})
obs, p = cohort_diff("max_aortic_diameter_mm", wasserstein_distance)
rows.append({"axis": "labeled diameter", "external": f"median {df.max_aortic_diameter_mm[df.split == ext].median():.1f} mm",
             "training": f"median {df.max_aortic_diameter_mm[df.split == trn].median():.1f} mm", "distance": obs,
             "measure": "W1 mm", "p": p, "material": bool(p <= 0.01 and obs >= 2.0)})
shift = pd.DataFrame(rows).set_index("axis")
display(Markdown(f"**4. How {ext} differs from {trn}** (`material` = p ≤ 0.01 and TV ≥ 0.20 or W1 ≥ 2 mm)"), shift.round(3))

# 5. The model in each cohort, person-level intervals
rows = []
for sp in SPLITS:
    idx = np.flatnonzero((df.split == sp).to_numpy())
    r = perf(idx)
    row = {"cohort": sp}
    for k in ["sensitivity", "specificity", "mae_mm", "dice", "no_output"]:
        lo, hi = prop_ci(idx, k) if k in RATES else boot_person(idx, k)
        row[k] = f"{r[k]:.3f} ({lo:.3f}–{hi:.3f})"
    row["sensitivity, ≥ 30 mm rule"] = f"{perf(idx, truth=aaa30)['sensitivity']:.3f}"
    rows.append(row)
display(Markdown("**5. Model performance by cohort** (point estimate and 95% interval with the person as the unit: "
                 "exact Clopper–Pearson for rates, resampling people for error and Dice)"),
        pd.DataFrame(rows).set_index("cohort"))

# 6. Claim statement, filled in from the numbers above
ext_flags = sev_tab[sev_tab.site.isin(DEV_SPLIT[ext]) & (sev_tab.severity == "high")]
thin = subgroups.loc[ext]
thin = thin[thin.evidence == "insufficient"].reset_index()
st = structure.loc[ext]
display(Markdown(f"""**6. Data characterization statement ({ext} cohort), draft**

- **Intended task and population:** detect AAA (maximum aortic diameter ≥ 30 mm) and measure the diameter on abdominal CT.
- **Prediction unit:** the scan. **Evaluation unit:** the person ({st['estimated people']} people behind {st['scans']} scans,
  {st['scans per person']:.2f} scans per person); every interval resamples people.
- **Independence from training:** {indep.loc['people in more than one cohort', 'result']} people appear in both cohorts
  ({indep.loc['people in more than one cohort', 'detail']}); they must be removed from one side before the external result is reported.
- **Subgroups that cannot support a claim** (fewer than 5 people with AAA): {'; '.join(f"{k}: {', '.join(map(str, v))}" for k, v in thin.groupby('subgroup', sort=False).value.apply(list).items()) or 'none'}.
- **Overall:** {st['people with AAA']} people with AAA in this cohort, so its sensitivity interval is wide; one more missed case moves it by {1 / max(st['people with AAA'], 1):.0%}.
- **Known problems in this cohort (high severity):** {'; '.join(f"{r.site}: {r._3} ({r._6})" for r in ext_flags.itertuples()) or 'none'}.
- **Material differences from training:** {', '.join(shift.index[shift.material]) or 'none'}.
"""))
''')

md(r"""
### 12b. Hospital AI committee: will it work on our patients?

**What this does.** Treats `COMMITTEE_SITE` as the committee's hospital and the other hospitals as the vendor's training data. It uses **only the summary statistics** produced by the federated audit (`federated/summaries.json`): category counts, histograms and the model's confusion counts at the committee's own hospital (a local validation). It then answers the three questions the committee asked:

1. **Do our patients and scanners fall inside what the model was trained on?** Per axis: the share of our scans in categories the training data has **none** of (`missing`) or **fewer than 10** of (`thin`), plus scans outside the training diameter range.
2. **Does it work here?** Sensitivity, specificity, error and no-output rate on our own scans, next to the training hospitals', and re-scored with the model's 30 mm definition (if the two disagree, our AAA definition differs from the vendor's).
3. **What should trigger a review after go-live?** Numeric triggers, each tied to a test in this audit and its detection limit (section 9).

**The decision rule:** **no-go** if ≥ 20% of our scans fall in a missing category on any axis, or local sensitivity is ≥ 20 points below the training hospitals'; **caution** if ≥ 20% fall in thin categories, our AAA definition disagrees with 30 mm in ≥ 3% of scans, the model gives no answer for > 3% of scans, ≥ 5% of scans fall outside the training diameter range, or the federated audit flags an acquisition shift; otherwise **go**.

**What to expect.** A verdict for every hospital (as if each were the committee's), then the full one-page card for `COMMITTEE_SITE`.
""")
code(r'''
import subprocess, os
FED = Path("federated")
if RERUN_FEDERATED or not (FED / "summaries.json").exists() or not (FED / "out" / "fed_results.csv").exists():
    env = dict(os.environ, PYTHON=sys.executable, IID_DATA_ROOT=str(DATA_ROOT))
    print(subprocess.run(["bash", str(FED / "run_federated.sh")], env=env, capture_output=True, text=True, check=True).stdout[-1500:])
_raw = json.loads((FED / "summaries.json").read_text())
SUMM = {h: r["summary"] for h, r in _raw.items() if r["status"] == "ok"}
FEDR = pd.read_csv(FED / "out" / "fed_results.csv")
FEDR["flag"] = FEDR.flag.fillna("")
DIAM_EDGES = np.arange(5, 120.5, 0.5)          # must match federated/my_audit.py
AXES = ["scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat", "sex", "age_band"]

def rates(m):
    pos, neg = m["tp"] + m["fn"], m["tn"] + m["fp"]
    return {"sensitivity": m["tp"] / pos if pos else np.nan, "specificity": m["tn"] / neg if neg else np.nan,
            "mae_mm": m["abs_err_sum"] / (pos + neg), "no_output": m["no_output"] / m["n"]}

def committee(T):
    train = [s for s in SUMM if s != T]
    me = SUMM[T]
    cov = []
    for ax in AXES:
        tr = pd.Series({k: sum(SUMM[s]["cats"][ax].get(k, 0) for s in train)
                        for k in set().union(*[SUMM[s]["cats"][ax] for s in train + [T]])})
        for v, n in me["cats"][ax].items():
            cov.append({"axis": ax, "value": v, "our scans": n, "our share": n / me["n_cases"],
                        "training scans": int(tr.get(v, 0)), "training share": tr.get(v, 0) / tr.sum(),
                        "status": "missing" if tr.get(v, 0) == 0 else "thin" if tr.get(v, 0) < 10 else "covered"})
    cov = pd.DataFrame(cov)
    by_axis = cov.pivot_table(index="axis", columns="status", values="our share", aggfunc="sum").reindex(AXES).fillna(0)
    for c in ["missing", "thin"]:
        if c not in by_axis:
            by_axis[c] = 0.0
    # diameter range: our scans in 0.5 mm bins with no training scan within ±2 mm
    tr_h = sum(np.add(SUMM[s]["diameter_hist"]["aaa"], SUMM[s]["diameter_hist"]["no_aaa"]) for s in train)
    my_h = np.add(me["diameter_hist"]["aaa"], me["diameter_hist"]["no_aaa"])
    near = np.convolve(tr_h, np.ones(9), mode="same") > 0
    out_range = my_h[~near].sum() / me["n_cases"]
    # local validation vs training hospitals
    tr_m = {k: sum(SUMM[s]["model"][k] for s in train) for k in ["tp", "fn", "tn", "fp", "no_output", "n", "abs_err_sum"]}
    here, there = rates(me["model"]), rates(tr_m)
    m30 = me["model_30mm"]
    sens30 = m30["tp"] / (m30["tp"] + m30["fn"]) if m30["tp"] + m30["fn"] else np.nan
    below = DIAM_EDGES[:-1] < 30
    disagree = (np.array(me["diameter_hist"]["aaa"])[below].sum() + np.array(me["diameter_hist"]["no_aaa"])[~below].sum())
    fl = FEDR[(FEDR.site == T) & (FEDR.flag == "strong")]
    acq = fl[fl.family == "acquisition"]

    nogo, caution = [], []
    for ax, r in by_axis.iterrows():
        if r.missing >= 0.2:
            nogo.append(f"{r.missing:.0%} of our scans have a {ax} the model never saw in training")
        elif r.thin >= 0.2:
            caution.append(f"{r.thin:.0%} of our scans have a {ax} with < 10 training scans")
    below30 = int(np.array(me["diameter_hist"]["aaa"])[DIAM_EDGES[:-1] < 30].sum())
    n30 = m30["tp"] + m30["fn"]
    if here["sensitivity"] < there["sensitivity"] - 0.2:
        why = []
        if below30:
            why.append(f"{below30} of our {me['aaa_count']} AAA labels are aortas under 30 mm, which the model calls normal by design")
        if n30:
            why.append(f"on our {n30} aortas ≥ 30 mm it found {m30['tp']}" + (" (too few to judge)" if n30 < 5 else ""))
        nogo.append(f"local sensitivity {here['sensitivity']:.0%} vs {there['sensitivity']:.0%} at the training hospitals"
                    + (f": {'; '.join(why)}" if why else ""))
    if disagree / me["n_cases"] >= 0.03:
        caution.append(f"our AAA labels disagree with the 30 mm definition in {disagree} scans ({disagree / me['n_cases']:.0%})")
    if here["no_output"] > 0.03:
        caution.append(f"the model gives no diameter for {here['no_output']:.0%} of our scans")
    if out_range >= 0.05:
        caution.append(f"{out_range:.0%} of our scans have diameters outside the training range")
    for r in acq.itertuples():
        caution.append(f"acquisition differs from training: {r.measure} ({r.site_value})")
    verdict = "NO-GO" if nogo else "CAUTION" if caution else "GO"
    return dict(verdict=verdict, nogo=nogo, caution=caution, coverage=cov, by_axis=by_axis, here=here, there=there,
                sens30=sens30, disagree=disagree, out_range=out_range)

C = {s: committee(s) for s in SUMM}
overview = pd.DataFrame({s: {"verdict": c["verdict"], "reasons": " · ".join(c["nogo"] + c["caution"]) or "—"}
                         for s, c in C.items()}).T
display(Markdown("**Verdict for each hospital, as if it were the committee's** (vendor training = the other hospitals)"), overview)
''')

code(r'''
# The one-page card for COMMITTEE_SITE
T, c = COMMITTEE_SITE, C[COMMITTEE_SITE]
me = SUMM[T]
gap = c["coverage"][c["coverage"].status != "covered"]
lines = "\n".join(f"- **{'no-go' if r in c['nogo'] else 'caution'}:** {r}" for r in c["nogo"] + c["caution"]) or "- nothing outside the rules"
display(Markdown(f"""### {T}: **{c['verdict']}**

{lines}

**Local validation, our scans vs the training hospitals:** sensitivity {c['here']['sensitivity']:.0%} vs {c['there']['sensitivity']:.0%};
specificity {c['here']['specificity']:.0%} vs {c['there']['specificity']:.0%}; mean diameter error {c['here']['mae_mm']:.1f} vs
{c['there']['mae_mm']:.1f} mm; no answer {c['here']['no_output']:.0%} vs {c['there']['no_output']:.0%}.
Sensitivity with the model's own 30 mm definition: {c['sens30']:.0%} (on {me['model_30mm']['tp'] + me['model_30mm']['fn']} aortas ≥ 30 mm).
"""))
display(Markdown("**Our subgroups that are thin or missing in training**"),
        gap.round(3).set_index(["axis", "value"]) if len(gap) else Markdown("_None: every category we see has ≥ 10 training scans._"))

# Monitoring plan: numeric triggers from our baseline, each tied to a test and its detection limit
from scipy.stats import binom
n_win = 100
p0 = me["aaa_count"] / me["n_cases"]
lo, hi = binom.ppf(0.005, n_win, p0), binom.ppf(0.995, n_win, p0)
phase = {k: v / me["n_cases"] for k, v in me["cats"]["contrast_phase"].items()}
thick = {k: v / me["n_cases"] for k, v in me["cats"]["slice_thickness_class"].items()}
no_out = c["here"]["no_output"]
lim = dict(zip(limits.index, limits.values)) if "limits" in globals() else {}
plan = pd.DataFrame([
    {"watch": "AAA rate", "baseline": f"{p0:.0%}", "review if": f"AAA in any {n_win} consecutive scans < {lo:.0f} or > {hi:.0f}",
     "why": "case mix changed (label prior); PPV/NPV no longer hold", "audit test": "label prior: AAA rate"},
    {"watch": "contrast phase mix", "baseline": ", ".join(f"{k} {v:.0%}" for k, v in phase.items()),
     "review if": f"TV ≥ 0.20 from baseline over {n_win} scans, or a phase not in training", "why": "protocol drift (acquisition)",
     "audit test": "acquisition: phase mix"},
    {"watch": "slice thickness mix", "baseline": ", ".join(f"{k} {v:.0%}" for k, v in thick.items()),
     "review if": f"TV ≥ 0.20 from baseline over {n_win} scans (audit detection limit: {lim.get('thick-slice scans', '0.25 share of scans')} thick)",
     "why": "protocol drift (acquisition)", "audit test": "acquisition: thickness mix"},
    {"watch": "scanner vendor", "baseline": ", ".join(me["cats"]["scanner_vendor"]), "review if": "any vendor the model was not trained on",
     "why": "outside training support", "audit test": "coverage check above"},
    {"watch": "model gives no diameter", "baseline": f"{no_out:.1%}", "review if": f"> {max(0.03, 2 * no_out):.0%} of scans in a window",
     "why": "silent failures", "audit test": "section 8: no-output rate"},
    {"watch": "radiologist − model diameter (on scans with a report)", "baseline": f"{c['here']['mae_mm']:.1f} mm mean |error|",
     "review if": f"mean shifts by ≥ 2 mm (audit detection limit: a {lim.get('diameters measured larger', '3 mm')} shift in ~80 scans)",
     "why": "measurement convention or model drift (labeling)", "audit test": "labeling: residual shift"},
    {"watch": "sensitivity on confirmed AAA", "baseline": f"{c['here']['sensitivity']:.0%}",
     "review if": "below the lower bound of the local-validation interval", "why": "missed aneurysms", "audit test": "section 8"},
]).set_index("watch")
display(Markdown("**After go-live: what to watch**"), plan)
''')

md(r"""
### 12c. Data network: the same audit without moving data

**What this does.** `federated/my_audit.py` runs inside each hospital through the audit harness (see README.md, "Data source and credits"), which rejects anything row-level. Only summaries leave: counts, category × AAA tables, histograms on fixed shared bins, regression sums, embedding moments in a shared random projection, and one **Bloom filter** (a fixed-size bit array of hashed image fingerprints, SimHash codes) per hospital. `federated/aggregate.py` runs the same problem types, flagging rule and two-pass outlier exclusion as this notebook, drawing fake hospitals from the pooled binned counts with as many cases as each hospital has *people*.

Two rounds are needed. Round 1 gets the network's mean embedding, so every hospital centres its fingerprints the same way. Round 2 adds the duplicate summaries: a similarity histogram, the people count at a grid of thresholds, and the Bloom filter. The overlap between two hospitals' filters, above what chance and ordinary look-alikes explain, counts the scans they share **without either side revealing a scan, an ID or an embedding**.

**What to expect.** The same flags as the central audit for nearly every hospital × problem type, the B ↔ E and B ↔ G shared patients found through the filters, and an honest list of what the federated version cannot do.
""")
code(r'''
fed_best = (FEDR.assign(_r=FEDR.flag.map({"strong": 0, "weak": 1, "": 2})).sort_values(["_r", "p"])
            .groupby(["site", "family"]).head(1).set_index(["site", "family"]))
fed_board = fed_best.flag.unstack("family").reindex(index=SITES, columns=FAMILIES).fillna("")
cen_board = board[FAMILIES]
cmp = pd.DataFrame("", index=SITES, columns=FAMILIES)
for s in SITES:
    for f in FAMILIES:
        a, b = cen_board.loc[s, f] != "", fed_board.loc[s, f] != ""
        cmp.loc[s, f] = "both" if a and b else "central only" if a else "federated only" if b else ""
agree = (cmp.isin(["both", ""])).to_numpy().mean()
display(Markdown(f"**Central vs federated flags** (blank = neither flags it). Agreement on {agree:.0%} of the "
                 f"{cmp.size} hospital × problem-type cells."), cmp)

fed_hits = sum(1 for s, k in ANSWER_KEY.items() for f in k if fed_board.loc[s, f] != "")
fed_fa = [(s, f) for s in SITES for f in FAMILIES
          if fed_board.loc[s, f] != "" and f not in ANSWER_KEY.get(s, {}) and (s, f) not in SIDE_EFFECTS]
display(Markdown(f"**Federated audit against the answer key:** {fed_hits} of {sum(len(k) for k in ANSWER_KEY.values())} "
                 f"planted problems found; false alarms: {', '.join(f'{s} {f} ({fed_board.loc[s, f]})' for s, f in fed_fa) or 'none'}."))

bp = pd.read_csv(FED / "out" / "fed_bloom_pairs.csv")
display(Markdown("**Shared patients found through the Bloom filters** (hospital pairs whose filters overlap beyond chance)"),
        bp[bp.linked][["a", "b", "both", "expected", "p", "est_scan_pairs"]].round(3).set_index(["a", "b"]))

warn = {h: len(r.get("warnings", [])) for h, r in _raw.items()}
size = {h: len(json.dumps(r["summary"])) / 1e3 for h, r in _raw.items()}
display(Markdown("**What left each hospital**"),
        pd.DataFrame({"status": {h: r["status"] for h, r in _raw.items()}, "summary size (kB)": size,
                      "small-count warnings (< 5)": warn}).round(0))
display(Markdown(r"""**What was lost by not pooling the data**

| Central audit | Federated version | Cost |
| --- | --- | --- |
| site-vs-rest classifier AUC on embeddings and metadata | Fréchet distance between Gaussian summaries in a shared 32-d projection, null from Gaussian draws | sees mean and spread only; a hospital that differs in a non-Gaussian way can slip through |
| fake hospitals built from real patients | fake hospitals drawn from pooled *binned* counts, sized by estimated people | each measure is resampled separately, so links between columns (e.g. organs within one patient) are lost |
| cross-hospital duplicates matched scan to scan, checked in the images | Bloom-filter overlap gives *how many* shared scans per hospital pair, not *which* | no image check, no metadata confirmation; a hospital must re-identify its own matches locally to act |
| slope test by regression on rows | slope from regression sums, normal approximation | slightly less exact p-values |
| exam names only at this hospital, either column | each column separately (Bonferroni × 2) | marginally less power |
| negative and positive controls (section 9) | not re-run federated | the federated false-alarm rate is assumed, not measured |
| small cells | ~300 small-count warnings per hospital, mostly fine histogram bins | a real network that suppresses counts < 5 would need coarser bins, losing some resolution (e.g. the exact AAA cut-off) |
"""))
''')

# ---------------- 13 one-page summary
md(r"""
## 13. One-page summary

Everything above, on one page for a non-ML reader: what is wrong at each hospital in plain words, what it means for an AI, what each customer should do, and how far to trust it. Generated from this run's numbers and saved as `SUMMARY.md` next to the notebook, so it never drifts from the results.
""")
code(r'''
PLAIN = [  # (substring of the measure name, plain label)
    ("another hospital", "same patients at another hospital"), ("repeat patients", "scans from repeat patients"),
    ("hidden repeats", "near-identical scans under different patient IDs"), ("near-duplicate scan pairs", "near-identical scan pairs"),
    ("AAA rate", "AAA rate"), ("size-class", "AAA size mix"), ("diameter distribution", "aortic diameter"),
    ("age-band", "age mix"), ("share female", "share of women"), ("organ", "body size (organ volumes)"),
    ("phase/HU", "recorded contrast phase contradicts the image"), ("AUC, image", "hospital recognisable from the images"),
    ("AUC, scan metadata", "hospital recognisable from scan settings"), ("scanner vendor", "scanner make"),
    ("contrast phase mix", "contrast phase"), ("slice-thickness", "slice thickness"), ("kVp", "tube voltage"),
    ("residual", "diameters measured differently"), ("slope", "measurement scale"),
    ("30 mm", "AAA labels disagree with the 30 mm definition"), ("within site", "AAA cases scanned differently from the rest"),
    ("diagnosis words", "diagnosis written in the exam name"), ("exam names used only here", "exam names only this hospital uses"),
]
MEANS = {
    "clustering": "the same person is counted more than once, so results look more certain than they are and the same anatomy can sit in both training and test",
    "label prior": "a different case mix, so numbers like PPV and NPV will not transfer",
    "population": "different patients, so results must be reported per subgroup",
    "acquisition": "scans taken differently, so validate on this protocol before relying on the model",
    "labeling": "a different definition of AAA, so the model is marked wrong for following the standard one",
    "shortcut": "a model can learn the paperwork instead of the anatomy",
}
def plain(measure):
    return next((lab for key, lab in PLAIN if key in measure), measure)

def finding(site, fam):
    r = best.loc[(site, fam)]
    rv = r.rest_value if isinstance(r.rest_value, str) and r.rest_value and "should be" not in r.rest_value else ""
    txt = f"{plain(r.measure)}: {r.site_value}" + (f" (elsewhere {rv})" if rv else "")
    return txt.replace(" | no AAA: ", "; non-AAA cases: ").replace("|", "/")

rows = []
for s in SITES:
    t = sev_tab[sev_tab.site == s]
    if t.empty:
        rows.append(f"| {s[-1].upper()} | **clean** | no test beat both chance and the minimum that matters | — |")
        continue
    what = "<br>".join(f"*{r.severity}* · {finding(s, r._3)}" for r in t.itertuples())
    means = "<br>".join(dict.fromkeys(MEANS[f] for f in t["problem type"]))
    rows.append(f"| {s[-1].upper()} | **{t.severity.iloc[0]}** | {what} | {means} |")
hosp_table = "\n".join(rows)

cc = C[COMMITTEE_SITE]
verdicts = " · ".join(f"{s[-1].upper()} {v}" for s, v in overview.verdict.items())
st_ext = structure.loc[ext]
n_flag = int((R.flag != "").sum()); n_tested = int(tested.sum())
fa_rate, fa_any = summary_neg["false-alarm rate, strong"], summary_neg["false-alarm rate, strong or weak"]
lim_txt = "; ".join(f"{k}: {v}" for k, v in limits.items())
watch = "; ".join(f"{w}: review if {r['review if']}" for w, r in plan.head(3).iterrows())
clean_sites = [s[-1].upper() for s in SITES if sev_tab[sev_tab.site == s].empty]
low_sites = [s[-1].upper() for s in SITES if not sev_tab[sev_tab.site == s].empty and set(sev_tab[sev_tab.site == s].severity) == {"low"}]
clean_txt = (f"{' and '.join(clean_sites)} {'is' if len(clean_sites) == 1 else 'are'} clean" if clean_sites else "no hospital is clean") + \
            (f"; {' and '.join(low_sites)} {'has' if len(low_sites) == 1 else 'have'} only low-severity flags" if low_sites else "")
ext_sens = prop_ci(np.flatnonzero((df.split == ext).to_numpy()), "sensitivity")

summary_md = f"""# IID audit of seven hospitals: one-page summary

**Bottom line.** Five of the seven hospitals would mislead an AI that detects abdominal aortic aneurysm (AAA) on CT,
each in a different way: the same patients counted twice or appearing at two hospitals (B, E, G), a different definition
of AAA (E), the answer written in the exam name (G), different scanning (C) and a different case mix (D). {clean_txt}.
Most of these change what a model's accuracy *means* rather than the model itself.

## What is wrong, hospital by hospital

| Hospital | Worst | What we found | What it means for an AI |
| --- | --- | --- | --- |
{hosp_table}

## What each customer should do

**Regulated developer** (training = {', '.join(x[-1].upper() for x in DEV_SPLIT[trn])}, external validation = {', '.join(x[-1].upper() for x in DEV_SPLIT[ext])}).
Count people, not scans: {structure.loc[trn, 'scans']} training scans are {structure.loc[trn, 'estimated people']} people.
The external cohort is **not independent**: {indep.loc['people in more than one cohort', 'result']} of its people are also in training
({indep.loc['people in more than one cohort', 'detail']}), and G's exam names reveal the diagnosis. Remove both before reporting.
It holds only {st_ext['people with AAA']} people with AAA, so one missed case moves sensitivity by {1 / max(st_ext['people with AAA'], 1):.0%}
(its sensitivity interval is {ext_sens[0]:.0%}–{ext_sens[1]:.0%}, exact, with the person as the unit),
and {int((subgroups.loc[ext].evidence == 'insufficient').sum())} of its {len(subgroups.loc[ext])} subgroups cannot support a claim.

**Hospital AI committee** (from summary statistics only, as a committee would have them). Verdicts: {verdicts}.
For {COMMITTEE_SITE}: **{cc['verdict']}**. {'. '.join(x[0].upper() + x[1:] for x in (cc['nogo'] + cc['caution'])[:2])}.
After go-live, watch: {watch}.

**Data network.** The audit also runs inside each hospital with only summaries leaving, and passes the official harness.
It raises the same flags as the central audit in {agree:.0%} of hospital × problem-type cells and finds
{fed_hits} of {sum(len(k) for k in ANSWER_KEY.values())} planted problems. Patients shared between hospitals are found
through overlapping Bloom filters of hashed image fingerprints, without any scan, ID or embedding leaving a hospital.
The cost: the filters say *how many* scans two hospitals share, not *which*, and there is no image classifier test.

## How far to trust this

- **Against the published answer key:** {tally['planted problems found']} planted problems found; clean hospitals called clean:
  {tally['clean hospitals called clean']}; false alarms: {tally['false alarms (strong)']} strong, {tally['false alarms (weak)']} weak.
  The keys are public and the tests were tuned on all seven hospitals, so this is not a blind-test result.
- **Flags are corrected for the number of tests:** {n_flag} flags out of {n_tested} chance-based tests, each with a
  Benjamini–Hochberg q-value ≤ {FDR_WEAK} (strong: ≤ {FDR_STRONG}) and an effect big enough to matter.
- **False alarms when nothing is wrong:** on hospitals made of shuffled people, {fa_rate:.1%} of tests raise a strong flag
  ({fa_any:.1%} strong or weak). This covers every between-hospital, classifier and shortcut test; the clustering checks are
  not chance tests and are checked by the similarity gap and the metadata of every cross-hospital match.
- **Smallest problem it catches** (flaws planted on purpose, caught as strong in ≥ {POWER:.0%} of {POS_REPS} repetitions): {lim_txt}.
- **Limits:** the baseline model was trained on this data, so its absolute accuracy is optimistic; E's lumen-versus-wall
  measurement offset is below the detection limit (only its 25 mm cut-off is caught).

*Reproduce with `bash run_all.sh`; every number here comes from that run. Details: `iid_audit.ipynb`.*
"""
summary_md = re.sub(r"hospital_([a-g])", lambda m: m.group(1).upper(), summary_md)   # A..G throughout
Path("SUMMARY.md").write_text(summary_md)
display(Markdown(summary_md))
''')

code(r'''
# Save the tables a reader needs, so a run leaves a record next to the notebook
R.to_csv(OUT_DIR / "results.csv", index=False)
board.to_csv(OUT_DIR / "scoreboard.csv")
sev_tab.to_csv(OUT_DIR / "severity.csv", index=False)
score.to_csv(OUT_DIR / "scorecard.csv", index=False)
subgroups.to_csv(OUT_DIR / "developer_subgroups.csv")
overview.to_csv(OUT_DIR / "committee_verdicts.csv")
cmp.to_csv(OUT_DIR / "federated_vs_central.csv")
print("wrote", ", ".join(sorted(p.name for p in OUT_DIR.iterdir())))
''')

code('''
# Every test, for digging in. Filter e.g. R[R.site == "hospital_b"] or R[R.family == "labeling"]
R.sort_values(["site", "p"]).round({"effect": 3, "null_mean": 3, "null_hi": 3, "p": 4, "z": 1})
''')

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "hack", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], len(cells), "cells")
