"""Combine the hospitals' summaries centrally and run the IID tests from summaries alone.

    python federated/aggregate.py federated/summaries_round1.json --round1   # writes network_constants.json
    python federated/aggregate.py federated/summaries.json --out federated/  # tests -> fed_results.csv, fed_board.csv

Same problem types, same flagging rule (Benjamini-Hochberg q-value AND minimum effect) and the same two-pass
outlier exclusion as iid_audit.ipynb. Where the notebook resamples patients from rows, this resamples
cases from the pooled *binned* counts (multivariate hypergeometric), drawing as many cases as the
hospital has estimated real people, so repeat scans cannot make a hospital look more certain.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from scipy.stats import false_discovery_control, fisher_exact, norm, poisson, wasserstein_distance

HERE = Path(__file__).parent
import sys
sys.path.insert(0, str(HERE))
import my_audit as A  # noqa: E402  (shared bin definitions)

N_PERM, SEED, OUTLIER_Z = 300, 0, 4
N_PERM_MAX = 5000            # extend the null up to this when no fake hospital is as extreme (resolves small p)
N_GAUSS, N_GAUSS_MAX = 100, 1000   # Gaussian draws for the embedding-shift test
FDR_STRONG, FDR_WEAK = 0.05, 0.10
rng = np.random.default_rng(SEED)

MIN_EFFECT = [   # identical to iid_audit.ipynb section 7, plus the federated stand-in for the AUC test
    ("share of cases from repeat patients", 0.10), ("near-duplicate", 1), ("patients also found at another hospital", 1),
    ("AAA rate difference", 0.05), ("AAA size-class mix", 0.10), ("diameter distribution", 2.0),
    ("age-band mix", 0.20), ("share female", 0.10), ("organ volumes", 0.30), ("phase/HU mismatch", 0.05),
    ("embedding shift", 2.0), ("mix (TV)", 0.20), ("mean residual shift", 2.0), ("slope difference", 0.10),
    ("disagreement with ≥30 mm rule", 0.03), ("(within site, TV)", 0.30), ("exam name", 0.30),
]
FAMILIES = ["clustering", "label prior", "population", "acquisition", "labeling", "shortcut"]


def min_effect(measure):
    return next((t for k, t in MIN_EFFECT if k in measure), np.nan)


def flag(p):
    """Raw-p rule (kept for comparison only)."""
    return "strong" if p <= 0.01 else "weak" if p <= 0.05 else ""


def qflag(q):
    return "strong" if q <= FDR_STRONG else "weak" if q <= FDR_WEAK else ""


def extend_null(draw, obs, null, n_max):
    """Draw more null values while none reaches the observed one, up to n_max in total."""
    if np.isnan(obs) or (null >= obs).sum() > 0 or len(null) >= n_max:
        return null
    more = np.array([draw() for _ in range(n_max - len(null))])
    return np.concatenate([null, more[~np.isnan(more)]])


# ---------------------------------------------------------------------------------------------
def load(path):
    res = json.loads(Path(path).read_text())
    bad = {h: r.get("reason") for h, r in res.items() if r["status"] != "ok"}
    if bad:
        print("rejected nodes (left out):", bad)
    return {h: r["summary"] for h, r in sorted(res.items()) if r["status"] == "ok"}


def round1(S, out):
    n = sum(s["n_cases"] for s in S.values())
    mean = np.sum([np.asarray(s["emb_sum"]) for s in S.values()], axis=0) / n
    out.write_text(json.dumps({"emb_mean": mean.tolist(), "n_cases": n, "nodes": list(S)}))
    print(f"wrote {out} (network mean embedding over {n} cases from {len(S)} nodes)")


# ---- count-vector helpers ---------------------------------------------------------------------
def vec(d, keys):
    return np.array([d.get(k, 0) for k in keys], float)


def tv(a, b):
    return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()


def rate(a):   # a = [negatives, positives]
    return a[1] / a.sum()


def centers(bins):
    return (bins[:-1] + bins[1:]) / 2


def w1(a, b, c):
    return wasserstein_distance(c, c, a, b) if a.sum() and b.sum() else np.nan


def hmean(a, c):
    return (a * c).sum() / a.sum()


class Fed:
    def __init__(self, S):
        self.S, self.sites = S, list(S)
        self.rows = []
        self.people = {s: self._people(s) for s in self.sites}

    # effective number of independent people per node
    def _people(self, s):
        d = self.S[s].get("dups")
        if d is None:
            return self.S[s]["clusters"]["n_patient_ids"]
        return d["people_at_threshold"][self.thr_index()]

    def thr_index(self):
        if not hasattr(self, "_thr"):
            mins = [s["dups"]["known_repeat_min_sim"] for s in self.S.values() if s.get("dups") and s["dups"]["known_repeat_min_sim"]]
            self.THR = (min(mins) - 0.005) if mins else 0.981
            self._thr = int(np.argmin(np.abs(A.THR_GRID - self.THR)))
        return self._thr

    # ---- generic two-pass hypergeometric test on per-node count vectors --------------------
    def run_counts(self, family, measure, get, stat, describe, signed=False, blocks=None):
        """`blocks`: (start, end) slices of the count vector that are separate histograms of the same cases (e.g. one
        per organ). Each block is drawn on its own with k cases, so every organ in a fake hospital has k cases."""
        C = {s: get(s) for s in self.sites}

        def test(s, pool, n_max=N_PERM):
            pool_c = sum(C[t] for t in pool)
            obs = stat(C[s], pool_c - C[s])
            per_block = [pool_c[a:b] for a, b in blocks] if blocks else [pool_c]
            k = int(min(self.people[s], min(x.sum() for x in per_block) - 1))

            def draw():
                f = np.concatenate([rng.multivariate_hypergeometric(x.astype(np.int64), k) for x in per_block]).astype(float)
                return stat(f, pool_c - f)
            null = np.array([draw() for _ in range(N_PERM)])
            null = null[~np.isnan(null)]
            null = extend_null(draw, obs, null, n_max)
            p = (1 + (null >= obs).sum()) / (1 + len(null))
            return obs, null, p, (obs - null.mean()) / (null.std() + 1e-12)

        first = {s: test(s, self.sites) for s in self.sites}
        outl = [s for s, (o, n, p, z) in first.items() if p <= 0.01 and z >= OUTLIER_Z]
        for s in self.sites:
            ref = [t for t in self.sites if t != s and t not in outl]
            if outl and len(ref) >= 3:
                obs, null, p, z = test(s, ref + [s], N_PERM_MAX)
                excl = ", ".join(t for t in outl if t != s)
            else:
                obs, null, p, z = test(s, self.sites, N_PERM_MAX) if first[s][2] <= 1 / (N_PERM + 1) else first[s]
                excl, ref = "", [t for t in self.sites if t != s]
            rest_c = sum(C[t] for t in ref)
            self.add(s, family, measure, describe(C[s]), describe(rest_c), obs, np.quantile(null, .95), p, z, excl)

    def add(self, s, family, measure, sv, rv, effect, null_hi, p, z=np.nan, excl=""):
        self.rows.append(dict(site=s, family=family, measure=measure, site_value=sv, rest_value=rv, effect=float(effect),
                              null_hi=null_hi, p=float(p), z=z, excluded_from_reference=excl))

    # ---------------------------------------------------------------------------------------
    def clustering(self):
        S = self.S
        sizes = sorted({int(k) for s in S.values() for k in s["clusters"]["cluster_size_counts"]})
        P = {s: vec({int(k): v for k, v in S[s]["clusters"]["cluster_size_counts"].items()}, sizes) for s in self.sites}
        sz = np.array(sizes, float)
        share = lambda c: (c * sz)[sz > 1].sum() / (c * sz).sum()
        for s in self.sites:     # fake hospitals: as many patients as this node has, drawn from all nodes' patients
            pool = sum(P.values())
            obs = share(P[s])
            draw = lambda: share(rng.multivariate_hypergeometric(pool.astype(np.int64), int(P[s].sum())))
            null = extend_null(draw, obs, np.array([draw() for _ in range(N_PERM)]), N_PERM_MAX)
            p = (1 + (null >= obs).sum()) / (1 + len(null))
            self.add(s, "clustering", "share of cases from repeat patients", f"{obs:.0%}",
                     f"{share(pool - P[s]):.0%}", obs, np.quantile(null, .95), p, (obs - null.mean()) / (null.std() + 1e-12))
        if not all(S[s].get("dups") for s in self.sites):
            return
        k = self.thr_index()
        edges = A.SIM_BINS
        above = edges[:-1] >= A.THR_GRID[k] - 1e-9
        for key, measure in [(None, "near-duplicate scan pairs"),
                             ("sim_hist_diff_id", "near-duplicates with different patient_id (hidden repeats)")]:
            cnt = {s: int(np.array(S[s]["dups"]["sim_hist_diff_id"])[above].sum()
                          + (0 if key else np.array(S[s]["dups"]["sim_hist_same_id"])[above].sum())) for s in self.sites}
            for s in self.sites:
                others = [cnt[t] for t in self.sites if t != s]
                lam = max(np.median(others), 0.5)
                self.add(s, "clustering", measure, f"{cnt[s]} pairs", f"median {np.median(others):g} pairs", cnt[s],
                         poisson.ppf(.95, lam), poisson.sf(cnt[s] - 1, lam), (cnt[s] - lam) / np.sqrt(lam))
        self.cross_site()

    def cross_site(self):
        """Overlap between two nodes' Bloom filters, above what chance and ordinary look-alikes explain."""
        B = {s: np.unpackbits(np.frombuffer(base64.b64decode(self.S[s]["bloom"]["b64"]), np.uint8)).astype(bool)
             for s in self.sites}
        b0 = self.S[self.sites[0]]["bloom"]
        m, L, bits = b0["bits"], b0["bands"], b0["band_bits"]
        p_band = (1 - np.degrees(np.arccos(self.THR)) / 180) ** bits     # band agreement for a pair at the threshold
        pairs = []
        for i, a in enumerate(self.sites):
            for b in self.sites[i + 1:]:
                both = int((B[a] & B[b]).sum())
                chance = B[a].sum() * B[b].sum() / m
                pairs.append(dict(a=a, b=b, both=both, chance=chance, excess=both - chance,
                                  nn=self.S[a]["n_cases"] * self.S[b]["n_cases"]))
        P = pd.DataFrame(pairs)
        bg = np.median(P.excess / P.nn)                    # ordinary look-alike collisions per scan pair
        P["expected"] = P.chance + np.maximum(bg, 0) * P.nn
        P["p"] = [poisson.sf(r.both - 1, r.expected) for r in P.itertuples()]
        P["est_scan_pairs"] = (P.both - P.expected) / (L * p_band)
        P["linked"] = (P.p <= 0.01) & (P.est_scan_pairs >= 1)
        self.bloom_pairs = P
        for s in self.sites:
            mine = P[((P.a == s) | (P.b == s)) & P.linked]
            partners = sorted(set(mine.a) | set(mine.b) - {s}) if len(mine) else []
            partners = [t for t in partners if t != s]
            est = float(mine.est_scan_pairs.sum())
            self.add(s, "clustering", "patients also found at another hospital (Bloom filter)",
                     (f"≈{est:.0f} matching scan pairs, shared with {', '.join(partners)}" if partners else "0"),
                     "should be 0", est if partners else 0.0, 0.0, float(mine.p.min()) if len(mine) else 1.0)

    def label_prior(self):
        S = self.S
        self.run_counts("label prior", "AAA rate difference",
                        lambda s: np.array([S[s]["n_cases"] - S[s]["aaa_count"], S[s]["aaa_count"]], float),
                        lambda a, b: abs(rate(a) - rate(b)), lambda c: f"{rate(c):.0%} ({c[1]:.0f})")
        keys = sorted({k for s in S.values() for k in s["cats"]["aaa_size_class"]})
        self.run_counts("label prior", "AAA size-class mix (TV)", lambda s: vec(S[s]["cats"]["aaa_size_class"], keys), tv,
                        lambda c: ", ".join(f"{k} {v / c.sum():.0%}" for k, v in sorted(zip(keys, c), key=lambda x: -x[1])[:3]))
        c = centers(A.DIAM_BINS)
        self.run_counts("label prior", "diameter distribution (W1, mm)",
                        lambda s: np.add(S[s]["diameter_hist"]["aaa"], S[s]["diameter_hist"]["no_aaa"]).astype(float),
                        lambda a, b: w1(a, b, c), lambda h: f"mean {hmean(h, c):.1f} mm")

    def population(self):
        S = self.S
        keys = sorted({k for s in S.values() for k in s["cats"]["age_band"]})
        self.run_counts("population", "age-band mix (TV)", lambda s: vec(S[s]["cats"]["age_band"], keys), tv,
                        lambda c: f"{(c > 0).sum()} bands")
        self.run_counts("population", "share female",
                        lambda s: np.array([S[s]["n_cases"] - S[s]["cats"]["sex"].get("F", 0), S[s]["cats"]["sex"].get("F", 0)], float),
                        lambda a, b: abs(rate(a) - rate(b)), lambda c: f"{rate(c):.0%} F")
        # organ volumes: W1 per organ in network-SD units, averaged. Each organ's histogram is drawn with the full
        # k cases (organs drawn independently of each other: the link between organs within a patient is lost)
        sd = {}
        for o in A.ORGAN_BINS:
            s1, s2, n = (sum(S[s]["organ_moments"][o][i] for s in self.sites) for i in range(3))
            sd[o] = np.sqrt(s2 / n - (s1 / n) ** 2)
        lens = np.cumsum([0] + [len(b) - 1 for b in A.ORGAN_BINS.values()])
        cs = [centers(b) for b in A.ORGAN_BINS.values()]

        def stat(a, b):
            return np.mean([w1(a[lens[i]:lens[i + 1]], b[lens[i]:lens[i + 1]], cs[i]) / sd[o] for i, o in enumerate(A.ORGAN_BINS)])
        self.run_counts("population", "organ volumes (mean W1 in SDs)",
                        lambda s: np.concatenate([S[s]["organs"][o] for o in A.ORGAN_BINS]).astype(float), stat,
                        lambda h: f"liver mean {hmean(h[lens[0]:lens[1]], cs[0]):.0f} mL",
                        blocks=[(lens[i], lens[i + 1]) for i in range(len(A.ORGAN_BINS))])

    def acquisition(self):
        S = self.S
        for col, title in [("scanner_vendor", "scanner vendor"), ("contrast_phase", "contrast phase"),
                           ("slice_thickness_class", "slice-thickness class"), ("kvp_cat", "tube voltage (kVp)")]:
            keys = sorted({k for s in S.values() for k in s["cats"][col]})
            self.run_counts("acquisition", f"{title} mix (TV)", lambda s, c=col, k=keys: vec(S[s]["cats"][c], k), tv,
                            lambda c, k=keys: ", ".join(f"{a} {v / c.sum():.0%}" for a, v in sorted(zip(k, c), key=lambda x: -x[1])[:3]))
        self.run_counts("acquisition", "phase/HU mismatch rate",
                        lambda s: np.array([S[s]["n_cases"] - S[s]["phase_hu_mismatch"], S[s]["phase_hu_mismatch"]], float),
                        lambda a, b: rate(a) - rate(b), lambda c: f"{rate(c):.0%} ({c[1]:.0f})")
        self.embedding_shift()

    def embedding_shift(self):
        """Fréchet distance between Gaussian summaries in the shared projection (stand-in for the AUC test)."""
        S = self.S

        def pooled(ms):
            n = sum(m["n"] for m in ms)
            mu = sum(m["n"] * np.asarray(m["mean"]) for m in ms) / n
            second = sum((m["n"] - 1) * np.asarray(m["cov"]) + m["n"] * np.outer(m["mean"], m["mean"]) for m in ms)
            return n, mu, (second - n * np.outer(mu, mu)) / (n - 1)

        def frechet(m1, c1, m2, c2):
            cs = sqrtm(c1 @ c2).real
            return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * cs))

        for s in self.sites:
            rest = [S[t]["emb_proj"] for t in self.sites if t != s]
            _, mr, cr = pooled(rest)
            _, ms, cv = pooled([S[s]["emb_proj"]])
            obs = frechet(ms, cv, mr, cr)
            _, mp, cp = pooled(rest + [S[s]["emb_proj"]])
            k = int(self.people[s])

            def draw():
                x = rng.multivariate_normal(mp, cp, k)
                return frechet(x.mean(0), np.cov(x, rowvar=False), mp, cp)
            null = extend_null(draw, obs, np.array([draw() for _ in range(N_GAUSS)]), N_GAUSS_MAX)
            ratio = obs / null.mean()
            p = (1 + (null >= obs).sum()) / (1 + len(null))
            self.add(s, "acquisition", "embedding shift (Fréchet ÷ chance)", f"{obs:.1f} (chance ≈ {null.mean():.1f})", "",
                     ratio, np.quantile(null, .95) / null.mean(), p, (obs - null.mean()) / (null.std() + 1e-12))

    def labeling(self):
        S = self.S
        c = centers(A.RESID_BINS)
        self.run_counts("labeling", "mean residual shift (mm)", lambda s: np.array(S[s]["residual_hist"], float),
                        lambda a, b: abs(hmean(a, c) - hmean(b, c)), lambda h: f"{hmean(h, c):+.1f} mm")
        below = A.DIAM_BINS[:-1] < 30

        def disagree(s):
            h = S[s]["diameter_hist"]
            d = np.array(h["aaa"])[below].sum() + np.array(h["no_aaa"])[~below].sum()
            return np.array([S[s]["n_cases"] - d, d], float)
        self.run_counts("labeling", "AAA call disagreement with ≥30 mm rule", disagree,
                        lambda a, b: abs(rate(a) - rate(b)), lambda c_: f"{c_[1]:.0f} cases")
        # slope of label ~ model from the regression sums; z-test with a design effect for repeats
        def fit(r):
            n, sx, sy, sxx, sxy, syy = (r[k] for k in ["n", "sx", "sy", "sxx", "sxy", "syy"])
            vx, cxy, vy = sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n
            b = cxy / vx
            resid = max(vy - b * cxy, 1e-9) / (n - 2)
            return b, np.sqrt(resid / vx)
        for s in self.sites:
            rest = {k: sum(S[t]["regression_sums"][k] for t in self.sites if t != s) for k in S[s]["regression_sums"]}
            (b1, se1), (b2, se2) = fit(S[s]["regression_sums"]), fit(rest)
            deff = S[s]["n_cases"] / self.people[s]
            z = abs(b1 - b2) / np.sqrt(se1 ** 2 * deff + se2 ** 2)
            self.add(s, "labeling", "label-vs-model slope difference", f"slope {b1:.2f}", f"slope {b2:.2f}", abs(b1 - b2),
                     np.nan, 2 * norm.sf(z), z)

    def shortcut(self):
        S = self.S
        for col in ["scanner_vendor", "contrast_phase", "slice_thickness_class", "kvp_cat"]:
            for s in self.sites:
                t = np.array(list(S[s]["xtab_aaa"][col].values()), float)       # rows: categories, cols: [no AAA, AAA]
                if t[:, 1].sum() < 2 or t[:, 0].sum() < 2:
                    continue
                stat = lambda pos: tv(pos, t.sum(1) - pos)
                obs = stat(t[:, 1])
                draw = lambda: stat(rng.multivariate_hypergeometric(t.sum(1).astype(np.int64), int(t[:, 1].sum())).astype(float))
                null = extend_null(draw, obs, np.array([draw() for _ in range(N_PERM)]), N_PERM_MAX)
                self.add(s, "shortcut", f"AAA vs {col} (within site, TV)", "", "", obs, np.quantile(null, .95),
                         (1 + (null >= obs).sum()) / (1 + len(null)))
        for s in self.sites:
            (a, b), (c, d) = S[s]["leak_term_2x2"]
            p = fisher_exact([[a, b], [c, d]], alternative="greater")[1] if a + b else 1.0
            eff = (a / (a + b) - c / (c + d)) if a + b else 0.0
            self.add(s, "shortcut", "AAA vs diagnosis words in exam name (Fisher)",
                     f"{a + b} cases with a diagnosis word, {a} AAA", "", eff, np.nan, p)
            best = (1.0, 0.0, "")
            for col in A.TEXT_COLS:          # exam names no other node uses (per column; Bonferroni x2)
                others = {k for t in self.sites if t != s for k in S[t]["xtab_aaa"][col]}
                x = {k: v for k, v in S[s]["xtab_aaa"][col].items() if k not in others}
                u = np.array(list(x.values()), float).sum(0) if x else np.zeros(2)
                tot = np.array(list(S[s]["xtab_aaa"][col].values()), float).sum(0)
                o = tot - u
                if u.sum() == 0:
                    continue
                pp = min(1.0, 2 * fisher_exact([[u[1], u[0]], [o[1], o[0]]], alternative="greater")[1])
                eff = u[1] / u.sum() - (o[1] / o.sum() if o.sum() else 0)
                top = max(x.items(), key=lambda kv: kv[1][1])
                if pp < best[0]:
                    best = (pp, eff, f"{u.sum():.0f} cases with a hospital-only {col}, {u[1]:.0f} AAA; top '{top[0]}' ({top[1][1]}/{sum(top[1])} AAA)")
            self.add(s, "shortcut", "AAA vs exam names used only here (Fisher)", best[2], "", best[1], np.nan, best[0])

    # ---------------------------------------------------------------------------------------
    def results(self):
        R = pd.DataFrame(self.rows)
        R["min_effect"] = R.measure.map(min_effect)
        assert R.min_effect.notna().all(), R[R.min_effect.isna()].measure.unique()
        R["p_only_flag"] = np.where(R.effect >= R.min_effect, R.p.map(flag), "")
        R["q"] = np.nan
        ok = R.p.notna()
        R.loc[ok, "q"] = false_discovery_control(R.loc[ok, "p"].to_numpy(), method="bh")
        R["flag"] = np.where(R.effect >= R.min_effect, R.q.map(lambda q: qflag(q) if q == q else ""), "")
        R["_rank"] = R.flag.map({"strong": 0, "weak": 1, "": 2})
        best = (R.sort_values(["_rank", "p"]).groupby(["site", "family"]).head(1).set_index(["site", "family"]))
        board = best.flag.unstack("family").reindex(index=self.sites, columns=FAMILIES).fillna("")
        return R.drop(columns="_rank"), board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries")
    ap.add_argument("--round1", action="store_true", help="only compute the network constants")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    S = load(a.summaries)
    if a.round1:
        round1(S, A.CONSTANTS)
        return
    F = Fed(S)
    for step in [F.clustering, F.label_prior, F.population, F.acquisition, F.labeling, F.shortcut]:
        step()
    R, board = F.results()
    a.out.mkdir(parents=True, exist_ok=True)
    R.to_csv(a.out / "fed_results.csv", index=False)
    board.to_csv(a.out / "fed_board.csv")
    if hasattr(F, "bloom_pairs"):
        F.bloom_pairs.to_csv(a.out / "fed_bloom_pairs.csv", index=False)
    pd.Series({s: F.people[s] for s in F.sites}, name="estimated_people").to_csv(a.out / "fed_people.csv")
    print(f"same-person threshold (from nodes' known repeats): {F.THR:.3f}" if hasattr(F, "THR") else "")
    print("estimated real people:", {s[-1]: F.people[s] for s in F.sites})
    print(board.to_string())
    print(f"wrote {a.out}/fed_results.csv, fed_board.csv")


if __name__ == "__main__":
    main()
