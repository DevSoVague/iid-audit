# IID audit of seven simulated hospitals 

An audit of whether seven virtual hospitals of abdominal CT (AAA detection) break the IID assumption, and which way:
clustering and duplication, label prior, population, acquisition, labeling convention, and shortcuts. Each finding is
tested against chance, given a minimum clinically meaningful size, ranked by severity, and tied to what it does to the
baseline model. The audit then answers three customers: a regulated developer, a hospital AI committee, and a federated
data network that can't move data.

## Why this project, and what it assesses

**The problem.** Medical AI models are usually validated as if every case were independent and identically distributed (IID):
each scan stands alone, and all scans come from the same population. In multi-site imaging data that is often false, and when
it is, reported accuracy can overstate how well a model will work at a new hospital. "We shuffled the data" does not fix it:
shuffling neither separates scans of the same person nor removes differences between hospitals.

**Why this project.** Model developers, hospital AI committees and research networks all end up asking the same questions: can
this data be combined, and can this evaluation be trusted? This project builds an audit that answers them for a concrete case,
seven simulated hospitals of abdominal CT used to detect abdominal aortic aneurysm (AAA), each hiding different problems. It
also checks the audit itself: how often it raises a false alarm and how small a problem it can miss.

**What it aims to assess**, for each hospital:
1. Where the IID assumption breaks, and in which of six ways (below).
2. Whether the difference is real or what chance would produce, and whether it is large enough to matter clinically.
3. Whether it changes what the AI model does at that hospital.
4. How urgent it is, and what to do about it.

**The six IID problems**

| Problem | What goes wrong | Why it matters |
| --- | --- | --- |
| **Clustering and duplication** | The same person is counted more than once, or appears at two hospitals, sometimes under a new ID | Repeat scans carry the same label and move together, so the evidence is overstated and training and test can share a patient |
| **Label prior** | The disease is more or less common, or aortas are larger or smaller | Predictive values (PPV, NPV) do not transfer to a hospital with a different case mix |
| **Population** | Different ages, sex mix or body size | Performance can differ by subgroup, and the model may not have seen this population |
| **Acquisition and scanner** | Different scanners, contrast phase, slice thickness or settings | A model trained on one protocol can fail on another |
| **Labeling convention** | A hospital measures or defines the disease differently, for example a lower AAA size cut-off | The model is scored against labels that follow another rule |
| **Shortcut** | The label lines up with something that is not anatomy, such as the scanner or "AAA surveillance" in the exam name | A model can learn the shortcut instead of the disease |

**Who it is for.** A regulated developer characterising test and validation cohorts, a hospital AI committee deciding whether a
model will work on its own patients, and a data network that cannot move its data (a federated version computes the same audit
from summaries). Tests, results and limits are in [`REPORT.md`](REPORT.md).

## Results at a glance

| | |
| --- | --- |
| Planted problems found | **9 of 9** (central audit), **9 of 9** (federated audit, from summaries only) |
| Clean hospitals called clean | 1 of 2 (F yes; A raises one borderline strong flag, p = 0.005, q = 0.038) |
| False alarms | 2 strong (A's shortcut, E's contrast-phase mix), 0 weak |
| False-alarm rate with nothing to find | 0.2% strong (0.7% strong or weak) over 434 shuffled-data tests |
| Smallest problem caught (≥ 80% of 10 trials) | 3 mm diameter shift · 12 extra AAA cases · 26 mm AAA cut-off · 25% thick-slice scans · exam names giving away 60% of AAA cases · 5 hidden repeats |
| Central vs federated | the same flag in 41 of 42 hospital × problem-type cells |
| Reproducibility | two full runs give identical results (every effect, p-value and flag) |
| Full report | [`REPORT.md`](REPORT.md); one-page summary in [`SUMMARY.md`](SUMMARY.md); design rationale in [`docs/STUDY_DESIGN.md`](docs/STUDY_DESIGN.md) |

The answer keys are public, and the tests were adjusted while looking at results from all seven hospitals, so these
scores are from the same hospitals the tests were tuned on, so they are **not a blind test**.

## Reproduce

**1. Environment** (Python 3.12, exact versions pinned):

```bash
conda env create -f environment.yml
conda activate hack
```

**2. Data.** The tables (about 10 MB) are public on Hugging Face as `slicepoint/slicepoint-hospitals`:

```bash
hf download slicepoint/slicepoint-hospitals --repo-type dataset --local-dir data/hospitals \
    --include "hospital_*/*.parquet" --include "manifest.json"
```

The CT volumes and masks (about 14 GB) are only needed for the one image cell in section 1b; it skips itself without them.
To keep the data somewhere else, set `IID_DATA_ROOT=/path/to/hospitals`.

**3. Run everything** (about 4 minutes):

```bash
bash run_all.sh
```

This regenerates `iid_audit.ipynb` from `_scripts/make_audit.py`, runs the federated audit through the official harness,
and executes the notebook. Or open `iid_audit.ipynb` and run all cells: it finds the data next to itself and runs the
federated audit itself if its outputs are missing.

Every run writes `audits/run_info.json` with the time, Python and package versions, every setting, and the sha256 of every
data file. The 20 files covered by the dataset's own `manifest.json` (hospitals A–E) are checked against it. Seeds are
fixed (`SEED = 0` in the notebook, fixed seeds in `federated/`).

## Run it on a single dataset

You don't need seven hospitals. `single/audit_one.py` audits **one** dataset, alone or against a reference:

```bash
# one dataset, nothing else
python single/audit_one.py --data path/to/my_hospital

# one dataset against reference hospitals (a hospital folder, or a root with hospital_* folders)
python single/audit_one.py --data path/to/my_hospital --reference data/hospitals
```

`--data` is a folder with `features.parquet` and `labels.parquet`, and, if you have them, `predictions.parquet` and
`embeddings.parquet` (the same tables as the seven hospitals). A dataset that is also inside the reference is left out of it.
Output goes to `single/out/<name>/`: `report.md` (findings by severity, the model's numbers, every test, and what could not
run), `results.csv`, `severity.csv` and `run_info.json`.

| | Alone | With a reference |
| --- | --- | --- |
| Clustering: repeat patients, near-duplicate scans, hidden repeats under new IDs | yes | yes, plus the same people found in the reference |
| Shortcut: AAA vs scanner, phase, thickness, kVp, and diagnosis words in the exam name | yes | yes, plus exam names used only here |
| Labeling: AAA labels vs the 30 mm rule, labeled-vs-model diameter shift | yes | yes, plus the slope |
| The model: sensitivity, specificity, diameter error, Dice, scans with no output | yes | yes, plus against the reference |
| Label prior, population, acquisition (mix and "which hospital?" classifiers) | **not run** | yes |

Alone, a clean result means "no internal problems", not "matches the data the model was trained on": the comparisons with
other hospitals are listed under *Not evaluated*. Checks that need a missing column (no model predictions, no embeddings) are
skipped and listed the same way. Two cautions with a reference: a small reference gives less power (a single reference
hospital can only reach a weak flag on a handful of cases), and the comparison is only as representative as the reference.

`python single/check_parity.py` audits each of the seven hospitals against the other six and compares with the notebook: **39 of 42**
cells identical, and a flag is present in the same cells in **40 of 42**. The differences are borderline flags (A's shortcut,
E's label prior, the strength of E's contrast-phase flag), because the single-dataset tool corrects over one hospital's
roughly 26 tests where the notebook corrects over all 175. It takes about 4 minutes.

## What is where

| Path | What |
| --- | --- |
| `iid_audit.ipynb` | The audit. §1–6 one problem type each · §7 summary, flagging rule and false-discovery check · §8 does it matter for the model · §9 negative and positive controls · §10 answer key · §11 severity · §12 the three customers · §13 one-page summary |
| `_scripts/make_audit.py` | Generates the notebook (edit here, not in the notebook) |
| `single/audit_one.py` | Audits one dataset alone or against a reference; `single/check_parity.py` checks it against the notebook |
| `federated/my_audit.py` | Runs inside each hospital; returns summaries only (passes the audit harness; see "Data source and credits") |
| `federated/aggregate.py` | Runs the same tests centrally from the summaries |
| `federated/run_federated.sh` | Round 1 (network mean embedding) → round 2 (duplicate fingerprints) → aggregate |
| `audits/` | Tables from the last run: `results.csv` (every test), `scoreboard.csv`, `severity.csv`, `scorecard.csv`, `developer_subgroups.csv`, `committee_verdicts.csv`, `federated_vs_central.csv`, `run_info.json` |
| `federated/out/` | Federated results, the Bloom-filter hospital-pair overlaps, estimated people per hospital |
| `environment.yml`, `run_all.sh` | Environment and one-command reproduction |
| `SUMMARY.md` | One-page summary for non-ML readers, written by the notebook (section 13) from the run's numbers |
| `REPORT.md` | The full write-up: starting plan, what we found, the tests, each hospital, the final tool |
| `explore/` | Exploratory notebooks from before the audit (data readers, side-by-side hospital comparison, first hunt); not needed to reproduce |
| `docs/` | `STUDY_DESIGN.md`: objectives, design choices and why, how the work is judged |

## Methods in one paragraph

Scans are first grouped into **people**: scans that share a patient ID or are near-identical images (centred embedding
similarity above a threshold learned from known same-patient pairs), across all hospitals. Each hospital is then compared with
all the others pooled, and chance comes from fake hospitals of the same number of **people** drawn from the pool, so repeat
scans always move together; a two-pass exclusion keeps one extreme hospital from distorting the reference. A test raises a flag
only if its **Benjamini–Hochberg q-value** over all chance-based tests is ≤ 0.05 (strong) or ≤ 0.10 (weak) **and** the effect
reaches a minimum set in clinical units (for example 2 mm of diameter, 5 points of AAA rate, total variation 0.20 for a
scan-type mix). Model impact is measured with person-level intervals (exact for rates). A negative control (people shuffled
into fake hospitals) measures the false-alarm rate over every between-hospital, classifier and shortcut test, and positive
controls (each flaw planted ten times at increasing size) give detection limits. The federated version uses only counts,
histograms on fixed bins, regression sums, embedding moments in a shared random projection, and a Bloom filter of SimHash
codes for cross-hospital linkage.

## Limits

- The baseline model was trained on this dataset, so its absolute performance is optimistic. Comparisons between
  hospitals still hold.
- The recovery score is not a blind test: the answer keys were public and the tests were tuned on all seven hospitals.
- The q-values are computed over the 175 tests of one audit; the single-dataset mode, with fewer tests, is less stringent.
- Detection limits come from planting flaws into one hospital (F), ten trials per size; real flaws may be easier or harder
  to see.
- E's lumen-versus-wall measurement offset (+0.6 mm) is below the audit's 3 mm detection limit. Only E's 25 mm cut-off is
  caught. E's sensitivity (0% against 91%) is mostly its labeling convention, but the model also misses both aortas of 30 mm
  or more (0 of 2, too few to judge).
- Federated: no classifier AUC (a Gaussian Fréchet distance stands in), measures are resampled one at a time, the Bloom
  filter counts shared scans but does not say which, there is no federated negative control, and about 300 small-count cells
  per hospital would need coarser bins on a network that suppresses counts under 5.

## Data source and credits

The audit runs on the **SlicePoint Hospitals** dataset (Hugging Face: [`slicepoint/slicepoint-hospitals`](https://huggingface.co/datasets/slicepoint/slicepoint-hospitals),
Asher Informatics PBC; the SlicePoint project is at [github.com/AshMatics/slicepoint](https://github.com/AshMatics/slicepoint)).
It is licensed CC BY 4.0 and is modified from the **TotalSegmentator dataset v2.0.1** (University Hospital Basel): a subset of its
abdominal CT scans, sampled, perturbed and re-identified into seven simulated hospitals, with derived tables added. The
planted problems and their answer keys are published in the dataset card. Segmentations are by the TotalSegmentator model
(Apache-2.0) and image embeddings by [Merlin](https://huggingface.co/stanfordmimi/Merlin) (MIT).

The federated audit runs through the audit harness (`harness.py`) from the same repository; put it in `harness/` or set
`HARNESS=/path/to/harness.py`.

If you use this work, please also cite TotalSegmentator: Wasserthal J. et al., *Radiology: Artificial Intelligence* 2023;5(5),
[doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024); dataset
[doi:10.5281/zenodo.10047292](https://doi.org/10.5281/zenodo.10047292).

## What can be shared

The code and the summary tables in `audits/` and `federated/out/` can be shared. The data stays under its source licence (see
above) and is not redistributed here.
