# IID audit of seven simulated hospitals

A tool that checks whether data from several hospitals can safely be treated as independent and identically distributed (IID),
and, if it cannot, says where it breaks, how much it matters for an AI model, and what to do about it. It is built and tested on
seven simulated hospitals of abdominal CT used to detect abdominal aortic aneurysm (AAA), and it also runs on a single dataset of
your own.

## Why this exists

Medical AI models are usually validated as if every case were independent and identically distributed: each scan stands alone,
and all scans come from the same population. In multi-site imaging data that is often false, and when it is, reported accuracy
can overstate how well a model will work at a new hospital. "We shuffled the data" does not fix it: shuffling neither separates
scans of the same person nor removes differences between hospitals.

Developers, hospital AI committees and research networks all end up asking the same questions: can this data be combined, and can
this evaluation be trusted? This tool answers them with evidence, and measures its own false-alarm rate and the smallest problem
it can detect, so you know how far to trust it.

## What it checks

Six ways the IID assumption breaks:

| Problem | What goes wrong | Why it matters |
| --- | --- | --- |
| **Clustering and duplication** | The same person is counted more than once, or appears at two hospitals, sometimes under a new ID | Repeat scans carry the same label and move together, so the evidence is overstated and training and test can share a patient |
| **Label prior** | The disease is more or less common, or aortas are larger or smaller | Predictive values (PPV, NPV) do not transfer to a hospital with a different case mix |
| **Population** | Different ages, sex mix or body size | Performance can differ by subgroup, and the model may not have seen this population |
| **Acquisition and scanner** | Different scanners, contrast phase, slice thickness or settings | A model trained on one protocol can fail on another |
| **Labeling convention** | A hospital measures or defines the disease differently, for example a lower AAA size cut-off | The model is scored against labels that follow another rule |
| **Shortcut** | The label lines up with something that is not anatomy, such as the scanner or a diagnosis written in the exam name | A model can learn the shortcut instead of the disease |

## What you get

For every hospital in your data:
- **Flags** for each problem type, with the evidence behind them: the numbers, what chance would give, and how big the effect is.
- **Severity** (high, medium or low) and a **recommended action** for each flag.
- **Model impact:** the AI model's sensitivity, specificity, diameter error and outline quality at that hospital, with honest
  confidence intervals, and a re-score under the standard 30 mm AAA definition.
- **Answers for three audiences:** a regulated developer (test and validation cohorts, independence, subgroup evidence), a hospital
  AI committee (go, caution or no-go from summary statistics, plus what to monitor after go-live), and a data network that cannot
  move its data (the same audit from summaries only).
- **A one-page summary** in plain language.

## Quick start

There are three ways to use it. All need the environment first (Python 3.12, exact versions pinned):

```bash
conda env create -f environment.yml
conda activate hack
```

### 1. Run the full audit on the seven hospitals

Download the tables (about 10 MB; the source is credited at the end):

```bash
hf download slicepoint/slicepoint-hospitals --repo-type dataset --local-dir data/hospitals \
    --include "hospital_*/*.parquet" --include "manifest.json"
```

Then run everything (about 4 minutes):

```bash
bash run_all.sh
```

This regenerates `iid_audit.ipynb`, runs the federated audit, and executes the notebook, which writes the result tables to
`audits/` and a one-page `SUMMARY.md`. You can also open `iid_audit.ipynb` and run all cells. To keep the data elsewhere, set
`IID_DATA_ROOT=/path/to/hospitals`. The CT volumes (about 14 GB) are optional and used for one image cell only.

### 2. Audit your own dataset

You do not need seven hospitals. `single/audit_one.py` audits **one** dataset, alone or against reference hospitals:

```bash
# one dataset, nothing else
python single/audit_one.py --data path/to/my_hospital

# one dataset against reference hospitals (a hospital folder, or a root with hospital_* folders)
python single/audit_one.py --data path/to/my_hospital --reference path/to/references
```

Output goes to `single/out/<name>/`: `report.md` (findings by severity, the model's numbers, every test, and what could not
run), `results.csv`, `severity.csv` and `run_info.json`.

| Check | Alone | With a reference |
| --- | --- | --- |
| Repeat patients, near-duplicate scans, hidden repeats under new IDs | yes | yes, plus the same people found in the reference |
| Shortcuts: AAA against scanner, phase, thickness, kVp, and diagnosis words in the exam name | yes | yes, plus exam names used only here |
| Labeling: AAA labels against the 30 mm rule, labeled-versus-model diameter shift | yes | yes, plus the slope |
| The model: sensitivity, specificity, diameter error, Dice, scans with no output | yes | yes, plus against the reference |
| Label prior, population, acquisition (mix and "which hospital?" classifiers) | **not run** | yes |

**Alone, a clean result means "no internal problems", not "matches the data the model was trained on".** The comparisons with other
hospitals are listed under *Not evaluated*, with the reason. To run them, give it a reference.

### 3. Audit a network that cannot pool its data

The federated version runs inside each hospital and shares only summaries (counts, histograms on fixed bins, regression sums,
embedding moments in a shared random projection, and a Bloom filter that finds the same patient at two hospitals without sharing
scans). A central party combines them and runs the same tests.

```bash
bash federated/run_federated.sh [DATA_ROOT]
```

Round 1 computes the network's mean embedding; round 2 adds the duplicate fingerprints; then the summaries are aggregated. It runs
through an audit harness that rejects anything row-level (see "Data source and credits"; set `HARNESS=/path/to/harness.py`). The
harness is a check that no row-level data leaves, not a privacy guarantee.

## Input format

Each hospital is a folder of parquet tables, one row per CT scan:

| Table | Needed? | Columns |
| --- | --- | --- |
| `features.parquet` | required | `case_id`, `patient_id`; optional, each unlocks checks: `age_band`, `sex`, `scanner_vendor`, `contrast_phase`, `slice_thickness_mm`, `slice_thickness_class`, `kvp`, `study_description`, `protocol_name`, `aorta_hu_mean`, `aorta_hu_sd`, `organ_volumes_liver`, `organ_volumes_spleen`, `organ_volumes_kidney_left`, `organ_volumes_kidney_right` |
| `labels.parquet` | required | `case_id`, `aaa` (true/false), `max_aortic_diameter_mm`; optional `aaa_size_class` |
| `predictions.parquet` | optional | `case_id`, `pred_max_diameter_mm`, `pred_aaa`, `pred_aorta_dice` (the AI model's output) |
| `embeddings.parquet` | optional | `case_id`, `emb_0` ... `emb_2047` (an image fingerprint per scan from a CT foundation model) |

Without predictions the model checks are skipped; without embeddings the duplicate and image-based checks are skipped. Anything
skipped is listed with the reason, never guessed.

## Reading the results

**A test raises a flag only if both conditions hold.**
1. **It beats chance after correcting for the number of tests.** Chance is measured with fake hospitals of the same number of *people*
   (scans of one person always move together). The flag uses the Benjamini-Hochberg q-value: **strong** at q <= 0.05, **weak** at
   q <= 0.10.
2. **The effect is big enough to matter clinically.** For example 2 mm of diameter, 5 points of AAA rate, a total variation of 0.20 for a
   scanner or phase mix, 3% of AAA labels that break the 30 mm rule.

**Rule-based checks** (a person found at two hospitals) have no chance level: one confirmed match is a finding.

**Severity**
- **High:** the flag changes what the model's numbers mean (a different labeling convention, people shared between hospitals,
  the diagnosis in the exam name, or a measured performance difference).
- **Medium:** strong, and at least twice the minimum that matters, with no measured change in the model.
- **Low:** everything else.

**What to do about each problem**

| Problem | Typical action |
| --- | --- |
| Clustering and duplication | Count people, not scans; deduplicate across hospitals before any train/test split; split and resample by person; report the effective sample size |
| Label prior | Report results per AAA size class; do not carry PPV or NPV across hospitals with a different case mix |
| Population | Report results by age band and sex; check the intended-use population covers this one |
| Acquisition and scanner | Report results by protocol; validate on the new protocol before use, and add it to training if it is missing |
| Labeling convention | Re-label to one definition before training or scoring; never mix conventions in one test set |
| Shortcut | Remove the leaking field from anything the model can see, retest with it masked, and stratify splits by it |

**Reading the model numbers.** Sensitivity and specificity come with exact 95% intervals with the person as the unit, so a small
cohort gets a wide interval rather than a false "100%". The re-score under the 30 mm definition separates "the model is worse
here" from "this hospital defines the disease differently".

**Where to look for your question**

| If you want to know | Look at |
| --- | --- |
| Is my validation set independent of my training set? | People against scans, and any people shared between hospitals or cohorts (notebook section 12a; `report.md` "People, not scans") |
| Will this model work on my patients? | The committee verdict and its reasons, and the monitoring plan (notebook section 12b) |
| Can we combine these hospitals' data? | The flags by problem type and the severity table (`audits/severity.csv`; `report.md` "Findings") |
| What can we audit without sharing data? | The federated comparison (notebook section 12c) |
| Why was a check not run? | The *Not evaluated* table |

## How far to trust it

The audit is checked against itself, not just against known answers:
- **False alarms.** People are shuffled into fake hospitals, so there is nothing to find, and the whole audit is run on them: **0.2%**
  of 434 tests raised a strong flag (0.7% strong or weak). This covers every between-hospital, classifier and shortcut test.
- **Detection power.** Known flaws are planted at increasing size, ten times per size. The smallest caught as strong in at least 80%
  of trials: a 3 mm diameter shift, 12 extra AAA cases, a 26 mm AAA cut-off, 25% thick-slice scans, exam names giving away 60% of
  AAA cases, and 5 hidden repeat scans.

**These are not a blind test.** The published answer keys for the seven hospitals were visible while the tests were tuned, so
recovering the planted problems is a check of the method against known answers, not evidence that it generalises to new hospitals.
Independent validation on new, sealed scenarios is the obvious next step.

## Limits

- The AI model was trained on this data, so its absolute accuracy is optimistic; comparisons between hospitals still hold.
- Hospitals have 80 to 100 scans and few AAA cases, so intervals are wide and one case moves sensitivity by several points.
- The q-values are computed over the tests of one audit; the single-dataset mode, with fewer tests, is less stringent than the full
  audit. A small reference gives less power, and a comparison is only as representative as its reference.
- Detection limits come from planting flaws into one hospital; real flaws may be easier or harder to see.
- A very small measurement offset (well under the 3 mm detection limit) cannot be caught.
- Federated: no classifier AUC (a Gaussian Frechet distance stands in), measures are resampled one at a time, the Bloom filter counts
  shared scans but does not say which, there is no federated false-alarm control, and about 300 small-count cells per hospital
  would need coarser bins on a network that suppresses counts under 5.
- "Same person" means near-identical images, checked against sex, age band, contrast phase and diameter. It is strong evidence,
  not proof of identity.

## What is where

| Path | What |
| --- | --- |
| `iid_audit.ipynb` | The audit: one section per problem, summary and flagging rule, model impact, controls, severity, the three audiences, one-page summary |
| `_scripts/make_audit.py` | Generates the notebook (edit here, not in the notebook) |
| `single/audit_one.py` | The single-dataset mode; `single/check_parity.py` checks it against the notebook |
| `federated/my_audit.py` | Runs inside each hospital and returns summaries only |
| `federated/aggregate.py` | Runs the same tests centrally from the summaries |
| `federated/run_federated.sh` | Round 1, round 2, aggregate |
| `audits/` | Tables from the last run: every test, scoreboard, severity, committee verdicts, developer subgroups, federated comparison, and `run_info.json` |
| `federated/out/` | Federated results, Bloom-filter overlaps, estimated people per hospital |
| `SUMMARY.md` | One-page summary written by the notebook from the run's numbers |
| `REPORT.md` | The full write-up of method, findings and validation |
| `docs/STUDY_DESIGN.md` | Objectives, design choices and why, how the work is judged |
| `explore/` | Exploratory notebooks from before the audit; not needed to reproduce |
| `environment.yml`, `run_all.sh` | Pinned environment and one-command run |

Every run writes `audits/run_info.json` with the time, Python and package versions, every setting and the sha256 of every data file,
and seeds are fixed, so a rerun gives identical results.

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
