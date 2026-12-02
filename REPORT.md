# Auditing the IID assumption across hospitals: method, findings and tool

**An audit of seven simulated hospitals of abdominal CT used to detect abdominal aortic aneurysm (AAA).**

This report describes the objective and design of the audit, the six problems it looks for and the tests used for each, what
it found at each hospital, how far the audit itself can be trusted, and the tool that results. Every number is taken from the
last run of `iid_audit.ipynb` (tables in `audits/` and `federated/out/`). The design rationale is in
[`docs/STUDY_DESIGN.md`](docs/STUDY_DESIGN.md); a one-page version is in [`SUMMARY.md`](SUMMARY.md); instructions to reproduce
are in [`README.md`](README.md).

---

## Contents

1. [Summary](#1-summary)
2. [Background and objectives](#2-background-and-objectives)
3. [Design and rationale](#3-design-and-rationale)
4. [Data](#4-data)
5. [The six problems](#5-the-six-problems)
6. [Methods](#6-methods)
7. [Findings by hospital](#7-findings-by-hospital)
8. [Effect on the model](#8-effect-on-the-model)
9. [Validation of the audit](#9-validation-of-the-audit)
10. [The three audiences](#10-the-three-audiences)
11. [The tool](#11-the-tool)
12. [Limitations](#12-limitations)
13. [Future work](#13-future-work)

---

## 1. Summary

**Problem.** Medical AI models are validated on the assumption that cases are independent and identically distributed (IID).
In multi-site imaging data that is often false: the same patient is scanned repeatedly or at two hospitals, hospitals differ
in who they scan and how, some define the disease differently, and some record fields that give the answer away.

**What was built.** An audit that compares each hospital with all the others pooled and asks, for six kinds of problem,
whether the difference is (a) beyond what chance produces after correcting for the number of tests and (b) large enough to
matter clinically. It ties each flag to the baseline model's behaviour at that hospital, ranks severity, proposes an action,
and answers three audiences: a regulated developer, a hospital AI committee and a data network that cannot move its data. A
federated version computes the same audit from summaries that leave each hospital, and a single-dataset mode runs it on one
hospital alone or against reference hospitals.

**Results on the seven hospitals.**

| | |
| --- | --- |
| Planted problems found | **9 of 9** (central audit); **9 of 9** (federated audit, from summaries only) |
| Clean hospitals called clean | F is clean. A raises one strong flag, a false alarm (section 7) |
| False alarms | 2 strong (A's shortcut, E's contrast-phase mix), 0 weak |
| False-alarm rate with nothing to find | **0.2%** strong, 0.7% strong or weak, over 434 shuffled-data tests covering every between-hospital, classifier and shortcut test |
| Smallest problem caught (in ≥ 80% of 10 trials) | a 3 mm diameter shift; 12 extra AAA cases; a 26 mm AAA cut-off; 25% thick-slice scans; exam names giving away 60% of AAA cases; 5 hidden repeat scans |
| Central against federated | the same flag in 41 of 42 hospital × problem-type cells |
| Reproducibility | two full runs give identical results (every effect, p-value and flag) |

**What the audit found.** Hospital B counts the same people repeatedly: 80 scans are 40 people. B, E and G share patients
across hospitals. C scans every patient on one protocol, D has a different case mix, E defines AAA differently, and G's exam
names give the diagnosis away. F is clean. For the baseline model, the consequential finding is at E: its sensitivity is 0%
against 91% elsewhere, because 5 of its 7 AAA labels are aortas under 30 mm, which the model, by design, calls normal.

**The main caveat.** The published answer keys were visible while the tests were tuned on all seven hospitals. The recovery
score (9 of 9) is therefore **not a blind test**. The false-alarm rate, the detection power and the agreement
between implementations do not depend on the keys.

---

## 2. Background and objectives

The audit was designed for a published problem set, "IID Is a Lie": seven virtual hospitals of abdominal CT,
most hiding at least one flaw that would affect an AI model, and three audiences with different questions.

| Audience | Question |
| --- | --- |
| Regulated developer | "Characterize my test and external-validation cohorts for my regulatory and clinical team." |
| Hospital AI committee | "Will this AAA model work on our patients, and what should we watch after go-live?" |
| Data network | "I have six hospitals and can't move their data. Can I audit them anyway?" |

**Objectives.** For each hospital, (1) find where the IID assumption breaks and in which way; (2) separate real differences
from chance and from differences too small to matter; (3) say whether each changes the model's behaviour, how urgent it is, and
what to do; (4) answer the three audiences. The full statement is in the design document.

---

## 3. Design and rationale

The principles below were set out in [`docs/STUDY_DESIGN.md`](docs/STUDY_DESIGN.md). This section gives the reasoning, and the
alternatives that were considered and set aside.

| Decision | Alternative considered | Why this choice |
| --- | --- | --- |
| **Reference: all other hospitals pooled**, minus clearly extreme ones (two-pass) | Compare each hospital with one designated clean hospital (A) | A single reference is one small sample (100 scans) with its own chance quirks, and it is clean only by assumption. Pooling gives a larger, more varied reference. The two-pass step stops one extreme hospital (D, for example) from making every other hospital look odd. |
| **Unit: the person.** Scans are grouped into people before any test: a shared patient ID or a near-identical image, across all hospitals | Resample scans, or patients by ID | Repeat scans carry the same label and move together, so scan-level resampling overstates the evidence and lets duplicates make a hospital look different. Patient IDs alone miss repeats registered under new IDs and people seen at two hospitals. |
| **Chance level: fake hospitals of the same number of people** drawn from the pooled data | Split a clean hospital into halves and compare them | A split of a 100-scan hospital does not match the sizes of the 80-scan hospitals and ignores clustering. Fake hospitals of the right size, drawn by person, build the clustering into the null. More fake hospitals are drawn (up to 5,000) when none is as extreme, so small p-values are resolved. |
| **Flag = corrected q-value *and* a clinical minimum effect** | Raw p ≤ 0.05 | The audit runs about 175 chance-based tests, so some small p-values are luck; and with enough data a trivial difference is significant. Flags use the Benjamini–Hochberg q-value (≤ 0.05 strong, ≤ 0.10 weak), and the effect must reach a minimum in clinical units (for example 2 mm of diameter, 5 points of AAA rate). The minimums were set before looking at the answer keys. |
| **Tie every flag to the model**, with person-level intervals, and re-score under the standard 30 mm definition | Report differences in the data only | A clinician asks whether the model's behaviour changes. A different definition of AAA, for example, can look like a model failure. |
| **Validate the audit**: negative control, positive control, answer-key score | Report only the key score | The key is public, so the score alone cannot show how often the audit cries wolf or how small a problem it misses. |
| **Federated version from fixed-bin summaries and a Bloom filter** | Skip it, or pool the data | The data network cannot pool. The comparison with the central audit shows what is lost. |
| **Rule-based checks for cross-hospital people** | A chance test | A person should never appear at two hospitals, so one confirmed match is a finding and needs no p-value. |

The first exploratory comparison used hospital A as the reference, with an A-versus-A noise null. It surfaced the loud
problems but had the weaknesses in the first two rows above, which led to the design in this table.

---

## 4. Data

Each hospital is a folder of four tables, one row per CT scan. Hospital A has 100 scans and each other hospital 80, so
**580 scans in all**.

| Table | Contents |
| --- | --- |
| `features` | Patient ID, age band, sex, scanner maker, contrast phase (dye or none, and timing), slice thickness, tube voltage (kVp), the free-text exam name and protocol name, aorta brightness (`aorta_hu_mean`, `aorta_hu_sd`), liver, spleen and kidney volumes |
| `labels` | The hospital's own truth: the maximum aortic diameter in mm, AAA yes/no, and an AAA size class |
| `predictions` | The baseline model's output: its diameter, AAA yes/no, and how well its aorta outline fit (Dice) |
| `embeddings` | A 2,048-number fingerprint of each image from a CT foundation model (Merlin); similar scans have similar fingerprints |

The CT volumes and aorta masks (about 14 GB) are used for one optional image cell. The audit runs on the small tables
(about 10 MB). The data are published on Hugging Face as the **dataset** `slicepoint/slicepoint-hospitals`, built from the
public TotalSegmentator v2.0.1 collection (University Hospital Basel, CC BY 4.0). The models that produced the masks,
predictions and embeddings ran when the dataset was built; the audit reads only their outputs.

**Source and credits.** SlicePoint Hospitals (Hugging Face `slicepoint/slicepoint-hospitals`, Asher Informatics PBC; CC BY 4.0), modified
from the TotalSegmentator dataset v2.0.1 (Wasserthal J. et al., *Radiology: Artificial Intelligence* 2023;5(5),
doi:10.1148/ryai.230024; dataset doi:10.5281/zenodo.10047292). Segmentations are by the TotalSegmentator model (Apache-2.0)
and embeddings by Merlin (MIT).

The **baseline model was trained on this dataset**, so its absolute performance is optimistic. Comparisons between hospitals
still hold because the same model measures every hospital.

---

## 5. The six problems

| # | Problem | The question | Columns that reveal it | Why it matters |
| --- | --- | --- | --- | --- |
| 1 | **Clustering and duplication** | Is the same person counted many times, or present at two hospitals? | `patient_id`, the embeddings | Repeat scans are not independent evidence, so accuracy looks more certain than it is. The same person in training and test leaks the answer. |
| 2 | **Label prior** | Is AAA much more or less common, or are aortas larger or smaller? | AAA rate, size class, diameter | Predictive values depend on how common the disease is, so they do not transfer. |
| 3 | **Population** | Are these different kinds of patients? | Age band, sex, organ volumes | Performance can differ by subgroup, and the model may not have seen this population. |
| 4 | **Acquisition and scanner** | Were scans taken differently? | Scanner maker, contrast phase, slice thickness, kVp, aorta brightness, the embeddings | A model trained on one protocol can fail on another. |
| 5 | **Labeling convention** | Does this hospital measure or define AAA differently? | Labeled diameter against the model's; the diameter where "AAA" switches on | The model is scored against labels; if the labels follow another definition, the score is meaningless. |
| 6 | **Shortcut** | Can a model cheat? | Within one hospital: AAA against scanner, phase, thickness, kVp, and words in the exam name | A model can learn the scanner or the paperwork instead of the aneurysm. |

---

## 6. Methods

### 6.1 People, before any test

Scans are grouped into **people** first, because every test resamples people.

1. Compare every scan with every other by cosine similarity of the **centred** embeddings (the pooled mean is subtracted, so
   the similarity reflects what differs between scans rather than what all abdominal CTs share).
2. **Learn the same-person threshold from known repeats.** Scans that share a `patient_id` are known to be one person. The
   least similar of the **25 known pairs** scores 0.986, so the threshold is **0.981** (0.005 margin below it).
3. **Link** any pair above the threshold or sharing a patient ID, and group the links into people across all hospitals
   (union-find).
4. **Pairs above the threshold with different `patient_id`s** are *hidden repeats*; pairs between hospitals are *shared
   people*, checked against the tables (sex, age band, contrast phase and labeled diameter must agree on at least 3 of 4).

The call is not close. The least similar pair merged as one person scores 0.982; the **most similar pair kept as different
people scores 0.942**; 99.9% of pairs from different hospitals are below 0.767. All **6** cross-hospital matches were
confirmed by the tables.

**Why B has 60 pairs from 40 people.** Three scans of one person make 3 pairs. B's grouping gives 20 people with three scans
each (20 × 3 = 60 pairs) and 20 people with one scan, so 80 scans are 40 people; by patient ID alone B looks like 60 patients.

### 6.2 The test machinery

- **Reference.** Each hospital is compared with all others pooled, leaving it out. A **two-pass exclusion** runs each test
  once, drops any hospital that is clearly extreme on that measure (p ≤ 0.01 and z ≥ 4) from the reference, and runs it again.
- **Chance.** Thousands of fake hospitals of the same number of **people** are drawn from the pooled data, and the real value
  is placed among them. When no fake hospital is as extreme, up to 5,000 are drawn so the p-value is resolved.
- **Flag.** A test raises a flag only if **both** hold:
  - its **Benjamini–Hochberg q-value** over all chance-based tests is ≤ 0.05 (**strong**) or ≤ 0.10 (**weak**). In this audit
    there are 175 such tests, and q ≤ 0.05 corresponds to p ≤ 0.0050;
  - its **effect reaches a minimum that matters clinically** (table below).
- **Rule-based checks.** A person found at two hospitals involves no chance and is not corrected.

| Problem | Test | Minimum effect that matters |
| --- | --- | --- |
| Clustering | share of cases from repeat patients | 10% of cases |
| | near-duplicate scan pairs; pairs with different patient IDs | 1 pair |
| | people found at another hospital (rule-based) | 1 person |
| Label prior | AAA rate difference | 5 points |
| | aorta diameter distribution (Wasserstein) | 2 mm |
| | AAA size-class mix (total variation) | 0.10 |
| Population | age-band mix (total variation) | 0.20 |
| | share female | 10 points |
| | organ volumes (Wasserstein, in standard deviations) | 0.3 SD |
| Acquisition | scanner, contrast phase, slice thickness, kVp mix (total variation) | 0.20 |
| | "which hospital?" classifier from scan settings or image fingerprints (AUC) | 0.70 |
| | contrast phase against aorta brightness mismatch rate | 5 points |
| Labeling | disagreement with the 30 mm rule | 3% of cases |
| | steady residual shift (labeled minus model diameter) | 2 mm |
| | label-versus-model slope difference | 0.10 |
| Shortcut | AAA against a category within one hospital (total variation) | 0.30 |
| | AAA against diagnosis words, or exam names used only here | 0.30 |

*Total variation* is the share of cases that would have to change category to make two mixes identical: 0 means the same, 1
completely different.

### 6.3 The tests by problem

**1. Clustering.** The effective sample size `n_eff = n / (1 + (k̄ − 1)·ρ)`, where ρ is the ICC of the labeled diameter; a
permutation test on the share of cases from repeat patients; a count of near-duplicate pairs against the other hospitals'
median (Poisson); and the rule-based search for people at two hospitals (section 6.1).

**2. Label prior.** Difference in AAA rate; total variation of the AAA size-class mix; Wasserstein distance (in mm) between
diameter distributions.

**3. Population.** Total variation of the age-band mix; difference in share female; Wasserstein distance of organ volumes as
a body-size stand-in.

**4. Acquisition.** Total variation of scanner, phase, thickness and kVp mixes; two **classifier tests** that ask whether a
quick model can tell this hospital from the rest from (a) the scan settings or (b) the image fingerprints, with folds split by
person, a fixed random projection of the embeddings (nothing fitted outside the training fold) and scaling fitted inside each
fold; and the mismatch between the recorded contrast phase and the aorta brightness (no contrast under about 100 HU, venous
120–200, arterial above 200).

**5. Labeling.** The baseline model is a **common ruler**, since it measures every hospital the same way. Tests: the
**residual** (labeled minus model diameter), where a steady shift suggests a different way of measuring; the **AAA cut-off**,
counted as labels that disagree with the standard ≥ 30 mm rule; and the label-versus-model slope.

**6. Shortcut.** Inside one hospital, does AAA line up with something that is not anatomy? The AAA label is shuffled within
the hospital and the total variation between AAA and non-AAA cases recomputed, for scanner, phase, slice thickness and kVp.
For free text, the exam and protocol names are searched for diagnosis words (*AAA, aneurysm, surveillance, EVAR, endoleak,
follow-up, repair, stent*) and for names used at no other hospital, with a one-sided Fisher exact test.

### 6.4 Does it matter for the model? The impact tests

For each hospital: **sensitivity**, **specificity**, **diameter error**, **Dice** and the **share of scans with no output**.
Intervals have the **person** as the unit: **exact (Clopper–Pearson)** for rates, so a perfect score on a few cases still gets
an honest lower bound, and resampling of people for error and Dice. Each hospital is compared with the rest by the same
fake-hospital test; a difference **matters** only if its q-value (over every hospital × metric) is ≤ 0.05 and it exceeds a
clinical minimum. Every hospital is also **re-scored under the standard 30 mm definition** to separate a worse model from a
different definition of AAA.

### 6.5 Severity

| Severity | Rule |
| --- | --- |
| **High** | The flag changes what the model's numbers mean: a different labeling convention; people at two hospitals, or at least 20% of scans repeating a person; the diagnosis in the exam name; or a measured performance difference in a matching problem family |
| **Medium** | Strong, with an effect at least twice the minimum that matters, but no measured change in the model |
| **Low** | Otherwise |

A labeling flag removes sensitivity and specificity impact hits from other families, since the labeling convention already
explains them. Every flag carries an action, for example: re-label to one definition before training or scoring; count people,
not scans, and split by person; remove the leaking field and retest.

---

## 7. Findings by hospital

Strong flags ● and weak flags ○. "Planted" is what the published answer key lists. After the correction the audit raises
**27 flags** (25 strong, 2 weak).

| Hospital | Clustering | Label prior | Population | Acquisition | Labeling | Shortcut | Planted | Committee verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A** | – | – | – | – | – | ● *(false alarm)* | nothing (clean) | GO |
| **B** | ● | – | – | – | – | – | repeat patients, hidden IDs; patients shared with E and G | CAUTION |
| **C** | – | – | – | ● | – | – | all thick-slice, all venous | CAUTION |
| **D** | – | ● | ● | ● | – | ● *(side effect)* | more AAA, older, more male, more arterial | CAUTION |
| **E** | ● | ○ *(side effect)* | – | ● *(false alarm)* | ● | – | lumen measurement with a 25 mm cut-off; 2 patients shared with B | **NO-GO** |
| **F** | – | – | – | – | – | – | nothing (clean) | GO |
| **G** | ● | – | – | – | – | ● | the exam name gives the answer; 2 patients shared with B | GO |

### Hospital A: planted clean. One flag, a false alarm.
- **Test that fired:** the link between AAA and contrast phase inside the hospital. AAA cases are 56% arterial and 33% venous;
  non-AAA cases are 63% venous and 27% no contrast. Difference 0.46 against a minimum of 0.30; p = 0.005, **q = 0.038**.
- **Why it is probably chance:** A has only 9 AAA cases, so two or three scans move the percentages a lot; the flag sits at the
  edge of the cut-off, and with about 175 tests a few borderline passes are expected. The correction does not remove it.
- **Severity:** low.

### Hospital B: repeated patients, from every angle
| Test | B | Everyone else | Chance gives |
| --- | --- | --- | --- |
| Share of scans from patients with more than one scan | **44%** | 0% | at most 15% |
| Near-identical scan pairs | **60** | median 0 | at most 2 |
| …of which have different patient IDs | **35** | median 0 | at most 2 |
| People also found at another hospital | **4** (2 at E, 2 at G) | should be 0 | 0 |

- **What made it stand out:** the fingerprints. Patient IDs show some repeats; the fingerprints reveal 35 more pairs that are
  the same person under a new ID. **80 scans are 40 people.** The ICC of diameter among repeats is 1.0, so repeats add no new
  information.
- **Effect on intervals:** resampling people instead of scans widens B's diameter-error interval by about 1.4 times.
- **The earlier weak shortcut flag** (every AAA case venous, raw p = 0.037) does **not survive the correction**.
- **Committee:** CAUTION, because the model gave no diameter for 5% of B's scans (section 8).

### Hospital C: one scan protocol only
| Test | C | Everyone else | Chance gives |
| --- | --- | --- | --- |
| Slice-thickness mix | **100% thick** | thin 55%, standard 33%, thick 12% | total variation up to 0.14 (C scores **0.88**) |
| Contrast phase mix | **100% venous** | venous 60%, none 27%, arterial 14% | up to 0.13 (C scores **0.40**) |
| "Which hospital?" classifier, scan settings | **0.98** | – | up to 0.58 |
| "Which hospital?" classifier, image fingerprints | **0.88** | – | up to 0.58 |

- **What made it stand out:** a total variation of 0.88 is almost the largest possible: nearly every scan would have to
  change category to look like the other hospitals. Even the images alone give C away.
- **Model impact:** none measurable.

### Hospital D: many differences at once, all linked
| Test | D | Everyone else | Chance gives |
| --- | --- | --- | --- |
| AAA rate | **25%** (20 cases) | 9% | gap up to 8 points (D's is **16**) |
| Aneurysm size mix | 11% ≥ 55 mm | 1% | up to 0.08 (D scores 0.16) |
| Aorta diameter | median **23.1 mm** | 21.0 mm | shift up to 2.2 mm (D's is **6.8 mm**) |
| Age mix | **80% aged 60–79** | 46% | up to 0.19 (D scores **0.43**) |
| Share female | **25%** | 44% | gap up to 13 points (D's is 19) |
| Contrast phase | **70% arterial** | 14% | up to 0.14 (D scores **0.56**) |
| Tube voltage | **49% at 100 kV** | 26% | up to 0.18 (D scores 0.26) |
| Classifier, scan settings / image fingerprints | **0.80 / 0.71** | – | up to 0.58 |

- **What made it stand out:** D is extreme on three problem types at once, which is why the two-pass step takes D out of the
  reference for other hospitals.
- **The shortcut flags** (every AAA case arterial, p = 0.0014; and AAA against kVp, weak) are the same story seen from the
  inside: D's older, sicker patients get more arterial scans, so AAA and phase move together. They are counted as a side effect.
- **Model impact:** none measurable. 6% of D's aortas are wider than anything in the training hospitals (the committee's
  CAUTION).

### Hospital E: a different definition of AAA
| Test | E | Everyone else | Chance gives |
| --- | --- | --- | --- |
| AAA labels that break the 30 mm rule | **5 scans (6%)** | 0 | up to 1.8% |
| People also found at B | **2** | should be 0 | 0 |
| Contrast phase mix | 81% venous, 0% none | venous 60%, none 27% | up to 0.14 (E scores 0.27) |
| Aorta diameter | median 20.6 mm | 21.1 mm | shift up to 1.9 mm (E's is 2.07; weak, q = 0.093) |

- **What made it stand out:** the common ruler. No other hospital has one AAA label that breaks the 30 mm rule; E has five,
  all aortas of 25.7 to 27.9 mm called AAA, matching a planted 25 mm cut-off. The model measures them within 0.7 mm of E's own
  label, so the model is not mismeasuring them.
- **Model impact:** E's sensitivity is **0% against 91% elsewhere** (q = 0.003). Under the 30 mm rule E has **2** AAA cases,
  not 7, and the model still catches **neither** (0 of 2, too few to judge). The labeling convention therefore explains 5 of
  E's 7 apparent misses, not all of them. This drives the NO-GO.
- **Side effect:** the diameter shift is a consequence of the different measurement.
- **False alarm:** the contrast-phase flag is not in the key. It is real in the data (E has no non-contrast scans) but not a
  planted problem.
- **Not caught:** the 0.6 mm lumen-versus-wall offset is below the audit's 3 mm detection limit.

### Hospital F: nothing stood out
Every test stayed inside the range chance gives. No flags at all.

### Hospital G: the answer is written in the exam name
| Test | G | Chance gives |
| --- | --- | --- |
| Exam names with a diagnosis word | **8 scans, 7 of them AAA (88%)**; AAA among all other scans: **0%** | p ≈ 3 × 10⁻⁹ |
| Exam names used only at G | the same 8: "CTA Abdominal Aorta – AAA Surveillance" | same |
| People also found at B | **2**, under new IDs | should be 0 |

- **What made it stand out:** the exam name alone gets the AAA label right 15 times out of 16. A model trained on G could learn
  to read the text instead of the image.
- **Model impact:** none measurable. The committee verdict is GO because the baseline model reads only the image and cannot use
  the exam name. The shortcut endangers anyone *training* on G, not anyone running this model there.

### Tests removed by the two rules
- **By the size check:** E's scan-metadata classifier (AUC 0.65 against a minimum of 0.70).
- **By the false-discovery correction:** B's contrast-phase shortcut, which the raw-p rule would have flagged weak.

---

## 8. Effect on the model

| Hospital | AAA cases | Sensitivity (95%) | Specificity (95%) | Diameter error, mm (95%) | Dice | No output |
| --- | --- | --- | --- | --- | --- | --- |
| A | 9 | 0.89 (0.52–1.00) | 1.00 (0.96–1.00) | 0.69 (0.49–0.98) | 0.974 | 0% |
| B | 7 | 0.86 (0.09–0.99) | 1.00 (0.90–1.00) | 0.72 (0.40–1.20) | 0.970 | **5%** |
| C | 7 | 0.86 (0.42–1.00) | 1.00 (0.95–1.00) | 0.63 (0.43–0.87) | 0.961 | 1% |
| D | 20 | 0.90 (0.68–0.99) | 0.98 (0.91–1.00) | 1.20 (0.64–1.87) | 0.977 | 0% |
| E | 7 | **0.00 (0.00–0.41)** | 1.00 (0.95–1.00) | 0.97 (0.75–1.25) | 0.979 | 1% |
| F | 7 | 1.00 (0.59–1.00) | 1.00 (0.95–1.00) | 0.68 (0.45–0.98) | 0.976 | 0% |
| G | 7 | 1.00 (0.59–1.00) | 1.00 (0.95–1.00) | 0.59 (0.40–0.85) | 0.972 | 1% |

Intervals have the person as the unit. **Reading it:**
- **Only one comparison is statistically solid and clinically meaningful: E's sensitivity** (q = 0.003).
- **B's 5% no-output rate** (4 scans, against 0.6% elsewhere) is **not** significant once people are the unit and the
  correction is applied. It still triggers the committee's fixed rule (more than 3% of scans), so B stays at CAUTION, but it
  should be read as a flag to watch, not an established difference.
- **E's drop is mostly a definition, not a worse model.** Scored under the 30 mm rule, E has 2 AAA cases and the model still
  misses both (0 of 2). Two cases cannot show whether the model is worse there.
- **The other flags change what the model's numbers *mean*** (how certain they are, whether they transfer) more than what the
  model does.
- **The intervals are wide.** With 7 to 20 AAA cases per hospital, one case moves sensitivity by 5 to 14 points.

---

## 9. Validation of the audit

The flag is defined by a q-value over all 175 tests, which cannot be computed on one shuffled hospital. The controls therefore
apply the raw p-value that corresponds to q ≤ 0.05 (p ≤ 0.0050, strong) or q ≤ 0.10 (p ≤ 0.0133, weak) in this audit, with the
clinical minimum, and use 601 fake hospitals per test. Each control answers: *would this test have been flagged in this audit?*

### 9.1 Negative control: does it cry wolf?
People are shuffled into fake hospitals of the real sizes, so nothing is wrong by construction. For the shortcut tests the
labels (AAA, diameters, the model's output) are also shuffled between people inside each fake hospital; without that, a real
link in the pooled data would travel with the patients and be a real finding.

| Group | Tests | Strong | Weak | Strong rate | Strong or weak |
| --- | --- | --- | --- | --- | --- |
| Between hospitals (sections 2–5 of the notebook) | 294 | 0 | 2 | 0.0% | 0.7% |
| Classifier tests | 14 | 0 | 0 | 0.0% | 0.0% |
| Shortcut tests | 126 | 1 | 0 | 0.8% | 0.8% |
| **All** | **434** | **1** | **2** | **0.2%** | **0.7%** |

The control covers every chance-based test. **Clustering is not a chance test** and is checked differently: by the gap
between the least similar merged pair (0.982) and the most similar pair kept apart (0.942), and by the table check of all
6 cross-hospital matches (6 of 6 confirmed). The classifier tests ran in one of the three repetitions because they are slow.

### 9.2 Positive control: how small a problem can it catch?
Each flaw is planted into F at increasing size, **10 times per size** with fresh random draws. The detection limit is the
smallest size caught as strong in at least 80% of the repetitions.

| Planted flaw | Size (share caught as strong) | Detection limit |
| --- | --- | --- |
| Diameters measured larger | 1 mm (0%), 2 mm (0%), 3 mm (100%), 4 mm (100%) | **3 mm** |
| More AAA (prevalence) | 4 cases (0%), 8 (0%; 60% weak), 12 (100%) | **12 cases** |
| Lower AAA cut-off | 28 mm (0%), 26 mm (100%), 25 mm (100%) | **26 mm** |
| Thick-slice scans | 25% (90%), 50% (100%), 100% (100%) | **25% of scans** |
| AAA written into the exam name | 30% (0%; 100% weak), 60% (100%), 100% (100%) | **60% of AAA cases** |
| Hidden repeat scans | 2 copies (0%), 5 (100%), 10 (100%) | **5 copies** |

This is the answer to "how big a problem could hide in a hospital that passes?". The real flaws found (B's 20 triplets, C's
100% thick slices, E's 25 mm cut-off, G's exam name covering 88% of its AAA cases) sit above these limits.

### 9.3 Effect of the false-discovery correction
Of the tests the raw-p rule would have flagged, the correction removes one (B's contrast-phase shortcut), and 27 flags remain.
The correction does **not** clear A's flag (q = 0.038).

### 9.4 Score against the published answer key
| Outcome | Count |
| --- | --- |
| Planted problems found | **9 of 9** |
| Side effects of planted problems (not false alarms) | 2: D's shortcut, E's label prior |
| False alarms | 2 strong (A's shortcut, E's contrast-phase mix), 0 weak |
| Not caught | none of the 9 planted; E's 0.6 mm offset is below the detection limit |

### 9.5 What the key score can and cannot show
**The detection code never reads the answer keys.** They are typed in only at the scoring section, and the federated code never
touches them. But the keys shaped the work: the six problem types are those the dataset documentation says were planted;
thresholds, the two-pass exclusion and the similarity cut-off were tuned while results for all seven hospitals were visible and
the keys public; scoring and severity judgement calls used the keys' explanations; and hospitals F and G, meant as held-out,
were examined alongside the rest. So **"9 of 9" is not a blind-test result.** What holds independently of the keys is the false-alarm
rate, the detection power, the agreement between implementations, and the size of each effect (C really is 100% thick-slice;
B really has 20 triplets).

---

## 10. The three audiences

### 10.1 Regulated developer
Cohorts: training = A, B, C, D, E; external validation = F, G.
- **Count people, not scans.** The 420 training scans carry 400 patient IDs but are **378 people** (16 people hold more than
  one ID, 21 extra IDs in all).
- **The external cohort is not independent.** 2 people appear in both cohorts (the B patients also at G), and G's exam names
  reveal the diagnosis. Both must be removed before the external result is reported.
- **It is small.** The external cohort has 160 scans and only **14 people with AAA**. Its sensitivity is 1.00 with an exact
  95% interval of **0.77–1.00**, so a single missed case moves it by about 7 points, and **16 of its 24 subgroups** cannot
  support a claim. Training sensitivity is 0.76 (0.59–0.86).
- **Subgroup evidence** is graded adequate (at least 20 people with AAA), limited (at least 5) or insufficient.

### 10.2 Hospital AI committee
Verdicts come from summary statistics only, as a committee would have them.

| Hospital | Verdict | Main reason |
| --- | --- | --- |
| A | GO | nothing found |
| B | CAUTION | the model gives no diameter for 5% of its scans |
| C | CAUTION | acquisition differs from training (all thick-slice, all venous) |
| D | CAUTION | acquisition differs; 6% of diameters outside the training range |
| E | **NO-GO** | local sensitivity 0% against 91%: 5 of 7 AAA labels are aortas under 30 mm, which the model calls normal by design; on the 2 aortas of 30 mm or more it found 0 (too few to judge) |
| F | GO | nothing found |
| G | GO | the shortcut affects anyone training on G, not this model |

Each verdict comes with a **monitoring plan**: for example, review if AAA in any 100 consecutive scans is below 2 or above 17;
if the contrast-phase or slice-thickness mix moves by a total variation of 0.20 over 100 scans; if a scanner vendor appears
that the model never saw; or if more than 3% of scans in a window have no model output.

### 10.3 Data network
The federated audit raises the same flag as the central audit in **41 of 42** cells and finds 9 of 9 planted problems
(section 11.2).

---

## 11. The tool

### 11.1 The audit notebook
`iid_audit.ipynb` is generated by `_scripts/make_audit.py` and runs end to end in about four minutes. Its steps:

1. **Read** the four tables and group scans into people (section 6.1).
2. **Choose the reference** for each hospital: all others pooled, minus clearly extreme ones.
3. **Run the tests** for the six problems with fake hospitals of the same number of people.
4. **Flag** by q-value and clinical minimum.
5. **Measure the model** at each hospital, with person-level intervals and the 30 mm re-score.
6. **Rate severity** and attach an action to each flag.
7. **Validate the audit**: negative control, positive control, answer-key score.
8. **Answer the three audiences** and write `SUMMARY.md` from the run's own numbers.
9. **Record provenance** in `audits/run_info.json`: time, Python and package versions, every setting, and the sha256 of every
   data file (the 20 files covered by the dataset's own manifest are checked against it).

### 11.2 The federated version
**The constraint.** The data cannot leave each hospital, so the audit runs inside each one and returns only summaries: counts,
crosstabs, histograms on fixed shared bins, regression sums, moments of a shared random projection of the embeddings, and a
Bloom filter. An aggregator reruns the tests from those summaries. The official harness, which rejects anything row-level,
accepted all seven hospitals.

**Two rounds.**
- **Round 1** computes the network's mean embedding so every hospital centres its fingerprints identically.
- **Round 2** adds the duplicate summaries: a similarity histogram, the number of people at a grid of thresholds, and a Bloom
  filter.

**Cross-hospital linking without sharing scans.** Each hospital turns every fingerprint into 32 bands of 24-bit SimHash codes,
hashes them (blake2b) into a Bloom filter of 2²⁰ bits, and returns only that filter. The overlap between two hospitals' filters,
above what chance and ordinary look-alikes explain, counts the scans they share without either side revealing a scan, an ID or
an embedding. A Poisson test gives a p-value.

**The aggregator** draws fake hospitals from the pooled binned counts, sized by the estimated number of people (B ≈ 40). Each
organ's histogram is drawn with the full number of cases. The embedding shift is a Fréchet distance against a Gaussian null,
standing in for the classifier AUC. Flags use the same q-value and clinical-minimum rule.

**Results.**
- 9 of 9 planted problems found, and the same flag as the central audit in **41 of 42** cells. The one difference is E's weak
  label-prior flag, which the federated audit does not raise.
- The Bloom filters link **B–E and B–G** (about 4 scan pairs each, p ≈ 10⁻¹⁴), matching the central audit.
- The federated audit raises the same two false alarms as the central one (A's shortcut, E's contrast-phase mix).
- **What is lost:** the filter says *how many* scans two hospitals share, not *which*; there is no classifier AUC; measures
  are resampled one at a time, so links between columns are lost; and about 300 small-count cells per hospital would need
  coarser bins on a network that suppresses counts below 5. The federated version also has no negative or positive control of
  its own: its false-alarm rate is assumed to track the central audit's, not measured.

### 11.3 The single-dataset mode
The notebook audits all seven hospitals at once. Most real users have one dataset, sometimes with nothing to compare it with.
`single/audit_one.py` audits **one** dataset, alone or against reference hospitals the user supplies:

```bash
python single/audit_one.py --data path/to/my_hospital                                        # alone
python single/audit_one.py --data path/to/my_hospital --reference data/hospitals   # with a reference
```

- **Input:** a folder with `features.parquet` and `labels.parquet`, and optionally `predictions.parquet` and
  `embeddings.parquet`. The reference is a hospital folder or a root holding `hospital_*` folders.
- **Output** (`single/out/<name>/`): `report.md` (findings by severity, the model's numbers, every test, and a **Not
  evaluated** list with reasons), `results.csv`, `severity.csv`, `run_info.json`.

| Check | Alone | With a reference |
| --- | --- | --- |
| Clustering: repeat patients, near-duplicates, hidden repeats, people against scans | yes | yes |
| Clustering: the same people found in the reference | no | yes |
| Shortcut: AAA against scanner, phase, thickness, kVp; diagnosis words in the exam name | yes | yes |
| Shortcut: exam names used only at this dataset | no | yes |
| Labeling: AAA labels against the 30 mm rule; labeled-versus-model diameter shift | yes | yes |
| Labeling: label-versus-model slope | no | yes |
| The model: sensitivity, specificity, diameter error, Dice, no output; 30 mm re-score | yes | yes |
| The model against the reference | no | yes |
| Label prior, population, acquisition (mix, classifiers) | **no** | yes |

**Without a reference**, tests whose chance level needs other hospitals use rule-based forms: repeat patients and labels that
break the 30 mm rule are compared with an expected 0; near-duplicate pairs with an expected 0.5 pairs (the notebook's floor); and
the labeled-versus-model shift with a patient-level bootstrap against 0 mm. **With a reference** the method is the notebook's.
The same-person threshold is learned from known repeats when there are at least 5, otherwise the default 0.981 (learned on the seven hospitals) is used and the report says so. **Missing inputs are never guessed:** with no predictions, no embeddings or a
mostly empty column, the checks that need them are skipped and listed.

**Agreement with the notebook** (`single/check_parity.py`): each of the seven hospitals audited against the other six agrees on the
strongest flag in **39 of 42** cells, and on whether any flag is present in **40 of 42**. The differences are A's shortcut,
E's label prior and the strength of E's contrast-phase flag, all borderline flags that the answer key lists as false alarms or
side effects. They arise because the single-dataset tool corrects over one hospital's roughly 26 tests, where the notebook
corrects over all 175.

**Limits.** Alone, a clean result means no internal problems, not that the dataset matches the data a model was trained on. A
small reference gives less power. The comparison is only as representative as the reference. The tool copies the notebook's
logic, so `single/check_parity.py` is what guards against drift.

### 11.4 Files

| Path | What |
| --- | --- |
| `iid_audit.ipynb` | The audit (sections 0–13) |
| `_scripts/make_audit.py` | Generates the notebook (edit here, not in the notebook) |
| `federated/my_audit.py` | Runs inside each hospital; returns summaries only |
| `federated/aggregate.py` | Reruns the tests centrally from the summaries |
| `federated/run_federated.sh` | Round 1, round 2, aggregate |
| `single/audit_one.py`, `single/check_parity.py` | The single-dataset mode and its check against the notebook |
| `audits/` | `results.csv` (every test), `scoreboard.csv`, `severity.csv`, `scorecard.csv`, `developer_subgroups.csv`, `committee_verdicts.csv`, `federated_vs_central.csv`, `run_info.json` |
| `federated/out/` | Federated results, Bloom-filter overlaps, estimated people per hospital |
| `SUMMARY.md` | One-page summary for non-ML readers, written by the notebook |
| `docs/` | `STUDY_DESIGN.md` |
| `explore/` | Exploratory notebooks (data readers, hospital comparison, first hunt); not needed to reproduce |
| `environment.yml`, `run_all.sh` | Pinned environment and one-command reproduction |

### 11.5 How to run
```bash
conda env create -f environment.yml && conda activate hack
hf download slicepoint/slicepoint-hospitals --repo-type dataset --local-dir data/hospitals \
    --include "hospital_*/*.parquet" --include "manifest.json"
bash run_all.sh        # about 4 minutes
```
This regenerates the notebook, runs the federated audit through the harness and executes everything. Seeds are fixed, and
repeated runs gave identical effects, p-values and flags.

---

## 12. Limitations

- **Not a blind test.** The keys were public and the tests were tuned on all seven hospitals (section 9.5).
- **The baseline model was trained on this data**, so its absolute performance is optimistic. Between-hospital comparisons hold.
- **Small samples.** Hospitals have 80–100 scans and 7–20 AAA cases, so intervals are wide.
- **Flags depend on a family of tests.** The q-values are computed over the 175 tests of one audit. A different test set changes
  the correction; the single-dataset mode, with fewer tests, is less stringent than the notebook.
- **One planted-flaw hospital.** Detection power comes from planting into F only, with 10 trials per size; real flaws may be
  easier or harder to see.
- **Some things are missed.** E's 0.6 mm lumen-versus-wall offset is below the 3 mm limit.
- **Controls are approximate.** They apply the raw p-value corresponding to the audit's q cut-offs, and the classifier tests ran
  in one of three repetitions.
- **Federated trade-offs** are listed in section 11.2.
- **"Same person" means near-identical images.** It is checked against sex, age band, contrast phase and diameter, but it is
  strong evidence, not proof of identity.

---

## 13. Future work

1. **A blind test.** Freeze every setting, generate new hospitals from the full dataset with random hidden problems and sealed
   keys, run the audit unchanged, then open the keys. This removes the main credibility gap.
2. **Fix and verify.** Apply a remedy for each problem (deduplicate, reweight, recalibrate, relabel to one definition) and
   measure the model before and after.
3. **Retrain the baseline on the vendor training cohort only**, so "does this hurt the model?" has a clean answer.
4. **Catch E's 0.6 mm offset** with a paired comparison of each reported diameter against one measured from the aorta mask.
5. **Predict performance at a new hospital before it has labels**, from the embedding shift and the scan-type mix.
6. **Live monitoring:** turn the committee's static triggers into a check on new scans, tested on simulated drifting streams.
7. **Stronger privacy for the federated audit:** adaptive coarser bins and optional differential-privacy noise, with the
   detection lost at each privacy level, and a federated negative control.
8. **Repeat the positive control** across several hospitals and more sizes.
9. **An interactive committee dashboard** for verdicts, evidence and monitoring triggers.
