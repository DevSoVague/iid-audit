# Study design: auditing the IID assumption across hospitals

This document states what the audit set out to do, the design choices behind it and why they were made, how the work was
organised, and how it is judged. The results are in [`REPORT.md`](../REPORT.md); the method in detail is in the same report.

---

## 1. Objective

Medical AI models are usually validated under the assumption that cases are **independent and identically distributed**
(IID): that each scan stands alone and comes from the same population. In multi-site imaging data this is often false. The
same patient is scanned more than once, sometimes under a new identifier; hospitals differ in who they scan and how; some
define the disease differently; and some record fields that give the answer away.

The objective is to build and validate an **audit** that, for each hospital in a network:

1. finds where the IID assumption breaks, and in which of six ways (section 3);
2. separates differences that are real from differences chance would produce, and from differences too small to matter
   clinically;
3. says whether each difference changes what an AI model does at that hospital, how urgent it is, and what to do about it;
4. answers three audiences with different needs: a regulated developer, a hospital AI committee, and a data network that
   cannot move its data (section 2).

The test bed is seven simulated hospitals of abdominal CT, built from public scans, used to detect abdominal aortic
aneurysm (AAA). Five contain deliberately planted problems and two are clean. The planted problems are published, which
shapes what the results can claim (section 6).

## 2. Audiences

| Audience | Question | What the audit must give them |
| --- | --- | --- |
| Regulated developer | "Characterize my test and external-validation cohorts for my regulatory and clinical team." | The evaluation unit (people, not scans), independence of the validation cohort from training, subgroup evidence, and the model's performance with honest intervals |
| Hospital AI committee | "Will this AAA model work on our patients, and what should we watch after go-live?" | A go / caution / no-go verdict from summary statistics only, the reasons, and numeric monitoring triggers |
| Data network | "I have six hospitals and can't move their data. Can I audit them anyway?" | The same audit computed from summaries that leave each hospital, including duplicate patients across hospitals, with an account of what is lost |

## 3. The six problems

Clustering and duplication · label prior · population · acquisition and scanner · labeling convention · shortcut. Each is
defined, with its columns, tests and clinical relevance, in the report (section 6). They were taken from the published
description of how the hospitals were built, so the audit is designed around known categories rather than an open-ended
search for anything unusual.

## 4. Design principles, and why

| Principle | Reason |
| --- | --- |
| **Compare each hospital with all the others pooled**, leaving it out, rather than with one designated clean hospital. | A single reference is one small sample with its own chance quirks, and it is clean only by assumption. A pooled reference is larger and more varied. A two-pass step removes clearly extreme hospitals from the pool so one outlier cannot make every other hospital look odd. |
| **The unit is the person, not the scan.** Scans are grouped into people before any test (same patient identifier, or a near-identical image, across all hospitals). | Repeat scans of one person carry the same label and move together. Treating them as independent overstates the evidence and lets duplicates make a hospital look different. A person seen at two hospitals is invisible to any per-hospital table. |
| **Chance is measured with fake hospitals of the same number of people**, drawn from the pooled data. | It builds the clustering into the null, so the p-value answers "would a random hospital of this size look this different?" |
| **A flag needs both statistical and clinical significance**: a false-discovery-corrected q-value, and an effect above a minimum set in clinical units. | With 80 to 100 scans per hospital and about 175 tests, some small p-values are luck, and with enough data a trivial difference is significant. The minimums (for example 2 mm of diameter, 5 points of AAA rate) were set before looking at the answer keys. |
| **Tie every flag to the model.** | A flag says the data differ; a clinician needs to know whether the model's behaviour changes. Performance is reported with intervals whose unit is the person, and re-scored under the standard 30 mm definition of AAA. |
| **Validate the audit itself**: a negative control (false alarms), a positive control (detection power), and a score against the published answer key. | An audit that cannot say how often it cries wolf, or how small a problem it can miss, cannot be trusted. |
| **Make the federated version a faithful restatement**, using only counts, histograms, regression sums, projected embedding moments and a Bloom filter. | The data network cannot pool data. The comparison with the central audit shows exactly what is lost. |
| **Reproducibility is a requirement.** Seeds, package versions, settings and file checksums are recorded; one command regenerates everything. | A regulator or collaborator must be able to rerun the audit and get the same result. |

## 5. Work packages

| # | Work package | Output |
| --- | --- | --- |
| 1 | Data familiarisation and schema comparison | Reader notebooks (`explore/`) |
| 2 | Exploratory comparison of each hospital with a clean reference, with an A-versus-A noise null | `explore/hunt.ipynb`; the limits of this design motivated the principles above |
| 3 | The audit notebook: one section per problem, summary and flagging rule, model impact, controls, answer-key score, severity | `iid_audit.ipynb` |
| 4 | The three audience views | Notebook section 12 |
| 5 | The federated audit and aggregator, run through the official harness | `federated/` |
| 6 | Hardening: false-discovery control, person-level resampling, exact intervals, complete controls, reproducibility record | `audits/`, `run_all.sh`, `environment.yml` |
| 7 | A single-dataset mode, for users with one hospital and optionally a reference | `single/` |
| 8 | Reporting | `REPORT.md`, `SUMMARY.md`, `README.md` |

## 6. How the work is judged

- **Recovery:** every planted problem found, with a clear distinction between findings, side effects of planted problems and
  false alarms.
- **False-alarm rate:** measured on shuffled data across every between-hospital, classifier and shortcut test.
- **Detection power:** the smallest planted flaw caught in at least 80% of repeated trials.
- **Consistency:** the federated audit raises the same flags as the central audit, and the single-dataset tool agrees with
  the notebook.
- **Reproducibility:** two full runs give identical results.

**A limit on what the recovery score can show.** The answer keys are public and the tests were tuned while results from all
seven hospitals were visible, so recovery is **not a blind test**. The false-alarm rate, the detection power
and the agreement between implementations do not depend on the keys. A blind test, with new hospitals and sealed keys, is the
first item of future work.

## 7. Data governance

- Source data stay in a local folder that is excluded from version control, and are not redistributed. Licences are those of
  the source collection (CC BY 4.0, TotalSegmentator).
- Only derived summary tables and code are shareable.
- An event access link used during the original data release is private, is not part of the project, and is not to be
  shared or committed.
- Nothing is published, sent or pushed to an external service without explicit approval.

## 8. Not yet done

- **A blind test** on newly generated hospitals with sealed answer keys.
- **Fix-and-verify:** applying a remedy for each problem and measuring the model before and after.
