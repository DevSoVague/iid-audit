# IID audit of seven hospitals: one-page summary

**Bottom line.** Five of the seven hospitals would mislead an AI that detects abdominal aortic aneurysm (AAA) on CT,
each in a different way: the same patients counted twice or appearing at two hospitals (B, E, G), a different definition
of AAA (E), the answer written in the exam name (G), different scanning (C) and a different case mix (D). F is clean; A has only low-severity flags.
Most of these change what a model's accuracy *means* rather than the model itself.

## What is wrong, hospital by hospital

| Hospital | Worst | What we found | What it means for an AI |
| --- | --- | --- | --- |
| A | **low** | *low* · AAA cases scanned differently from the rest: AAA: arterial 56%, venous 33%; non-AAA cases: venous 63%, non-contrast 27% | a model can learn the paperwork instead of the anatomy |
| B | **high** | *high* · same patients at another hospital: 4 people, shared with E, G | the same person is counted more than once, so results look more certain than they are and the same anatomy can sit in both training and test |
| C | **medium** | *medium* · slice thickness: thick 100% (elsewhere thin 55%, standard 33%, thick 12%) | scans taken differently, so validate on this protocol before relying on the model |
| D | **medium** | *medium* · contrast phase: arterial 70%, venous 22%, non-contrast 8% (elsewhere venous 60%, non-contrast 27%, arterial 14%)<br>*medium* · aortic diameter: median 23.1 mm (elsewhere median 21.0 mm)<br>*medium* · age mix: 4 bands; 70-79 42%, 60-69 38% (elsewhere 9 bands; 60-69 24%, 70-79 22%)<br>*low* · AAA cases scanned differently from the rest: AAA: arterial 100%; non-AAA cases: arterial 60%, venous 30% | scans taken differently, so validate on this protocol before relying on the model<br>a different case mix, so numbers like PPV and NPV will not transfer<br>different patients, so results must be reported per subgroup<br>a model can learn the paperwork instead of the anatomy |
| E | **high** | *high* · same patients at another hospital: 2 people, shared with B<br>*high* · AAA labels disagree with the 30 mm definition: 5 cases (elsewhere 0 cases)<br>*low* · contrast phase: venous 81%, arterial 19% (elsewhere venous 60%, non-contrast 27%, arterial 14%)<br>*low* · aortic diameter: median 20.6 mm (elsewhere median 21.1 mm) | the same person is counted more than once, so results look more certain than they are and the same anatomy can sit in both training and test<br>a different definition of AAA, so the model is marked wrong for following the standard one<br>scans taken differently, so validate on this protocol before relying on the model<br>a different case mix, so numbers like PPV and NPV will not transfer |
| F | **clean** | no test beat both chance and the minimum that matters | — |
| G | **high** | *high* · same patients at another hospital: 2 people, shared with B<br>*high* · diagnosis written in the exam name: 8 cases with a diagnosis word, 7 AAA (88%); AAA without: 0%; e.g. 'CTA Abdominal Aorta - AAA Surveillance' | the same person is counted more than once, so results look more certain than they are and the same anatomy can sit in both training and test<br>a model can learn the paperwork instead of the anatomy |

## What each customer should do

**Regulated developer** (training = A, B, C, D, E, external validation = F, G).
Count people, not scans: 420 training scans are 378 people.
The external cohort is **not independent**: 2 of its people are also in training
(2 × B + G), and G's exam names reveal the diagnosis. Remove both before reporting.
It holds only 14 people with AAA, so one missed case moves sensitivity by 7%
(its sensitivity interval is 77%–100%, exact, with the person as the unit),
and 16 of its 24 subgroups cannot support a claim.

**Hospital AI committee** (from summary statistics only, as a committee would have them). Verdicts: A GO · B CAUTION · C CAUTION · D CAUTION · E NO-GO · F GO · G GO.
For E: **NO-GO**. Local sensitivity 0% vs 91% at the training hospitals: 5 of our 7 AAA labels are aortas under 30 mm, which the model calls normal by design; on our 2 aortas ≥ 30 mm it found 0 (too few to judge). Our AAA labels disagree with the 30 mm definition in 5 scans (6%).
After go-live, watch: AAA rate: review if AAA in any 100 consecutive scans < 2 or > 17; contrast phase mix: review if TV ≥ 0.20 from baseline over 100 scans, or a phase not in training; slice thickness mix: review if TV ≥ 0.20 from baseline over 100 scans (audit detection limit: 0.25 share of scans thick).

**Data network.** The audit also runs inside each hospital with only summaries leaving, and passes the official harness.
It raises the same flags as the central audit in 98% of hospital × problem-type cells and finds
9 of 9 planted problems. Patients shared between hospitals are found
through overlapping Bloom filters of hashed image fingerprints, without any scan, ID or embedding leaving a hospital.
The cost: the filters say *how many* scans two hospitals share, not *which*, and there is no image classifier test.

## How far to trust this

- **Against the published answer key:** 9 of 9 planted problems found; clean hospitals called clean:
  1 of 2 (F); false alarms: 2 strong, 0 weak.
  The keys are public and the tests were tuned on all seven hospitals, so this is not a blind-test result.
- **Flags are corrected for the number of tests:** 27 flags out of 175 chance-based tests, each with a
  Benjamini–Hochberg q-value ≤ 0.1 (strong: ≤ 0.05) and an effect big enough to matter.
- **False alarms when nothing is wrong:** on hospitals made of shuffled people, 0.2% of tests raise a strong flag
  (0.7% strong or weak). This covers every between-hospital, classifier and shortcut test; the clustering checks are
  not chance tests and are checked by the similarity gap and the metadata of every cross-hospital match.
- **Smallest problem it catches** (flaws planted on purpose, caught as strong in ≥ 80% of 10 repetitions): diameters measured larger: 3 mm; more AAA (prevalence): 12 cases; lower AAA cut-off: 26 mm cut-off; thick-slice scans: 0.25 share of scans; AAA written into exam name: 0.6 share of AAA cases; hidden repeat scans: 5 copies.
- **Limits:** the baseline model was trained on this data, so its absolute accuracy is optimistic; E's lumen-versus-wall
  measurement offset is below the detection limit (only its 25 mm cut-off is caught).

*Reproduce with `bash run_all.sh`; every number here comes from that run. Details: `iid_audit.ipynb`.*
