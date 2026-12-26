# Protocol: does argus's "±" cover the difference between two scans?

Status: written before anyone on this project opened the scans.
drafted with Claude. Descisions and planning are mine.

## Why

Argus measures a tumour on two CT scans and reports a change only when the
difference is bigger than its own measuring uncertainty, shown as "±". It works
out that "±" on each scan alone, by moving the click and the edge a little.
This study tests whether that is enough to cover the difference between two
scans of the same tumour.

In the RIDER Lung CT set, each patient was scanned twice within 15 minutes. No
tumour grows or shrinks in that time, so every change argus reports is a false
positive.

## Questions

1. **Main question, uncertainty.** How often does argus report a change in a
   tumour that has not changed? This is the false-positive rate.
2. **Condition, size agreement.** Is argus's long axis close to the reference?

The study is about uncertainty, not about how accurate argus is. The condition
is there because argus can be wrong in the same way twice. If it measures the
chest wall with the tumour on both scans, the two numbers agree, and the main
question alone would count that as a success.

## What I expect, and what counts as failing

| | I expect | Fails if | With all 28 tumours measured |
|---|---|---|---|
| False-positive rate | 5% | above 10% | 3 or more false positives |
| Size agreement | 85% | below 80% | 6 or more tumours with the wrong size |

- If size agreement fails, the false-positive rate is not presented as a
  success, however good it looks.
- If argus measures fewer than 20 of the 28 tumours, the main question stays
  unanswered. Refusing the hard ones is not a way to pass.
- I will publish the result either way.

Before writing this I had read Zhao et al. 2009, which used these scans. I had
seen argus work on other scans and on simulated tumours, never on these.

## Data

- **Scans:** RIDER Lung CT, The Cancer Imaging Archive.
- **Outlines:** RIDER-LungCT-Seg. I use the ones a radiation oncologist drew by
  hand, not the automatic ones.
- **Patients:** everyone with a hand-drawn outline on both scans. The archive
  lists 31 patients, 3 of them outlined on only one scan, so I expect 28. That
  gives 28 pairs and 56 measurements.
- **Tumours:** one per patient. If more than one is outlined, I use the one with
  the largest reference long axis on the first scan, and the same tumour on the
  second.
- Nobody is left out for any other reason. Not for a hard tumour, and not for a
  bad result.

## Reference long axis

The longest straight-line distance, in millimetres, between any two points on
the hand-drawn tumour contour in a single axial CT slice. Every slice is checked
and the longest distance is kept. Both points are on the same closed contour.
It is calculated from the contour points, without argus's code.

## Method

1. Argus is fixed at one commit, after its known bugs are fixed and before the
   first run: [FILL IN BEFORE RUNNING]. Fixes are tested on other scans, never
   on these.
2. A script places the click on each scan: the point inside the hand-drawn
   outline that is furthest from its edge.
3. Argus measures the long axis and its "±" on each scan separately, with the
   same code and settings as the app.
4. **False positive:** the two long axes differ by more than the two "±" values
   added together. This is the app's own rule.
5. **Right size:** on both scans, argus's long axis is within 20% of that scan's
   own reference.
6. **Refused:** on at least one of the scans, argus will not measure the tumour
   or gives its size a "?". A refused tumour does not count as measured. The two
   reasons are counted separately.

Results are counted per tumour, not per scan. Two scans of one tumour are not
independent, so counting 56 measurements would make the result look more certain
than it is.

## What I will report

- False-positive rate: false positives out of all measured tumours, with a 95%
  range (exact binomial).
- The same rate for only the tumours with the right size, because a wrong size
  can hide a false positive.
- Size agreement: tumours with the right size out of all measured tumours, with
  a 95% range.
- Refusals: number out of all included tumours, with the reason for each.
- The difference between the two scans in mm and %, with 95% limits of
  agreement, to compare with Zhao et al. 2009.
- The "±" itself: median and largest, in mm and %. A very wide "±" would hide
  every change.
- One table with every tumour in it, and a picture of every failure.

## Limits

- 28 tumours is a small number. With no false positives at all, the true rate
  could still be as high as about 12%.
- Luck matters. If the true rate were 5%, argus would still fail about 1 time in
  6. If it were 10%, argus would still pass almost half the time. A pass means
  no sign of a problem, not proof that there is none.
- Clicks at the centre are a best case. A doctor's click will be less exact.
- Each scan gets its own click, so this does not test how argus carries a lesion
  from one scan to the next.
- Two scans 15 minutes apart on the same scanner differ less than two real
  visits months apart.
- This does not test whether argus notices tumours that really did change.
- One doctor drew the outlines, and another might draw them differently.
- These are lung tumours. The result says nothing about liver or brain.

## Extra analysis

Anything I think of after seeing the results, including a better cutoff, is
reported separately and labelled as exploratory.

## Changes

Any change to this file after the first run is listed here with its date and
reason.

## Sources

- Zhao et al. 2009: https://pmc.ncbi.nlm.nih.gov/articles/PMC2797680
- Outlines: https://www.cancerimagingarchive.net/analysis-result/rider-lungct-seg/
- Scans: https://wiki.cancerimagingarchive.net/x/Y4RXAQ
