# mvtecad2-decision-eval

Evaluation code for the *decision layer* of MVTec AD 2 — the code behind every number in
*"The Decision Rule Is the Method: A Measurement Study of Anomaly-Score Thresholding for
Unsupervised Industrial Visual Inspection on MVTec AD 2"*.

The field reports threshold-free score quality; deployments ship binary decisions. This
package measures the step in between, and it exists because that step is where tens of F1
points and factor-of-586 calibration errors were found hiding.

## What is in it

| function | what it measures | why it is here |
|---|---|---|
| `seg_f1(pred, gt, convention)` | pixel F1, **both** conventions (`micro`, `per_image`) | the benchmark does not state which it uses, and they disagree materially — declare yours |
| `auc_pro(maps, gts, limit)` | per-region overlap AUC | cross-validated against MVTec's reference implementation (worst disagreement 2.8e-3) |
| `class_f1_counts(maps, labels, thr)` | image-level F1 **with tp/fp/fn/tn** | the scalar cannot carry a behavioural claim: on 5 of 8 objects, F1 equal to the trivial line does *not* imply the threshold rejected everything |
| `always_reject_f1(labels)` | the trivial reference line `2p/(1+p)` | 61.4% of published leaderboard image-level scores fail to beat it — never print ClassF1 without this beside it |
| `mu_plus_k_sigma(val_maps, k)` | the benchmark's own threshold rule | so you can measure it rather than assume it |
| `expected_calibration_error(...)` | ECE with explicit binning | reported as secondary only: per-image normalisation drives it flat by construction |
| `conditional_coverage(maps, gts, thr, q)` | achieved vs nominal false-positive **area** rate | nominal rates are missed by up to 586x and no threshold-free metric reveals it — report this at your operating point |
| `paired_scene_bootstrap(...)` | scene-paired deltas with 95% intervals | the split's 1,084 images are 184 scenes; unpaired comparisons overstate evidence ~sqrt(6)-fold |

## Install

```bash
pip install ./toolkit          # from the reproducibility repository
```

## Three examples

Run from this directory (`PYTHONPATH=.` if not installed):

1. `examples/01_always_reject.py` — why an image-level F1 without its reference line is
   unreadable, on synthetic data reproducing the degenerate case.
2. `examples/02_coverage.py` — achieved vs nominal false-positive area rate for a
   mu+3sigma threshold under a simulated illumination shift.
3. `examples/03_paired_bootstrap.py` — the same rule comparison done unpaired and
   scene-paired, showing the interval width difference the pairing buys.

## Reporting checklist

If you report thresholded results on MVTec AD 2, the paper's Section "A reporting
checklist for this benchmark" compresses our findings into eight items — always-reject
line beside ClassF1, rule named beside the metric, evaluation resolution in every table,
achieved-vs-nominal FP rate, SegF1 convention declared, scene-paired intervals,
calibration-data statement, per-condition robustness. Every item is a measured failure
mode, not advice.

## Provenance

`metrics.py` is copied verbatim from the study's `src/eval/metrics.py` by
`scripts/build_toolkit.py`, which also runs the full test suite against the packaged copy.
Eleven of the tests have analytically derived expected values; writing them found (and
fixed) a real integration bug in the PRO curve. Do not edit `metrics.py` here — edit the
canonical copy and rebuild.
