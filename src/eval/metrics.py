"""MVTec AD 2 evaluation metrics, implemented locally.

The official scores come from MVTec's evaluation server, whose implementation is not
public. MVTec's own distributed helper carries the disclaimer that it is "provided for
convenience and local testing only. Official scores are computed by the respective challenge
servers, whose implementations may differ." So nothing here can be called *the* metric --
these are our best reading of the paper (arXiv:2503.21622v1 Sec. 4.2), and where the paper is
ambiguous we implement every reading and report the spread. See notes/decisions.md D-018.

Definitions implemented:

AucPro_0.05
    Area under the per-region-overlap curve, integrated to FPR = 0.05 and normalised by
    0.05 so a perfect map scores 1. PRO at threshold t is the mean over *all* connected
    ground-truth components in the whole split of the fraction of that component covered by
    the prediction -- every region weighted equally regardless of size (paper Eq. 1). FPR is
    computed over pooled normal pixels of the split.

SegF1
    Pixel F1 of a *binary* map against the ground truth. The paper says only "the harmonic
    mean of precision and recall (F1) on the pixel level" and does not say whether the
    confusion matrix is pooled over the split or F1 is averaged per image. Both are
    implemented:
      * ``micro``     -- pool TP/FP/FN over the whole split, then one F1.  [working default]
      * ``per_image`` -- F1 per image, then arithmetic mean.
    They differ materially, so every result records which was used.

ClassF1
    Image score = max pixel of the anomaly map; image is rejected if any pixel exceeds the
    threshold. Binary F1 over image labels with *anomalous* as the positive class. Pooled
    over the split (this is what reproduces the paper's published decimals -- see
    notes/sota_methods.md).

Everything takes float32 score maps and boolean ground truth, and is deliberately plain
numpy: this code is the measuring instrument, so it is written to be read, not to be fast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SegF1Convention = str  # "micro" | "per_image"
CONVENTIONS: tuple[str, ...] = ("micro", "per_image")


# --------------------------------------------------------------------------- helpers
def _as_bool(mask) -> np.ndarray:
    return np.asarray(mask) > 0


def _f1(tp: float, fp: float, fn: float) -> float:
    """F1 with the degenerate case defined explicitly.

    If there are no positives in either the prediction or the ground truth, precision and
    recall are both undefined. We return 1.0: an empty prediction on an empty ground truth
    is a perfect answer. Returning 0.0 there would punish correct behaviour on good images
    and is the single easiest way to get a per-image-averaged SegF1 badly wrong.
    """
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2 * tp / denom


# --------------------------------------------------------------------------- SegF1
def seg_f1(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
    convention: SegF1Convention = "micro",
) -> float:
    """Pixel-level F1 of binary predictions. See module docstring on `convention`."""
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")
    if len(pred_masks) != len(gt_masks):
        raise ValueError(f"{len(pred_masks)} predictions vs {len(gt_masks)} ground truths")

    if convention == "micro":
        tp = fp = fn = 0
        for p, g in zip(pred_masks, gt_masks):
            p, g = _as_bool(p), _as_bool(g)
            tp += int(np.count_nonzero(p & g))
            fp += int(np.count_nonzero(p & ~g))
            fn += int(np.count_nonzero(~p & g))
        return _f1(tp, fp, fn)

    scores = []
    for p, g in zip(pred_masks, gt_masks):
        p, g = _as_bool(p), _as_bool(g)
        scores.append(_f1(
            int(np.count_nonzero(p & g)),
            int(np.count_nonzero(p & ~g)),
            int(np.count_nonzero(~p & g)),
        ))
    return float(np.mean(scores)) if scores else 0.0


def seg_f1_all(pred_masks, gt_masks) -> dict[str, float]:
    """Both conventions at once. Use this everywhere until D-018 is resolved."""
    return {c: seg_f1(pred_masks, gt_masks, c) for c in CONVENTIONS}


# --------------------------------------------------------------------------- ClassF1
def class_f1(
    score_maps: list[np.ndarray],
    image_labels: list[bool],
    threshold: float,
) -> float:
    """Image-level F1. Image score is the max pixel; positive class is 'anomalous'."""
    return class_f1_counts(score_maps, image_labels, threshold)["f1"]


def class_f1_counts(
    score_maps: list[np.ndarray],
    image_labels: list[bool],
    threshold: float,
) -> dict[str, float]:
    """ClassF1 together with the confusion counts it was computed from.

    A-3. The scalar alone cannot support a claim about behaviour. Our text said the
    threshold "never accepts a single good image", inferring that from ClassF1 landing
    exactly on the trivial line 2p/(1+p) -- but the equality does not force it. With 15
    anomalous and 5 good images the trivial line is 0.857142...; so is tp=12, fp=1, fn=3,
    which accepts four good images and misses three defects. The scalars are equal and the
    behaviour is not. `test_metrics.py` pins that counter-example.

    So the behavioural claim needs `n_good_accepted == 0`, which is a count, and this
    returns it.
    """
    tp = fp = fn = tn = 0
    for m, lbl in zip(score_maps, image_labels):
        pred = float(np.max(m)) > threshold
        if pred and lbl:
            tp += 1
        elif pred and not lbl:
            fp += 1
        elif not pred and lbl:
            fn += 1
        else:
            tn += 1
    return {"f1": _f1(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            # tn is a good image the threshold ACCEPTED; fn is a defect it MISSED.
            "n_good_accepted": tn, "n_anomalous_missed": fn,
            "n_good": tn + fp, "n_anomalous": tp + fn}


def always_reject_f1(image_labels: list[bool]) -> float:
    """ClassF1 of the degenerate 'reject everything' predictor: 2p/(1+p).

    Reported alongside ClassF1 always. On MVTec AD 2's anomaly-majority private splits this
    scores 78.0 and beats four of the seven official baselines, so a ClassF1 without this
    reference line is not interpretable. See notes/sota_methods.md.
    """
    p = float(np.mean(image_labels))
    return 2 * p / (1 + p) if p > 0 else 0.0


# --------------------------------------------------------------------------- AucPro
def _pro_at(pred: np.ndarray, components: list[np.ndarray]) -> list[float]:
    """Per-component overlap fractions at one thresholded prediction."""
    return [float(np.count_nonzero(pred & c) / np.count_nonzero(c)) for c in components]


def auc_pro(
    score_maps: list[np.ndarray],
    gt_masks: list[np.ndarray],
    integration_limit: float = 0.05,
    n_thresholds: int = 300,
) -> float:
    """AU-PRO integrated to `integration_limit` FPR, normalised to [0, 1].

    Each connected ground-truth component is weighted equally regardless of area, pooled
    over the whole split (paper Eq. 1). FPR is over pooled normal pixels.

    `n_thresholds` sets the resolution of the sweep. 300 is enough for 3 decimal places on
    the splits we use; the test suite pins the exact value on synthetic cases.
    """
    components: list[np.ndarray] = []
    comp_of_image: list[int] = []
    for i, g in enumerate(gt_masks):
        g = _as_bool(g)
        if not g.any():
            continue
        labelled, n = ndimage.label(g)
        for k in range(1, n + 1):
            components.append(labelled == k)
            comp_of_image.append(i)

    if not components:
        raise ValueError("no ground-truth components: AucPro is undefined on this split")

    all_scores = np.concatenate([np.asarray(m, dtype=np.float32).ravel() for m in score_maps])
    lo, hi = float(all_scores.min()), float(all_scores.max())
    if lo == hi:
        return 0.0
    thresholds = np.linspace(hi, lo, n_thresholds)

    normal_total = sum(int(np.count_nonzero(~_as_bool(g))) for g in gt_masks)

    fprs, pros = [], []
    for t in thresholds:
        fp = 0
        overlaps = []
        preds = []
        for m, g in zip(score_maps, gt_masks):
            p = np.asarray(m) > t
            preds.append(p)
            fp += int(np.count_nonzero(p & ~_as_bool(g)))
        for c, img_i in zip(components, comp_of_image):
            overlaps.append(float(np.count_nonzero(preds[img_i] & c) / np.count_nonzero(c)))
        fprs.append(fp / normal_total if normal_total else 0.0)
        pros.append(float(np.mean(overlaps)))
        if fprs[-1] > integration_limit:
            break

    fprs = np.asarray(fprs)
    pros = np.asarray(pros)

    # Interpolate the crossing point so the integral ends exactly at the limit.
    if fprs[-1] > integration_limit:
        x0, x1 = fprs[-2], fprs[-1]
        y0, y1 = pros[-2], pros[-1]
        y_at = y0 + (y1 - y0) * (integration_limit - x0) / (x1 - x0)
        fprs = np.append(fprs[:-1], integration_limit)
        pros = np.append(pros[:-1], y_at)

    if fprs[0] > 0:
        fprs = np.insert(fprs, 0, 0.0)
        pros = np.insert(pros, 0, 0.0)

    # If the sweep never reaches the limit, hold the last PRO out to it. This is the case
    # for a good detector -- a perfect map attains PRO = 1 at FPR = 0 and never generates a
    # false positive, so without this the integral over [0, 0.05] would be 0 instead of 1.
    # PRO is monotone non-decreasing in FPR, so holding is the correct extension.
    if fprs[-1] < integration_limit:
        fprs = np.append(fprs, integration_limit)
        pros = np.append(pros, pros[-1])

    # np.trapezoid is numpy>=2.0; np.trapz was REMOVED in newer numpy 2.x, so the old
    # getattr(np, "trapezoid", np.trapz) form crashed on the default argument itself --
    # it is evaluated eagerly. Colab hit exactly that after a 6-hour training run.
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(pros, fprs) / integration_limit)


# --------------------------------------------------------------------------- thresholds
def mu_plus_k_sigma(validation_maps: list[np.ndarray], k: float = 3.0) -> float:
    """The official baseline threshold: mean + k*std over pooled defect-free pixels.

    Verbatim from the paper: "the segmentation threshold is set to the average of the
    per-pixel anomaly values of the defect-free validation images plus three times their
    standard deviation." This is a Gaussian assumption on a heavy-tailed, spatially
    correlated field -- it is the incumbent we are trying to beat, not a good idea.
    """
    pooled = np.concatenate([np.asarray(m, dtype=np.float64).ravel() for m in validation_maps])
    return float(pooled.mean() + k * pooled.std())


# --------------------------------------------------------------------------- calibration
def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, adaptive: bool = False
) -> float:
    """ECE with equal-width bins, or equal-mass bins when `adaptive`.

    Equal-width ECE is the standard but is biased when the score distribution is highly
    skewed -- which anomaly scores always are, since almost every pixel is normal. Report
    both; the adaptive variant is the honest one here.
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    if probs.size == 0:
        return float("nan")

    if adaptive:
        edges = np.quantile(probs, np.linspace(0, 1, n_bins + 1))
        edges = np.unique(edges)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    if edges.size < 2:
        return 0.0

    idx = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, edges.size - 2)
    ece = 0.0
    for b in range(edges.size - 1):
        sel = idx == b
        n = int(np.count_nonzero(sel))
        if n == 0:
            continue
        ece += (n / probs.size) * abs(labels[sel].mean() - probs[sel].mean())
    return float(ece)


# --------------------------------------------------------------------------- bootstrap
@dataclass
class Interval:
    point: float
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lo:.4f}, {self.hi:.4f}]"


def paired_scene_bootstrap(
    scene_ids: list[str],
    stat_a,
    stat_b,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Interval:
    """CI for the DIFFERENCE stat_a - stat_b, resampling scenes ONCE per replicate.

    MVTec AD 2's test_public photographs the same scenes under every illumination
    condition, so comparing two conditions is a paired design. Running two independent
    bootstraps and eyeballing whether the intervals overlap throws that away: the
    between-scene variance, which dominates here, cancels in the difference but not in
    either marginal. Two conditions can have heavily overlapping marginal intervals while
    their difference is unambiguous.

    Both statistics must be evaluated on the SAME resampled scene list.
    """
    rng = np.random.default_rng(seed)
    unique = list(dict.fromkeys(scene_ids))
    n = len(unique)
    if n == 0:
        raise ValueError("no scenes given")

    point = stat_a(unique) - stat_b(unique)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = [unique[i] for i in rng.integers(0, n, size=n)]
        draws[b] = stat_a(sample) - stat_b(sample)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return Interval(float(point), float(lo), float(hi))


def scene_bootstrap(
    scene_ids: list[str],
    statistic,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Interval:
    """Percentile bootstrap CI resampled over SCENES, not images.

    This is not a stylistic preference. In MVTec AD 2's test_public every scene appears
    under 4-7 illumination conditions, so an image-level bootstrap treats ~6 photographs of
    the same object as 6 independent observations and produces intervals roughly sqrt(6)
    times too narrow. Effective n per object is 19-27 scenes, not 80-162 images -- see
    notes/dataset_structure.md.

    `statistic` takes a list of scene ids (with repeats) and returns a float.
    """
    rng = np.random.default_rng(seed)
    unique = list(dict.fromkeys(scene_ids))
    n = len(unique)
    if n == 0:
        raise ValueError("no scenes given")

    point = statistic(unique)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = [unique[i] for i in rng.integers(0, n, size=n)]
        draws[b] = statistic(sample)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return Interval(float(point), float(lo), float(hi))


def conditional_coverage(
    score_maps: list[np.ndarray],
    gt_masks: list[np.ndarray],
    threshold: float,
    nominal_q: float,
) -> dict:
    """Achieved vs nominal false-positive AREA rate at a fixed threshold (the K3/K4 metric).

    A threshold set at the (1-q) quantile of defect-free validation scores should flag
    about q of every test image's *normal* pixels. This measures what it actually flags:
    per image, the strictly-above-threshold fraction of defect-free pixels; then the mean,
    median and p90 over images and the mean's ratio to `nominal_q` -- the same convention
    as the harness, so a paper row can be reproduced from raw maps with one call. Images
    with no normal pixels are skipped. Call once per illumination condition to reproduce
    the per-condition coverage tables.
    """
    if not 0.0 < nominal_q < 1.0:
        raise ValueError("nominal_q must be in (0, 1)")
    rates = []
    for m, g in zip(score_maps, gt_masks):
        normal = ~_as_bool(g)
        n = int(np.count_nonzero(normal))
        if n:
            rates.append(float(np.count_nonzero((m > threshold) & normal) / n))
    if not rates:
        raise ValueError("no image with defect-free pixels")
    r = np.asarray(rates, dtype=np.float64)
    return {
        "threshold": float(threshold),
        "n_images": int(r.size),
        "achieved_mean": float(r.mean()),
        "achieved_median": float(np.median(r)),
        "achieved_p90": float(np.percentile(r, 90)),
        "ratio_to_nominal": float(r.mean() / nominal_q),
    }
