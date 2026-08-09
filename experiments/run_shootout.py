"""Faz 2: B0-B3 decision-rule shoot-out with paired scene bootstrap.

Answers one question: **how much of the illumination damage does a one-line score
normalisation recover, and where does it fail?** If a per-image z-score recovers most of it,
then a conformal calibration layer is competing against one line of code and we need to know
that before designing it.

The carrier is frozen and identical across all rules. Only the score -> decision map changes.
The threshold is always calibrated on the `regular`-only defect-free validation split, never
on test data.

| rule | transform | threshold |
|------|-----------|-----------|
| B0 | raw score (incumbent) | mu+3sigma of validation raw scores |
| B1 | per-image z: (s - mean_img) / std_img | mu+3sigma of z-scored validation |
| B2 | per-image quantile mapping onto the validation score distribution | mu+3sigma of validation |
| B3 | EfficientAD-style global affine from validation quantiles | mu+3sigma of normalised validation |

B3 is affine and global, so it must produce *bit-identical decisions* to B0 -- a monotone
affine map moves the scores and the threshold by the same amount. It is included anyway
because it changes the score *scale*, hence ECE, and because the script asserts the
equivalence as a self-check on the whole pipeline.

Statistics are paired: for each condition, the CI is on
Delta = metric(regular) - metric(condition), with both evaluated on the SAME resampled scene
set. Scene-level, never image-level. Sufficient statistics are precomputed per scene so a
bootstrap replicate is an O(n) aggregation rather than a re-evaluation.

    python experiments/run_shootout.py --object vial
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "eval"))

from carrier import Carrier, CarrierConfig  # noqa: E402
from metrics import always_reject_f1, seg_f1  # noqa: E402

NAME_RE = re.compile(r"^(\d+)_(.+)$")
N_THRESH = 200          # AucPro sweep resolution
N_ECE_BINS = 15
# A paired difference smaller than this is float noise, not an effect. B3 is a positive
# affine rescaling of B0 and cannot change any decision, yet rounding at the comparison
# boundary flips a handful of pixels; on `fabric` that produced a mixture interval of
# [-7.1e-08, -4.4e-09], which excludes zero and was duly reported as SIGNIFICANT.
#
# The floor is MEASURED, not guessed -- a first attempt at 1e-6 still let two B3 rows
# through. Sweeping every artefact: the largest |B3 point| anywhere is 2.99e-06 and the
# smallest genuinely significant non-B3 result is 0.0034, a factor of 1136 apart. 1e-4 sits
# 33x above the noise and 34x below the smallest real effect -- centred in log space, so it
# can neither admit noise nor mask anything we have ever measured.
SIG_TOL = 1e-4

# B3 is the pipeline self-check. Tolerating its noise is right; tolerating a genuine B3-vs-B0
# difference would hide a real bug, so the magnitude is asserted rather than merely floored.
B3_EQUIV_CEILING = 1e-4
INTEGRATION_LIMIT = 0.05


# --------------------------------------------------------------------------- rules
def rule_b0(maps, val_maps, _):
    return maps, val_maps


def _z(m):
    s = m.std()
    return (m - m.mean()) / (s if s > 1e-12 else 1.0)


def rule_b1(maps, val_maps, _):
    return [_z(m) for m in maps], [_z(m) for m in val_maps]


def _transport(m, grid):
    """B2's per-image quantile transport onto a reference distribution grid."""
    q = np.linspace(0.0, 1.0, grid.size)
    flat = m.ravel()
    order = np.argsort(flat, kind="stable")
    u = np.empty(flat.size, dtype=np.float64)
    u[order] = (np.arange(flat.size) + 0.5) / flat.size
    return np.interp(u, q, grid).reshape(m.shape).astype(np.float32)


def rule_b2(maps, val_maps, ref):
    """Per-image quantile mapping onto the pooled validation score distribution.

    Each image's scores are replaced by the validation-distribution value at the same
    within-image quantile. Every image then has the validation score distribution by
    construction, so the flagged-pixel budget per image is constant. That is the honest
    reading of quantile mapping, and its rigidity is a genuine property of the rule, not a
    handicap we imposed.
    """
    grid = ref["val_quantile_grid"]           # values at uniform quantiles of validation
    return ([_transport(m, grid) for m in maps],
            [_transport(m, grid) for m in val_maps])


def rule_b3(maps, val_maps, ref):
    """EfficientAD Sec. 3.4 style: global affine from two validation quantiles."""
    qa, qb = ref["val_q90"], ref["val_q995"]
    d = max(qb - qa, 1e-12)
    f = lambda m: ((m - qa) / d).astype(np.float32)  # noqa: E731
    return [f(m) for m in maps], [f(m) for m in val_maps]


def rule_c2(maps, val_maps, ref):
    """C2: robust per-image standardisation, calibrated conformally on defect-free data.

    Built against the two failure mechanisms the shoot-out exposed, not invented in the
    abstract:

    * **B1 fails because its statistics are contaminated.** Mean and standard deviation are
      taken over *all* pixels of the test image, defects included, so a defective image
      inflates its own scale and suppresses its own anomaly tail. That is why B1 collapses to
      0.00x achieved rate on overexposed -- it flags nothing at all.
    * **B2 fails because it forces the whole distribution.** Quantile mapping pushes the test
      image's entire score distribution onto the defect-free validation distribution, so the
      anomaly tail is destroyed by construction. Hence its systematic 0.39x-0.94x
      under-flagging: valid but loose, the signature of a conservative conformal procedure.

    So C2 standardises with statistics that defects cannot move but that still track the
    upper part of the distribution: location = median, scale = (q90 - q50). Measured on this
    benchmark's own ground truth (scripts/defect_area.py -> results/defect_area.json), the
    defect occupies a median 0.14% of the frame and under 10% on 98.2% of anomalous images,
    so q90 is normal-dominated on almost every image, while sitting close enough to the tail
    that the scale moves with the tail under a photometric shift.

    An earlier version of this docstring cited "0.01%-6.75% per the dataset paper". That
    figure is Real-IAD's, not MVTec AD 2's, and the MVTec AD 2 paper states no defect-area
    distribution at all. See D-050.

    That last point is the whole design, and it was found by measurement, not by reasoning:
    an IQR scale (q75 - q25) FAILS exactly like B1, collapsing to 0.00x achieved rate on the
    exposure conditions, because under exposure change the inter-quartile bulk inflates
    faster than the tail does, so the standardised tail shrinks and nothing clears the
    threshold. Variants tried and their mean |log2(achieved/nominal)| over all conditions at
    q=0.1%: (q75-q25) 2.81, (q99-q50) 2.65, (q99-q90) 2.89, **(q90-q50) 0.34**.

    SELECTION CAVEAT: those variants were compared on vial's test_public, so this choice is
    a selection step on labelled test data. The remaining objects are held out and serve as
    validation of the choice -- see the Faz 4 report.

    The threshold is a distribution-free order statistic over the per-image thresholds of
    the defect-free validation images, so it carries a finite-sample guarantee under
    exchangeability rather than an observation. Illumination shift breaks exchangeability,
    which is exactly what the per-condition coverage table measures.
    """
    def std(m):
        q50, q90 = np.quantile(m, [0.50, 0.90])
        s = q90 - q50
        return ((m - q50) / (s if s > 1e-12 else 1.0)).astype(np.float32)

    return [std(m) for m in maps], [std(m) for m in val_maps]


RULES = {
    "B0_raw": rule_b0,
    "B1_per_image_z": rule_b1,
    "B2_quantile_map": rule_b2,
    "B3_global_affine": rule_b3,
    "C2_robust_conformal": rule_c2,
}


# ------------------------------------------------------------------ D-061 method window
# EXP-01 / EXP-02 rules (experiments/EXP-01.md, EXP-02.md -- frozen pre-registrations).
# OPT-IN via --exp-rules: the published artefacts were produced without them, and the
# default rule set must stay byte-identical to what produced those artefacts (the A-3
# relaunch is what config drift costs). Both share B2's transport as the map transform;
# they differ from B2 only in how the coverage threshold LEVEL is chosen, which lives in
# the coverage block of main().

def rule_b2c(maps, val_maps, ref):
    """EXP-01 B2c_scalar: B2's transport; the per-object scalar correction c_o (estimated
    leave-one-out on validation only, never on test) moves the coverage threshold from
    level q to q' = q / c_o. Transform-wise identical to B2 by design."""
    return rule_b2(maps, val_maps, ref)


def rule_c4(maps, val_maps, ref):
    """EXP-02 C4_transport_conformal: transport-then-conformalize. Scores are first
    mapped by B2's quantile transport; the threshold is then chosen by C2's existing
    distribution-free order-statistic machinery on the TRANSPORTED validation images.
    Nothing in the guarantee layer changes; only the representation does."""
    return rule_b2(maps, val_maps, ref)


EXP_RULES = {
    "B2c_scalar": rule_b2c,
    "C4_transport_conformal": rule_c4,
}


def exp01_loo_correction(val_raw, qs, n_grid, seed, n_boot=1000):
    """EXP-01's frozen estimator: for each validation image i, build the quantile
    transport from the other n-1 images, transport i, and measure its fraction of pixels
    above the reference (1-q) quantile. c_o(q) = mean_i(achieved_i) / q, with an
    image-level bootstrap CI. Validation data only -- test is never touched."""
    n = len(val_raw)
    ach = {q: np.empty(n) for q in qs}
    for i in range(n):
        others = np.concatenate([m.ravel() for j, m in enumerate(val_raw) if j != i])
        grid = np.quantile(others, np.linspace(0, 1, n_grid)).astype(np.float32)
        ti = _transport(val_raw[i], grid).ravel()
        for q in qs:
            thr = float(np.quantile(others, 1 - q))
            ach[q][i] = float(np.mean(ti > thr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for q in qs:
        c = float(ach[q].mean() / q)
        boots = ach[q][idx].mean(axis=1) / q
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out[str(q)] = {"c_o": c, "achieved_loo_mean": float(ach[q].mean()),
                       "c_o_ci": [float(lo), float(hi)], "n_val": n,
                       "per_image_achieved": [float(x) for x in ach[q]]}
    return out


# --------------------------------------------------------------------------- stats
@dataclass
class SceneStat:
    """Everything needed to aggregate any of our metrics over a set of scenes."""
    tp: int
    fp: int
    fn: int
    f1_image: float
    n_components: int
    comp_overlap_sum: np.ndarray     # (T,) sum of per-component overlap fractions
    fp_at: np.ndarray                # (T,) false-positive pixel counts
    n_normal: int
    ece_count: np.ndarray            # (bins,)
    ece_prob_sum: np.ndarray
    ece_label_sum: np.ndarray
    label: bool
    image_score: float


def scene_stats(score, gt, threshold, thresholds, prob) -> SceneStat:
    pred = score > threshold
    g = gt.astype(bool)
    tp = int(np.count_nonzero(pred & g))
    fp = int(np.count_nonzero(pred & ~g))
    fn = int(np.count_nonzero(~pred & g))
    denom = 2 * tp + fp + fn
    f1_img = 1.0 if denom == 0 else 2 * tp / denom

    comps = []
    if g.any():
        lab, n = ndimage.label(g)
        comps = [lab == k for k in range(1, n + 1)]

    n_normal = int(np.count_nonzero(~g))

    # Counting "pixels above t" for 200 thresholds by 200 full-array comparisons is
    # O(n_pixels * n_thresholds), which is fine at 0.17 MP and hopeless at 2.66 MP. One
    # histogram against the threshold grid gives the same numbers in a single pass:
    # searchsorted buckets each pixel by which threshold interval it falls in, and a
    # reversed cumulative sum turns that into "how many exceed each threshold".
    thr_asc = thresholds[::-1]                      # thresholds arrive descending

    def n_above(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return np.zeros(thr_asc.size)
        buckets = np.bincount(np.searchsorted(thr_asc, values, side="right"),
                              minlength=thr_asc.size + 1).astype(np.float64)
        # counts[i] = number of values strictly greater than thr_asc[i]
        counts = np.cumsum(buckets[::-1])[::-1][1:]
        return counts[::-1]                          # back to the descending order

    fp_at = n_above(score[~g])
    overlap = np.zeros(thresholds.size)
    for c in comps:
        overlap += n_above(score[c]) / np.count_nonzero(c)

    edges = np.linspace(0.0, 1.0, N_ECE_BINS + 1)
    idx = np.clip(np.digitize(prob.ravel(), edges[1:-1]), 0, N_ECE_BINS - 1)
    cnt = np.bincount(idx, minlength=N_ECE_BINS).astype(np.float64)
    psum = np.bincount(idx, weights=prob.ravel(), minlength=N_ECE_BINS)
    lsum = np.bincount(idx, weights=g.ravel().astype(np.float64), minlength=N_ECE_BINS)

    return SceneStat(tp, fp, fn, f1_img, len(comps), overlap, fp_at, n_normal,
                     cnt, psum, lsum, bool(g.any()), float(score.max()))


def agg_seg_f1_micro(stats):
    tp = sum(s.tp for s in stats); fp = sum(s.fp for s in stats); fn = sum(s.fn for s in stats)
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def agg_seg_f1_per_image(stats):
    return float(np.mean([s.f1_image for s in stats])) if stats else 0.0


def agg_auc_pro(stats, thresholds):
    k = sum(s.n_components for s in stats)
    if k == 0:
        return float("nan")
    pro = sum(s.comp_overlap_sum for s in stats) / k
    normal = sum(s.n_normal for s in stats)
    fpr = sum(s.fp_at for s in stats) / max(normal, 1)
    order = np.argsort(fpr)
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= INTEGRATION_LIMIT
    x, y = fpr[keep], pro[keep]
    if x.size == 0:
        x, y = np.array([0.0]), np.array([0.0])
    if x[0] > 0:
        x, y = np.insert(x, 0, 0.0), np.insert(y, 0, 0.0)
    if x[-1] < INTEGRATION_LIMIT:
        x, y = np.append(x, INTEGRATION_LIMIT), np.append(y, y[-1])
    # Eager-default hazard: np.trapz is gone in newer numpy 2.x, so referencing it as a
    # getattr default raises even when np.trapezoid exists (see src/eval/metrics.py).
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(y, x) / INTEGRATION_LIMIT)


def agg_ece(stats):
    cnt = sum(s.ece_count for s in stats)
    psum = sum(s.ece_prob_sum for s in stats)
    lsum = sum(s.ece_label_sum for s in stats)
    total = cnt.sum()
    if total == 0:
        return float("nan")
    nz = cnt > 0
    return float(np.sum(cnt[nz] / total * np.abs(lsum[nz] / cnt[nz] - psum[nz] / cnt[nz])))


def agg_class_f1(stats, threshold):
    tp = fp = fn = 0
    for s in stats:
        pred = s.image_score > threshold
        if pred and s.label:
            tp += 1
        elif pred and not s.label:
            fp += 1
        elif not pred and s.label:
            fn += 1
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def _class_counts(stats, threshold):
    """Image-level confusion counts behind ClassF1 (A-3).

    `n_good_accepted` is the number the manuscript's behavioural sentence is actually
    about; the F1 scalar does not determine it.
    """
    tp = fp = fn = tn = 0
    for s in stats:
        pred = s.image_score > threshold
        if pred and s.label:
            tp += 1
        elif pred and not s.label:
            fp += 1
        elif not pred and s.label:
            fn += 1
        else:
            tn += 1
    return {"class_tp": tp, "class_fp": fp, "class_fn": fn, "class_tn": tn,
            "n_good_accepted": tn, "n_anomalous_missed": fn}


METRICS = {
    "SegF1_micro": lambda st, th, thr: agg_seg_f1_micro(st),
    "SegF1_per_image": lambda st, th, thr: agg_seg_f1_per_image(st),
    "AucPro_0.05": lambda st, th, thr: agg_auc_pro(st, th),
    "ECE": lambda st, th, thr: agg_ece(st),
    "ClassF1": lambda st, th, thr: agg_class_f1(st, thr),
}


# --------------------------------------------------------------------------- data
def parse_split(d: Path):
    out = defaultdict(list)
    for p in sorted(d.glob("*.png")):
        m = NAME_RE.match(p.stem)
        if m:
            out[m.group(2)].append((m.group(1), p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="vial")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--eval-size", type=int, nargs=2, default=None,
                    help="H W for metric computation; default = native / 4 per side")
    ap.add_argument("--carrier-patches", type=int, default=1400,
                    help="target patch count; input size is derived at the native aspect")
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--alpha", type=float, default=0.10,
                    help="C2 conformal miscoverage level; the guarantee is that a new "
                         "normal image's achieved FP-area rate is at most q with "
                         "probability >= 1-alpha")
    ap.add_argument("--tag", default="", help="suffix for the output filename")
    ap.add_argument("--seed", type=int, default=42,
                    help="carrier + bootstrap seed. 42 everywhere by protocol; the only "
                         "sanctioned deviation is WS-4's seed-band study (D-059), which "
                         "runs 42-46 and tags each output with its seed.")
    ap.add_argument("--carrier", default="dinov2_memorybank",
                    choices=["dinov2_memorybank", "padim", "patchcore_wrn50", "efficientad"],
                    help="score-map producer. WS-1 swaps this and NOTHING else -- every "
                         "metric, bootstrap and coverage table is computed by the same code "
                         "that produced the published results (D-053).")
    ap.add_argument("--exp-rules", action="store_true",
                    help="D-061 method window: also run B2c_scalar (EXP-01) and "
                         "C4_transport_conformal (EXP-02). OPT-IN so the default rule set "
                         "stays byte-identical to the published artefacts.")
    ap.add_argument("--cstats", action="store_true",
                    help="D-071 audit pack: additionally dump the per-scene / per-image "
                         "statistics the pipeline already computes (tp/fp/fn, image "
                         "scores, per-scene coverage rates at the published thresholds, "
                         "validation image-max scores and per-validation-image "
                         "(1-q)-quantiles) to results/cstats/. OPT-IN; the main flow and "
                         "the shootout payload are untouched.")
    args = ap.parse_args()

    obj = args.object
    root = args.data / obj
    if not root.is_dir():
        sys.exit(f"not found: {root}")

    native = Image.open(next((root / "train" / "good").glob("*.png"))).size  # (W, H)
    native_mp = native[0] * native[1] / 1e6

    # Sizes are derived from each object's native aspect ratio rather than hard-coded:
    # vial is portrait (1400x1900) and can is landscape (2232x1024), so a single fixed
    # input would distort one of them and quietly change what the carrier sees.
    aspect = native[0] / native[1]                       # W / H
    gh = max(1, round((args.carrier_patches / aspect) ** 0.5))
    gw = max(1, round(gh * aspect))
    cfg = CarrierConfig(height=gh * 14, width=gw * 14, seed=args.seed)

    if args.eval_size:
        eh, ew = args.eval_size
    else:
        eh, ew = native[1] // 4, native[0] // 4          # 4x per side = 16x area
    print(f"object={obj} device={cfg.device} carrier_in={cfg.height}x{cfg.width} "
          f"eval={eh}x{ew} ({eh*ew/1e6:.3f} MP) native={native[1]}x{native[0]} "
          f"({native_mp:.3f} MP) downscale={native[0]*native[1]/(eh*ew):.1f}x seed={cfg.seed}")

    train = sorted((root / "train" / "good").glob("*.png"))
    val = sorted((root / "validation" / "good").glob("*.png"))
    good, bad = parse_split(root / "test_public" / "good"), parse_split(root / "test_public" / "bad")
    gt_dir = root / "test_public" / "ground_truth" / "bad"
    conditions = sorted(set(good) | set(bad))

    if args.carrier == "dinov2_memorybank":
        carrier = Carrier(cfg)
    elif args.carrier == "efficientad":
        # EXP-03 third carrier: trains at its own standard resolution (recipe untouched,
        # pre-registration), maps upsampled to the eval size inside score().
        from carrier_efficientad import EffAdConfig, EfficientAdCarrier
        carrier = EfficientAdCarrier(EffAdConfig(seed=cfg.seed, device=cfg.device,
                                                 smooth_sigma=cfg.smooth_sigma))
    else:
        # WS-1 carriers take the EVALUATION size directly: both are convolutional, so there
        # is no patch-grid to derive and no 14-pixel divisibility constraint.
        from carriers_ws1 import CARRIERS, WS1Config
        wcfg = WS1Config(height=eh, width=ew, seed=cfg.seed,
                         device=cfg.device, smooth_sigma=cfg.smooth_sigma)
        carrier = CARRIERS[args.carrier](wcfg)
    info = carrier.fit(train)
    info["carrier_name"] = args.carrier
    info["batch"] = carrier.auto_batch()
    if cfg.device == "cuda":
        info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        info["total_gpu_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    print("carrier:", json.dumps(info))

    t0 = time.time()
    val_raw = list(carrier.score(val, (eh, ew)))
    raw = {}
    gts = {}
    scenes = {}
    for cond in conditions:
        bi, gi = bad.get(cond, []), good.get(cond, [])
        mb = list(carrier.score([p for _, p in bi], (eh, ew)))
        mg = list(carrier.score([p for _, p in gi], (eh, ew)))
        gt = [np.asarray(Image.open(gt_dir / f"{i}_{cond}_mask.png").resize((ew, eh),
                                                                           Image.NEAREST)) > 0
              for i, _ in bi]
        raw[cond] = mb + mg
        gts[cond] = gt + [np.zeros((eh, ew), bool)] * len(gi)
        scenes[cond] = [f"b{i}" for i, _ in bi] + [f"g{i}" for i, _ in gi]
    print(f"scored {sum(len(v) for v in raw.values())} test + {len(val_raw)} val maps "
          f"in {time.time()-t0:.0f}s")

    pooled_val = np.concatenate([m.ravel() for m in val_raw])
    ref = {
        "val_quantile_grid": np.quantile(pooled_val, np.linspace(0, 1, 2001)).astype(np.float32),
        "val_q90": float(np.quantile(pooled_val, 0.90)),
        "val_q995": float(np.quantile(pooled_val, 0.995)),
    }

    active_rules = dict(RULES)
    exp01 = None
    if args.exp_rules:
        active_rules.update(EXP_RULES)
        # EXP-01's frozen estimator runs on validation only, before any test statistic.
        t_loo = time.time()
        exp01 = {"loo": exp01_loo_correction(
            val_raw, qs=(0.001, 0.005, 0.01, 0.05), n_grid=2001, seed=cfg.seed,
            n_boot=args.n_boot)}
        print("  exp01 LOO c_o: " + "  ".join(
            f"q={q}: {exp01['loo'][str(q)]['c_o']:.3f}" for q in (0.05, 0.01))
            + f"  ({time.time()-t_loo:.0f}s)")

    results = {}
    rule_stats = {}
    b0_masks = {}
    val_img_max = {}     # EXP-03 secondary output: per-rule validation image-max scores
    # D-071 --cstats capture. Both dicts stay empty unless the flag is set; everything
    # in them is a copy of a value the loop computes anyway, taken at the moment it
    # exists (transformed maps are loop-local and cannot be recovered afterwards).
    cstats_val_thr = {}   # rule -> {q: [per-validation-image (1-q)-quantile]}
    cstats_rates = {}     # rule -> {q: {condition: {scene_id: flagged-normal fraction}}}
    for rule_name, rule in active_rules.items():
        t1 = time.time()
        val_t, = [rule(val_raw, val_raw, ref)[1]]
        val_img_max[rule_name] = [float(m.max()) for m in val_t]
        if args.cstats:
            cstats_val_thr[rule_name] = {
                str(q): [float(np.quantile(m, 1 - q)) for m in val_t]
                for q in (0.001, 0.005, 0.01, 0.05)}
            cstats_rates[rule_name] = {}
        pooled = np.concatenate([m.ravel() for m in val_t])
        thr = float(pooled.mean() + args.k * pooled.std())
        vmin, vmax = float(pooled.min()), float(pooled.max())
        span = max(vmax - vmin, 1e-9)

        trans = {c: rule(raw[c], val_raw, ref)[0] for c in conditions}
        allsc = np.concatenate([m.ravel()[::37] for c in conditions for m in trans[c]])
        thresholds = np.linspace(allsc.max(), allsc.min(), N_THRESH)

        stats = {}
        for c in conditions:
            stats[c] = {}
            for sid, m, g in zip(scenes[c], trans[c], gts[c]):
                prob = np.clip((m - vmin) / span, 0, 1)
                stats[c][sid] = scene_stats(m, g, thr, thresholds, prob)

        if rule_name == "B0_raw":
            b0_masks = {c: [m > thr for m in trans[c]] for c in conditions}
        if rule_name == "B3_global_affine":
            # B3 is a positive affine rescaling, so mathematically it cannot change any
            # decision. In float32 a pixel sitting exactly on the threshold can still flip,
            # and there are more such pixels at higher resolution -- so report the
            # disagreement RATE, not a boolean. Anything above ~1e-5 is a real bug.
            diff = tot = 0
            for c in conditions:
                for a, b in zip([m > thr for m in trans[c]], b0_masks[c]):
                    diff += int(np.count_nonzero(a != b))
                    tot += a.size
            rate = diff / tot
            verdict = "OK (float rounding)" if rate < 1e-5 else "*** BUG ***"
            print(f"  self-check: B3 vs B0 decisions differ on {diff}/{tot} pixels "
                  f"({rate:.2e}) -> {verdict}")
            results.setdefault("_selfcheck", {})["b3_vs_b0_pixel_disagreement"] = rate

        # point estimates
        rows = {}
        for c in conditions:
            st = list(stats[c].values())
            rows[c] = {k: f(st, thresholds, thr) for k, f in METRICS.items()}
            rows[c]["ClassF1_always_reject"] = always_reject_f1([s.label for s in st])
            # A-3: the scalar cannot carry a behavioural claim. ClassF1 landing exactly on
            # 2p/(1+p) does not force "the threshold accepted no good image" -- on five of
            # the eight objects other integer tables tie the same value
            # (scripts/trivial_line_identifiability.py). Store the counts so the claim can
            # be checked instead of inferred.
            rows[c].update(_class_counts(st, thr))
            rows[c]["flagged_pct"] = float(np.mean([
                (s.tp + s.fp) / (s.tp + s.fp + s.fn + s.n_normal - s.fp) for s in st])) * 100

        # paired bootstrap on Delta = regular - condition
        sids = scenes[conditions[0]]
        rng = np.random.default_rng(cfg.seed)
        uniq = list(dict.fromkeys(sids))
        idx = [rng.integers(0, len(uniq), size=len(uniq)) for _ in range(args.n_boot)]
        deltas = {}
        for c in conditions:
            if c == "regular":
                continue
            deltas[c] = {}
            for mname, f in METRICS.items():
                d = np.empty(args.n_boot)
                for b, ii in enumerate(idx):
                    samp = [uniq[i] for i in ii]
                    a = f([stats["regular"][s] for s in samp], thresholds, thr)
                    bb = f([stats[c][s] for s in samp], thresholds, thr)
                    d[b] = a - bb
                lo, hi = np.quantile(d, [0.025, 0.975])
                deltas[c][mname] = {
                    "point": rows["regular"][mname] - rows[c][mname],
                    "lo": float(lo), "hi": float(hi),
                    "excludes_zero": bool(lo > 0 or hi < 0),
                }

        # ---- conditional coverage: achieved vs nominal false-positive AREA rate.
        # The threshold is the (1-q) quantile of the validation score distribution, so a
        # well-behaved rule should flag about q of the normal pixels of every test image.
        # This is the metric a per-image normalisation CANNOT trivially satisfy: B1 fixes
        # each image's score *distribution* but not the *achieved rate* under shift.
        pooled_sorted = np.sort(pooled)
        coverage = {}
        for q in (0.001, 0.005, 0.01, 0.05):
            if rule_name == "B2c_scalar":
                # EXP-01: threshold taken at the corrected level q' = q / c_o, where c_o
                # comes from the leave-one-out validation estimator above. c_o <= 0 would
                # mean the correction is undefined (validation flags nothing); that is
                # itself a reportable outcome, so fall back to q and record it.
                c_o = exp01["loo"][str(q)]["c_o"]
                q_eff = q / c_o if c_o > 1e-9 else q
                q_eff = min(max(q_eff, 1e-7), 0.5)
                exp01["loo"][str(q)]["q_effective"] = q_eff
                tq = float(pooled_sorted[min(len(pooled_sorted) - 1,
                                             int((1 - q_eff) * len(pooled_sorted)))])
            elif rule_name in ("C2_robust_conformal", "C4_transport_conformal"):
                # Distribution-free calibration. Each defect-free validation image gives the
                # threshold that would flag exactly q of ITS pixels; a new normal image is
                # exchangeable with those, so the ceil((n+1)(1-alpha))-th order statistic of
                # those thresholds bounds the achieved rate at level q with probability
                # >= 1-alpha. This is a guarantee under exchangeability, not an observation
                # -- and illumination shift breaks exchangeability, which is precisely what
                # the per-condition table below is measuring.
                per_img = np.array([float(np.quantile(m, 1 - q)) for m in val_t])
                n = per_img.size
                k = int(np.ceil((n + 1) * (1 - args.alpha))) - 1
                tq = float(np.sort(per_img)[min(max(k, 0), n - 1)])
            else:
                tq = float(pooled_sorted[min(len(pooled_sorted) - 1,
                                             int((1 - q) * len(pooled_sorted)))])
            coverage[str(q)] = {}
            if args.cstats:
                cstats_rates[rule_name][str(q)] = {}
            for c in conditions:
                rates = []
                for sid, m, g in zip(scenes[c], trans[c], gts[c]):
                    normal = ~g
                    n = int(np.count_nonzero(normal))
                    if n:
                        r_ = float(np.count_nonzero((m > tq) & normal) / n)
                        rates.append(r_)
                        if args.cstats:
                            cstats_rates[rule_name][str(q)].setdefault(c, {})[sid] = r_
                rates = np.asarray(rates)
                coverage[str(q)][c] = {
                    "threshold": tq,
                    "achieved_mean": float(rates.mean()),
                    "achieved_median": float(np.median(rates)),
                    "achieved_p90": float(np.percentile(rates, 90)),
                    "ratio_to_nominal": float(rates.mean() / q),
                }

        if rule_name == "B2c_scalar":
            # EXP-01 SegF1 guard: paired scene bootstrap of SegF1_micro(B2c) - SegF1_micro(B2)
            # at the SAME nominal budget q -- B2 thresholds at the reference (1-q) quantile,
            # B2c at the corrected (1-q'). The transform is shared, so only the threshold
            # differs; formula matches agg_seg_f1_micro (2tp / (2tp+fp+fn)).
            exp01["segf1_guard"] = {}
            uniqq = list(dict.fromkeys(scenes[conditions[0]]))
            rngq = np.random.default_rng(cfg.seed)
            idxq = [rngq.integers(0, len(uniqq), size=len(uniqq))
                    for _ in range(args.n_boot)]
            shifted_q = [c for c in conditions if c != "regular"]
            for q in (0.05, 0.01):
                q_eff = exp01["loo"][str(q)]["q_effective"]
                pick = lambda lvl: float(pooled_sorted[min(  # noqa: E731
                    len(pooled_sorted) - 1, int((1 - lvl) * len(pooled_sorted)))])
                t_of = {"b2": pick(q), "b2c": pick(q_eff)}
                per = {lbl: {c: {} for c in conditions} for lbl in t_of}
                for lbl, tt in t_of.items():
                    for c in conditions:
                        for sid, m, g in zip(scenes[c], trans[c], gts[c]):
                            pred = m > tt
                            per[lbl][c][sid] = (int(np.count_nonzero(pred & g)),
                                               int(np.count_nonzero(pred & ~g)),
                                               int(np.count_nonzero(~pred & g)))

                def seg(lbl, c, samp):
                    tp = fp = fn = 0
                    for s in samp:
                        if s in per[lbl][c]:
                            a, b_, f_ = per[lbl][c][s]
                            tp += a; fp += b_; fn += f_
                    d_ = 2 * tp + fp + fn
                    return 1.0 if d_ == 0 else 2 * tp / d_

                def proxyq(lbl, samp):
                    reg = seg(lbl, "regular", samp)
                    if not shifted_q:
                        return reg
                    return 0.5 * reg + 0.5 * sum(
                        seg(lbl, c, samp) for c in shifted_q) / len(shifted_q)

                dq = np.empty(args.n_boot)
                for b, ii in enumerate(idxq):
                    samp = [uniqq[i] for i in ii]
                    dq[b] = proxyq("b2c", samp) - proxyq("b2", samp)
                lo, hi = np.quantile(dq, [0.025, 0.975])
                exp01["segf1_guard"][str(q)] = {
                    "axis": "mixture_proxy" if shifted_q else "regular_only",
                    "point": float(proxyq("b2c", uniqq) - proxyq("b2", uniqq)),
                    "lo": float(lo), "hi": float(hi),
                    "thr_b2": t_of["b2"], "thr_b2c": t_of["b2c"],
                    "q_effective": q_eff,
                }
                g_ = exp01["segf1_guard"][str(q)]
                print(f"  exp01 SegF1 guard q={q}: B2c-B2 {g_['point']:+.4f} "
                      f"[{g_['lo']:+.4f}, {g_['hi']:+.4f}] ({g_['axis']})")

        results[rule_name] = {"threshold": thr, "val_range": [vmin, vmax],
                              "rows": rows, "paired_deltas": deltas,
                              "coverage": coverage}
        rule_stats[rule_name] = stats
        print(f"  {rule_name:18s} thr={thr:.6f}  "
              f"SegF1(regular)={rows['regular']['SegF1_micro']:.4f}  "
              f"({time.time()-t1:.0f}s)")

    # ---- cross-rule paired comparison at `regular`: what does B1 cost when nothing is wrong?
    # Rule-vs-rule on the same scenes is a paired comparison too, and the first question a
    # practitioner asks about a cheap trick is what it gives up in the nominal condition.
    sids = scenes["regular"]
    uniq = list(dict.fromkeys(sids))
    rng = np.random.default_rng(cfg.seed)
    idx = [rng.integers(0, len(uniq), size=len(uniq)) for _ in range(args.n_boot)]
    cross = {}
    thr_of = {rn: results[rn]["threshold"] for rn in active_rules}
    for other in [r for r in active_rules if r != "B0_raw"]:
        cross[other] = {}
        for mname, f in METRICS.items():
            d = np.empty(args.n_boot)
            for b, ii in enumerate(idx):
                samp = [uniq[i] for i in ii]
                a = f([rule_stats["B0_raw"]["regular"][s] for s in samp], None, thr_of["B0_raw"])
                bb = f([rule_stats[other]["regular"][s] for s in samp], None, thr_of[other])
                d[b] = a - bb
            lo, hi = np.quantile(d, [0.025, 0.975])
            pt = (results["B0_raw"]["rows"]["regular"][mname]
                  - results[other]["rows"]["regular"][mname])
            cross[other][mname] = {
                "point": pt, "lo": float(lo), "hi": float(hi),
                "excludes_zero": bool((lo > 0 or hi < 0) and abs(pt) > SIG_TOL)}
        s = cross[other]["SegF1_micro"]
        print(f"  regular cost B0-{other}: SegF1 {s['point']:+.4f} "
              f"[{s['lo']:+.4f}, {s['hi']:+.4f}] "
              f"{'significant' if s['excludes_zero'] else 'not significant'}")

    # ---- cross-rule paired comparison on the MIXTURE axis (F-1(4)).
    # The `regular`-only comparison above answers "what does the rule cost when nothing is
    # wrong". It is the WRONG test for a rule whose advantage is under shift -- on
    # sheet_metal C2's whole margin is in the shifted conditions, so a regular-only interval
    # understates it and we said so in the paper before we could measure it. This block
    # measures the axis the K0 ratios actually use:
    #     proxy = 0.5*metric(regular) + 0.5*mean_over_shifted(metric)
    # computed inside each bootstrap replicate on the SAME resampled scene set, so it stays
    # paired. Scene ids are shared across conditions (verified: mean IoU 0.969), which is
    # what makes one resample usable for every condition at once.
    shifted_conds = [c for c in conditions if c != "regular"]
    cross_mix = {}

    # WS-2: VisA has no illumination axis, so an adapted object carries exactly one
    # condition and the mixture axis is undefined there -- not zero, undefined. Skip the
    # block instead of dividing by len([]). No MVTec AD 2 object takes this path (all have
    # >= 3 shifted conditions), so no existing artefact can change.
    if not shifted_conds:
        cross_mix = None

    def proxy_of(rn, samp):
        reg = METRICS["SegF1_micro"](
            [rule_stats[rn]["regular"][s] for s in samp], None, thr_of[rn])
        mix = sum(METRICS["SegF1_micro"](
            [rule_stats[rn][c][s] for s in samp if s in rule_stats[rn][c]],
            None, thr_of[rn]) for c in shifted_conds) / len(shifted_conds)
        return 0.5 * reg + 0.5 * mix

    for other in ([r for r in active_rules if r != "B0_raw"] if cross_mix is not None else []):
        d = np.empty(args.n_boot)
        for b, ii in enumerate(idx):
            samp = [uniq[i] for i in ii]
            d[b] = proxy_of("B0_raw", samp) - proxy_of(other, samp)
        lo, hi = np.quantile(d, [0.025, 0.975])
        full = [uniq[i] for i in range(len(uniq))]
        pt = proxy_of("B0_raw", full) - proxy_of(other, full)
        cross_mix[other] = {
            "point": float(pt), "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool((lo > 0 or hi < 0) and abs(pt) > SIG_TOL)}
        s = cross_mix[other]
        if other == "B3_global_affine" and abs(s["point"]) > B3_EQUIV_CEILING:
            raise SystemExit(
                f"SELF-CHECK FAILED: B3 differs from B0 by {s['point']:.3e} on the mixture "
                f"axis, above the {B3_EQUIV_CEILING:.0e} equivalence ceiling. B3 is a "
                f"positive affine rescaling and cannot change a decision, so this is a "
                f"pipeline bug, not a result.")
        print(f"  mixture cost B0-{other}: proxy {s['point']:+.4f} "
              f"[{s['lo']:+.4f}, {s['hi']:+.4f}] "
              f"{'significant' if s['excludes_zero'] else 'not significant'}")

    # ---- EXP-02 guard: what does transport-then-conformalize cost against C2 itself?
    # Paired scene bootstrap of SegF1 (C4 - C2) on the mixture axis (regular-only where the
    # object has no shifted conditions, i.e. the VisA transfers). Negative = C4 costs SegF1.
    exp02 = None
    if args.exp_rules:
        rng_e = np.random.default_rng(cfg.seed)
        idx_e = [rng_e.integers(0, len(uniq), size=len(uniq)) for _ in range(args.n_boot)]
        d_e = np.empty(args.n_boot)
        if cross_mix is not None:
            for b, ii in enumerate(idx_e):
                samp = [uniq[i] for i in ii]
                d_e[b] = (proxy_of("C4_transport_conformal", samp)
                          - proxy_of("C2_robust_conformal", samp))
            pt_e = (proxy_of("C4_transport_conformal", uniq)
                    - proxy_of("C2_robust_conformal", uniq))
            axis_e = "mixture_proxy"
        else:
            def _reg_of(rn, samp):
                return METRICS["SegF1_micro"](
                    [rule_stats[rn]["regular"][s] for s in samp], None, thr_of[rn])
            for b, ii in enumerate(idx_e):
                samp = [uniq[i] for i in ii]
                d_e[b] = (_reg_of("C4_transport_conformal", samp)
                          - _reg_of("C2_robust_conformal", samp))
            pt_e = (_reg_of("C4_transport_conformal", uniq)
                    - _reg_of("C2_robust_conformal", uniq))
            axis_e = "regular_only"
        lo_e, hi_e = np.quantile(d_e, [0.025, 0.975])
        exp02 = {"c4_minus_c2_segf1": {"axis": axis_e, "point": float(pt_e),
                                       "lo": float(lo_e), "hi": float(hi_e)}}
        print(f"  exp02 SegF1 guard: C4-C2 {pt_e:+.4f} [{lo_e:+.4f}, {hi_e:+.4f}] ({axis_e})")

    # ---- EXP-03 secondary output (pre-registered, descriptive, this carrier only):
    # an IMAGE-level threshold calibrated from the validation image-max scores at the
    # (1 - 0.05) quantile, per rule; ClassF1 and the good-part acceptance rate under it.
    exp3_img = None
    if args.carrier == "efficientad":
        exp3_img = {}
        for rn in active_rules:
            thr_img = float(np.quantile(np.asarray(val_img_max[rn]), 0.95))
            per_cond = {}
            for c in conditions:
                st = list(rule_stats[rn][c].values())
                tp = sum(1 for s in st if s.label and s.image_score > thr_img)
                fp = sum(1 for s in st if not s.label and s.image_score > thr_img)
                fn = sum(1 for s in st if s.label and s.image_score <= thr_img)
                good = sum(1 for s in st if not s.label)
                den = 2 * tp + fp + fn
                per_cond[c] = {
                    "ClassF1": (2 * tp / den) if den else 1.0,
                    "good_accept_rate": ((good - fp) / good) if good else None,
                }
            exp3_img[rn] = {"threshold": thr_img, "per_condition": per_cond}

    payload = {
        "object": obj, "seed": cfg.seed, "k": args.k, "carrier_name": args.carrier,
        "exp3_image_level": exp3_img,
        "exp_rules": bool(args.exp_rules),
        "exp01": exp01,
        "exp02": exp02,
        "cross_rule_regular": cross,
        "cross_rule_mixture": cross_mix,
        "cross_rule_mixture_definition": (
            "0.5*SegF1_micro(regular) + 0.5*mean over shifted conditions; paired scene "
            "bootstrap, same resampled scene set for both rules and every condition"),
        "eval_size": [eh, ew], "eval_mp": eh * ew / 1e6,
        "native_size": [native[1], native[0]], "native_mp": native_mp,
        "downscale_area": native[0] * native[1] / (eh * ew),
        "carrier": {**info, "input": [cfg.height, cfg.width]},
        "conditions": conditions, "n_scenes": len(scenes[conditions[0]]),
        "n_boot": args.n_boot, "rules": results,
    }
    args.out.mkdir(exist_ok=True)
    suffix = "" if args.carrier == "dinov2_memorybank" else f"_{args.carrier}"
    dest = args.out / f"shootout_{obj}{args.tag}{suffix}.json"
    dest.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nwrote {dest}")

    if args.cstats:
        # D-071: the per-scene / per-image statistics behind the aggregates above.
        # Everything here is a copy of a value the pipeline computed on its normal
        # path; nothing was re-derived by separate code.
        cs = {
            "object": obj, "seed": cfg.seed, "carrier_name": args.carrier,
            "eval_size": [eh, ew], "conditions": conditions,
            "n_scenes": len(scenes[conditions[0]]),
            "declared_in": "notes/decisions.md D-071 (pre-declared before any run)",
            "rules": {},
        }
        for rn in active_rules:
            cs["rules"][rn] = {
                "mu_k_threshold": thr_of[rn],
                "val_img_max": val_img_max[rn],
                "val_per_image_thresholds": cstats_val_thr.get(rn, {}),
                "coverage_thresholds": {
                    q: results[rn]["coverage"][q][conditions[0]]["threshold"]
                    for q in results[rn]["coverage"]},
                "per_scene_rates": cstats_rates.get(rn, {}),
                "per_scene": {
                    c: {sid: {"label": bool(s.label),
                              "image_score": float(s.image_score),
                              "tp": s.tp, "fp": s.fp, "fn": s.fn,
                              "n_normal": s.n_normal}
                        for sid, s in rule_stats[rn][c].items()}
                    for c in conditions},
            }
        cdir = args.out / "cstats"
        cdir.mkdir(exist_ok=True)
        cdest = cdir / f"cstats_{obj}{suffix}.json"
        cdest.write_text(json.dumps(cs, indent=1, default=float))
        print(f"wrote {cdest}")


if __name__ == "__main__":
    main()
