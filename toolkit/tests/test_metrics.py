"""Synthetic tests for the evaluation harness.

The harness is our measuring instrument, and there is no published `test_public` reference
number to check it against (see notes/decisions.md D-018). So its correctness is established
against cases whose answers can be worked out by hand.

Every expected value below is derived analytically in the test's own comment. Nothing here
is a regression snapshot of what the code happened to print.

    python -m pytest src/eval/test_metrics.py -v
    python src/eval/test_metrics.py            # same, without pytest
"""

from __future__ import annotations

import numpy as np

from mvtecad2_decision_eval import (
    paired_scene_bootstrap,
    always_reject_f1,
    auc_pro,
    class_f1,
    expected_calibration_error,
    mu_plus_k_sigma,
    scene_bootstrap,
    seg_f1,
    seg_f1_all,
)

H = W = 20


def _blank():
    return np.zeros((H, W), dtype=bool)


def _box(r0, r1, c0, c1):
    m = _blank()
    m[r0:r1, c0:c1] = True
    return m


# --------------------------------------------------------------------------- 1. perfect
def test_perfect_prediction():
    """Prediction == ground truth. Both conventions must give exactly 1.0."""
    gts = [_box(2, 6, 2, 6), _box(10, 14, 10, 15), _blank()]
    preds = [g.copy() for g in gts]

    got = seg_f1_all(preds, gts)
    assert got["micro"] == 1.0, got
    # Per-image: images 1 and 2 are perfect (F1=1); image 3 is empty-on-empty, which we
    # define as 1.0. Mean = 1.0.
    assert got["per_image"] == 1.0, got
    print("  1. perfect prediction            micro=1.0  per_image=1.0   OK")


# --------------------------------------------------------------------------- 2. inverted
def test_inverted_prediction():
    """Prediction is the exact complement. TP=0, so F1 must be exactly 0."""
    gt = _box(2, 6, 2, 6)
    pred = ~gt

    got = seg_f1_all([pred], [gt])
    assert got["micro"] == 0.0, got
    assert got["per_image"] == 0.0, got
    print("  2. inverted prediction           micro=0.0  per_image=0.0   OK")


# --------------------------------------------------------------------------- 3. all-zero
def test_all_zero_masks():
    """The failure mode that scores 0 on the server and burns an upload.

    One anomalous image (16 gt pixels) and one good image, predicted all-normal.
      micro:     TP=0, FP=0, FN=16 -> F1 = 0
      per_image: image 1 F1 = 0; image 2 empty-on-empty = 1 -> mean = 0.5
    The two conventions disagree by 0.5 here, which is exactly why we report both.
    """
    gts = [_box(2, 6, 2, 6), _blank()]
    preds = [_blank(), _blank()]

    got = seg_f1_all(preds, gts)
    assert got["micro"] == 0.0, got
    assert abs(got["per_image"] - 0.5) < 1e-12, got
    print("  3. all-zero masks                micro=0.0  per_image=0.5   OK  <- conventions diverge")


# --------------------------------------------------------------------------- 4. all-one
def test_all_one_masks():
    """Predict everything anomalous. Precision collapses to the anomalous pixel fraction.

    One image, 400 pixels, gt box 4x4 = 16 anomalous.
      TP=16, FP=384, FN=0 -> F1 = 2*16 / (2*16 + 384 + 0) = 32/416 = 0.076923...
    """
    gt = _box(2, 6, 2, 6)
    pred = np.ones((H, W), dtype=bool)

    expected = 32 / 416
    got = seg_f1_all([pred], [gt])
    assert abs(got["micro"] - expected) < 1e-12, (got, expected)
    assert abs(got["per_image"] - expected) < 1e-12, got
    print(f"  4. all-one masks                 micro={got['micro']:.6f} (= 32/416)   OK")


# --------------------------------------------------------------------------- 5. shifted
def test_shifted_mask():
    """Shift the prediction by k pixels along one axis -- graded, hand-computable overlap.

    gt is rows 5:10, cols 5:10 (5x5 = 25 px). Shifting right by k keeps a 5x(5-k) overlap.
      TP = 5*(5-k), FP = 5*k, FN = 5*k
      F1 = 2*TP / (2*TP + FP + FN) = 10*(5-k) / (10*(5-k) + 10k) = (5-k)/5
    So F1 falls linearly 1.0, 0.8, 0.6, 0.4, 0.2, 0.0 as k goes 0..5.
    """
    gt = _box(5, 10, 5, 10)
    for k in range(6):
        pred = _box(5, 10, 5 + k, 10 + k)
        expected = (5 - k) / 5
        got = seg_f1([pred], [gt], "micro")
        assert abs(got - expected) < 1e-12, (k, got, expected)
    print("  5. shifted mask k=0..5           F1 = (5-k)/5 exactly           OK")


# --------------------------------------------------------------------------- AucPro
def test_auc_pro_perfect_and_equal_weighting():
    """A perfect map scores 1.0; and a tiny region counts as much as a huge one.

    Two components, areas 4 and 144. A prediction that covers only the big one reaches
    PRO = 0.5, not 144/148 = 0.97 -- equal weighting per region is the whole point of PRO
    and the reason MVTec uses it for few-pixel defects.
    """
    small = _box(1, 3, 1, 3)          # 4 px
    big = _box(5, 17, 5, 17)          # 144 px
    gt = small | big

    perfect = np.where(gt, 1.0, 0.0).astype(np.float32)
    assert abs(auc_pro([perfect], [gt]) - 1.0) < 1e-6, auc_pro([perfect], [gt])

    big_only = np.where(big, 1.0, 0.0).astype(np.float32)
    got = auc_pro([big_only], [gt])
    assert abs(got - 0.5) < 1e-6, got
    print(f"  6. AucPro perfect=1.0, big-region-only={got:.4f} (= 0.5, equal weighting)  OK")


# --------------------------------------------------------------------------- ClassF1
def test_class_f1_and_always_reject():
    """ClassF1, and the degenerate reference line 2p/(1+p).

    6 images, 4 anomalous -> p = 2/3, trivial F1 = 2*(2/3)/(1+2/3) = (4/3)/(5/3) = 0.8.
    A detector that flags every image must therefore score exactly 0.8.
    """
    labels = [True, True, True, True, False, False]
    maps = [np.full((4, 4), 9.0) for _ in labels]      # every image over threshold

    assert abs(class_f1(maps, labels, threshold=1.0) - 0.8) < 1e-12
    assert abs(always_reject_f1(labels) - 0.8) < 1e-12

    # A perfect detector.
    maps = [np.full((4, 4), 9.0 if l else 0.0) for l in labels]
    assert class_f1(maps, labels, threshold=1.0) == 1.0
    print("  7. ClassF1 always-reject=0.8 (=2p/(1+p)), perfect=1.0          OK")


# --------------------------------------------------------------------------- threshold
def test_mu_plus_k_sigma():
    """mu + k*sigma on a known array."""
    maps = [np.array([[0.0, 2.0], [4.0, 6.0]])]        # mean 3, population std sqrt(5)
    expected = 3.0 + 3.0 * np.sqrt(5.0)
    assert abs(mu_plus_k_sigma(maps, k=3.0) - expected) < 1e-12
    print(f"  8. mu+3sigma = {expected:.6f}                              OK")


# --------------------------------------------------------------------------- ECE
def test_ece():
    """Perfectly calibrated -> 0. Confidently wrong -> 1."""
    rng = np.random.default_rng(42)
    probs = rng.uniform(0, 1, 200_000)
    labels = rng.uniform(0, 1, 200_000) < probs        # by construction P(y=1|p)=p
    ece = expected_calibration_error(probs, labels, n_bins=15)
    assert ece < 0.01, ece

    probs = np.ones(1000)
    labels = np.zeros(1000, dtype=bool)
    assert abs(expected_calibration_error(probs, labels) - 1.0) < 1e-9
    print(f"  9. ECE calibrated={ece:.5f} (<0.01), confidently-wrong=1.0    OK")


# --------------------------------------------------------------------------- bootstrap
def test_scene_bootstrap_is_scene_level():
    """The CI must widen when conditions-per-scene are recognised as non-independent.

    30 scenes, each replicated 7 times as "conditions". Bootstrapping over the 210 images
    gives an interval about sqrt(7) times too narrow. This test pins the ratio so that a
    future refactor cannot silently reintroduce image-level resampling.
    """
    rng = np.random.default_rng(0)
    scene_val = {f"s{i}": float(rng.normal()) for i in range(30)}
    scenes = list(scene_val)
    images = [s for s in scenes for _ in range(7)]     # 7 conditions per scene

    def stat(ids):
        return float(np.mean([scene_val[i] for i in ids]))

    by_scene = scene_bootstrap(scenes, stat, n_boot=1000, seed=42)
    by_image = scene_bootstrap(images, stat, n_boot=1000, seed=42)

    # scene_bootstrap dedupes, so passing the inflated list must NOT narrow the interval.
    w_scene = by_scene.hi - by_scene.lo
    w_image = by_image.hi - by_image.lo
    assert abs(w_scene - w_image) < 1e-9, (w_scene, w_image)

    # And a genuine image-level bootstrap would be visibly narrower -- demonstrate it.
    def naive(ids):
        return float(np.mean([scene_val[i] for i in ids]))

    rng2 = np.random.default_rng(42)
    draws = [naive([images[i] for i in rng2.integers(0, len(images), len(images))])
             for _ in range(1000)]
    w_naive = float(np.quantile(draws, 0.975) - np.quantile(draws, 0.025))
    ratio = w_scene / w_naive
    assert 2.0 < ratio < 3.4, ratio        # expected ~sqrt(7) = 2.65
    print(f" 10. scene bootstrap CI is {ratio:.2f}x wider than image-level (~sqrt7=2.65) OK")


# --------------------------------------------------------------------------- paired
def test_paired_bootstrap_beats_marginal_overlap():
    """The point of pairing: a difference can be decisive while the marginals overlap.

    30 scenes with a large between-scene spread (sd 1.0) and a small, perfectly consistent
    condition effect (-0.30 on every scene). The two marginal CIs must overlap heavily,
    while the paired CI for the difference must exclude 0 -- which is exactly the situation
    the Faz 1 table was in.
    """
    rng = np.random.default_rng(7)
    scenes = [f"s{i}" for i in range(30)]
    a_val = {s: float(rng.normal(0, 1.0)) for s in scenes}
    b_val = {s: a_val[s] - 0.30 for s in scenes}

    def stat_a(ids):
        return float(np.mean([a_val[i] for i in ids]))

    def stat_b(ids):
        return float(np.mean([b_val[i] for i in ids]))

    ma = scene_bootstrap(scenes, stat_a, n_boot=2000, seed=42)
    mb = scene_bootstrap(scenes, stat_b, n_boot=2000, seed=42)
    overlap = min(ma.hi, mb.hi) - max(ma.lo, mb.lo)
    assert overlap > 0, (ma, mb)          # marginals overlap...

    d = paired_scene_bootstrap(scenes, stat_a, stat_b, n_boot=2000, seed=42)
    assert abs(d.point - 0.30) < 1e-9, d
    assert d.lo > 0, d                    # ...but the paired difference is decisive
    assert (d.hi - d.lo) < 1e-6, d        # and here the effect is exact, so the CI is a point
    print(f" 11. paired bootstrap: marginals overlap by {overlap:.3f}, "
          f"paired diff {d}  excludes 0   OK")


TESTS = [
    test_perfect_prediction,
    test_inverted_prediction,
    test_all_zero_masks,
    test_all_one_masks,
    test_shifted_mask,
    test_auc_pro_perfect_and_equal_weighting,
    test_class_f1_and_always_reject,
    test_mu_plus_k_sigma,
    test_ece,
    test_scene_bootstrap_is_scene_level,
    test_paired_bootstrap_beats_marginal_overlap,
]

if __name__ == "__main__":
    print("harness self-test\n")
    for t in TESTS:
        t()
    print(f"\n{len(TESTS)}/{len(TESTS)} passed")


def test_class_f1_equality_does_not_imply_behaviour():
    """A-3: the trivial-line equality does not mean the threshold rejected everything.

    Counter-example from the review. 15 anomalous + 5 good images: the always-reject
    predictor scores 2p/(1+p) = 30/35. A predictor with tp=12, fp=1, fn=3 scores
    2*12/(2*12+1+3) = 24/28 -- the same number, while accepting four good images and
    missing three defects. Any claim about what the threshold *did* needs the counts.
    """
    from mvtecad2_decision_eval import class_f1_counts

    def maps(n_hi, n_lo):
        return [np.full((2, 2), 9.0) for _ in range(n_hi)] + \
               [np.full((2, 2), 0.0) for _ in range(n_lo)]

    # Reject everything: all 20 images score above threshold.
    labels = [True] * 15 + [False] * 5
    r_all = class_f1_counts(maps(20, 0), labels, threshold=1.0)
    assert (r_all["tp"], r_all["fp"], r_all["fn"], r_all["tn"]) == (15, 5, 0, 0)
    assert r_all["n_good_accepted"] == 0

    # tp=12, fp=1, fn=3, tn=4 -- same F1, completely different behaviour.
    # Order: 12 anomalous flagged, 3 anomalous missed, 1 good flagged, 4 good accepted.
    scores = [9.0] * 12 + [0.0] * 3 + [9.0] * 1 + [0.0] * 4
    lbls = [True] * 15 + [False] * 5
    r_mix = class_f1_counts([np.full((2, 2), s) for s in scores], lbls, threshold=1.0)
    assert (r_mix["tp"], r_mix["fp"], r_mix["fn"], r_mix["tn"]) == (12, 1, 3, 4)

    assert abs(r_all["f1"] - r_mix["f1"]) < 1e-12, "the counter-example must tie exactly"
    assert abs(r_all["f1"] - 30 / 35) < 1e-12
    assert r_mix["n_good_accepted"] == 4 and r_mix["n_anomalous_missed"] == 3


def test_conditional_coverage_analytic():
    """Achieved FP-area rate, derived by hand.

    Image A: scores 0..99 on a 10x10 grid, no defects. Threshold 89.5, strictly-above
    convention -> pixels 90..99 flagged: achieved = 10/100 = 0.10 exactly.
    Image B: same grid, but the ten highest-scoring pixels are defect -> among the 90
    normal pixels (scores 0..89) only 0 exceed 89.5: achieved = 0.
    Mean over the two images = 0.05; at nominal q = 0.05 the ratio is exactly 1.0.
    A defect mask must EXCLUDE its pixels from the rate, or image B would double count.
    """
    from mvtecad2_decision_eval import conditional_coverage

    a = np.arange(100, dtype=np.float64).reshape(10, 10)
    no_defect = np.zeros((10, 10), dtype=bool)
    top10_defect = a >= 90.0

    r_a = conditional_coverage([a], [no_defect], threshold=89.5, nominal_q=0.05)
    assert abs(r_a["achieved_mean"] - 0.10) < 1e-12
    assert abs(r_a["ratio_to_nominal"] - 2.0) < 1e-12

    r_ab = conditional_coverage([a, a], [no_defect, top10_defect],
                                threshold=89.5, nominal_q=0.05)
    assert r_ab["n_images"] == 2
    assert abs(r_ab["achieved_mean"] - 0.05) < 1e-12
    assert abs(r_ab["ratio_to_nominal"] - 1.0) < 1e-12

    # Strictly above: a threshold AT the top score flags nothing.
    r_top = conditional_coverage([a], [no_defect], threshold=99.0, nominal_q=0.01)
    assert r_top["achieved_mean"] == 0.0
