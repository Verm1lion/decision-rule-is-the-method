"""Achieved vs nominal false-positive area rate, under a simulated illumination shift.

The mu+3sigma rule promises (implicitly) that about q of every normal image's pixels get
flagged when the threshold sits at the (1-q) validation quantile. This example calibrates
on defect-free "validation" score maps, then evaluates the achieved rate on test maps
drawn from the same distribution and from a brightened one -- the shape of the failure the
study measures at up to 586x on real data.
"""
import numpy as np

rng = np.random.default_rng(42)

# Defect-free validation scores: heavy-tailed, like real anomaly maps.
val = [rng.gamma(2.0, 0.5, (128, 128)) for _ in range(30)]
pooled = np.concatenate([v.ravel() for v in val])

for q in (0.001, 0.01):
    thr = float(np.quantile(pooled, 1 - q))
    same = [rng.gamma(2.0, 0.5, (128, 128)) for _ in range(20)]
    shifted = [rng.gamma(2.0, 0.5, (128, 128)) * 1.25 for _ in range(20)]   # +25% gain

    rate = lambda maps: float(np.mean([(m > thr).mean() for m in maps]))    # noqa: E731
    print(f"nominal q={q:.3%}")
    print(f"  same illumination     achieved={rate(same):.4%}  "
          f"ratio={rate(same) / q:6.2f}x")
    print(f"  +25% gain (shifted)   achieved={rate(shifted):.4%}  "
          f"ratio={rate(shifted) / q:6.2f}x")

print("\na fixed quantile threshold keeps its promise only while the score distribution")
print("stays put; a 25% gain change breaks it by ~5x at q=0.1% here, and by up to 586x")
print("on the real benchmark. Report the achieved rate at your operating point, not")
print("just the nominal one.")
