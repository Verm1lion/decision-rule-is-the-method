"""Why an image-level F1 is unreadable without the always-reject line beside it.

Builds the degenerate case measured on 7 of MVTec AD 2's 8 objects: a threshold low
enough that every image is flagged. ClassF1 looks healthy (0.86); the constant
"reject everything" predictor scores exactly the same. Then the counter-example from the
study's A-3 analysis: a threshold that accepts four good images and misses three defects
-- different behaviour, identical scalar. The counts are the only way to tell them apart.
"""
import numpy as np

from mvtecad2_decision_eval import always_reject_f1, class_f1_counts

rng = np.random.default_rng(42)

# 15 anomalous + 5 good images, the fruit_jelly / vial composition.
labels = [True] * 15 + [False] * 5

# Case 1: a mu+3sigma-style threshold that is far below every image's max score.
maps_all_flagged = [rng.random((64, 64)) + 1.0 for _ in labels]
r1 = class_f1_counts(maps_all_flagged, labels, threshold=0.5)

# Case 2: same scalar, opposite behaviour -- accepts 4 good images, misses 3 defects.
peak = [2.0] * 12 + [0.1] * 3 + [2.0] * 1 + [0.1] * 4         # tp=12, fn=3, fp=1, tn=4
maps_mixed = [np.full((64, 64), 0.05) + np.eye(64) * p for p in peak]
r2 = class_f1_counts(maps_mixed, labels, threshold=1.0)

triv = always_reject_f1(labels)
print(f"always-reject reference 2p/(1+p) : {triv:.6f}")
print(f"case 1  F1={r1['f1']:.6f}  good accepted={r1['n_good_accepted']}  "
      f"defects missed={r1['n_anomalous_missed']}   (rejects everything)")
print(f"case 2  F1={r2['f1']:.6f}  good accepted={r2['n_good_accepted']}  "
      f"defects missed={r2['n_anomalous_missed']}   (same F1, opposite behaviour)")

assert abs(r1["f1"] - triv) < 1e-12 and abs(r2["f1"] - triv) < 1e-12
print("\nboth thresholds tie the trivial line exactly; only the counts differ.")
print("=> never print ClassF1 without 2p/(1+p) beside it, and report the counts.")
