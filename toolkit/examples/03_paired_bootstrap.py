"""What scene-pairing buys: the same comparison, unpaired and paired.

MVTec AD 2's test_public photographs every scene under every illumination condition, so
comparing two conditions is a paired design. This example builds scenes with large
between-scene variance and a small, consistent condition effect -- the structure of the
real data -- and shows that two marginal intervals overlap heavily while the paired
difference excludes zero decisively.
"""
import numpy as np

from mvtecad2_decision_eval import paired_scene_bootstrap, scene_bootstrap

rng = np.random.default_rng(42)

scenes = [f"s{i:02d}" for i in range(20)]
base = {s: 0.4 + 0.25 * rng.random() for s in scenes}          # scene difficulty dominates
f1_regular = {s: base[s] + 0.01 * rng.standard_normal() for s in scenes}
f1_shifted = {s: base[s] - 0.03 + 0.01 * rng.standard_normal() for s in scenes}  # true -0.03

stat_reg = lambda ids: float(np.mean([f1_regular[s] for s in ids]))     # noqa: E731
stat_shf = lambda ids: float(np.mean([f1_shifted[s] for s in ids]))     # noqa: E731

m1 = scene_bootstrap(scenes, stat_reg, seed=42)
m2 = scene_bootstrap(scenes, stat_shf, seed=43)
d = paired_scene_bootstrap(scenes, stat_reg, stat_shf, seed=42)

print(f"marginal, regular : [{m1.lo:+.4f}, {m1.hi:+.4f}]")
print(f"marginal, shifted : [{m2.lo:+.4f}, {m2.hi:+.4f}]   <- overlap: inconclusive?")
print(f"paired difference : [{d.lo:+.4f}, {d.hi:+.4f}]   excludes zero: "
      f"{d.lo > 0 or d.hi < 0}")

print("\nthe between-scene variance cancels in the paired difference and not in either")
print("marginal. eyeballing marginal overlap discards exactly the structure the")
print("benchmark paid to create. (and: 1,084 images here are 184 scenes -- resample")
print("scenes, never images.)")
