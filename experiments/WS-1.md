# WS-1 — external-carrier replication, pre-registered

Frozen 2026-07-26, **before any of the 24 runs existed** (project ledger D-052, revised
the same day as D-053 after the criteria were tested against our own carrier first).
Reproduced here verbatim in substance so the criteria can be checked against the results
without access to the project's internal ledger.

## Design

Two carriers we did not build (PaDiM, PatchCore-WRN50) × three objects
(`vial`, `sheet_metal`, `wallplugs`) × four resolution levels × the four
decision-changing rules (B0, B1, B2, C2). B3 is a positive affine map that changes no
decision and is excluded. **24 runs.**

## Pass criteria, fixed in advance

**K4 — per-image affine correction is insufficient.**
Both per-image affine rules (B1, C2) must drift at least **2×** as much as quantile
mapping (B2), on **at least 2 of 3 objects**. The bar was set deliberately below the
≥5× our own carrier shows, to test direction rather than demand an identical effect
size. Our own carrier at the time: vial 2.88×, sheet_metal 6.15×, wallplugs 12.15×,
with B2 lowest-drift on all three.

**K3 — μ+3σ misses its nominal rate (primary gate, B0 only).**
In-band fraction ≤ **1/7** at q = 0.1 %, band [0.90, 1.10], on **≥2 of 3 objects**.
No "no rule attains it" claim is constructed for B1/B2/C2; instead the object-to-object
spread of the in-band fraction is reported (0.00–0.67 across the 28 object–rule pairs
on our own carrier).

**K2 — rule ordering reverses with resolution.**
The best rule must flip between the lowest and highest rung, on **≥2 of 3 objects**,
and the winner's margin over the runner-up must be at least **10 % of the largest
statistic at that end**; otherwise the object counts as *partial*, not *replicated*.
(Recorded at the time: our own L1 run carries three rules, not four — C2 did not exist
when it was made — so the WS-1 ladder and our published ladder are not directly
comparable at L1, and any cross-reference must say so.)

## Reporting rules, also fixed in advance

- Every criterion is reported **whatever it shows**; a failed replication is published
  as a failed replication.
- The anchor against the published EfficientAD baseline is **weak evidence only**
  (Spearman ≥ 0.60 at n = 8 is not significant, p ≈ 0.06–0.12); it may raise a flag,
  never support a claim. It covers all 8 objects, `can` included. If it fails, the
  paper says so in those words.
- `walnuts` B2 being worse than the baseline (0.5977 → 0.2486) must appear wherever B2
  is described as the most stable rule.

## Outcome

Reported in the manuscript (Section 3, external-carrier replication, and Section 4):
K4 replicated on both carriers, K3 refuted as written on both, K2 refuted on PaDiM and
partial on PatchCore. Artefacts: `results/ws1/` (24 run files) and
`results/ws1_verdicts.json`.
