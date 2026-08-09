"""mvtecad2-decision-eval: the decision layer of MVTec AD 2, measured honestly.

Evaluation code behind "The Decision Rule Is the Method" -- both SegF1 conventions,
AucPro cross-validated against MVTec's reference, image-level ClassF1 with its confusion
counts, the always-reject reference line, conditional coverage, and the scene-paired
bootstrap. See README.md for the three worked examples and the reporting checklist.
"""
from .metrics import (
    CONVENTIONS,
    always_reject_f1,
    auc_pro,
    class_f1,
    class_f1_counts,
    conditional_coverage,
    expected_calibration_error,
    mu_plus_k_sigma,
    paired_scene_bootstrap,
    scene_bootstrap,
    seg_f1,
    seg_f1_all,
)

__version__ = "0.1.1"
__all__ = [
    "CONVENTIONS", "always_reject_f1", "auc_pro", "class_f1", "class_f1_counts",
    "conditional_coverage", "expected_calibration_error", "mu_plus_k_sigma",
    "paired_scene_bootstrap", "scene_bootstrap", "seg_f1", "seg_f1_all",
]
