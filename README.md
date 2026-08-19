# The Decision Rule Is the Method — reproducibility package

Code, result artefacts and the evaluation toolkit accompanying the manuscript
*"The Decision Rule Is the Method: A Measurement Study of Anomaly-Score Thresholding
for Unsupervised Industrial Visual Inspection on MVTec AD 2"* (under review). Every
number and table in the paper derives from the
JSON artefacts shipped here; the scripts that produced them are included unchanged.

## Layout

```
src/          carriers: frozen DINOv2 patch memory bank (main), PaDiM / PatchCore
              (replication), EfficientAD-S (third carrier)
experiments/  run_shootout.py (the measurement pipeline) + the frozen pre-registration
              documents EXP-01/02/03 as written before the runs
scripts/      analysis: tables, figures, leaderboard audit, calibration, statistics
toolkit/      mvtecad2_decision_eval — runs the decision-layer protocol on any
              directory of score maps; ships its own tests and examples
results/      the JSON artefacts behind every reported number, including the dated
              leaderboard snapshot (results/leaderboard_snapshot_2026-07-25.json,
              733 entries, taken 2026-07-25)
paper/        empty output folders for regenerated tables and figures
```

## Tier A — regenerate every table and figure (CPU, minutes)

No datasets needed; everything derives from the shipped artefacts.

```
pip install numpy scipy matplotlib pillow
python scripts/make_tables.py     # -> paper/tables/*.tex
python scripts/make_figures.py    # -> paper/figures/*.pdf
```

The remaining analysis scripts (`scripts/*.py`) each rebuild one artefact from the
raw result JSONs; headers state their inputs and outputs.

## Tier B — full re-run (GPU, datasets)

The datasets are **not** redistributed here. Download MVTec AD 2 from MVTec and VisA
from its authors, then run `experiments/run_shootout.py` (configuration is embedded
in each results JSON; the pipeline reads it back rather than trusting defaults).
Deterministic seed 42 throughout. `pip install torch torchvision` in addition to the
Tier A requirements (DINOv2 weights arrive via `torch.hub`).

MVTec's official submission checker is **not** vendored (it is CC-BY-NC licensed);
download it from the MVTec AD 2 website if you need the leaderboard upload path.

## Toolkit

```
pip install -e toolkit
python -m pytest toolkit/tests
```

`toolkit/examples/` shows the three core measurements (always-reject reference line,
conditional coverage, paired scene-level bootstrap) on synthetic score maps.

## License

MIT (see `LICENSE`). The MVTec AD 2 and VisA datasets and the MVTec official checker
keep their own licenses and are obtained from their owners.
