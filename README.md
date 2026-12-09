# Clinical AI Drift Monitor

**When a deployed medical imaging model quietly gets worse, which monitoring method notices first?**

A small, reproducible study with a live dashboard. It trains a chest X-ray
classifier, simulates realistic changes in the incoming data (new scanner,
contrast change, noise, different patient mix), and compares **label-free** and
**label-based** monitors on how fast they raise an alarm and how often they
raise false ones.

> **Live demo:** _link added after deployment to Hugging Face Spaces._

![Example run: true AUROC crashes at drift onset; a label-free monitor fires the
same day, the label-based monitor only a week later](results/timeline_example.png)

## Why this matters

AI models in radiology are increasingly deployed, but performance drops caused by
changes in scanners, acquisition protocols, or patient mix are often noticed late
— sometimes only after labels catch up weeks later. This project measures how
quickly different monitoring signals detect such drift, and which ones are fooled
by it.

## How to run it (3 commands)

```bash
make train          # train the classifier, pick the threshold, save reference stats
make experiments    # run the full drift experiment grid, write results/
make app            # launch the dashboard
```

(Run inside the `validation_project` conda environment; see **Setup** below.)

## Results

All numbers come from `results/` (grid of **6 scenarios × 3 severities × 2 onset
types × 20 seeds**, 60-day streams, ~200 images/day). The table below is the
high-severity, abrupt-onset slice; the full grid is in
[`results/summary.csv`](results/summary.csv).

**Detection delay (days from drift onset to first alarm):**

| Scenario | Fastest label-free monitor | Delay | `auroc` (label-based) | `sensitivity` (label-based) |
|---|---|---|---|---|
| contrast_shift | `ks_score` | 0 | 7.7 | 10.0 |
| noise | `mean_prob` | 0 | 6.6 | 11.3 |
| blur_resolution | `mean_prob` | 0 | 6.6 | 11.3 |
| compression | `mean_prob` | 0 | 7.4 | 11.2 |
| prevalence_shift | AUROC unaffected | — | — | — |

Calibration holds the **false-alarm rate at ~1 per 60 days** on no-drift runs
(measured 0.70–1.00 across monitors; see
[`results/false_alarms.csv`](results/false_alarms.csv)).

![Detection delay by monitor and scenario](results/delay_heatmap.png)

### Findings

- **Label-free score monitors catch image-quality drift almost immediately**
  (0-day delay for contrast, noise, blur, and compression), while label-based
  AUROC/sensitivity monitors lag **~7–11 days** — essentially the label-arrival
  delay. This is the headline: you do not have to wait for labels to see trouble.
- **Noise is the most damaging drift** (AUROC drops ~0.43 at high severity) and is
  caught instantly by every label-free monitor.
- **The input-intensity check is blind to blur and compression** (`intensity_shift`
  detects them only ~45–50% of the time, with 9–13 day delays): those transforms
  barely change mean pixel intensity, so a histogram check misses them.
- **Prevalence shift does not hurt AUROC** at all, yet 9/10 monitors still fire on
  it — only the label-based `auroc` monitor stays largely quiet (40% alarm rate),
  because AUROC is prevalence-invariant. A monitor that only tracks score/intensity
  distributions will therefore raise alarms on harmless case-mix changes.
- Across monitors, the simple **two-sample KS test of the score distribution** is
  the most consistent early detector that is also cheap and label-free.

## Limitations

- Drift is **simulated** via image transforms and sampling changes, not observed
  from real multi-site deployment.
- Small, single dataset (PneumoniaMNIST, 128×128); binary task only.
- "Performance dropped" is judged by AUROC; a monitor is credited with a true
  detection only when AUROC actually fell.

## Next steps

- Real multi-site data and richer modalities (e.g. prostate MRI).
- Reader studies; alignment with EU AI Act post-market monitoring requirements.
- Multi-label extension (ChestMNIST, 14 findings) and embedding-drift monitors
  (MMD) at scale.

## Setup

```bash
conda create -n validation_project python=3.12
conda activate validation_project
pip install -e ".[dev]"
```

All downloads (the MedMNIST dataset and pretrained weights) are stored inside the
project folder under `data/`.

## Data

[MedMNIST v2](https://medmnist.com/) — PneumoniaMNIST (binary: normal vs
pneumonia). Official train/val/test splits; the test split is used as the
deployment stream. Licence and citation:

> Jiancheng Yang, Rui Shi, Donglai Wei, et al. "MedMNIST v2 - A large-scale
> lightweight benchmark for 2D and 3D biomedical image classification."
> *Scientific Data*, 2023. Dataset released under CC BY 4.0.

## Reproducibility

Fixed seeds, one config file (`configs/default.yaml`), one command per step. The
clean-test baseline for the saved model is AUROC 0.985, sensitivity 0.992,
specificity 0.739 at a val-selected threshold (sensitivity ≥ 0.90).

## Repository layout

```
configs/default.yaml       # single source of truth
src/drift_monitor/
  data.py                  # loading, splits, daily stream sampling
  model.py                 # ResNet-18, training, threshold selection
  drift.py                 # scenario functions + severity/onset schedule
  monitors.py              # monitor statistics
  alarms.py                # CUSUM + calibration
  evaluate.py              # runs all experiments, writes results
app/streamlit_app.py       # dashboard
tests/                     # pytest
results/                   # precomputed runs (small files only)
```
