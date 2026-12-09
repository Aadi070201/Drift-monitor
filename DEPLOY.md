# Deploying the dashboard to Hugging Face Spaces

The app is fully precomputed: it reads `results/` and runs **no model inference at
runtime**, so it stays instant on a free CPU Space.

## What the Space needs (and what it doesn't)

Required in the repo pushed to the Space:

- `streamlit_app.py` (root entrypoint) and `app/streamlit_app.py`
- `src/drift_monitor/` and `pyproject.toml` (installed as a package)
- `configs/default.yaml`
- `requirements.txt`
- `results/daily_stats.parquet`, `results/calibration.json`,
  `results/summary.csv`, `results/false_alarms.csv`, and
  `results/sample_images.npz` (example images; avoids a large dataset download)

**Not needed at runtime:** the trained `models/` checkpoint or the full MedMNIST
dataset — the app never loads the model and uses the committed image sample.

## Steps

1. Create a new **Space** on Hugging Face with **SDK = Streamlit**.
2. Push this repository to the Space's git remote (the entrypoint
   `streamlit_app.py` is auto-detected; no extra config needed).
3. On a Linux CPU host, install the CPU build of torch by making the first line of
   `requirements.txt` resolvable with the CPU index. If the default install pulls a
   GPU build, add this to the Space settings or a `packages`/pip config:

   ```
   --extra-index-url https://download.pytorch.org/whl/cpu
   ```

4. Once it builds, copy the Space URL into the **Live demo** link at the top of
   `README.md`.

## Optional: a GIF at the top of the README

Record a short screen capture of the dashboard (changing scenario/severity and
watching the alarm markers move), save it as `docs/demo.gif`, and replace the
static `results/timeline_example.png` hero image in `README.md` with it.
