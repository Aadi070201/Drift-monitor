"""Streamlit dashboard for the clinical AI drift monitor.

Everything shown is precomputed: the app reads ``results/daily_stats.parquet``
and the calibrated CUSUM thresholds, and recomputes alarms on the fly (fast).
No model inference happens at runtime, so it stays instant on a free CPU host.
The test split is loaded only to render example before/after images.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from drift_monitor.alarms import CusumCalibration, cusum_alarms
from drift_monitor.data import Split, load_config, load_split
from drift_monitor.drift import apply_scenario, strength_schedule
from drift_monitor.monitors import LABEL_BASED, MONITOR_INFO

RESULTS = Path("results")

st.set_page_config(page_title="Clinical AI Drift Monitor", layout="wide")


@st.cache_data
def load_everything():
    cfg = load_config("configs/default.yaml")
    daily = pd.read_parquet(RESULTS / "daily_stats.parquet")
    summary = pd.read_csv(RESULTS / "summary.csv")
    far = pd.read_csv(RESULTS / "false_alarms.csv")
    cals = {m: CusumCalibration(**v)
            for m, v in json.loads((RESULTS / "calibration.json").read_text()).items()}
    return cfg, daily, summary, far, cals


@st.cache_resource
def load_test(_cfg):
    """Example images: prefer the small committed sample (instant on a cloud
    host); fall back to the full test split locally."""
    sample = RESULTS / "sample_images.npz"
    if sample.exists():
        npz = np.load(sample)
        return Split(images=npz["images"], labels=npz["labels"])
    return load_split(_cfg, "test")


def select_run(daily: pd.DataFrame, scenario: str, severity: str, onset: str, seed: int):
    """Daily rows for one configuration (``none`` ignores severity/onset)."""
    q = (daily.scenario == scenario) & (daily.seed == seed)
    if scenario != "none":
        q &= (daily.severity == severity) & (daily.onset == onset)
    return daily[q].sort_values("day")


def main() -> None:
    cfg, daily, summary, far, cals = load_everything()
    onset_day = cfg["stream"]["drift_start_day"]
    perf_metric = cfg["evaluate"]["perf_metric"]
    label_lag = cfg["monitors"]["label_delay_days"]

    st.title("Clinical AI Drift Monitor")
    st.caption("When a deployed chest X-ray model quietly gets worse, which "
               "monitoring method notices first?")

    # --- Sidebar controls ---
    sb = st.sidebar
    sb.header("Scenario")
    scenario = sb.selectbox("Drift scenario", cfg["experiment"]["scenarios"])
    severity = sb.selectbox("Severity", cfg["experiment"]["severities"], index=2)
    onset = sb.selectbox("Onset", cfg["experiment"]["onsets"])
    seed = sb.selectbox("Seed", sorted(daily.seed.unique()))
    monitors = sb.multiselect("Monitors to overlay", list(MONITOR_INFO),
                              default=["ks_score", "mean_prob", "auroc"])

    run = select_run(daily, scenario, severity, onset, seed)
    if run.empty:
        st.warning("No precomputed data for this selection.")
        return

    days = run.day.to_numpy()

    # --- Main timeline ---
    st.subheader("Deployment timeline")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(days, run[perf_metric], color="k", lw=2)
    a1.axvline(onset_day, ls="--", color="r", label="drift onset")
    a1.set_ylabel(f"true {perf_metric}")
    a1.legend(loc="lower left")
    a1.set_title(f"{scenario} | {severity} | {onset} | seed {seed}")

    for mon in monitors:
        cal = cals[mon]
        z = (run[mon].to_numpy() - cal.mu) / cal.sigma
        (line,) = a2.plot(days, z, label=mon)
        lag = label_lag if mon in LABEL_BASED else 0
        post = [a + lag for a in cusum_alarms(run[mon].to_numpy(), cal) if a + lag >= onset_day]
        if post:
            a2.axvline(post[0], ls=":", color=line.get_color())
    a2.axvline(onset_day, ls="--", color="r")
    a2.set_xlabel("day")
    a2.set_ylabel("standardized statistic")
    a2.legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Dotted vertical lines mark each monitor's first alarm after drift "
               "onset (label-based monitors include the label-arrival delay).")

    # --- Example images before vs after drift ---
    st.subheader("Example images: before vs after drift")
    if scenario == "prevalence_shift":
        st.info("Prevalence shift changes the patient mix, not the pixels. "
                "The sampled pneumonia share moves from "
                f"{run.iloc[0]['pos_rate']:.2f}-ish toward a different case mix; "
                "the images themselves are unchanged.")
    test = load_test(cfg)
    sched = strength_schedule(cfg, severity if scenario != "none" else "high",
                              onset if scenario != "none" else "abrupt")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(test.labels), size=4)
    before = test.images[idx]
    after = apply_scenario(before, scenario, float(sched[-1]), np.random.default_rng(seed))
    cols = st.columns(4)
    for c, b, a in zip(cols, before, after):
        c.image(np.concatenate([b, a], axis=1), caption="before | after",
                clamp=True, width="stretch")

    # --- Summary for this scenario ---
    st.subheader("Monitor comparison for this scenario")
    sub = summary[summary.scenario == scenario]
    if scenario != "none":
        sub = sub[(sub.severity == severity) & (sub.onset == onset)]
    st.dataframe(sub.drop(columns=["scenario"]).reset_index(drop=True),
                 width="stretch")

    # --- Tabs: full results + false alarms ---
    st.subheader("All results")
    t1, t2 = st.tabs(["Full detection table", "False-alarm rates"])
    t1.dataframe(summary, width="stretch")
    t2.dataframe(far, width="stretch")


if __name__ == "__main__":
    main()
