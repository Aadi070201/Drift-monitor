"""Run the full experiment grid and write results.

For every (scenario, severity, onset, seed) it builds the 60-day stream, scores
each day, and records every monitor's daily statistic plus the true daily
performance. Monitors are then calibrated on the no-drift runs and scored on
detection delay, false-alarm rate, miss rate, and how much performance had
already dropped when the alarm fired.

Scenarios that do not alter pixels (``none``, ``prevalence_shift``) reuse scores
precomputed once over the whole test set; the pixel-altering scenarios run the
model per day, parallelized across processes.

    python -m drift_monitor.evaluate --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alarms import CusumCalibration, calibrate, cusum_alarms, false_alarms_per_60d
from .data import load_config, load_split, setup_paths
from .drift import iter_stream
from .model import load_model, predict
from .monitors import LABEL_BASED, MONITOR_INFO, compute_day_monitors, prepare_reference

CACHED_SCENARIOS = {"none", "prevalence_shift"}  # pixels unchanged -> reuse scores

# Worker-process globals (populated by _worker_init under spawn).
_G: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Grid execution
# --------------------------------------------------------------------------- #
def build_tasks(cfg: dict[str, Any]) -> list[tuple[str, str, str, int]]:
    """(scenario, severity, onset, seed) tasks. ``none`` ignores severity/onset,
    so it runs once per seed."""
    seeds = cfg["experiment"]["seeds"]
    tasks: list[tuple[str, str, str, int]] = [("none", "high", "abrupt", s) for s in seeds]
    for scenario in cfg["experiment"]["scenarios"]:
        if scenario == "none":
            continue
        for severity in cfg["experiment"]["severities"]:
            for onset in cfg["experiment"]["onsets"]:
                tasks += [(scenario, severity, onset, s) for s in seeds]
    return tasks


def _worker_init(config_path: str, n_threads: int) -> None:
    import torch

    torch.set_num_threads(n_threads)
    cfg = load_config(config_path)
    model, threshold, reference = load_model(cfg)
    test = load_split(cfg, "test")
    clean_probs, clean_embs = predict(model, test.images)
    _G.update(cfg=cfg, model=model, threshold=threshold,
              reference=prepare_reference(reference), test=test,
              clean_probs=clean_probs, clean_embs=clean_embs)


def _process_task(task: tuple[str, str, str, int]) -> list[dict[str, Any]]:
    scenario, severity, onset, seed = task
    cfg, model, test, ref = _G["cfg"], _G["model"], _G["test"], _G["reference"]
    threshold = _G["threshold"]
    rows: list[dict[str, Any]] = []
    for day in iter_stream(test, cfg, scenario, severity, onset, seed):
        if scenario in CACHED_SCENARIOS:
            probs = _G["clean_probs"][day.sampled]
            embs = _G["clean_embs"][day.sampled]
        else:
            probs, embs = predict(model, day.images)
        stats = compute_day_monitors(probs, embs, day.images, day.labels, ref, threshold)
        rows.append({"scenario": scenario, "severity": severity, "onset": onset,
                     "seed": seed, "day": day.index, "strength": day.strength, **stats})
    return rows


def run_grid(cfg: dict[str, Any], config_path: str, limit_seeds: int | None = None) -> pd.DataFrame:
    tasks = build_tasks(cfg)
    if limit_seeds is not None:
        tasks = [t for t in tasks if t[3] < limit_seeds]
    n_jobs = cfg["evaluate"]["n_jobs"]
    threads = max(1, 16 // n_jobs)
    print(f"running {len(tasks)} runs across {n_jobs} workers ({threads} threads each)...")

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=n_jobs, initializer=_worker_init, initargs=(config_path, threads)
    ) as ex:
        for i, run_rows in enumerate(ex.map(_process_task, tasks), 1):
            rows.extend(run_rows)
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} runs done")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Calibration + detection metrics
# --------------------------------------------------------------------------- #
def calibrate_monitors(daily: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, CusumCalibration]:
    """Calibrate every monitor's CUSUM on the no-drift runs."""
    n_days = cfg["stream"]["n_days"]
    none = daily[daily.scenario == "none"]
    cals: dict[str, CusumCalibration] = {}
    for monitor in MONITOR_INFO:
        mat = (none.pivot(index="seed", columns="day", values=monitor)
               .sort_index(axis=1).to_numpy())
        cals[monitor] = calibrate(mat, k=cfg["alarms"]["cusum_k"],
                                  target_per_60d=cfg["alarms"]["target_false_alarms_per_60d"],
                                  n_days=n_days)
    return cals


def _detection_record(
    series: np.ndarray, perf: np.ndarray, monitor: str,
    cal: CusumCalibration, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Detection outcome for one monitor on one drift run."""
    onset = cfg["stream"]["drift_start_day"]
    n_days = cfg["stream"]["n_days"]
    delay_lag = cfg["monitors"]["label_delay_days"] if monitor in LABEL_BASED else 0
    base_days = cfg["evaluate"]["baseline_days"]
    tail_days = cfg["evaluate"]["tail_days"]

    baseline = np.nanmean(perf[:base_days])
    tail = np.nanmean(perf[-tail_days:])
    dropped = (baseline - tail) > cfg["evaluate"]["perf_drop_threshold"]

    alarms = [a + delay_lag for a in cusum_alarms(series, cal)]
    post = [a for a in alarms if a >= onset and a < n_days]
    pre = [a for a in alarms if a < onset]
    det_day = post[0] if post else None

    perf_at_alarm = perf[min(det_day, n_days - 1)] if det_day is not None else np.nan
    return {
        "dropped": bool(dropped),
        "detected": det_day is not None,
        "delay": (det_day - onset) if det_day is not None else np.nan,
        "pre_onset_alarms": len(pre),
        "perf_drop_at_alarm": (baseline - perf_at_alarm) if det_day is not None else np.nan,
    }


def evaluate_detection(
    daily: pd.DataFrame, cals: dict[str, CusumCalibration], cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per scenario/severity/onset/monitor, false-alarm per monitor)."""
    perf_metric = cfg["evaluate"]["perf_metric"]

    # False alarms per monitor from the no-drift runs.
    n_days = cfg["stream"]["n_days"]
    none = daily[daily.scenario == "none"]
    far_rows = []
    for monitor, cal in cals.items():
        mat = none.pivot(index="seed", columns="day", values=monitor).sort_index(axis=1).to_numpy()
        far_rows.append({"monitor": monitor,
                         "false_alarms_per_60d": round(false_alarms_per_60d(mat, cal, n_days), 3),
                         "cusum_h": round(cal.h, 2)})
    far = pd.DataFrame(far_rows)

    # Detection metrics on the drifting runs.
    drift = daily[daily.scenario != "none"]
    records = []
    for (scenario, severity, onset, seed), g in drift.groupby(
        ["scenario", "severity", "onset", "seed"], sort=False
    ):
        g = g.sort_values("day")
        perf = g[perf_metric].to_numpy()
        for monitor, cal in cals.items():
            rec = _detection_record(g[monitor].to_numpy(), perf, monitor, cal, cfg)
            rec.update(scenario=scenario, severity=severity, onset=onset,
                       seed=seed, monitor=monitor)
            records.append(rec)
    runs = pd.DataFrame(records)

    def _agg(g: pd.DataFrame) -> pd.Series:
        dropped = g[g.dropped]
        det = dropped[dropped.detected]
        alarmed = g[g.detected]
        nd = len(dropped)
        return pd.Series({
            "n_runs": len(g),
            "n_dropped": nd,
            # Alarm behaviour over all runs (captures drift even when AUROC is
            # unaffected, e.g. prevalence shift).
            "alarm_rate": round(g.detected.mean(), 3),
            "mean_alarm_delay": round(alarmed.delay.mean(), 2) if len(alarmed) else np.nan,
            # Detection conditioned on performance actually dropping.
            "detection_rate": round(len(det) / nd, 3) if nd else np.nan,
            "mean_delay_days": round(det.delay.mean(), 2) if len(det) else np.nan,
            "miss_rate": round(1 - len(det) / nd, 3) if nd else np.nan,
            "mean_perf_drop_at_alarm": round(det.perf_drop_at_alarm.mean(), 4)
            if len(det) else np.nan,
        })

    summary = (runs.groupby(["scenario", "severity", "onset", "monitor"], sort=False)
               .apply(_agg, include_groups=False).reset_index())
    return summary, far


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def _markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def make_plots(
    daily: pd.DataFrame, summary: pd.DataFrame, far: pd.DataFrame,
    cals: dict[str, CusumCalibration], results_dir: Path, cfg: dict[str, Any]
) -> None:
    """Three key plots: a delay heatmap, false-alarm bars, and one timeline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monitors = list(MONITOR_INFO)
    onset = cfg["stream"]["drift_start_day"]

    # 1) Detection-delay heatmap (high severity, abrupt), scenario x monitor.
    focus = summary[(summary.severity == "high") & (summary.onset == "abrupt")]
    scenarios = [s for s in cfg["experiment"]["scenarios"] if s != "none"]
    grid = (focus.pivot(index="scenario", columns="monitor", values="mean_delay_days")
            .reindex(index=scenarios, columns=monitors))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(grid.to_numpy(dtype=float), aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(monitors)), monitors, rotation=45, ha="right")
    ax.set_yticks(range(len(scenarios)), scenarios)
    for i in range(len(scenarios)):
        for j in range(len(monitors)):
            v = grid.to_numpy(dtype=float)[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, ax=ax, label="mean detection delay (days)")
    ax.set_title("Detection delay by monitor and scenario (high severity, abrupt)")
    fig.tight_layout()
    fig.savefig(results_dir / "delay_heatmap.png", dpi=110)
    plt.close(fig)

    # 2) False-alarm rate per monitor on no-drift runs.
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(far.monitor, far.false_alarms_per_60d, color="#c0504d")
    ax.axhline(cfg["alarms"]["target_false_alarms_per_60d"], ls="--", color="k", label="target")
    ax.set_ylabel("false alarms / 60 days")
    ax.set_title("False-alarm rate on no-drift runs")
    ax.set_xticks(range(len(far.monitor)), far.monitor, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "false_alarms.png", dpi=110)
    plt.close(fig)

    # 3) Example timeline: a high-severity abrupt noise run.
    ex = daily[(daily.scenario == "noise") & (daily.severity == "high")
               & (daily.onset == "abrupt")]
    if not ex.empty:
        ex = ex[ex.seed == ex.seed.min()].sort_values("day")
        days = ex.day.to_numpy()
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        a1.plot(days, ex[cfg["evaluate"]["perf_metric"]], color="k")
        a1.axvline(onset, ls="--", color="r", label="drift onset")
        a1.set_ylabel(f"true {cfg['evaluate']['perf_metric']}")
        a1.legend()
        a1.set_title("Example run: noise, high severity, abrupt onset")
        for mon, col in [("ks_score", "#1f77b4"), ("auroc", "#ff7f0e")]:
            cal = cals[mon]
            z = (ex[mon].to_numpy() - cal.mu) / cal.sigma
            a2.plot(days, z, label=mon, color=col)
            alarms = cusum_alarms(ex[mon].to_numpy(), cal)
            lag = cfg["monitors"]["label_delay_days"] if mon in LABEL_BASED else 0
            post = [a + lag for a in alarms if a + lag >= onset]
            if post:
                a2.axvline(post[0], ls=":", color=col)
        a2.axvline(onset, ls="--", color="r")
        a2.set_xlabel("day")
        a2.set_ylabel("standardized statistic")
        a2.legend()
        fig.tight_layout()
        fig.savefig(results_dir / "timeline_example.png", dpi=110)
        plt.close(fig)


def write_outputs(
    daily: pd.DataFrame, summary: pd.DataFrame, far: pd.DataFrame,
    cals: dict[str, CusumCalibration], results_dir: Path, cfg: dict[str, Any]
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(results_dir / "daily_stats.parquet", index=False)
    summary.to_csv(results_dir / "summary.csv", index=False)
    far.to_csv(results_dir / "false_alarms.csv", index=False)
    (results_dir / "calibration.json").write_text(json.dumps(
        {m: vars(c) for m, c in cals.items()}, indent=2))

    findings = make_findings(summary, far, cfg)
    (results_dir / "findings.md").write_text(findings)

    # A focused results table: high severity, abrupt onset.
    focus = summary[(summary.severity == "high") & (summary.onset == "abrupt")]
    md = ["# Results (high severity, abrupt onset)\n",
          _markdown_table(focus[["scenario", "monitor", "detection_rate",
                                  "mean_delay_days", "miss_rate", "mean_perf_drop_at_alarm"]]),
          "\n\n# False alarms on no-drift runs (per monitor)\n",
          _markdown_table(far), "\n\n", findings]
    (results_dir / "summary.md").write_text("\n".join(md))
    make_plots(daily, summary, far, cals, results_dir, cfg)
    print(f"wrote results to {results_dir}/")


def make_findings(summary: pd.DataFrame, far: pd.DataFrame, cfg: dict[str, Any]) -> str:
    """Plain-language findings derived entirely from the numbers above."""
    lines = ["## Findings\n"]
    focus = summary[(summary.severity == "high") & (summary.onset == "abrupt")]
    order = {m: i for i, m in enumerate(MONITOR_INFO)}  # stable, simplest-first tiebreak

    for scenario in cfg["experiment"]["scenarios"]:
        if scenario == "none":
            continue
        sub = focus[focus.scenario == scenario].copy()

        # Scenarios that actually degrade performance: report the fastest monitor
        # (ties broken toward the simplest label-free monitor), plus the label lag.
        dropped = sub[sub.detection_rate.notna() & (sub.detection_rate > 0)].copy()
        if not dropped.empty:
            dropped["_o"] = dropped.monitor.map(order)
            dropped = dropped.sort_values(["mean_delay_days", "_o"])
            best = dropped.iloc[0]
            lab = dropped[dropped.monitor == "auroc"]
            lab_delay = f"{lab.iloc[0].mean_delay_days:g}" if not lab.empty else "n/a"
            lines.append(
                f"- **{scenario}**: AUROC dropped; `{best.monitor}` caught it in "
                f"{best.mean_delay_days:g} day(s), while the label-based AUROC monitor "
                f"took {lab_delay} days.")
            continue

        # Scenarios that do not degrade AUROC (e.g. prevalence shift): most
        # distribution monitors still fire; report the least sensitive one.
        n_flag = int((sub.alarm_rate >= 0.5).sum())
        least = sub.sort_values("alarm_rate").iloc[0]
        lines.append(
            f"- **{scenario}**: AUROC did not drop, yet {n_flag}/{len(sub)} monitors still "
            f"flagged the shift; least sensitive was `{least.monitor}` "
            f"(alarm rate {least.alarm_rate:g}).")

    noisiest = far.sort_values("false_alarms_per_60d", ascending=False).iloc[0]
    lines.append(f"- Most false-alarm-prone monitor on no-drift runs: "
                 f"`{noisiest.monitor}` ({noisiest.false_alarms_per_60d:g}/60 days).")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the experiment grid and write results.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--limit-seeds", type=int, default=None,
                    help="use only seeds < N (for a fast smoke run)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = setup_paths(cfg)
    daily = run_grid(cfg, args.config, limit_seeds=args.limit_seeds)
    cals = calibrate_monitors(daily, cfg)
    summary, far = evaluate_detection(daily, cals, cfg)
    write_outputs(daily, summary, far, cals, paths["results_dir"], cfg)
    export_sample_images(cfg, paths["results_dir"])


def export_sample_images(cfg: dict[str, Any], results_dir: Path, n: int = 400) -> None:
    """Save a small test-image sample so the deployed app can show example
    images without downloading the full dataset."""
    test = load_split(cfg, "test")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(test.labels), size=min(n, len(test.labels)), replace=False)
    np.savez_compressed(results_dir / "sample_images.npz",
                        images=test.images[idx], labels=test.labels[idx])


if __name__ == "__main__":
    main()
