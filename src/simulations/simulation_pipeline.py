import seaborn as sns

import matplotlib as mpl

import importlib

import matplotlib.pyplot as plt
import numpy as np
from filelock import FileLock

from matplotlib import ticker
from matplotlib.container import BarContainer
from scipy.stats import t
import warnings

"""High‑level orchestration utilities for the simulation → KPI/graph pipeline.

Refactored for clarity, cross‑platform paths, and a friendlier CLI.
"""

from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time


# Project‑internal imports — adjust to your package structure
from src.analysis.graph_generator import GraphGenerator
from src.analysis.key_performance_indicators import KPICalculator
from src.simulations.simulation_runner import SimulationRunner

from pathlib import Path
import pandas as pd
from fastparquet import write as pq_write
import logging

log = logging.getLogger(__name__)

AGG_KPI_FILE = Path("data/results/kpi_master.parquet")


def mean_and_ci(samples, alpha: float = 0.05):
    """
    Return (mean, half-width) of a two-sided (1-alpha) confidence interval.
    Uses Student-t (exact for any n if samples ~ N).
    """
    samples = np.asarray(samples, dtype=float)
    samples = samples[~np.isnan(samples)]
    n = len(samples)
    if n == 0:
        return np.nan, np.nan
    m = samples.mean()
    sem = samples.std(ddof=1) / np.sqrt(n)
    h = t.ppf(1 - alpha / 2, n - 1) * sem
    return m, h


def safe_mean(x):
    """Mean of list or scalar passthrough (for scatter/box convenience)."""
    if isinstance(x, (list, tuple, np.ndarray)):
        x = np.asarray(x, dtype=float)
        return np.nanmean(x) if x.size else np.nan
    return x

def _get_progress(iterable, total, disable: bool):
    """
    Wrap *iterable* in a tqdm progress-bar if tqdm is available,
    otherwise provide a minimal hand-rolled wrapper that still
    prints ETA every ~5 s.
    """
    if disable:
        yield from iterable
        return

    tqdm_mod = importlib.util.find_spec("tqdm")
    if tqdm_mod is not None:
        from tqdm import tqdm  # type: ignore
        yield from tqdm(iterable, total=total, unit="parquet", ncols=80)
        return

    # ───── fallback: simple “percentage | ETA” logger ───────────
    start = time.perf_counter()
    last_report = start

    for idx, item in enumerate(iterable, 1):
        now = time.perf_counter()
        if now - last_report > 5 or idx == total:
            elapsed = now - start
            per_item = elapsed / idx
            eta = per_item * (total - idx)
            log.info("… %d/%d (%.1f %%)   ETA %.0fs", idx, total, idx / total * 100, eta)
            last_report = now
        yield item


# ─── NEW: one‑stop entry point ─────────────────────────────────────────
def generate_graphs_from_parquet(cwd: str | Path,
                                 parquet_path: str | Path = r"data\results\kpi_master.parquet",
                                 out_base: str | Path = r"data\results\summarized_data"
                                 ) -> None:
    """
    Re‑build bar‑, scatter‑ and box‑plots directly from kpi_master.parquet.

    Parameters
    ----------
    parquet_path : str | Path
        Location of the aggregated KPI parquet (built by `_flush_buffer()`).
    out_base : str | Path
        Directory root where plots are written (mirrors original layout).
    """

    parquet_path = cwd / parquet_path
    out_base = cwd / out_base

    if _warn_missing(parquet_path, "KPI master parquet"):
        return

    df_all = pd.read_parquet(parquet_path)

    # ────────────────────────────────────────────────────────────────────
    # fixed metadata copied 1‑to‑1 from generate_data_and_graphs_all
    # ────────────────────────────────────────────────────────────────────
    kpis = [
        "D_max", "E_dev", "E_dev_elia", "D_95", "P_activated",
        "mean_abs_deviation", "IAE", "ACC", "E_loss"
    ]
    kpi_labels = {
        "D_max": {"label": "Maximum Deviation", "unit": "[MW]", "scale_fac": 1, "y_max": 8, "scale": "linear"},
        "E_dev": {"label": "Transient Energy Deviation", "unit": "[kWh]", "scale_fac": 1e3, "y_max": 1.5,
                  "scale": "linear"},
        "E_dev_elia": {"label": "Energy Deviation", "unit": "[kWh]", "scale_fac": 1e3, "y_max": 30, "scale": "linear"},
        "D_95": {"label": "95th Percentile Relative Deviation", "unit": "[%]", "scale_fac": 100, "y_max": 300,
                 "scale": "symlog",
                 "linthresh": 3, "ticks_over": 50, "ticks_under": 1, "start": 50, "end": 250},
        "P_activated": {"label": "Activated Power", "unit": "[kWh]", "scale_fac": 0.1 / 3.6, "y_max": 2.5, "scale": "linear"},
        "mean_abs_deviation": {"label": "Mean Absolute Deviation", "unit": "[MW]", "scale_fac": 1, "y_max": 1,
                               "scale": "linear"},
        "IAE": {"label": "Integral Absolute Error", "unit": "[kWh]", "scale_fac": 0.1 / 3.6, "y_max": 35,
                "scale": "symlog",
                "linthresh": 70, "ticks_over": 100, "ticks_under": 10, "start": 100, "end": 700},
        "ACC": {"label": "Accuracy", "unit": "[%]", "scale_fac": 100, "y_max": 100, "scale": "linear"},
        "E_loss": {"label": "Energy Losses", "unit": "[kWh]", "scale_fac": 1e3, "y_max": 8, "scale": "linear"}
    }
    bar_colors = ["#E69F00", "#56B4E9", "#009E73", "#F0E442"]
    cat_order_map = {"CIGRE": 0, "SB Spring": 4, "SB Summer": 8, "SB Fall": 12, "SB Winter": 16}
    scenario_order_map = {"Comm": 0, "Mixed": 1, "Device": 2}
    sort_key = lambda idx: idx.map({
        f"{sc} - {cat}": cat_order_map[cat] + scenario_order_map[sc]
        for cat in cat_order_map for sc in scenario_order_map
    })

    base_comm_decent = (
        df_all[
            (df_all["failure_percent"] == 0)
            & (df_all["strategy"] == "decentralized")
            ]
        .copy()
        .reset_index(drop=True)
    )

    base_0 = (df_all[(df_all["failure_percent"] == 0)].copy().reset_index(drop=True))

    # style
    plt.style.use('seaborn-v0_8-whitegrid')
    mpl.rcParams.update({
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 100
    })
    # sns.set_context("talk", font_scale=1.0)

    # ────────────────────────────────────────────────────────────────────
    # 1) BAR CHARTS ± 95% CI
    # ────────────────────────────────────────────────────────────────────
    for failure_percent, df_fp in df_all.groupby("failure_percent"):

        if failure_percent != 0:
            filler_parts = []
            for timing in ("not_distributed", "distributed"):
                part = base_comm_decent.copy()
                part["failure_percent"] = failure_percent
                part["failure_timing"] = timing
                part["failure_type"] = "comm"

                # drop CIGRE rows for the distributed half
                if timing == "distributed":
                    part = part[part["benchmark"] != "cigre"]

                filler_parts.append(part)

            # concatenate the selected fragments (some may be empty)
            filler = pd.concat(filler_parts, ignore_index=True)

            # append and de-duplicate just in case
            df_fp = (
                pd.concat([df_fp, filler], ignore_index=True)
                .drop_duplicates(
                    subset=[
                        "benchmark",
                        "season",
                        "failure_type",
                        "strategy",
                        "failure_timing",
                        "failure_percent",
                        "seed"
                    ],
                    keep="first",
                )
            )
        else:
            filler_parts = []
            for timing in ("not_distributed", "distributed"):
                for failure_type in ("comm", "mixed", "device"):
                    part = base_0.copy()
                    part["failure_timing"] = timing
                    part["failure_type"] = failure_type
                    if timing == "distributed":
                        part = part[part["benchmark"] != "cigre"]

                    filler_parts.append(part)
            filler = pd.concat(filler_parts, ignore_index=True)
            df_fp = (
                pd.concat([df_fp, filler], ignore_index=True)
                .drop_duplicates(
                    subset=[
                        "benchmark",
                        "season",
                        "failure_type",
                        "strategy",
                        "failure_timing",
                        "failure_percent",
                        "seed"
                    ],
                    keep="first",
                )
            )
        # build a mask for the rows you DON’T want
        mask = (df_fp['failure_percent'] == 0) & (df_fp['failure_type'].isna())  # or .isnull()

        # keep everything else
        df_fp = df_fp.loc[~mask].copy()  # copy() is optional but avoids a SettingWithCopyWarning

        # pre‑compute labels that the original function expects
        df_fp = df_fp[df_fp["scenario_choser"] == "normal"].copy()
        df_fp["ScenarioLabel"] = (
                df_fp["failure_type"].str.capitalize() + " - " +
                df_fp.apply(
                    lambda r: ("CIGRE" if r["benchmark"] == "cigre"
                               else f"SB {r['season'].capitalize()}"), axis=1
                )
        )
        df_fp["StratLabel"] = df_fp.apply(
            lambda r: f"{r['strategy'].capitalize()} - "
                      f"{'Sequential' if r['failure_timing'] == 'distributed' else 'Simultaneous'}",
            axis=1
        )

        all_scenario_labels = [
            f"{ft.capitalize()} - {bench}"
            for ft, bench in product(
                ["comm", "mixed", "device"],
                ["CIGRE", "SB Spring", "SB Summer", "SB Fall", "SB Winter"],
            )
        ]
        all_strat_labels = [
            f"{st.capitalize()} - {'Sequential' if timing == 'distributed' else 'Simultaneous'}"
            for st, timing in product(["centralized", "decentralized"], ["not_distributed", "distributed"])
        ]

        for kpi in kpis:
            if kpi == "ACC":
                # keep ACC too – we still want its bar plot
                pass

            scale = kpi_labels[kpi]["scale_fac"]

            # group to lists
            grouped = (
                df_fp.groupby(["ScenarioLabel", "StratLabel"], sort=False)[kpi]  # we still need lists per KPI
                .apply(list)
                .unstack(fill_value=[])
            )

            grouped = (
                grouped.reindex(index=all_scenario_labels, level=0, fill_value=[])
                .reindex(columns=all_strat_labels, level=1, fill_value=[])
                .sort_index(axis=0, key=sort_key)  # keep your custom order
            )

            """
            # group into a table of lists: rows = ScenarioLabel, cols = StratLabel
            grouped = (
                df_fp.groupby(["ScenarioLabel", "StratLabel"])[kpi]
                .apply(list)
                .unstack(fill_value=[])
                .sort_index(key=sort_key)  # keep original ordering
            )
            """

            # compute mean and half‑width of CI
            mean_df = grouped.map(lambda lst: mean_and_ci(lst)[0]) * scale
            ci_df = grouped.map(lambda lst: mean_and_ci(lst)[1]) * scale

            # ─── plot ───────────────────────────────────────────────────
            n_groups = len(mean_df)
            fig, ax = plt.subplots(figsize=(max(min(n_groups * 0.5, 18), 8), 6))

            mean_df.plot.bar(
                yerr=ci_df,
                color=bar_colors,
                edgecolor="black",
                capsize=3,
                width=0.8,
                rot=90,
                error_kw=dict(elinewidth=1, capsize=3),
                ax=ax
            )

            # annotate NaN / zero
            bar_containers = [c for c in ax.containers if isinstance(c, BarContainer)]

            for col_name, container in zip(mean_df.columns, bar_containers):
                orig_vals = mean_df[col_name].values  # ← always in-bounds now

                for bar_idx, rect in enumerate(container):
                    v = orig_vals[bar_idx]
                    if pd.isna(v) or abs(v) < 1e-12:
                        label = "/" if pd.isna(v) else "0"
                        ax.text(rect.get_x() + rect.get_width() / 2,
                                0.01, label,
                                ha="center", va="bottom", fontsize=11)

            if kpi_labels[kpi]["scale"] == "symlog":
                p = kpi_labels[kpi]
                ax.set_yscale("symlog", linthresh=p["linthresh"])
                ax.yaxis.set_major_locator(
                    ticker.FixedLocator(
                        custom_symlog_locator(
                            p["linthresh"], p["ticks_under"], p["ticks_over"],
                            p["start"], p["end"]
                        )
                    )
                )
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(symlog_format))

            ax.set_ylim(0, kpi_labels[kpi]["y_max"])
            ax.set_ylabel(f"{kpi_labels[kpi]['label']} {kpi_labels[kpi]['unit']}")
            ax.set_xlabel("Failure Scenario (Failure Type + Benchmark/Season)")
            ax.set_title(f"{kpi_labels[kpi]['label']} – Failure Level: {failure_percent}%", pad=40)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)

            fig.tight_layout()
            out_dir = Path(out_base, kpi)
            out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_dir / f"{failure_percent}_percent.svg")
            plt.close(fig)

    scenario_label_map = {
        "normal": "Our Strategy",
        "device": "Device-only",
        "response": "Response-only",
        "request": "Request-only",
        "random": "Random mix",
        "WLS": "WLS State Estimation"
    }

    # ────────────────────────────────────────────────────────────────────
    # 2) ACC‑vs‑X SCATTER
    # ────────────────────────────────────────────────────────────────────
    scatter_palette = {
        "normal": ("#ff00ff", "D", 80, 1),
        "device": ("#ff6b00", "o", 60, 0.7),
        "request": ("#2f9e44", "o", 60, 0.7),
        "response": ("#003f5c", "o", 60, 0.7),
        "random": ("#9d4edd", "o", 60, 0.7),
        "WLS": ("#00d0ff", "X", 80, 1),
    }
    # 1) filter once, copy to avoid the SettingWithCopyWarning
    centralized_df = (
        df_all[(df_all["strategy"] == "centralized") & (df_all["failure_percent"] != 0)]
        .copy()
    )

    # 2) one tidy 'scenario' column (string-join is faster than repeated '+')
    centralized_df["scenario"] = (
        centralized_df[["benchmark",
                        "failure_percent",
                        "failure_type",
                        "failure_timing",
                        "scenario_choser",
                        "season"]]
        .astype(str)  # be sure everything is str first
        .agg("_".join, axis=1)  # join with a delimiter so it’s unambiguous
    )
    for kpi in kpis:
        if kpi == "ACC":
            continue
        plt.figure(figsize=(8, 6))
        for sc, (color, marker, size, alpha) in scatter_palette.items():
            sc_df = centralized_df[centralized_df["scenario_choser"] == sc].copy()
            if sc_df.empty:
                continue  # nothing to plot for this group

            idx = sc_df.groupby("scenario")[kpi].idxmax()
            idx = idx.dropna()  # remove NaNs
            if idx.empty:  # nothing to plot for this scenario-chooser
                continue
            idx = idx.astype(int)  # make sure dtype matches the DataFrame index

            plot_df = sc_df.loc[idx]

            plt.scatter(plot_df["ACC"] * 100,  # x-values
                        plot_df[kpi] * kpi_labels[kpi]["scale_fac"],  # y-values
                        color=color,
                        marker=marker,
                        s=size,
                        edgecolors="k",
                        alpha=alpha,
                        label=scenario_label_map[sc],
                        zorder=3 if sc == "normal" else 2)
        plt.xlabel("Accuracy of State Prediction [%]")
        plt.ylabel(f"{kpi_labels[kpi]['label']} {kpi_labels[kpi]['unit']}")
        plt.title(f"ACC vs. {kpi}", pad=35)
        plt.legend(bbox_to_anchor=(0.5, 1.125), loc="upper center", ncol=3)
        plt.tight_layout()
        out_dir = Path(out_base, kpi)
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_dir / f"ACC_vs_{kpi}.svg")
        plt.close()

    # ────────────────────────────────────────────────────────────────────
    # 3) GROUPED BOXPLOTS
    # ────────────────────────────────────────────────────────────────────
    # master list for the x‑axis
    df_all = (
        df_all[(df_all["strategy"] == "centralized") & (df_all["failure_percent"] != 0)]
        .copy()
    )

    failure_order_master = [
        "Comm - Simultaneous", "Comm - Sequential",
        "Device - Simultaneous", "Device - Sequential",
        "Mixed - Simultaneous", "Mixed - Sequential",
    ]
    scenario_label_map = {
        "normal": "Our Strategy",
        "device": "Device-only",
        "response": "Response-only",
        "request": "Request-only",
        "random": "Random mix",
        "WLS": "WLS State estimation"
    }

    scenario_order = [scenario_label_map[k]  # <- human-readable order
                      for k in ["normal", "WLS", "device", "response", "request", "random"]]
    # ------------------------------------------------------------------
    for season in ["spring", "summer", "fall", "cigre"]:
        if season == "cigre":
            df_box = (
                df_all[(df_all["benchmark"] == "cigre")]
                .copy()
            )
        else:
            df_box = (
                df_all[(df_all["benchmark"] == "simbench") & (df_all["season"] == season)]
                .copy()
            )
        if df_box.empty:
            continue
        # build columns once – no Python loop over rows
        ft_base = df_box["failure_type"].str.capitalize()
        ft_label = np.where(
            df_box["failure_timing"].str.lower() == "distributed",
            ft_base + " - Sequential",
            ft_base + " - Simultaneous",
        )

        df_box["scenario_choser"] = df_box["scenario_choser"].map(lambda sc: scenario_label_map[sc])

        df_box = df_box.assign(FailureType=ft_label)

        for kpi in kpis:
            df_long = (
                df_box[["FailureType", "scenario_choser", kpi]]
                .rename(columns={kpi: "Value", "scenario_choser": "ScenarioChoser"})
                .assign(Value=lambda d: d["Value"] * kpi_labels[kpi]["scale_fac"])
            )

            # keep only failure types that exist in the data
            failure_order = [
                ft for ft in failure_order_master if ft in df_long["FailureType"].unique()
            ]

            fig, ax = plt.subplots(figsize=(12, 6))
            sns.boxplot(
                data=df_long,
                x="FailureType",
                y="Value",
                hue="ScenarioChoser",
                order=failure_order,
                hue_order=scenario_order,
                width=0.8,
                linewidth=1,
                fliersize=3,
                ax=ax,
            )

            # plt.xticks(rotation=35)
            ax.set_xlabel("Failure Type - Failure Timing")
            ax.set_ylabel(f"{kpi_labels[kpi]['label']} {kpi_labels[kpi]['unit']}")
            ax.set_title(
                f"{kpi_labels[kpi]['label']} – Distribution by Failure Type - Timing & State Estimation (SE) Variant",
                pad=35
            )
            ax.legend(bbox_to_anchor=(0.5, 1.125), loc="upper center", ncol=3)
            fig.tight_layout()

            out_dir = Path(out_base, kpi)
            out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_dir / f"{kpi}_grouped_boxplot_{season}.svg")
            plt.close(fig)

    print("✅ All plots written to", Path(out_base).resolve())


def custom_symlog_locator(linthresh, ticks_below, ticks_over, start, end):
    """
    Custom function to generate tick locations for symlog scale.
    """
    major_ticks = list(np.arange(0, linthresh + ticks_below, ticks_below))
    major_ticks += list(np.arange(start, end + ticks_over, ticks_over))
    return major_ticks


def symlog_format(x, pos):
    """
    Custom formatter for symlog scale.
    """
    return f"{x:.1f}" if x % 1 != 0 else f"{int(x)}"


# ------------------------------------------------------------
# main routine
# ------------------------------------------------------------
def generate_parquet_file(
    cwd: str | Path,
    *,
    parquet_template: str = r"dataframes/simulation_results.parquet",
    n_jobs: int | None = None,
    show_progress: bool = True,
    **job_filters,
) -> None:
    """
    Build **kpi_master.parquet** directly from the existing simulation
    parquet files *with a progress bar & ETA*.

    Parameters
    ----------
    cwd : str | Path
        Project root.
    parquet_template : str, default "dataframes/simulation_results.parquet"
        Relative path beneath every simulation folder.
    n_jobs : int or None, default None
        Limit for debugging / unit-tests (process only the first *n* jobs).
    show_progress : bool, default True
        Disable to suppress the progress bar.
    **job_filters : Any
        Forwarded to `generate_jobs()` to restrict the scan.
    """
    cwd = Path(cwd).expanduser().resolve()

    all_jobs = list(generate_jobs(**job_filters))
    if n_jobs is not None:
        all_jobs = all_jobs[:n_jobs]

    rows: list[dict] = []
    for job in _get_progress(all_jobs, total=len(all_jobs), disable=not show_progress):
        base = _build_base_path(cwd, job)
        parquet_path = base / parquet_template

        if _warn_missing(parquet_path, "parquet"):
            continue

        try:
            df = pd.read_parquet(parquet_path)
        except Exception as exc:
            log.warning("⚠️  Could not read %s (%s) – skipped.", parquet_path, exc)
            continue

        if 1500 in df.index:
            df = df.drop(index=1500)

        compute_matrix = job.strategy == "centralized" and job.failure_percent != 0
        kpis = KPICalculator.compute_all_kpis(df, compute_matrix)

        failure_base = job.failure_type.split("_")[0] if job.failure_type else None
        failure_timing = (
            "distributed"
            if job.failure_type and "distributed" in job.failure_type
            else "not_distributed"
        )

        rows.append(
            {
                "benchmark": job.benchmark,
                "strategy": job.strategy,
                "failure_percent": job.failure_percent,
                "failure_type": failure_base,
                "failure_timing": failure_timing,
                "scenario_choser": job.scenario_chooser,
                "season": job.season,
                "seed": job.seed,
                **kpis,
            }
        )

    if not rows:
        log.error("No KPI rows were collected – aborting.")
        return

    # ───── single atomic write ─────────────────────────────────────────
    AGG_KPI_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame(rows)
    pq_write(AGG_KPI_FILE, df_all, compression="SNAPPY", write_index=False)
    log.info("✅ Wrote %d rows → %s", len(df_all), AGG_KPI_FILE.resolve())


# ─── kpi buffering helpers ─────────────────────────────────────────────


# ───────────────────────────────────────────────────────────── config ─────────

DEFAULT_THREADS = 4
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s · %(processName)s · %(levelname)s · %(message)s",
)
log = logging.getLogger("sim.pipeline")


# ───────────────────────────────────────────────────── dataclass Job ─────────

@dataclass(frozen=True, slots=True)
class Job:
    benchmark: str
    strategy: str
    failure_percent: int
    failure_type: Optional[str]
    season: Optional[str]
    seed: Optional[int]
    scenario_chooser: str


def _warn_missing(path: Path, kind: str = "file") -> bool:
    """
    Return *True* if *path* does NOT exist and emit a warning.
    Keeps all ‘missing-file’ messages consistent in one place.
    """
    if not path.is_file():
        warnings.warn(f"⚠️  {kind.capitalize()} not found – skipped: {path}")
        return True
    return False


# ───────────────────────────────────────────────────── path builder ──────────

def _build_base_path(root: Path, job: Job) -> Path:
    bm_segment = "simbench" if job.benchmark != "cigre" else "cigre"
    season_segment = f"_{job.season}" if job.season else ""

    if job.failure_percent == 0:
        suffix = f"0%{season_segment}/{job.strategy}"
    else:
        ft_label = job.failure_type or ""
        suffix = f"{job.failure_percent}%_{ft_label}{season_segment}/{job.strategy}"
        if job.strategy == "centralized":
            suffix += f"/{job.scenario_chooser}"
        if job.seed is not None:
            suffix += f"/seed_{job.seed}"

    return root / "data" / "results" / "simulation_results" / bm_segment / suffix


# ─────────────────────────────────────────── worker: KPI & graphs ───────────

def _generate_kpis_and_graphs(cwd: str | Path, job: Job) -> None:
    cwd = Path(cwd).expanduser().resolve()
    base = _build_base_path(cwd, job)
    parquet_path = base / "dataframes/simulation_results.parquet"
    if _warn_missing(parquet_path, "parquet"):
        return

    df = pd.read_parquet(parquet_path)
    if 1500 in df.index:
        df = df.drop(index=1500)

    compute_matrix = job.strategy == "centralized" and job.failure_percent != 0
    kpis = KPICalculator.compute_all_kpis(df, compute_matrix)

    kpi_dir = base / "kpi"
    kpi_dir.mkdir(parents=True, exist_ok=True)
    (kpi_dir / "kpis.json").write_text(json.dumps(kpis, indent=4), encoding="utf‑8")

    graph_dir = base / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    GraphGenerator.generate_all_graphs(df, job.failure_type, graph_dir)

    # --------------------------------------------------------------------
    # ----- 3)  GLOBAL KPI-MASTER UPSERT  (thread-safe)  ------------------
    # --------------------------------------------------------------------
    failure_base = job.failure_type.split("_")[0] if job.failure_type else None
    failure_timing = (
        "distributed"
        if job.failure_type and "distributed" in job.failure_type
        else "not_distributed"
    )

    row = {
        "benchmark": job.benchmark,
        "strategy": job.strategy,
        "failure_percent": job.failure_percent,
        "failure_type": failure_base,
        "failure_timing": failure_timing,
        "scenario_choser": job.scenario_chooser,
        "season": job.season,
        "seed": job.seed,
        **kpis,
    }

    agg_path = cwd / AGG_KPI_FILE
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(agg_path) + ".lock")

    # --------------------------------------------------------------------
    # From here down: **only changes** -----------------------------------
    # --------------------------------------------------------------------
    with lock:  # ← only one process writes at a time
        if not agg_path.exists():
            pd.DataFrame([row]).to_parquet(agg_path, index=False)
            return

        df_master = pd.read_parquet(agg_path)

        # columns that uniquely identify a scenario
        cols = [
            "benchmark", "strategy",
            "failure_percent", "failure_type",
            "failure_timing", "scenario_choser",
            "season", "seed",
        ]

        # convert the plain dict to a Series so pandas can broadcast correctly
        row_s = pd.Series(row).reindex(cols)  # ensure same column order

        # element-wise match:  value equals OR both sides are missing
        comparison = (
                df_master[cols].eq(row_s) |  # normal equality
                (df_master[cols].isna() & row_s.isna())  # NaN/None/NULL treated equal
        )
        mask = comparison.all(axis=1)

        if mask.any():
            # overwrite KPI columns in-place
            df_master.loc[mask, list(kpis.keys())] = list(kpis.values())
        else:
            # append new scenario row
            df_master = pd.concat([df_master, pd.DataFrame([row])],
                                  ignore_index=True)

        # remove any accidental duplicates (NaNs count as equal)
        df_master = (
            df_master
            .drop_duplicates(subset=cols, keep="first")
            .reset_index(drop=True)
        )

        df_master.to_parquet(agg_path, index=False)


# ─────────────────────────────────────────── worker: simulation ─────────────

def _run_simulation(cwd: str | Path, save_parquet: bool, generate_graphs: bool, job: Job) -> None:
    cwd = Path(cwd).expanduser().resolve()

    kwargs: Dict[str, Any] = {
        "base_directory": str(cwd),
        "benchmark": job.benchmark,
        "strategy": job.strategy,
        "failure_percent": job.failure_percent,
        "save_parquet": save_parquet,
        "generate_graphs": generate_graphs,
        "scenario_choser": job.scenario_chooser
    }
    if job.failure_type: kwargs["failure_type"] = job.failure_type
    if job.season: kwargs["season"] = job.season
    if job.seed is not None: kwargs["seed"] = job.seed

    t0 = time.perf_counter()
    SimulationRunner(**kwargs).run_simulation(scenario_choser=job.scenario_chooser)
    log.info("Simulation %s finished in %.1fs", job, time.perf_counter() - t0)


# ─────────────────────────────────────────── job generator ──────────────────

def _intersect_or_all(a: Optional[Sequence], b: Optional[Sequence]):
    if a is None: return list(b or [])
    if b is None: return list(a)
    return list(set(a) & set(b))


def _valid(j: Job) -> bool:
    if j.failure_percent == 0:
        if j.scenario_chooser != "normal": return False
        if j.failure_type and j.failure_type.split("_")[0] in {"mixed", "comm"}: return False
    if j.strategy == "decentralized":
        if j.failure_type in {"comm", "comm_distributed"}: return False
        if j.scenario_chooser != "normal": return False
    if j.benchmark == "cigre":
        if j.failure_type and "distributed" in j.failure_type: return False
        if j.failure_percent == 50 and j.failure_type == "mixed": return False
    if j.strategy == "centralized" and j.season == "winter" and j.scenario_chooser != "normal":
        return False
    return True

def generate_jobs(
        strategies: Optional[Sequence[str]] = None,
        benchmarks: Optional[Sequence[str]] = None,
        failure_percents: Optional[Sequence[int]] = None,
        failure_types: Optional[Sequence[str]] = None,
        seasons: Optional[Sequence[str]] = None,
        seeds: Optional[Sequence[int]] = None,
        scenario_choosers: Optional[Sequence[str]] = None,
) -> Iterator[Job]:
    benchmarks = _intersect_or_all(["simbench", "cigre"], benchmarks)
    strategies = _intersect_or_all(["centralized", "decentralized"], strategies)
    failure_percents = _intersect_or_all([0, 15, 30, 50], failure_percents)
    failure_types = _intersect_or_all([
        "device", "mixed", "comm", "mixed_distributed", "comm_distributed", "device_distributed"], failure_types)
    seasons = _intersect_or_all(["winter", "summer", "fall", "spring"], seasons)
    seeds = _intersect_or_all(range(35), seeds)
    scenario_choosers = _intersect_or_all(["normal", "request", "response", "device", "random", "WLS"], scenario_choosers)

    for bm, strat, frac, chooser in product(benchmarks, strategies, failure_percents, scenario_choosers):
        types_iter: Iterable[Optional[str]]
        seeds_iter: Iterable[Optional[int]]
        if frac == 0:
            types_iter, seeds_iter = [None], [None]
        else:
            types_iter, seeds_iter = failure_types, seeds
        seasons_iter: Iterable[Optional[str]] = seasons if bm == "simbench" else [None]
        for ft, season, seed in product(types_iter, seasons_iter, seeds_iter):
            job = Job(bm, strat, frac, ft, season, seed, chooser)
            if _valid(job):
                yield job

# 1)  helper at module level  (can be pickled)
from functools import partial

def _run_sim_worker(cwd: Path, job: Job,
                    save_parquet: bool, generate_graphs: bool):
    try:
        _run_simulation(cwd, save_parquet, generate_graphs, job)
    except Exception:
        raise                       # keep existing behaviour
    except BaseException:
        log.exception("Fatal crash in worker for %s", job)
        raise
    finally:
        # 👇 step 4 – log peak RSS in GB
        rss_gb = psutil.Process(os.getpid()).memory_info().rss / 2**30
        log.info("Peak RSS for %s --> %.2f GB", job, rss_gb)


# ─────────────────────────────────────────── pool & sequential helpers ───────
from concurrent.futures.process import BrokenProcessPool as BPP   # already present

def _run_sequential(fn, cwd: str | Path, jobs: Sequence[Job], *, show_progress:bool = True):
    """
    Fallback for debugging or single-core machines: run every job in-process,
    one after another, with the exact same logging/exception handling that
    _run_pool() uses.
    """
    for j in _get_progress(jobs, total=len(jobs), disable=not show_progress):
        try:
            fn(cwd, j)                   # just call the worker
            log.info("✅ %s", j)
        except SystemExit as e:  # ← NEW
            log.info("ℹ️  %s completed (SystemExit %s ignored in sequential mode)", j, e.code)
        except Exception:
            log.exception("❌ %s failed", j)



def _run_pool(fn, cwd: str | Path, jobs: Sequence[Job], threads: int = 1, *, show_progress: bool = True):
    cores = os.cpu_count() or 1
    workers = max(1, cores // threads)
    log.info("%s cores → %s workers × %s threads", cores, workers, threads)
    os.environ["GRB_THREADS"] = str(threads)
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(cwd / "logs" / "workers", 20)) as pool:
        fut_map = {pool.submit(fn, cwd, j): j for j in jobs}
        for fut in _get_progress(as_completed(fut_map),
                                 total=len(fut_map),
                                 disable=not show_progress):
            j = fut_map[fut]
            try:
                fut.result()
                log.info("✅ %s", j)

            except BPP as bp:
                #  ➜  log whatever details are available …
                exitcode = (
                    getattr(bp.__cause__, "exitcode", None)
                    if bp.__cause__ is not None else None
                )
                log.critical("💥 Process pool broke (exitcode=%s) while running %s",
                             exitcode, j, exc_info=True)
                raise  # keep original behaviour

            except Exception:
                log.exception("❌ %s failed", j)

import pickle

def _safe_submit(pool, fn, *args, **kw):
    payload = (fn, args, kw)
    size    = len(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    if size > 1.5 * 2**30:          # 1.5 GB safety margin
        log.error("❌ Payload > 1.5 GB – %s", args[1])  # args[1] is the Job
        return None
    return pool.submit(fn, *args, **kw)



# ─────────────────────────────────────────── public API ──────────────────────

# 2)  _run_pool stays the same, but we pass a *partial* of the helper
def run_simulations(cwd: Path,
                    save_parquet: bool,
                    generate_graphs: bool,
                    threads: int = DEFAULT_THREADS,
                    parallel: bool = True,          # ← NEW
                    **filters):
    jobs = list(generate_jobs(**filters))
    worker_fn = partial(_run_sim_worker,
                        save_parquet=save_parquet,
                        generate_graphs=generate_graphs)
    if parallel:
        _run_pool(worker_fn, cwd, jobs, threads)
    else:
        _run_sequential(worker_fn, cwd, jobs)



def build_reports(cwd: str | Path,
                  parallel: bool = True,           # ← NEW
                  **filters):
    jobs = list(generate_jobs(**filters))
    if parallel:
        _run_pool(_generate_kpis_and_graphs, cwd, jobs)
    else:
        _run_sequential(_generate_kpis_and_graphs, cwd, jobs)

# ── at top of simulation_pipeline.py ─────────────────────────
import faulthandler, os, logging, psutil, atexit, datetime as _dt
from pathlib import Path

def _worker_init(log_dir: str | Path, ram_warning_gb: int = 0):
    """
    Runs once *inside* every forked worker.
    • Enables faulthandler.
    • Creates a per-process log file (pid + start-time in the name).
    • Optionally registers a watchdog that warns when RSS exceeds N GB.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    ts   = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(log_dir) / f"worker-{os.getpid()}-{ts}.log"
    fh   = open(path, "w")
    faulthandler.enable(file=fh, all_threads=True)

    # replace default root-logger handlers with our file handler
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(logging.StreamHandler(fh))
    root.setLevel(logging.INFO)

    if ram_warning_gb:
        proc   = psutil.Process(os.getpid())
        thresh = ram_warning_gb * (1024**3)

        def _check_rss():
            rss = proc.memory_info().rss
            if rss > thresh:
                root.warning("⚠️  RSS exceeded %.1f GB", rss / 2**30)

        # run just before the process exits (normal or crash)
        atexit.register(_check_rss)

