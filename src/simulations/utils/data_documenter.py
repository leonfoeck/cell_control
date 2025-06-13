import errno
import os
import json
import logging
from pathlib import Path
from typing import Optional
from filelock import FileLock
import pandas as pd
import yaml
import time

from src.analysis.graph_generator import GraphGenerator
from src.analysis.key_performance_indicators import KPICalculator
from src.config.scenario_config import ScenarioConfig
from src.simulations.utils.simulator_attributes import SimulatorAttributes

logger = logging.getLogger(__name__)


class DataDocumenter:
    """
    Orchestrates how and where simulation outputs are saved, including:
      - CSV/HTML DataFrame exports
      - Scenario info (YAML)
      - Graphs (via GraphGenerator)
      - KPI calculations (JSON)
    """

    def __init__(
            self,
            strategy: str,
            benchmark: str,
            failure_percent: int,
            failure_type: Optional[str] = None,
            season: Optional[str] = None,
            base_output_dir: Optional[str] = None,
            seed: Optional[int] = None
    ) -> None:
        """
        Args:
            strategy: e.g. "decentralized" or "centralized"
            benchmark: e.g. "cigre" or "simbench"
            failure_percent: integer % describing how many assets fail
            failure_type: optional string describing the failure mode
            season: optional season name (e.g. "summer")
            base_output_dir: optional root directory for results
        """
        self.strategy = strategy
        self.benchmark = benchmark
        self.failure_percent = failure_percent
        self.failure_type = failure_type
        self.season = season
        self.base_output_dir = base_output_dir
        self.seed = seed

    def _ensure_dir(self, path: os.PathLike | str, retries: int = 5, delay: float = 0.1) -> None:
        """
        Create *path* like ``os.makedirs(path, exist_ok=True)`` but retry a few
        times when the underlying filesystem momentarily returns ``EIO`` or
        ``EEXIST`` (a common race on Windows/WSL bind-mounts).

        Raises the last OSError after *retries* attempts.
        """
        path = Path(path)
        for _ in range(retries):
            try:
                path.mkdir(parents=True, exist_ok=True)
                return
            except OSError as exc:
                if exc.errno in (errno.EEXIST, errno.EIO):
                    if path.is_dir():
                        return
                    time.sleep(delay)
                    continue
                raise

        raise RuntimeError(f"Could not create {path} after {retries} tries")

    def document_simulation_data(
        self,
        data: pd.DataFrame,
        scenario_info: ScenarioConfig,
        afrr_setpoints: list[float],
        *,
        generate_graphs: bool = True,
        save_parquet: bool = True,
        scenario_choser: Optional[str] = None
    ) -> None:
        """Run the full documentation pipeline for a single simulation run.

        Parameters
        ----------
        data : pd.DataFrame
            Raw simulation output at 0.1 s resolution.
        scenario_info : ScenarioConfig
            Metadata describing the benchmark grid and failure scenario.
        afrr_setpoints : list[float]
            Requested aFRR trajectory (4 s resolution).
        generate_graphs : bool, default ``True``
            Create and store all diagnostic plots.
        save_parquet : bool, default ``True``
            Persist the enriched simulation ``DataFrame`` and scenario YAML.
        scenario_choser : str, optional
            Additional sub‑folder for centralized runs.
        """

        logger.info("Starting data documentation …")

        data_enriched = self.prepare_data_for_graphs_and_kpis(
            df=data,
            strategy=self.strategy,
            time_col=SimulatorAttributes.TIME_COLUMN,
            target_col=SimulatorAttributes.POI_TARGET_COLUMN,
            delivered_col=SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN,
            afrr_setpoints=afrr_setpoints,
            error_col=SimulatorAttributes.ERROR_COLUMN,
            threshold_fraction=0.15,
        )

        if 1500 in data_enriched.index:
            data_enriched = data_enriched.drop(index=1500)

        with_confusion_matrix = self.strategy == "centralized" and self.failure_percent != 0 and scenario_choser != "WLS"
        kpis = KPICalculator.compute_all_kpis(data_enriched, with_confusion_matrix)
        self._upsert_kpi_row(kpis, scenario_choser)

        # ------------------------------------------------------------------
        # Sanity checks / early‑exit -------------------------------------------------
        # ------------------------------------------------------------------
        if not (generate_graphs or save_parquet):
            logger.warning("No output selected – skipping documentation step.")
            return

        if data.empty:
            logger.error("Received empty DataFrame – aborting documentation step.")
            return

        # ------------------------------------------------------------------
        # Resolve output directory *once* and create it atomically.
        # ------------------------------------------------------------------
        output_dir = Path(self._construct_output_folder(scenario_choser))
        self._ensure_dir(output_dir)


        # ------------------------------------------------------------------
        # Persist DataFrame + scenario description --------------------------
        # ------------------------------------------------------------------
        if save_parquet:
            df_dir = output_dir / "dataframes"
            self._ensure_dir(df_dir)
            if self.strategy == "centralized":
                data_enriched["CentralController: Real_failure_states"] = data_enriched["CentralController: Real_failure_states"].apply(str)
                data_enriched["CentralController: Predicted_failure_states"] = data_enriched[
                    "CentralController: Predicted_failure_states"].apply(str)
            self._save_dataframes(data_enriched, df_dir, save_parquet=True)
            self._save_scenario_info(scenario_info, output_dir)

        # ------------------------------------------------------------------
        # Diagnostic plots --------------------------------------------------
        # ------------------------------------------------------------------
        if generate_graphs:
            graph_dir = output_dir / "graphs"
            self._ensure_dir(graph_dir)
            self._generate_graphs(data_enriched, graph_dir)


        logger.info("Documentation complete --> %s", output_dir)

    def _upsert_kpi_row(
            self,
            kpi_values: dict[str, float],
            scenario_choser: str
    ) -> None:
        """
        Add *or* update exactly one row in the global KPI parquet that
        corresponds to the current simulation run.  Creates the file on
        the first call if it does not yet exist.
        """
        # ---- assemble one tidy row --------------------------------
        failure_base = (
            self.failure_type.split("_")[0] if self.failure_type else None
        )
        failure_timing = (
            "distributed"
            if self.failure_type and "distributed" in self.failure_type
            else "not_distributed"
        )

        row = {
            "benchmark": self.benchmark,
            "strategy": self.strategy,
            "failure_percent": self.failure_percent,
            "failure_type": failure_base,
            "failure_timing": failure_timing,
            "scenario_choser": scenario_choser,
            "season": self.season,
            "seed": self.seed,
            **kpi_values,
        }

        # ---- write / update parquet (thread-safe) -----------------
        # default to the current working directory if the caller passes None
        root = Path(self.base_output_dir or Path.cwd())

        AGG_KPI_FILE = root / "data" / "results" / "kpi_master.parquet"

        AGG_KPI_FILE.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(AGG_KPI_FILE) + ".lock")

        with lock:  # only one writer at a time
            if not AGG_KPI_FILE.exists():
                # first run → create file with a single row
                pd.DataFrame([row]).to_parquet(AGG_KPI_FILE, index=False)
                return  # nothing to update
            else:
                df = pd.read_parquet(AGG_KPI_FILE)

            # boolean mask that selects the row matching *this* scenario
            cols = [
                "benchmark", "strategy",
                "failure_percent", "failure_type",
                "failure_timing", "scenario_choser",
                "season", "seed",
            ]

            row_s = pd.Series(row).reindex(cols)
            comparison = (
                    df[cols].eq(row_s) |
                    (df[cols].isna() & row_s.isna())
            )
            mask = comparison.all(axis=1)
            if mask.any():
                # overwrite KPI columns in-place
                df.loc[mask, list(kpi_values.keys())] = list(kpi_values.values())
            else:
                # append new scenario row
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

            df = (
                df  # original frame
                .drop_duplicates(
                    subset=cols,
                    keep="first"  # "last" or False for different behaviour
                )
                .reset_index(drop=True)  # optional: clean, consecutive index
            )


            df.to_parquet(AGG_KPI_FILE, index=False)

    def _construct_output_folder(self, scenario_choser: Optional[str] = None) -> str:
        """
        Builds or retrieves path for saving results, based on scenario data.
        """

        # Build a subfolder name depending on failure details
        if self.failure_type is not None and self.season is not None:
            file_name = f"{self.failure_percent}%_{self.failure_type}_{self.season}"
        elif self.failure_type is not None:
            file_name = f"{self.failure_percent}%_{self.failure_type}"
        elif self.season is not None:
            file_name = f"{self.failure_percent}%_{self.season}"
        else:
            file_name = f"{self.failure_percent}%"
            file_name = f"{self.failure_percent}%"

        if self.failure_percent == 0:
            return os.path.join(
                str(self.base_output_dir),
                "data",
                "results",
                "simulation_results",
                self.benchmark,
                file_name,
                self.strategy
            )

        if self.strategy == "centralized":
            return os.path.join(
                str(self.base_output_dir),
                "data",
                "results",
                "simulation_results",
                self.benchmark,
                file_name,
                self.strategy,
                scenario_choser,
                f"seed_{self.seed}"
            )
        else:
            return os.path.join(
                str(self.base_output_dir),
                "data",
                "results",
                "simulation_results",
                self.benchmark,
                file_name,
                self.strategy,
                f"seed_{self.seed}"
            )

    def _generate_graphs(self, data: pd.DataFrame, graph_folder: str) -> None:
        """
        Generate relevant plots using GraphGenerator.
        """
        logger.debug("Generating graphs in folder: %s", graph_folder)

        # Plot delivered aFRR vs. thresholds
        if self.failure_type is None:
            distributed = None
        elif "distributed" in self.failure_type:
            distributed = "distributed"
        else:
            distributed = "not_distributed"
        GraphGenerator.generate_delivered_afrr_graph(df=data, distributed=distributed, output_dir=graph_folder)
        GraphGenerator.generate_power_error_graph(df=data, output_dir=graph_folder)
        GraphGenerator.generate_abs_power_error_graph(df=data, output_dir=graph_folder)
        GraphGenerator.generate_power_losses_per_time_step(df=data, output_dir=graph_folder)
        GraphGenerator.generate_activated_power_graph(df=data, output_dir=graph_folder)

    @staticmethod
    def _save_dataframes(data: pd.DataFrame, df_folder: str,
                         save_parquet: bool = True, save_html: bool = True) -> None:
        """
        Export the simulation DataFrame to CSV and/or HTML.
        """
        if save_parquet:
            parquet_path = os.path.join(df_folder, "simulation_results.parquet")
            data = DataDocumenter._dedup_columns(data)
            data.to_parquet(parquet_path, index=False)
            logging.debug("Saved Parquet to: %s", parquet_path)

    @staticmethod
    def _save_scenario_info(scenario_info: ScenarioConfig, output_folder: str) -> None:
        """
        Write scenario data to a YAML file for reference.
        """
        scenario_info_file = os.path.join(output_folder, "scenario_info.yaml")
        with open(scenario_info_file, "w") as f:
            yaml.dump(scenario_info.get_dict(), f, default_flow_style=False)
        logging.debug("Saved Scenario data to: %s", scenario_info_file)

    @staticmethod
    def _save_kpi_data(data: pd.DataFrame, output_folder: str) -> None:
        """
        Computes and stores KPI data (D_max, D_95, etc.) in JSON format.
        """
        calculator = KPICalculator(data)
        kpi_values = calculator.compute_all_kpis(False)

        kpi_file = os.path.join(output_folder, "kpi_data_not_normalized.json")

        with open(kpi_file, "w") as f:
            json.dump(kpi_values, f, indent=4)

        kpi_values_normalized = calculator.compute_all_kpis(True)

        kpi_file_normalized = os.path.join(output_folder, "kpi_data_normalized.json")

        with open(kpi_file_normalized, "w") as f:
            json.dump(kpi_values_normalized, f, indent=4)

        logging.debug("Saved KPI data to: %s", kpi_file)

    @staticmethod
    def _dedup_columns(df: pd.DataFrame) -> pd.DataFrame:
        if df.columns.duplicated().any():
            dupes = df.columns[df.columns.duplicated()].unique()
            logger.warning("Dropping duplicate columns: %s", list(dupes))
            df = df.loc[:, ~df.columns.duplicated()].copy()
        return df

    def prepare_data_for_graphs_and_kpis(
            self,
            df: pd.DataFrame,
            strategy: str,
            time_col: str,
            target_col: str,
            delivered_col: str,
            error_col: str,
            afrr_setpoints: Optional[list[float]] = None,
            threshold_fraction: float = 0.15
    ) -> pd.DataFrame:
        """
        Compute & attach all columns required by both Graphs & KPIs.
          - abs_afrr, abs_target, abs_error
          - 15-min bins (time_min)
          - bid_volume_positive, bid_volume_negative (using aFRR setpoints if provided)
          - threshold columns (upper_threshold, lower_threshold) using threshold_fraction
          - holding logic (80 steps for 'decentralized', else 0)
          - dt column for integration
        """
        df = df.copy().sort_values(by=time_col).reset_index(drop=True)

        # 1) Basic columns
        # Absolute error: |delivered| - |target|
        new_row = df.iloc[-1].copy()  # Copy the last row
        new_row[time_col] += 0.1  # Increment the time column
        df.loc[len(df)] = new_row  # Append the modified row correctly
        # 1. Store the original first value
        original_first_value = df.at[0, target_col]

        flex_cols = [col for col in df.columns if "StaticGen" in col or "Storage" in col]
        flex_used = df[flex_cols].subtract(df[flex_cols].iloc[0])
        # Optional: Calculate total used flexibility (absolute sum of changes per DER)
        df[target_col] = df[target_col].shift(1)
        df.at[0, target_col] = original_first_value
        df = df.iloc[:-1]
        df.reset_index(drop=True, inplace=True)

        new_cols = pd.concat([
            df[target_col].shift(-40).rename("afrr_requested"),
            flex_used.abs().sum(axis=1).rename("row_flex_sum"),
            (df[delivered_col] - df[target_col]).rename("real_error"),
        ], axis=1)
        new_cols["abs_error"] = new_cols["real_error"].abs()
        new_cols["time_min"] = (df[time_col] // 900) * 900
        df = pd.concat([df, new_cols], axis=1)

        # 3) Compute bid volumes per 15-min bin
        # Use the aFRR setpoints (list of floats, one every 4 seconds) if provided.
        if afrr_setpoints is not None:
            # Convert the aFRR setpoints list into a DataFrame.
            afrr_values = afrr_setpoints
            num_values = len(afrr_values)
            # Each element is taken at 4-second intervals.
            afrr_times = [i * 4 for i in range(num_values)]
            afrr_df = pd.DataFrame({"time": afrr_times, "afrr_value": afrr_values})
            # Create 15-minute bins for the aFRR data
            afrr_df["time_min"] = (afrr_df["time"] // 900) * 900

            # For each 15-minute bin, compute:
            #   - bid_volume_positive: the maximum aFRR value in that bin
            #   - bid_volume_negative: the minimum aFRR value in that bin
            bid_pos = (
                afrr_df.groupby("time_min")["afrr_value"]
                .max()
                .reset_index()
                .rename(columns={"afrr_value": "bid_volume_positive"})
            )
            bid_neg = (
                afrr_df.groupby("time_min")["afrr_value"]
                .min()
                .reset_index()
                .rename(columns={"afrr_value": "bid_volume_negative"})
            )
        else:
            # Fallback: use the simulation DataFrame's target column for bid volumes.
            bid_pos = (
                df.groupby("time_min")[target_col]
                .max()
                .reset_index()
                .rename(columns={target_col: "bid_volume_positive"})
            )
            bid_neg = (
                df.groupby("time_min")[target_col]
                .max(key=lambda x: -x)
                .reset_index()
                .rename(columns={target_col: "bid_volume_negative"})
            )

        # Merge the computed bid volumes back into the simulation DataFrame
        df = df.merge(bid_pos, on="time_min", how="left")
        df = df.merge(bid_neg, on="time_min", how="left")

        # 4) Compute threshold based on sign of the target value.
        df["threshold"] = df.apply(
            lambda row: row["bid_volume_positive"] * threshold_fraction
            if row[target_col] >= 0
            else abs(row["bid_volume_negative"]) * threshold_fraction,
            axis=1
        )
        # (Assuming you have already computed the bid volumes and added the "threshold" column)
        # Compute the instantaneous thresholds from the target and bid volumes:

        df["instant_upper"] = df[target_col] + df["threshold"]
        df["instant_lower"] = df[target_col] - df["threshold"]

        # If we are in decentralized mode, apply the delayed logic:

        delay_steps = 39  # 80 steps at 0.1s resolution => 8 seconds
        # Prepare lists to hold our new threshold values:
        new_upper = [None] * len(df)
        new_lower = [None] * len(df)

        # Initialize the state for the first row.
        new_upper[0] = df.loc[0, "instant_upper"]
        new_lower[0] = df.loc[0, "instant_lower"]
        upper_state = new_upper[0]
        lower_state = new_lower[0]

        # We will use these to store pending updates. Each is a tuple: (update_value, update_index)
        pending_lower_update = None  # For when the setpoint increases (delaying the lower threshold)
        pending_upper_update = None  # For when the setpoint decreases (delaying the upper threshold)

        # Iterate through the DataFrame row by row.
        for i in range(1, len(df)):
            current_target = df.loc[i, target_col]
            previous_target = df.loc[i - 1, target_col]
            current_instant_upper = df.loc[i, "instant_upper"]
            current_instant_lower = df.loc[i, "instant_lower"]

            # Check for a change in setpoint:
            if current_target > previous_target:
                # When the target increases:
                # - The upper threshold should track the new instantaneous value immediately.
                # - The lower threshold update is delayed.
                upper_state = current_instant_upper
                pending_lower_update = (current_instant_lower, i + delay_steps)
            elif current_target < previous_target:
                # When the target decreases:
                # - The lower threshold should update immediately.
                # - The upper threshold update is delayed.
                lower_state = current_instant_lower
                pending_upper_update = (current_instant_upper, i + delay_steps)
            # (If there is no change in target, we leave states unchanged.)

            # Check whether any pending delayed update is due:
            if pending_lower_update is not None and i >= pending_lower_update[1]:
                lower_state = pending_lower_update[0]
                pending_lower_update = None
            if pending_upper_update is not None and i >= pending_upper_update[1]:
                upper_state = pending_upper_update[0]
                pending_upper_update = None

            # Store the current state into our new thresholds.
            new_upper[i] = upper_state
            new_lower[i] = lower_state

        # Replace the thresholds with our delayed (stateful) values.
        df["upper_threshold"] = new_upper
        df["lower_threshold"] = new_lower

        # Optionally, drop the instantaneous columns if they are no longer needed.
        df.drop(columns=["instant_upper", "instant_lower"], inplace=True)

        storage_cols = [col for col in df.columns if col.startswith(SimulatorAttributes.STORAGE_MODEL_STR)]
        sgen_cols = [col for col in df.columns if col.startswith(SimulatorAttributes.STATIC_GEN_MODEL_STR)]
        load_cols = [col for col in df.columns if col.startswith(SimulatorAttributes.LOAD_MODEL_STR)]

        df["sum_storages"] = df[storage_cols].sum(axis=1)
        df["sum_sgens"] = df[sgen_cols].sum(axis=1)
        df["sum_loads"] = df[load_cols].sum(axis=1)
        df["gen-con"] = df["sum_loads"] - df["sum_sgens"] + df["sum_storages"]
        df["losses"] = df[SimulatorAttributes.P_EXT_GRID_COLUMN] - df["gen-con"]

        # 7) dt for integration (difference in time between consecutive entries)
        df["dt"] = df[time_col].diff().fillna(0.1)

        return df
