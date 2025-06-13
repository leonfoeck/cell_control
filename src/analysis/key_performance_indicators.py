import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.metrics import confusion_matrix

from src.simulations.utils.simulator_attributes import SimulatorAttributes


class KPICalculator:
    """
    Computes various KPIs assuming the DataFrame already has columns:
      - 'abs_error'
      - 'time_min'
      - 'bid_volume_positive', 'bid_volume_negative'
      - 'upper_threshold', 'lower_threshold'
      - 'dt'
    These columns should be prepared beforehand (e.g., in the DataDocumenter).
    """
    @staticmethod
    def compute_D_max(df: DataFrame) -> float:
        """
        Maximum Deviation, i.e. max(|delivered - target|).
        """
        return df['abs_error'].max()

    @staticmethod
    def calculate_IAE(df: DataFrame) -> float:
        df[SimulatorAttributes.POI_TARGET_COLUMN] = df[SimulatorAttributes.POI_TARGET_COLUMN].shift(1)
        df["real_abs_error"] = abs(
            df[SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN] - df[SimulatorAttributes.POI_TARGET_COLUMN]
        )
        return df['real_abs_error'].sum()

    @staticmethod
    def compute_D_95_fraction(df: DataFrame) -> float:
        """
        95th percentile of absolute deviations, normalized by the appropriate
        (positive or negative) bid volume.

        If the target is >=0, use 'bid_volume_positive';
        if the target is <0, use abs('bid_volume_negative').
        """
        df = df.copy()
        target_col = SimulatorAttributes.POI_TARGET_COLUMN
        df["denominator"] = df.apply(
            lambda row: row["bid_volume_positive"]
            if row[target_col] >= 0
            else abs(row["bid_volume_negative"]),
            axis=1
        )
        # Avoid division by zero
        df["relative_error"] = df["abs_error"] / df["denominator"].replace(0, pd.NA)
        return df["relative_error"].quantile(0.95)

    @staticmethod
    def compute_mean_deviation(df: DataFrame) -> float:
        """
        Mean Absolute Deviation = average(|delivered - target|).
        """
        return df['abs_error'].mean()

    @staticmethod
    def compute_E_loss(df: DataFrame) -> float:
        print(sum(df['losses'] / 36000))
        return sum(df['losses'] / 36000)


    @staticmethod
    def compute_E_dev(df: DataFrame) -> float:
        """
        Fine-grained Cumulative Energy of Significant Deviations, E_dev.

        This version calculates the deviation energy similarly to compute_E_dev_elia,
        but uses the full 0.1-second timescale. It uses the delayed logic by computing
        a permitted deviation from the threshold (by shifting it by -40 steps, i.e. 4 seconds)
        and then integrates only the excess deviation (error beyond the permitted deviation)
        over time.

        Conversion note:
          - With dt in seconds and errors in MW, energy (in Wh) is computed by:
            (MW * sec) / 3600.
          - In our simulation dt is typically 0.1 sec so the conversion factor becomes 36000.
        """
        df = df.copy()
        excess_error = (
                (df[SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN] - df['upper_threshold']).clip(lower=0) +
                (df['lower_threshold']- df[SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN]).clip(lower=0)
        )
        # Integrate the excess error over time.
        # (Since dt is in seconds and our simulation uses dt ~ 0.1 sec, we divide by 36000
        # to convert the integrated MW·sec to Wh.)
        E_dev = (excess_error * df['dt']).sum() / 36000.0
        return E_dev


    @staticmethod
    def compute_E_dev_elia(df: DataFrame) -> float:
        """
        Cumulative Energy of Significant Deviations (E_dev_elia) computed over 4-second intervals.

        This updated version uses either normalized or non-normalized columns based on the
        'normalized' flag. It samples the aFRR requested and delivered signals at 4-second intervals,
        applies a 4-second delay (shift of -40 rows) to the threshold to determine the permitted deviation,
        and then integrates only the excess error (if any) over time.

        The conversion factor of 900.0 converts the 4-second aggregated discrepancies to Wh.
        """
        df = df.copy()
        # Sample the requested aFRR every 4 seconds.
        aFRR_requested = df.loc[df[SimulatorAttributes.TIME_COLUMN] % 4 == 0, "afrr_requested"].tolist()
        # For delivered values, use an 8-second offset as in the original logic.
        aFRR_supplied = df.loc[
            ((round(df[SimulatorAttributes.TIME_COLUMN], 1) - 8) % 4 == 0) &
            ((round(df[SimulatorAttributes.TIME_COLUMN], 1) - 8) >= 0.0),
            SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN
        ].tolist()

        # Match the length of the requested list to the supplied list.
        aFRR_requested = aFRR_requested[:len(aFRR_supplied)]

        # Compute the permitted deviation using the appropriate threshold column.
        df['permitted_deviation'] = df["threshold"].shift(-40)
        permitted_deviation = df.loc[df[SimulatorAttributes.TIME_COLUMN] % 4 == 0, 'permitted_deviation'].tolist()
        # Convert to pandas Series
        s = pd.Series(permitted_deviation)

        # Replace 0 with NaN (since we need to fill them as well)
        s.replace(0, np.nan, inplace=True)

        # Fill NaN values using forward fill, then backward fill
        s.ffill(inplace=True)  # Forward fill
        s.bfill(inplace=True)  # Backward fill (in case any NaNs were at the start)

        # Convert back to list
        permitted_deviation = s.tolist()

        # Compute the discrepancy for each 4-second interval:
        aFRR_MW_discrepancy_4s = []
        for i in range(len(aFRR_requested)):
            # Calculate the excess deviation above the permitted threshold.
            discrepancy = max(abs(aFRR_requested[i] - aFRR_supplied[i]) - permitted_deviation[i], 0)
            aFRR_MW_discrepancy_4s.append(discrepancy)

        # Sum the discrepancies and convert to Wh.
        return sum(aFRR_MW_discrepancy_4s) / 900.0

    @staticmethod
    def used_flexibility_capacity(df: DataFrame):
        df = df.copy()
        flex_cols = [col for col in df.columns if "StaticGen" in col or "Storage" in col]
        flex_used = df[flex_cols].subtract(df[flex_cols].iloc[0])
        # Optional: Or total flexibility across all selected DERs
        total_flex_all = flex_used.abs().sum().sum() * (150/36000)
        return total_flex_all

    @staticmethod
    def compute_confusion_matrix(df: DataFrame) -> pd.DataFrame:
        """
        compute its confusion matrix.
        Applies the same filtering and not-important DER logic.
        Returns a confusion matrix DataFrame for the file.
        """
        # Determine not-important DERs (using previous row's P[MW] value)
        failed_der = set()
        not_important_der = set()
        not_3_states_der = set()
        prev_prev_row = None
        prev_row = None
        for time_val, row in df.iterrows():
            real_dict = KPICalculator.parse_failure_states(row['CentralController: Real_failure_states'])
            failed_der_now = set(real_dict.keys())
            newly_failed_der = failed_der_now - failed_der
            if prev_row is not None:
                for der in newly_failed_der:
                    prev_p_mw = pd.to_numeric(prev_row.get(f'{der}: P[MW]', np.nan), errors='coerce')
                    if np.isclose(prev_p_mw, 0.0, atol=1e-6):
                        not_important_der.add(der)
            if prev_prev_row is not None:
                for der in newly_failed_der:
                    prev_p_mw = pd.to_numeric(prev_row.get(f'{der}: P[MW]', np.nan), errors='coerce')
                    prev_prev_p_mw = pd.to_numeric(prev_prev_row.get(f'{der}: P[MW]', np.nan), errors='coerce')
                    if np.isclose(prev_prev_p_mw, prev_p_mw, atol=1e-6):
                        not_3_states_der.add(der)
            failed_der.update(failed_der_now)
            prev_prev_row = prev_row
            prev_row = row
        # Apply filtering on df.
        df = df[df['Time'] % 4 == 0].copy()
        df = df[df['Time'] <= 80]
        cols_to_keep = ['Time', 'CentralController: Real_failure_states', 'CentralController: Predicted_failure_states']
        df = df[cols_to_keep]
        df['CentralController: Predicted_failure_states'] = df['CentralController: Predicted_failure_states'].shift(-1)
        df = df[df['CentralController: Predicted_failure_states'] != '{}']
        df = df.dropna()
        df = df[df['CentralController: Real_failure_states'] != df['CentralController: Real_failure_states'].shift(1)]
        df.set_index('Time', inplace=True)
        counted_ders = set()
        aggregated_entries = []
        for time_val, row in df.iterrows():
            real_dict = KPICalculator.parse_failure_states(row['CentralController: Real_failure_states'])
            pred_dict = KPICalculator.parse_failure_states(row['CentralController: Predicted_failure_states'])
            if set(real_dict.keys()) != set(pred_dict.keys()):
                raise ValueError(
                    f"Mismatch in DER keys at time {time_val}:\n"
                    f"  Real keys: {sorted(real_dict.keys())}\n"
                    f"  Predicted keys: {sorted(pred_dict.keys())}"
                )
            for der in real_dict.keys():
                if der not in counted_ders and der not in not_important_der:
                    aggregated_entries.append((der, real_dict[der], pred_dict[der]))
                    counted_ders.add(der)
        # Build confusion matrix for this file.
        allowed_states = {"DEVICE_FAILURE", "RESPONSE_FAILURE", "REQUEST_FAILURE"}
        filtered_pairs = [
            (r.upper(), p.upper())
            for (_, r, p) in aggregated_entries
            if r.upper() in allowed_states and p.upper() in allowed_states
        ]
        if not filtered_pairs:
            return pd.DataFrame()
        real_series = pd.Series([r for r, _ in filtered_pairs], name="Real")
        pred_series = pd.Series([p for _, p in filtered_pairs], name="Predicted")
        matrix = pd.crosstab(real_series, pred_series)
        matrix = matrix.reindex(index=allowed_states, columns=allowed_states, fill_value=0)
        return matrix

    @staticmethod
    def compute_accuracy(confusion_matrix: pd.DataFrame):
        if confusion_matrix is None or confusion_matrix.empty:
            return 0.0
        correct_guesses = confusion_matrix.get("DEVICE_FAILURE").get("DEVICE_FAILURE") + confusion_matrix.get("RESPONSE_FAILURE").get("RESPONSE_FAILURE") + confusion_matrix.get("REQUEST_FAILURE").get("REQUEST_FAILURE")
        all_guesses = confusion_matrix.sum().sum()
        return correct_guesses / all_guesses

    @staticmethod
    def compute_all_kpis(df: DataFrame, compute_matrix:bool) -> dict[str, float]:
        """
        Compute all defined KPIs and return them as a dictionary.
        """
        if compute_matrix:
            confusion_matrix = KPICalculator.compute_confusion_matrix(df)
            accuracy = KPICalculator.compute_accuracy(confusion_matrix)
        else:
            accuracy = 0
        return {
            'D_max': KPICalculator.compute_D_max(df),
            'E_dev': KPICalculator.compute_E_dev(df),
            'E_dev_elia': KPICalculator.compute_E_dev_elia(df),
            'D_95': KPICalculator.compute_D_95_fraction(df),
            'P_activated': KPICalculator.used_flexibility_capacity(df),
            'mean_abs_deviation': KPICalculator.compute_mean_deviation(df),
            'IAE': KPICalculator.calculate_IAE(df),
            'ACC': accuracy,
            'E_loss': KPICalculator.compute_E_loss(df)
        }



        # --- New methods for computing one aggregated confusion matrix over all DERs and files ---

    @staticmethod
    def parse_failure_states(s) -> dict[str, str]:
        """
        Return a **dict[DER-id → STATE]** from whatever the DataFrame holds.

        Handles:
        • actual dict                        → returned as-is
        • NaN / None / '{}' / ''             → {}
        • legacy string with DERState enum   → parsed via regex
        """
        if s is None or (isinstance(s, float) and pd.isna(s)) or str(s).strip() in {"", "{}"}:
            return {}

        # 3) legacy string
        pattern = r"'([^']+)':\s*<DERState\.([^:]+):\s*\d+>"
        return {der: state for der, state in re.findall(pattern, str(s))}



    @staticmethod
    def process_confusion_files(root_directory: str) -> list:
        """
        Walk through all CSV files named "simulation_results.csv" in the root_directory
        (including subdirectories), apply filtering, and collect (der, real_state, predicted_state)
        tuples for all DERs. In each file, for each DER the first occurrence is counted only.
        If the keys in the real and predicted dictionaries do not match, a ValueError is raised.

        Returns a list of tuples (der, real_state, predicted_state) aggregated over all DERs and files.
        """
        aggregated_entries = []
        for dirpath, _, filenames in os.walk(root_directory):
            for filename in filenames:
                if filename == "simulation_results.csv":
                    file_path = os.path.join(dirpath, filename)
                    print(f"Processing file: {file_path}")
                    df = pd.read_csv(file_path)
                    # Determine not-important DERs based on previous row's P[MW] value.
                    failed_der = set()
                    not_important_der = set()
                    prev_row = None
                    for time_val, row in df.iterrows():
                        real_dict = KPICalculator.parse_failure_states(
                            row['CentralController: Real_failure_states'])
                        failed_der_now = set(real_dict.keys())
                        newly_failed_der = failed_der_now - failed_der
                        if prev_row is not None:
                            for der in newly_failed_der:
                                prev_p_mw = pd.to_numeric(prev_row.get(f'{der}: P[MW]', np.nan), errors='coerce')
                                if np.isclose(prev_p_mw, 0.0, atol=1e-6):
                                    not_important_der.add(der)
                        failed_der.update(failed_der_now)
                        prev_row = row

                    # Filter rows: Time is a multiple of 4 and <= 150.
                    df = df[df['Time'] % 4 == 0].copy()
                    df = df[df['Time'] <= 150]
                    cols_to_keep = ['Time', 'CentralController: Real_failure_states',
                                    'CentralController: Predicted_failure_states']
                    df = df[cols_to_keep]
                    df['CentralController: Predicted_failure_states'] = df[
                        'CentralController: Predicted_failure_states'].shift(-1)
                    df = df[df['CentralController: Predicted_failure_states'] != '{}']
                    df = df.dropna()
                    df = df[df['CentralController: Real_failure_states'] != df[
                        'CentralController: Real_failure_states'].shift(1)]
                    df.set_index('Time', inplace=True)

                    counted_ders = set()
                    for time_val, row in df.iterrows():
                        real_dict = KPICalculator.parse_failure_states(
                            row['CentralController: Real_failure_states'])
                        pred_dict = KPICalculator.parse_failure_states(
                            row['CentralController: Predicted_failure_states'])
                        if set(real_dict.keys()) != set(pred_dict.keys()):
                            raise ValueError(
                                f"Mismatch in DER keys at time {time_val} in file {file_path}:\n"
                                f"  Real keys: {sorted(real_dict.keys())}\n"
                                f"  Predicted keys: {sorted(pred_dict.keys())}"
                            )
                        for der in real_dict.keys():
                            if der not in counted_ders and der not in not_important_der:
                                aggregated_entries.append((der, real_dict[der], pred_dict[der]))
                                counted_ders.add(der)
        return aggregated_entries

    @staticmethod
    def build_global_confusion_matrix(aggregated_entries: list) -> pd.DataFrame:
        """
        Given a list of (der, real_state, predicted_state) tuples aggregated over all DERs and files,
        build and return a single confusion matrix DataFrame.
        Only the two allowed classes are considered: DEVICE_FAILURE and COMMUNICATION_FAILURE.
        """
        allowed_states = {"DEVICE_FAILURE", "RESPONSE_FAILURE", "REQUEST_FAILURE"}
        filtered_pairs = [
            (r.upper(), p.upper())
            for (_, r, p) in aggregated_entries
            if r.upper() in allowed_states and p.upper() in allowed_states
        ]
        if not filtered_pairs:
            return pd.DataFrame()
        real_series = pd.Series([r for r, _ in filtered_pairs], name="Real")
        pred_series = pd.Series([p for _, p in filtered_pairs], name="Predicted")
        matrix = pd.crosstab(real_series, pred_series)
        matrix = matrix.reindex(index=allowed_states, columns=allowed_states, fill_value=0)
        return matrix

    @staticmethod
    def report_wrong_predictions(aggregated_entries: list) -> dict:
        """
        Given a list of (der, real_state, predicted_state) tuples,
        return a dictionary mapping each DER (that appears with at least one wrong prediction)
        to a list of (real_state, predicted_state) tuples where the prediction was incorrect.
        """
        wrong = defaultdict(list)
        for der, real, pred in aggregated_entries:
            if real.upper() != pred.upper():
                wrong[der].append((real, pred))
        return dict(wrong)

    # --- New method to compute and write per-file confusion matrix results ---

    @classmethod
    def compute_and_write_confusion_matrices(cls, root_directory: str) -> None:
        """
        Walk through all simulation_results.csv files in the root_directory.
        For each file, compute its confusion matrix and write the results into
        the corresponding kpi_data_not_normalized.json file (located in the parent scenario folder).
        The confusion matrix is stored under a new key "confusion_matrix", merging with any existing KPI data.
        """
        for dirpath, _, filenames in os.walk(root_directory):
            for filename in filenames:
                if filename == "simulation_results.csv":
                    file_path = os.path.join(dirpath, filename)
                    print(f"Processing file: {file_path}")
                    cm = cls.compute_confusion_matrix_from_file(file_path)
                    # Determine scenario folder: assume that simulation_results.csv is under a "dataframes" folder.
                    scenario_folder = os.path.dirname(os.path.dirname(file_path))
                    json_file = os.path.join(scenario_folder, "kpi_data_not_normalized.json")

                    # Load existing KPI data if it exists; otherwise, use an empty dict.
                    if os.path.exists(json_file):
                        with open(json_file, "r") as f:
                            data = json.load(f)
                    else:
                        data = {}

                    # Add/update the confusion matrix results.
                    data["confusion_matrix"] = cm.to_dict() if not cm.empty else {}

                    # Write the merged data back to the JSON file.
                    with open(json_file, "w") as f:
                        json.dump(data, f, indent=4)
                    print(f"Wrote updated KPI data (with confusion matrix) to: {json_file}")

    @classmethod
    def compute_global_confusion_matrix(cls, root_directory: str) -> pd.DataFrame:
        """
        Process all simulation result files in the given root directory and compute one
        aggregated confusion matrix (over all DERs and files). Returns the aggregated confusion matrix DataFrame.
        """
        aggregated_entries = cls.process_confusion_files(root_directory)
        return cls.build_global_confusion_matrix(aggregated_entries)

def calculate_ISE(df: DataFrame) -> float:
    df[SimulatorAttributes.POI_TARGET_COLUMN] = df[SimulatorAttributes.POI_TARGET_COLUMN].shift(1)
    df["real_error"] = abs(
        df[SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN] - df[SimulatorAttributes.POI_TARGET_COLUMN]
    ) + 1
    df['squared_error'] = df['real_error'] ** 2
    return df['squared_error'].sum()

def calculate_IAE(df: DataFrame) -> float:
    df[SimulatorAttributes.POI_TARGET_COLUMN] = df[SimulatorAttributes.POI_TARGET_COLUMN].shift(1)
    df["real_abs_error"] = abs(
        df[SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN] - df[SimulatorAttributes.POI_TARGET_COLUMN]
    )
    return df['real_abs_error'].sum()


def fix_kpi_data(root_directory: str) -> None:
    """
    Walk through all simulation_results.csv files in the root_directory.
    For each file, compute its confusion matrix and write the results into
    the corresponding kpi_data_not_normalized.json file (located in the parent scenario folder).
    The confusion matrix is stored under a new key "confusion_matrix", merging with any existing KPI data.
    """
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == "simulation_results.csv":
                file_path = os.path.join(dirpath, filename)
                df = pd.read_csv(file_path)
                kpicalucator = KPICalculator(df)
                e_dev_not_normalized = kpicalucator.compute_E_dev(False)
                e_dev_elia_not_normalized = kpicalucator.compute_E_dev_elia(False)
                e_dev_normalized = kpicalucator.compute_E_dev(True)
                e_dev_elia_normalized = kpicalucator.compute_E_dev_elia(True)

                print(e_dev_normalized)
                print(e_dev_elia_normalized)
                print(e_dev_not_normalized)
                print(e_dev_elia_not_normalized)

                print(f"Processing file: {file_path}")
                # Determine scenario folder: assume that simulation_results.csv is under a "dataframes" folder.
                scenario_folder = os.path.dirname(os.path.dirname(file_path))
                json_file_1 = os.path.join(scenario_folder, "kpi_data_not_normalized.json")
                json_file_2 = os.path.join(scenario_folder, "kpi_data_normalized.json")

                # Load existing KPI data if it exists; otherwise, use an empty dict.
                if os.path.exists(json_file_1):
                    with open(json_file_1, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                data["E_dev"] = e_dev_not_normalized
                data["E_dev_elia"] = e_dev_elia_not_normalized

                # Write the merged data back to the JSON file.
                with open(json_file_1, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Wrote updated KPI data (with confusion matrix) to: {json_file_1}")

                # Load existing KPI data if it exists; otherwise, use an empty dict.
                if os.path.exists(json_file_2):
                    with open(json_file_2, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                data["E_dev"] = e_dev_normalized
                data["E_dev_elia"] = e_dev_elia_normalized
                """
                # Write the merged data back to the JSON file.
                with open(json_file_2, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Wrote updated KPI data (with confusion matrix) to: {json_file_2}")
                """


def add_energy_lost(root_directory: str) -> None:
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == "simulation_results.csv":
                file_path = os.path.join(dirpath, filename)
                df = pd.read_csv(file_path)

                energy_lost = sum(df['losses'] / 36000)


                # Determine scenario folder: assume that simulation_results.csv is under a "dataframes" folder.
                scenario_folder = os.path.dirname(os.path.dirname(file_path))
                json_file_1 = os.path.join(scenario_folder, "kpi_data_not_normalized.json")

                # Load existing KPI data if it exists; otherwise, use an empty dict.
                if os.path.exists(json_file_1):
                    with open(json_file_1, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                data["E_loss"] = energy_lost
                print(energy_lost)

                #Write the merged data back to the JSON file.
                with open(json_file_1, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Wrote updated KPI data (with confusion matrix) to: {json_file_1}")


def fix_e_dev_elia(root_directory: str) -> None:
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == "simulation_results.csv":
                file_path = os.path.join(dirpath, filename)
                df = pd.read_csv(file_path)

                kpicalucator = KPICalculator(df)
                e_dev_elia = kpicalucator.compute_E_dev_elia(False)


                # Determine scenario folder: assume that simulation_results.csv is under a "dataframes" folder.
                scenario_folder = os.path.dirname(os.path.dirname(file_path))
                json_file_1 = os.path.join(scenario_folder, "kpi_data_not_normalized.json")

                # Load existing KPI data if it exists; otherwise, use an empty dict.
                if os.path.exists(json_file_1):
                    with open(json_file_1, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                data["E_dev_elia"] = e_dev_elia


                #Write the merged data back to the JSON file.

                with open(json_file_1, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Wrote updated KPI data (with confusion matrix) to: {json_file_1}")


def fix_d_95_elia(root_directory: str) -> None:
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == "simulation_results.csv":
                file_path = os.path.join(dirpath, filename)
                df = pd.read_csv(file_path)

                kpicalucator = KPICalculator(df)
                d_95 = kpicalucator.compute_D_95_fraction(False)
                print(d_95)


                # Determine scenario folder: assume that simulation_results.csv is under a "dataframes" folder.
                scenario_folder = os.path.dirname(os.path.dirname(file_path))
                json_file_1 = os.path.join(scenario_folder, "kpi_data_not_normalized.json")

                # Load existing KPI data if it exists; otherwise, use an empty dict.
                if os.path.exists(json_file_1):
                    with open(json_file_1, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                data["D_95"] = d_95


                #Write the merged data back to the JSON file.

                with open(json_file_1, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Wrote updated KPI data: {json_file_1}")



def calcualte_charging_discharinging_power(root_directory):
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == "simulation_results.csv":
                file_path = os.path.join(dirpath, filename)
                df = pd.read_csv(file_path)

                failed_der = set()
                not_important_der = set()
                prev_row = None
                failed_charging = 0
                faild_discharing = 0
                failed_generation = 0
                for time_val, row in df.iterrows():
                    real_dict = KPICalculator.parse_failure_states(row['CentralController: Real_failure_states'])
                    failed_der_now = set(real_dict.keys())
                    newly_failed_der = failed_der_now - failed_der
                    if prev_row is not None:
                        for der in newly_failed_der:
                            prev_p_mw = pd.to_numeric(prev_row.get(f'{der}: P[MW]', np.nan), errors='coerce')
                            if real_dict[der] == 'DEVICE_FAILURE':
                                if 'Storage' in der:
                                    if prev_p_mw > 0:
                                        failed_charging += prev_p_mw
                                    else:
                                        faild_discharing += prev_p_mw
                                else:
                                    failed_generation += prev_p_mw

                    failed_der.update(failed_der_now)
                    prev_row = row

                print(f"Failed Charging: {failed_charging}")
                print(f"Failed Discharging: {faild_discharing}")
                print(f"Failed Generation: {failed_generation}")



                # Select storage-related columns
                df_storage = df.filter(like="Storage")  # Adjust if needed

                df_sgen = df.filter(like="StaticGen")  # Adjust if needed

                total_gen_power = df_sgen.sum().sum()

                # Calculate total charging power (sum of positive values)
                total_charging = df_storage[df_storage > 0].sum().sum()

                # Calculate total discharging power (sum of absolute negative values)
                total_discharging = abs(df_storage[df_storage < 0].sum().sum())

                # Print the results
                print(f"Total Charging Energy: {total_charging/36000}")
                print(f"Total Discharging Energy: {total_discharging/36000}")
                print(f"Total Generation Energy: {total_gen_power/36000}")

                """

                # Determine scenario folder: assume that simulation_results.csv is under a "dataframes" folder.
                scenario_folder = os.path.dirname(os.path.dirname(file_path))
                json_file_1 = os.path.join(scenario_folder, "kpi_data_not_normalized.json")

                # Load existing KPI data if it exists; otherwise, use an empty dict.
                if os.path.exists(json_file_1):
                    with open(json_file_1, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                data["discharging_power"] =
                data["charging_power"] =
                data["gen_power"] =


                #Write the merged data back to the JSON file.

                with open(json_file_1, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Wrote updated KPI data (with confusion matrix) to: {json_file_1}")
                
                """
