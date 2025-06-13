# File: src/simulations/utils/data_loader.py

"""
This module provides a `DataLoader` class responsible for loading power system networks
and associated data required for simulations. It supports both CIGRE and SimBench benchmarks,
handles profile data, aFRR setpoints, and ensures the network is correctly configured.
"""
import os

import logging

import pandas as pd
import pandapower as pp
import pandapower.networks as pn
import simbench as sb
from typing import Dict, List, Optional, Tuple, Union
from pandapower import pandapowerNet
from datetime import datetime, timedelta

from src.simulations.utils.net_checker import check_for_correct_values_and_add_missing_values

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles the loading of power system networks (SimBench or CIGRE), profiles, aFRR data,
    and performs necessary preprocessing steps such as validating and resetting the grid.
    """

    def __init__(self, base_directory:str):
        self.base_directory = base_directory

    def load_network_and_profiles(
        self,
        benchmark: str,
        net_file: Optional[str] = None,
        simbench_code: Optional[str] = None,
    ) -> Tuple[pandapowerNet, Optional[Dict[Tuple[str, str], pd.DataFrame]]]:
        """
        Load a power system network and its associated profiles based on the specified benchmark.

        Args:
            benchmark (str): The benchmark type ('cigre' or 'simbench').
            net_file (Optional[str]): Path to a network file. If None, a default network is loaded.
            simbench_code (Optional[str]): Specific SimBench network code (required if benchmark is 'simbench').

        Returns:
            Tuple[pandapowerNet, Optional[Dict[Tuple[str, str], pd.DataFrame]]]:
                - The loaded pandapower network.
                - A dictionary of profiles if applicable, otherwise None.

        Raises:
            ValueError: If an unsupported benchmark is provided or required parameters are missing.
        """
        if benchmark.lower() == "cigre":
            net = self._load_cigre_network(net_file)
            profiles = None
        elif benchmark.lower() == "simbench":
            if simbench_code is None:
                raise ValueError("simbench_code must be provided for SimBench benchmark.")
            net, profiles = self._load_simbench_network(net_file, simbench_code)
        else:
            raise ValueError(f"Unsupported benchmark type: '{benchmark}'. Supported types are 'cigre' and 'simbench'.")

        # Validate and preprocess the network
        check_for_correct_values_and_add_missing_values(net)

        return net, profiles

    @staticmethod
    def _load_cigre_network(net_file: Optional[str] = None) -> pandapowerNet:
        """
        Load a CIGRE medium-voltage network from a file or use the default CIGRE MV network with DERs.

        Args:
            net_file (Optional[str]): Path to a JSON file containing the network data.
                                       If None, the default CIGRE MV network with DERs is loaded.

        Returns:
            pandapowerNet: The loaded pandapower network.

        Raises:
            FileNotFoundError: If the provided net_file does not exist.
            ValueError: If the net_file is provided but cannot be parsed.
        """
        if net_file is None:
            logger.info("Loading default CIGRE medium-voltage network with DERs.")
            return pn.create_cigre_network_mv(with_der="all")
        else:
            if not os.path.isfile(net_file):
                raise FileNotFoundError(f"Network file '{net_file}' does not exist.")
            try:
                logger.info(f"Loading CIGRE network from file: {net_file}")
                return pp.from_json(net_file)
            except Exception as e:
                raise ValueError(f"Failed to load CIGRE network from '{net_file}': {e}")

    @staticmethod
    def _load_simbench_network(net_dir: Optional[str] = None, simbench_code: Optional[str] = None
    ) -> Tuple[pandapowerNet, Dict[Tuple[str, str], pd.DataFrame]]:
        """
        Load a SimBench network and its associated profiles.

        Args:
            net_dir (Optional[str]): Path to a directory containing all csv files with the network data.
                                       If None, a default SimBench network is loaded based on simbench_code.
            simbench_code (Optional[str]): Specific SimBench network code (e.g., '1-MV-urban--0-sw').

        Returns:
            Tuple[pandapowerNet, Dict[Tuple[str, str], pd.DataFrame]]:
                - The loaded pandapower network.
                - A dictionary of profiles keyed by (element_type, element_id).

        Raises:
            FileNotFoundError: If the provided net_file does not exist.
            ValueError: If the simbench_code is invalid or network loading fails.
        """
        if net_dir is None:
            if simbench_code is None:
                raise ValueError("simbench_code must be provided if net_dir is not specified.")
            logger.info(f"Loading SimBench network with code: {simbench_code}")
            try:
                net, profiles = sb.get_simbench_net(simbench_code)
            except Exception as e:
                raise ValueError(f"Failed to load SimBench network with code '{simbench_code}': {e}")
        else:
            if not os.path.isdir(net_dir):
                raise FileNotFoundError(f"SimBench network directory '{net_dir}' does not exist.")
            logger.info(f"Loading SimBench network from CSV directory: {net_dir}")
            try:
                net = sb.csv2pp(net_dir)
                profiles_all = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
                # Filter out empty DataFrames and structure profiles as {(type, id): DataFrame}
                profiles = {
                    (elm, col): df
                    for (elm, col), df in profiles_all.items()
                    if not df.empty
                }
            except Exception as e:
                raise ValueError(f"Failed to load SimBench network from '{net_dir}': {e}")

        return net, profiles

    def load_afrr_data(
            self, start_time: Union[datetime, int], end_time: Union[datetime, int]
    ) -> List[float]:
        """
        Load aFRR setpoint data from a CSV file and slice it based on a full datetime range.

        The CSV file is assumed to have a 'timestamp' column that is converted to a datetime index.
        The filtering is done using the provided start_time and end_time, where both date and time matter.

        Args:
            start_time (Union[datetime, int]): The simulation start time.
                If a datetime is provided, it is used directly.
                If an int is provided, it is assumed to be a UNIX timestamp in seconds.
            end_time (Union[datetime, int]): The simulation end time.
                If a datetime is provided, it is used directly.
                If an int is provided, it is assumed to be a UNIX timestamp in seconds.

        Returns:
            List[float]: A list of aFRR setpoint values within the specified datetime range.

        Raises:
            FileNotFoundError: If the aFRR data file does not exist.
            ValueError: If the CSV cannot be parsed or required columns are missing.
        """
        afrr_file_path = os.path.join(
            self.base_directory,
            "data",
            "aFRR",
            "afrr_setpoints_percentage_2024.csv",
        )
        if not os.path.isfile(afrr_file_path):
            raise FileNotFoundError(f"aFRR data file '{afrr_file_path}' does not exist.")

        try:
            logger.info(f"Loading aFRR data from: {afrr_file_path}")
            # Read the CSV file with 'timestamp' as the index
            df = pd.read_csv(afrr_file_path, index_col="timestamp")
            # Convert the index to datetime objects
            df.index = pd.to_datetime(df.index)

            afrr_column = "GERMANY_aFRR_SETPOINT_[MW]"
            if afrr_column not in df.columns:
                raise ValueError(f"Column '{afrr_column}' not found in aFRR data file.")

            # Convert start_time and end_time to datetime objects if necessary
            if isinstance(start_time, datetime):
                start_dt = start_time
            else:
                start_dt = datetime.fromtimestamp(start_time)

            if isinstance(end_time, datetime):
                end_dt = end_time
            else:
                end_dt = datetime.fromtimestamp(end_time)

            start_dt = start_dt.replace(year=2024)
            end_dt = end_dt.replace(year=2024)

            # Round up end_dt to the next 15-minute timeslot
            end_dt = self._round_up_to_next_quarter(end_dt)

            # Filter the DataFrame to include only rows within the given datetime range.
            # Both the date and time are taken into account.
            mask = (df.index >= start_dt) & (df.index <= end_dt)
            df_filtered = df.loc[mask]

            afrr_setpoints = df_filtered[afrr_column].to_numpy().tolist()
            logger.debug(f"Loaded aFRR setpoints from {start_dt} to {end_dt}, total entries: {len(afrr_setpoints)}")
            return afrr_setpoints

        except Exception as e:
            raise ValueError(f"Failed to load or process aFRR data: {e}")

    @staticmethod
    def _round_up_to_next_quarter(dt: datetime) -> datetime:
        """
        Round a datetime up to the next 15-minute timeslot, taking into account seconds and microseconds.

        If the provided datetime already falls exactly on a 15-minute boundary (with 0 seconds and 0 microseconds),
        it is returned unchanged. Otherwise, it is rounded up to the next quarter.

        Args:
            dt (datetime): The datetime to round.

        Returns:
            datetime: The rounded datetime.
        """
        # Check if dt is exactly on a quarter (i.e. minutes divisible by 15 and no seconds or microseconds)
        if dt.minute % 15 == 0 and dt.second == 0 and dt.microsecond == 0:
            return dt

        # Calculate the elapsed time within the current quarter.
        elapsed = timedelta(
            minutes=dt.minute % 15, seconds=dt.second, microseconds=dt.microsecond
        )
        # The full quarter duration is 15 minutes.
        quarter_duration = timedelta(minutes=15)
        # Compute the remaining time until the next quarter.
        remaining = quarter_duration - elapsed
        return dt + remaining

    @staticmethod
    def _datetime_to_seconds(dt: datetime) -> int:
        """
        Convert a datetime object to seconds since midnight.

        Args:
            dt (datetime): The datetime to convert.

        Returns:
            int: The number of seconds since midnight.
        """
        return dt.hour * 3600 + dt.minute * 60 + dt.second
