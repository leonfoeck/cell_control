# File: src/simulations/simulation_runner_main.py

"""
This module provides a high-level `SimulationRunner` class that orchestrates:
  1) Loading data and networks (via `DataLoader`)
  2) Selecting either a decentralized (PID-based) or centralized (DC-OPF-based) strategy
  3) Setting up and running the simulation using `SimulationManager`
  4) Documenting results (via `DataDocumenter`)
"""
import os
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import pandapower as pp
import simbench as sb

from src.analysis.calculate_base_values_of_grid import calculate_base_values
from src.config.scenario_config import ScenarioConfig
from src.simulations.strategies.centralized_strategy import CentralizedStrategy
from src.simulations.strategies.decentralized_strategy import DecentralizedStrategy
from src.simulations.strategies.manager import SimulationManager
from src.simulations.utils.simulator_attributes import SimulatorAttributes

from src.simulations.utils.data_loader import DataLoader
from src.simulations.utils.data_documenter import DataDocumenter


class SimulationRunner:
    """
    Orchestrates the entire simulation process:

      1) Loads or creates a pandapower network and optional profiles.
      2) Sets up the chosen control strategy (decentralized or centralized).
      3) Creates and configures a Mosaik-based SimulationManager.
      4) Runs the simulation and collects results.
      5) Documents results (CSV, KPI, plots) unless in tuning mode.
    """

    def __init__(
            self,
            benchmark: str,
            base_directory: str,
            generate_graphs: bool,
            save_parquet: bool,
            seed: Optional[int] = None,
            strategy: Optional[str] = None,
            failure_percent: Optional[int] = None,
            failure_type: Optional[str] = None,
            season: Optional[str] = None,
            scenario: Optional[int] = None,
            scenario_choser: Optional[str] = None,
            tuning: bool = False
    ) -> None:
        """
        Initialize the SimulationRunner, specifying the scenario, strategy, data usage,
        and whether we are in tuning mode.

        Args:
            strategy: A string indicating 'centralized' or 'decentralized' strategy.
            benchmark: A string indicating e.g. 'cigre' or 'simbench' for the network type.
            scenario: An integer scenario index for referencing scenario files.
            tuning: If True, indicates we run in 'tuning' mode and skip result documentation.
        """

        self.generate_graphs = generate_graphs
        self.save_parquet = save_parquet

        if tuning:
            self.scenario = ScenarioConfig(base_directory=base_directory, benchmark=benchmark, strategy="decentralized",
                                           tuning=tuning,
                                           scenario=scenario)
            strategy = "decentralized"
        else:
            if seed is not None:
                failure_dir = f"{base_directory}/scenarios/{benchmark}/failure_scenarios/{failure_percent}%_{failure_type}"
                os.makedirs(failure_dir, exist_ok=True)
                seed_file = f"{failure_dir}/{failure_percent}%_{failure_type}_{seed}.yaml"
                if not os.path.exists(seed_file):
                    if benchmark == 'cigre':
                        net_file = f"{base_directory}/data/benchmark_grids/cigre_mv_network_all_der.json"
                        net = pp.from_json(net_file)

                    else:
                        net_dir = f"{base_directory}/data/benchmark_grids/1-MV-urban--2-no_sw"
                        net = sb.csv2pp(net_dir)

                    failure_scenarios = self._create_random_failed_devices(net=net, failure_percent=failure_percent,
                                                                           failure_type=failure_type, seed=seed)
                    with open(seed_file, 'w') as file:
                        file.write("failures:\n")
                        for key, value in failure_scenarios.items():
                            file.write(f"  {key}:\n")
                            file.write(f"  - !tuple [{value['failure time']}, {value['failure type']}]\n")
                            file.write(f"  - !tuple [{value['recovery time']}, !DERState FULLY_FUNCTIONAL]\n")

            if benchmark == 'cigre':
                self.scenario = ScenarioConfig(
                    base_directory=base_directory,
                    strategy=strategy,
                    benchmark=benchmark,
                    scenario_choser=scenario_choser,
                    failure_percent=failure_percent,
                    failure_type=failure_type,
                    seed=seed
                )
            elif benchmark == 'simbench':
                self.scenario = ScenarioConfig(
                    base_directory=base_directory,
                    strategy=strategy,
                    benchmark=benchmark,
                    scenario_choser=scenario_choser,
                    failure_percent=failure_percent,
                    failure_type=failure_type,
                    season=season,
                    seed=seed
                )

        self.strategy = strategy.lower()
        self.benchmark = benchmark.lower()
        self.data_loader = DataLoader(base_directory=base_directory)
        self.data_documenter = DataDocumenter(
            base_output_dir=base_directory,
            strategy=strategy,
            benchmark=benchmark,
            failure_percent=failure_percent,
            failure_type=failure_type,
            season=season,
            seed=seed
        )
        self.tuning = tuning

    def run_simulation(
            self,
            pid_gains: Optional[List[float]] = None,
            scenario_choser: Optional[str] = None
    ) -> pd.DataFrame:
        """
        The main simulation entry point. Follows these steps:
          1) Load network & profiles (via DataLoader).
          2) Select the control strategy (decentralized or centralized).
          3) Build a Mosaik SimulationManager and run the simulation.
          4) Optionally document results.
          5) Return a DataFrame with the results.

        Args:
            pid_gains: Optional PID gains if using the decentralized strategy.

        Returns:
            A pandas DataFrame of simulation results.
        """
        # 1) Extract scenario parameters
        time_steps_in_seconds = self.scenario.get("time_steps")
        time_resolution = self.scenario.get("time_resolution", 0.1)
        step_sizes = {
            sim_key: round(sec / time_resolution)
            for sim_key, sec in time_steps_in_seconds.items()
        }
        min_step_size = min(step_sizes.values())

        # Build a core sim_config with Grid, AFRR, and Output simulators
        sim_config_main = self._build_core_sim_config(step_sizes, min_step_size)
        net, profiles, time_offset_for_profiles, simulation_duration_in_seconds = self._load_network_and_profiles()

        # Build aFRR setpoint data
        if self.scenario.get("afrr_setpoints") is not None:
            afrr_setpoints = self.scenario.get("afrr_setpoints")
            base_values_grid = self.scenario.get("base_values_grid")
            pos_afrr_demand = self.scenario.get("pos_afrr_demand")
            neg_afrr_demand = self.scenario.get("neg_afrr_demand")
        else:
            if self.benchmark == "cigre":
                start_time = datetime(2024, 1, 2, 9, 0, 0)
                end_time = start_time + pd.Timedelta(seconds=simulation_duration_in_seconds)
                afrr_setpoints, base_values_grid, neg_afrr_demand, pos_afrr_demand = self._build_afrr_setpoint_data(
                    net=net, start_time=start_time, s_nom=self.scenario.get("s_nom"),
                    end_time=end_time)
            elif self.benchmark == "simbench":
                start_time = self.scenario.get("start_time")
                end_time = self.scenario.get("end_time")
                afrr_setpoints, base_values_grid, neg_afrr_demand, pos_afrr_demand = self._build_afrr_setpoint_data(
                    net=net, start_time=start_time, s_nom=self.scenario.get("s_nom"),
                    end_time=end_time, profiles=profiles,
                    offset=time_offset_for_profiles)

        # Extend sim_config if strategy is decentralized or centralized
        if self.strategy == "decentralized":
            self._extend_sim_config_decentralized(sim_config_main, step_sizes)
            if pid_gains is None:
                pid_gains = self.scenario.get("pid_gains", [0.5, 0.1, 0.05])
            power_change_control = self.scenario.get("power_change_control", True)
            pid_gains_storages, pid_gains_sgens = \
                self._distribute_tuning_parameters_proportional_to_nominal_power(
                    net, pid_gains
                )
            use_ramp_rate = self.scenario.get("use_ramp_rate", False)
            strategy_obj = DecentralizedStrategy()
            strategy_kwargs = {
                "pid_gains_sgen": pid_gains_sgens,
                "pid_gains_storage": pid_gains_storages,
                "power_change_control": power_change_control,
                "use_ramp_rate": use_ramp_rate,
                "s_nom": self.scenario.get("s_nom", )
            }
        elif self.strategy == "centralized":
            self._extend_sim_config_centralized(sim_config_main, step_sizes)
            use_failures_in_dcopf = self.scenario.get("use_failures_in_dcopf", True)
            objective_function = self.scenario.get("objective_function")
            strategy_obj = CentralizedStrategy()
            strategy_kwargs = {
                "include_failures_in_dcopf": use_failures_in_dcopf,
                "objective_function": objective_function,
                "gamma": self.scenario.get("gamma"),
                "scenario_choser": scenario_choser
            }
        else:
            raise ValueError(f"Unknown strategy '{self.strategy}'.")

        # Additional scenario parameters
        efficient = self.scenario.get("efficient", True)
        failures = self.scenario.get("failures", None)

        # 2) Create SimulationManager & run
        manager = SimulationManager(
            time_resolution=time_resolution,
            sim_config=sim_config_main
        )

        data = manager.run_simulation(
            strategy=strategy_obj,
            net=net,
            end_time_in_seconds=simulation_duration_in_seconds,
            afrr_setpoints=afrr_setpoints,
            der_states=failures,
            profile_data=(profiles, time_offset_for_profiles),
            efficient=efficient,
            base_values_grid=base_values_grid,
            **strategy_kwargs
        )

        # 3) Document results if not tuning
        if not self.tuning:
            self.data_documenter.document_simulation_data(data=data, scenario_info=self.scenario,
                                                          afrr_setpoints=afrr_setpoints,
                                                          scenario_choser=scenario_choser,
                                                          generate_graphs=self.generate_graphs, save_parquet=self.save_parquet)

        return data

    def get_scenario(self) -> ScenarioConfig:
        """
        Get the loaded scenario parameters as a ScenarioConfig object.

        Returns:
            The `ScenarioConfig` used by this SimulationRunner.
        """
        return self.scenario

    # -------------------------------------------------------------------------
    #  Private helper methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _build_core_sim_config(
            step_sizes: Dict[str, int],
            min_step_size: int
    ) -> Dict[str, Any]:
        """
        Construct the core Mosaik sim_config dict with Grid, aFRR, and Output simulators.

        Args:
            step_sizes: A dict of {simulator_key: step_size_in_mosaik_steps}.
            min_step_size: The minimum step size among all simulators.

        Returns:
            A dictionary describing the core simulator configuration.
        """
        return {
            SimulatorAttributes.GRID_SIM_ID: {
                "runner": "python",
                "path": "src.simulations.simulators.grid_simulator:GridSimulator",
                "step_size": step_sizes["grid"],
            },
            SimulatorAttributes.AFRR_TARGET_SIM_ID: {
                "runner": "python",
                "path": "src.simulations.simulators.afrr_target_simulator:AFRRTargetSimulator",
                "step_size": step_sizes["afrr"],
            },
            SimulatorAttributes.OUTPUT_SIM_ID: {
                "runner": "python",
                "path": "mosaik.basic_simulators.output_simulator:OutputSimulator",
                "step_size": min_step_size,
            },
            SimulatorAttributes.FAILURE_SIM_ID: {
                "runner": "python",
                "path": "src.simulations.simulators.failure_simulator:FailureSimulator",
                "step_size": step_sizes["failure"],
            },
        }

    def _create_random_failed_devices(self, net: pp.pandapowerNet, failure_percent: int, failure_type: str,
                                      seed: int) -> dict[str, dict[str, Any]]:
        sum_nominal_power = net.sgen["sn_mva"].sum() + net.storage["sn_mva"].sum()
        nominal_power_failing = sum_nominal_power * failure_percent / 100
        failing_der = {}
        for index, row in net.sgen.iterrows():
            failing_der[f"StaticGen-{index}"] = row["sn_mva"]
        for index, row in net.storage.iterrows():
            failing_der[f"Storage-{index}"] = row["sn_mva"]
        failure_scenarios = {}
        existing_der = set(failing_der.keys())
        random.seed(int(seed))
        total_nominal_power_failing = 0
        device_power_failed = 0
        response_power_failed = 0
        request_power_failed = 0
        chosen_der = set()
        while True:
            viable_der = []
            missing_nominal_power = nominal_power_failing - total_nominal_power_failing
            for eid, nominal_power in failing_der.items():
                if eid in existing_der and nominal_power <= missing_nominal_power:
                    viable_der.append(eid)
            if len(viable_der) == 0:
                break
            choice = random.choice(viable_der)
            if "mixed" in failure_type:
                random_type = random.choice(
                    ["!DERState REQUEST_FAILURE", "!DERState RESPONSE_FAILURE", "!DERState DEVICE_FAILURE"])
                if random_type == "!DERState REQUEST_FAILURE" and request_power_failed >= nominal_power_failing / 4:
                    random_type = random.choice(["!DERState RESPONSE_FAILURE", "!DERState DEVICE_FAILURE"])
                    if random_type == "!DERState RESPONSE_FAILURE" and response_power_failed >= nominal_power_failing / 4:
                        random_type = "!DERState DEVICE_FAILURE"
                    elif random_type == "!DERState DEVICE_FAILURE" and device_power_failed >= nominal_power_failing / 2:
                        random_type = "!DERState RESPONSE_FAILURE"
                elif random_type == "!DERState RESPONSE_FAILURE" and response_power_failed >= nominal_power_failing / 4:
                    random_type = random.choice(["!DERState REQUEST_FAILURE", "!DERState DEVICE_FAILURE"])
                    if random_type == "!DERState REQUEST_FAILURE" and request_power_failed >= nominal_power_failing / 4:
                        random_type = "!DERState DEVICE_FAILURE"
                    elif random_type == "!DERState DEVICE_FAILURE" and device_power_failed >= nominal_power_failing / 2:
                        random_type = "!DERState REQUEST_FAILURE"
                elif random_type == "!DERState DEVICE_FAILURE" and device_power_failed >= nominal_power_failing / 2:
                    random_type = random.choice(["!DERState REQUEST_FAILURE", "!DERState RESPONSE_FAILURE"])
                    if random_type == "!DERState REQUEST_FAILURE" and request_power_failed >= nominal_power_failing / 4:
                        random_type = "!DERState RESPONSE_FAILURE"
                    elif random_type == "!DERState RESPONSE_FAILURE" and response_power_failed >= nominal_power_failing / 4:
                        random_type = "!DERState REQUEST_FAILURE"

                if random_type == "!DERState REQUEST_FAILURE":
                    request_power_failed += failing_der[choice]
                elif random_type == "!DERState RESPONSE_FAILURE":
                    response_power_failed += failing_der[choice]
                else:
                    device_power_failed += failing_der[choice]
            elif "device" in failure_type:
                random_type = "!DERState DEVICE_FAILURE"
            elif "comm" in failure_type:
                random_type = random.choice(["!DERState REQUEST_FAILURE", "!DERState RESPONSE_FAILURE"])
                if random_type == "!DERState REQUEST_FAILURE" and request_power_failed >= nominal_power_failing / 2:
                    random_type = "!DERState RESPONSE_FAILURE"
                elif random_type == "!DERState RESPONSE_FAILURE" and response_power_failed >= nominal_power_failing / 2:
                    random_type = "!DERState REQUEST_FAILURE"

                if random_type == "!DERState REQUEST_FAILURE":
                    request_power_failed += failing_der[choice]
                else:
                    response_power_failed += failing_der[choice]

            if "distributed" in failure_type:
                random_fail = random.choice(np.arange(8, 49, 4))
                random_fail += 0.1
                random_recovery = random.choice(np.arange(80, 131))
            else:
                random_fail = 8.1
                random_recovery = 80

            existing_der.remove(choice)
            chosen_der.add(choice)
            total_nominal_power_failing += failing_der[choice]

            failure_scenarios[choice] = {"failure type": random_type, "failure time": random_fail,
                                         "recovery time": random_recovery}

        return failure_scenarios

    def _load_network_and_profiles(
            self
    ) -> Tuple[pp.pandapowerNet, Any, int, int]:
        """
        Load or create a pandapower network and associated profiles based on
        the scenario settings (benchmark, net_file, etc.).

        Returns:
            A tuple containing:
              1) The pandapowerNet
              2) Profiles or None
              3) The time offset for profiles (int)
              4) The total simulation duration in seconds
        """
        net_file = self.scenario.get("net_file")
        if self.benchmark == "cigre":
            simulation_duration_in_seconds = self.scenario.get("duration", 0)
            net, profiles = self.data_loader.load_network_and_profiles(
                self.benchmark, net_file, None
            )
            time_offset_for_profiles = 0
        elif self.benchmark == "simbench":
            simbench_code = self.scenario.get("simbench_code", "1-MV-urban--0-sw")
            start_time_of_profiles = self.scenario.get("start_time_of_profiles")
            start_time = self.scenario.get("start_time")
            end_time = self.scenario.get("end_time")
            time_offset_for_profiles, simulation_duration_in_seconds = \
                self._calculate_profile_offset_and_duration_for_simbench(
                    start_time, end_time, start_time_of_profiles
                )
            net, profiles = self.data_loader.load_network_and_profiles(
                self.benchmark, net_file, simbench_code
            )
        else:
            raise ValueError(f"Unknown benchmark: '{self.benchmark}'.")

        return net, profiles, time_offset_for_profiles, simulation_duration_in_seconds

    def _build_afrr_setpoint_data(
            self, net: pp.pandapowerNet, start_time: datetime, end_time: datetime, s_nom: float,
            profiles: Optional[Dict] = None,
            offset: Optional[int] = 0
    ) -> tuple[list[float | Any] | list[float], Any, Any, Any]:
        """
        Construct the dictionary describing aFRR setpoint usage, either from an
        external file or a default approach.

        Returns:
            A dictionary specifying base_value_of_grid_in_mw, power_range_of_grid_in_mw,
            and possibly aFRR setpoints or a 'keep_afrr_signal_steady' boolean.
        """
        base_values_grid, neg_afrr_demands, pos_afrr_demands = calculate_base_values(net, start_time, end_time, s_nom,
                                                                                     profiles, offset)
        keep_afrr_signal_steady = self.scenario.get("keep_afrr_signal_steady", False)
        afrr_percentage_setpoints = self.data_loader.load_afrr_data(start_time, end_time)
        i = 0
        afrr_set_points = []
        for seconds in range(len(afrr_percentage_setpoints) - 1):
            if seconds % 225 == 0 and seconds != 0 and self.benchmark == 'simbench':
                i += 1
            if afrr_percentage_setpoints[seconds] > 0:
                afrr_signal = afrr_percentage_setpoints[seconds] * pos_afrr_demands[i]
            else:
                afrr_signal = afrr_percentage_setpoints[seconds] * neg_afrr_demands[i]
            afrr_set_points.append(afrr_signal)

        if keep_afrr_signal_steady:
            afrr_set_points = [afrr_set_points[0]] * len(afrr_set_points)
        else:
            if len(afrr_set_points) > 0:
                afrr_set_points = [0.0] + afrr_set_points[:-1]

        return afrr_set_points, base_values_grid, neg_afrr_demands, pos_afrr_demands

    @staticmethod
    def _extend_sim_config_decentralized(
            sim_config_main: Dict[str, Any],
            step_sizes: Dict[str, int]
    ) -> None:
        """
        Extend the core sim_config with decentralized (PID-based) components
        like sign switchers, PID simulators, etc.
        """
        sim_config_decentralized = {
            SimulatorAttributes.LIMIT_SIGN_SWITCHER_ID: {
                "runner": "python",
                "path": "src.simulations.simulators.limit_sign_switcher_simulator:LimitSignSwitcher",
                "step_size": step_sizes["limit_sign_switcher"],
            },
            SimulatorAttributes.POWER_CHANGE_SIGN_SWITCHER_ID: {
                "runner": "python",
                "path": "src.simulations.simulators.power_change_sign_switcher_simulator:PowerChangeSignSwitcher",
                "step_size": step_sizes["power_change_sign_switcher"],
            },
            SimulatorAttributes.PID_SIM_ID: {
                "runner": "python",
                "path": "src.simulations.simulators.pid_controller_simulator:PIDControllerSimulator",
                "step_size": step_sizes["pid"],
            },
        }
        sim_config_main.update(sim_config_decentralized)

    @staticmethod
    def _extend_sim_config_centralized(
            sim_config_main: Dict[str, Any],
            step_sizes: Dict[str, int]
    ) -> None:
        """
        Extend the core sim_config with centralized (DC-OPF) components,
        specifically the CentralControllerSimulator.
        """
        sim_config_centralized = {
            SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL: {
                "runner": "python",
                "path": "src.simulations.simulators.central_controller_simulator:CentralControllerSimulator",
                "step_size": step_sizes["central_controller"],
            }
        }
        sim_config_main.update(sim_config_centralized)

    @staticmethod
    def _distribute_tuning_parameters_proportional_to_nominal_power(
            net: pp.pandapowerNet,
            pid_gains: List[float]
    ) -> Tuple[
        List[Tuple[float, float, float]],
        List[Tuple[float, float, float]]
    ]:
        """
        Distribute the given PID gains proportionally according to each DER's
        nominal power rating (sn_mva). This helps scale the gains for storages
        and sgens that have different capacities.

        Args:
            net: The pandapower network with sgen/storage elements.
            pid_gains: A list [Kp, Ki, Kd] of base gains.

        Returns:
            A tuple of two lists (storages_pid, sgens_pid), each containing
            (Kp_scaled, Ki_scaled, Kd_scaled) for every storage/sgen in the net.
        """
        total_power = 0.0
        for _, storage in net.storage.iterrows():
            total_power += storage.sn_mva
        for _, sgen in net.sgen.iterrows():
            total_power += sgen.sn_mva

        if total_power == 0:
            # If no DER capacity is found, default to uniform gains
            storages_equal = [
                (pid_gains[0], pid_gains[1], pid_gains[2])
                for _ in net.storage.index
            ]
            sgens_equal = [
                (pid_gains[0], pid_gains[1], pid_gains[2])
                for _ in net.sgen.index
            ]
            return storages_equal, sgens_equal

        storages_pid = []
        for _, storage in net.storage.iterrows():
            ratio = storage.sn_mva / total_power
            storages_pid.append((
                pid_gains[0] * ratio,
                pid_gains[1] * ratio,
                pid_gains[2] * ratio
            ))

        sgens_pid = []
        for _, sgen in net.sgen.iterrows():
            ratio = sgen.sn_mva / total_power
            sgens_pid.append((
                pid_gains[0] * ratio,
                pid_gains[1] * ratio,
                pid_gains[2] * ratio
            ))

        return storages_pid, sgens_pid

    @staticmethod
    def _calculate_profile_offset_and_duration_for_simbench(
            start_time: Optional[str],
            end_time: Optional[str],
            start_time_of_profiles: Optional[str]
    ) -> Tuple[float, int]:
        """
        For simbench-based networks, calculate the time offset for applying profiles
        and the total simulation duration in seconds.

        Args:
            start_time: The scenario's start time (str or datetime-like).
            end_time: The scenario's end time (str or datetime-like).
            start_time_of_profiles: The baseline start time for the simbench profiles.

        Returns:
            A tuple (time_offset_for_profiles, sim_duration_in_seconds).
        """
        st_dt = pd.to_datetime(start_time)
        et_dt = pd.to_datetime(end_time)
        prof_dt = pd.to_datetime(start_time_of_profiles)
        time_offset_for_profiles = (st_dt - prof_dt).total_seconds() / (60 * 15)  # Steps in 15-min increments
        sim_duration_in_seconds = int((et_dt - st_dt).total_seconds())
        return time_offset_for_profiles, sim_duration_in_seconds
