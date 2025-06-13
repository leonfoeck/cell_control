# File: src/simulations/strategies/manager.py

"""
This module defines a `SimulationManager` class that orchestrates both
centralized and decentralized strategies for Mosaik-based simulations.
It creates the main simulators for the grid, aFRR targets, and outputs,
then delegates the setup of controllers to the chosen strategy. Finally,
it collects simulation results and returns them as a pandas DataFrame.
"""

from typing import Any, Dict, List, Optional, Tuple

import mosaik
import pandas as pd
import pandapower as pp
from pandas import DataFrame

from src.simulations.strategies.base_strategy import BaseControlStrategy
from src.simulations.strategies.decentralized_strategy import DecentralizedStrategy
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class SimulationManager:
    """
    A unified manager that can handle both decentralized (PID-based) and
    centralized (DC-OPF) strategies. It coordinates:

      1) Creation of Mosaik simulators for the grid, aFRR targets, and output.
      2) Delegation of grid/controller setup to a chosen `BaseControlStrategy`.
      3) Data collection from the simulation.
      4) Execution and final transformation of results into a DataFrame.
    """

    def __init__(
            self,
            time_resolution: float,
            sim_config: Dict[str, Any]
    ) -> None:
        """
        Initialize the SimulationManager, storing simulation configuration
        and building a Mosaik `World` with the core simulators.

        Args:
            time_resolution: The simulation's time resolution (seconds per step).
            sim_config: A dictionary specifying each simulator's runner/path/step_size.
        """
        self.time_resolution = time_resolution
        self.step_sizes: Dict[str, int] = {}
        simulators: Dict[str, Dict[str, str]] = {}

        # Extract runner info & step sizes from sim_config
        for sim_id, sim_info in sim_config.items():
            simulators[sim_id] = {sim_info["runner"]: sim_info["path"]}
            self.step_sizes[sim_id] = sim_info["step_size"]

        # Create the Mosaik world
        self.world = mosaik.World(simulators, time_resolution=self.time_resolution)

        # Start the core simulators: Grid, aFRR target, and Output
        self._start_main_simulators()

    def _start_main_simulators(self) -> None:
        """
        Start the primary simulators shared by all strategies:
          - Grid simulator
          - aFRR target simulator
          - Output simulator (for data collection)
        """
        step_size_afrr = self.step_sizes[SimulatorAttributes.AFRR_TARGET_SIM_ID]
        step_size_grid = self.step_sizes[SimulatorAttributes.GRID_SIM_ID]

        self.pp_sim = self.world.start(
            SimulatorAttributes.GRID_SIM_ID, step_size=step_size_grid
        )
        self.afrr_target_sim = self.world.start(
            SimulatorAttributes.AFRR_TARGET_SIM_ID, step_size=step_size_afrr
        )
        self.output_sim = self.world.start(SimulatorAttributes.OUTPUT_SIM_ID)

    def run_simulation(
            self,
            strategy: BaseControlStrategy,
            net: pp.pandapowerNet,
            end_time_in_seconds: int,
            afrr_setpoints: List[float],
            base_values_grid: List[float],
            der_states: Optional[Dict[str, List[Tuple[float, Any]]]] = None,
            profile_data: Optional[Tuple[Dict[Tuple[str, str], DataFrame], int]] = None,
            efficient: bool = False,
            **strategy_kwargs: Any
    ) -> pd.DataFrame:
        """
        Execute the Mosaik simulation with the specified strategy and parameters.

        Steps:
          1) Create the grid entity & aFRR target.
          2) Identify all sgens and storages from the grid entity.
          3) Have the strategy create control simulators and gather references.
          4) Connect everything (controllers, grid, target) via Mosaik.
          5) Collect data from the simulation into an internal dictionary.
          6) Run the world until the desired end time.
          7) Convert collected data to a DataFrame and return it.

        Args:
            strategy: A `BaseControlStrategy` instance (e.g., centralized or decentralized).
            net: The pandapower network.
            end_time_in_seconds: The total simulation runtime in real-world seconds.
            afrr_setpoints: List of aFRR setpoints to be used by the aFRR target.
            der_states: Optional dictionary describing DER failure states.
            profile_data: Optional (profile_dict, time_offset) for loading generation profiles.
            efficient: If True, skip detailed DER power collection (to save overhead).
            **strategy_kwargs: Additional arguments passed to the strategy.

        Returns:
            A pandas DataFrame containing simulation results.
        """
        # 1) Create the grid entity
        grid_entity = strategy.create_grid_entity(grid_sim=self.pp_sim, net=net, profile_data=profile_data,
                                                  base_values_grid=base_values_grid, **strategy_kwargs)

        strategy_kwargs["base_values_grid"] = base_values_grid  # Pass along if needed by the strategy
        if profile_data[0] is not None:
            strategy_kwargs["profile_data"] = profile_data  # Pass along if needed by the strategy

        # Identify the external grid child, if any
        ext_grid = [
            child for child in grid_entity.children
            if SimulatorAttributes.EXTERNAL_GRID_ID in child.eid
        ]
        strategy_kwargs["grid_entity"] = grid_entity  # Pass along if needed by the strategy

        # 2) Create aFRR target
        end_time = round(end_time_in_seconds / self.time_resolution)
        afrr_target = self.afrr_target_sim.aFRRTargetSimulator(afrr_setpoints=afrr_setpoints)

        # 3) Identify sgens & storages
        sgens = [
            child for child in grid_entity.children
            if SimulatorAttributes.STATIC_GEN_ID in child.eid
        ]
        storages = [
            child for child in grid_entity.children
            if SimulatorAttributes.STORAGE_ID in child.eid
        ]

        loads = [
            child for child in grid_entity.children
            if SimulatorAttributes.LOAD_MODEL_STR in child.eid
        ]

        buses_grid = [child for child in grid_entity.children if "Bus" in child.eid]

        lines_grid = [child for child in grid_entity.children if "Line" in child.eid]

        trafos_grid = [child for child in grid_entity.children if "Trafo" in child.eid]

        # 4) Use the strategy to create controllers
        controllers = strategy.create_controllers(
            world=self.world,
            net=net,
            sgens=sgens,
            storages=storages,
            der_states=der_states,
            time_resolution=self.time_resolution,
            step_sizes=self.step_sizes,
            **strategy_kwargs
        )

        controllers["buses_grid"] = buses_grid
        controllers["lines_grid"] = lines_grid
        controllers["trafos_grid"] = trafos_grid
        output_entity = self.output_sim.Dict()
        # 5) Connect the controllers
        strategy.connect_controllers(
            world=self.world,
            grid=grid_entity,
            controllers=controllers,
            sgens=sgens,
            storages=storages,
            ext_grid=ext_grid,
            afrr_target=afrr_target,
            output_entity=output_entity,
        )

        # 6) Collect data
        collected_data_dict = self._collect_data(
            grid=grid_entity,
            afrr_target=afrr_target,
            ext_grid=ext_grid,
            sgens=sgens,
            loads=loads,
            storages=storages,
            output_entity=output_entity,
            efficient=efficient, strategy=strategy
        )

        # 7) Run the simulation until the end time
        self.world.run(until=end_time)

        # 8) Transform the collected data into a DataFrame and return
        return self._transform_dict_to_df(collected_data_dict)

    def _collect_data(
            self,
            grid: Any,
            afrr_target: Any,
            ext_grid: List[Any],
            sgens: List[Any],
            storages: List[Any],
            loads: List[Any],
            output_entity: Any,
            strategy: BaseControlStrategy,
            efficient: bool = False,

    ) -> Dict[int, Dict[str, Dict[str, Any]]]:
        """
        Connect mandatory outputs to the output simulator, optionally collecting
        additional DER power signals if 'efficient' is False.

        Args:
            grid: The grid entity.
            afrr_target: The aFRR target entity.
            ext_grid: A list containing the external grid child entity (if any).
            sgens: List of static generator entities.
            storages: List of storage entities.
            output_entity: The Mosaik 'Dict' entity for data collection.
            efficient: If True, skip connecting DER power outputs to save overhead.

        Returns:
            The Mosaik data dictionary used internally for storing outputs.
        """
        # Connect the grid's error and aFRR target signals to the output
        self.world.connect(grid, output_entity, SimulatorAttributes.ERROR)
        self.world.connect(afrr_target, output_entity, SimulatorAttributes.AFRR_TARGET_STR)
        self.world.connect(grid, output_entity, SimulatorAttributes.CURRENT_AFRR_DELIVERED)
        self.world.connect(ext_grid[0], output_entity, SimulatorAttributes.POWER_CHANGE)
        if isinstance(strategy, DecentralizedStrategy):
            self.world.connect(grid, output_entity, SimulatorAttributes.FREQUENCY_DEVIATION)
            self.world.connect(grid, output_entity, SimulatorAttributes.FREQUENCY_DEVIATION_NO_FB)

        # Optionally collect DER power
        if not efficient:
            for sgen in sgens:
                self.world.connect(sgen, output_entity, SimulatorAttributes.POWER_CHANGE)
            for storage in storages:
                self.world.connect(storage, output_entity, SimulatorAttributes.POWER_CHANGE)
            for load in loads:
                self.world.connect(load, output_entity, SimulatorAttributes.POWER_CHANGE)

        # Return the internal dictionary used to store results
        return self.output_sim.get_dict(output_entity.eid)

    def _transform_dict_to_df(
            self,
            collected_data: Dict[int, Dict[str, Dict[str, Any]]]
    ) -> pd.DataFrame:
        """
        Convert Mosaik's nested dictionary of simulation data into a pandas DataFrame.

        Example nested structure:
          {
            time_step: {
              attribute: {
                "entity_id": value,
                ...
              },
              ...
            },
            ...
          }

        Args:
            collected_data: The raw data dictionary from Mosaik's output entity.

        Returns:
            A pandas DataFrame with columns representing each (entity, attribute).
        """
        times = sorted(collected_data.keys())
        data_dict: Dict[str, List[Any]] = {
            "Time": [t * self.time_resolution for t in times]
        }

        # Iterate over time steps in ascending order
        for t in times:
            record = collected_data[t]
            for attr, entity_dict in record.items():
                # For each attribute, we have a dict of {entity_id: value}
                for eid, val in entity_dict.items():
                    # Use the portion after '.' for the entity name
                    entity_name = eid.split(".", 1)[-1]
                    column_key = f"{entity_name}: {attr}"
                    if column_key not in data_dict:
                        data_dict[column_key] = []
                    data_dict[column_key].append(val)

        return pd.DataFrame(data_dict)
