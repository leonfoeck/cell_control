# File: src/simulations/strategies/centralized_strategy.py

"""
This module defines a centralized control strategy class (CentralizedStrategy)
that uses a DC-OPF-based approach. It creates and connects the necessary Mosaik
simulators and entities (central controller, failure simulators) to manage a
pandapower-based grid, its static generators, and storage units.
"""

from typing import Any, Dict, List, Optional, Tuple

import mosaik
import pandapower as pp
from mosaik.scenario import ModelFactory
from pandas import DataFrame

from src.simulations.strategies.base_strategy import BaseControlStrategy
from src.simulations.utils.net_checker import reset_grid
from src.simulations.utils.profiles import apply_profiles
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class CentralizedStrategy(BaseControlStrategy):
    """
    An example strategy that orchestrates a central (DC-OPF) approach.

    Responsibilities:
      - Create a grid entity with optional load/generation profiles.
      - Create the central controller simulator and optional failure simulators.
      - Connect these simulators to the grid, DERs, and aFRR target as needed.
    """

    def create_grid_entity(
            self,
            grid_sim: ModelFactory,
            net: pp.pandapowerNet,
            base_values_grid: List[float],
            profile_data: Optional[Tuple[Dict[Tuple[str, str], DataFrame], int]] = None,
            **kwargs: Any
    ) -> Any:
        """
        Create the grid entity for the simulation.

        If profile_data is provided, load/generation profiles are applied
        via the 'profiles' and 'time_offset' arguments. Otherwise, the
        net alone is passed to the grid simulator.

        Args:
            grid_sim: A Mosaik ModelFactory referencing the grid simulator.
            net: The pandapowerNet to simulate.
            profile_data: An optional tuple of (profile_dict, time_offset).
            base_values_grid: A list of base values for the grid entity.
            **kwargs: Additional parameters (unused here).

        Returns:
            A reference to the created Grid entity.
        """
        if profile_data is None:
            return grid_sim.Grid(net=net, base_values_grid=base_values_grid, centralized=True)
        return grid_sim.Grid(
            net=net,
            base_values_grid=base_values_grid, centralized=True,
            profiles=profile_data[0],
            time_offset=profile_data[1]
        )

    def create_controllers(
            self,
            world: mosaik.World,
            net: pp.pandapowerNet,
            sgens: List[Any],
            storages: List[Any],
            der_states: Optional[Dict[str, List[Tuple[float, Any]]]],
            time_resolution: float,
            step_sizes: Dict[str, int],
            **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Create a central controller simulator (DC-OPF) plus optional failure simulators.

        Args:
            world: The Mosaik World instance.
            net: The pandapower network object.
            sgens: List of static generator entities.
            storages: List of storage entities.
            der_states: Optional dictionary describing DER failure states.
            time_resolution: Simulation time resolution in seconds (unused here).
            step_sizes: A dict of step sizes for different simulators.
            **kwargs: Additional parameters, e.g. 'objective_function',
                      'include_failures_in_dcopf', or 'grid_entity'.

        Returns:
            A dictionary referencing the newly created central controller,
            failure simulators, and their associated Mosaik entities.
        """
        include_failures_dcopf = kwargs.get("include_failures_in_dcopf", True)
        objective_function = kwargs.get("objective_function")
        grid_entity = kwargs.get("grid_entity")
        base_values_grid = kwargs.get("base_values_grid")

        # Identify loads from the created grid entity (if any)
        loads_grid = [
            child for child in grid_entity.children
            if SimulatorAttributes.LOAD_MODEL_STR in child.eid
        ]

        # Start the central controller simulator
        step_size_cc = step_sizes[SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL]
        cc_sim = world.start(
            SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL,
            step_size=step_size_cc,
            der_states=der_states,
            include_failures_in_dcopf=include_failures_dcopf,
            gamma=kwargs.get("gamma", 0.0),
            scenario_choser=kwargs.get("scenario_choser", None)
        )

        # Also start a failure simulator for DER failures
        step_size_failure = step_sizes[SimulatorAttributes.FAILURE_SIM_MODEL]
        failure_sim_request = world.start(
            SimulatorAttributes.FAILURE_SIM_ID,
            step_size=step_size_failure,
            centralized=True,
            request_channel=True,
        )
        failure_sim_response = world.start(
            SimulatorAttributes.FAILURE_SIM_ID,
            step_size=step_size_failure,
            centralized=True,
            request_channel=False,
        )


        profile_data = kwargs.get("profile_data")

        if profile_data is not None:
            apply_profiles(net=net, profiles=profile_data[0], step=profile_data[1])
        reset_grid(net)

        # Create the central controller entity
        central_controller = cc_sim.CentralControllerSimulator(
            net=net,
            objective_function=objective_function,
            base_values_grid=base_values_grid
        )

        sgens_p_mw = net.sgen['p_mw'].values
        storages_p_mw = net.storage['p_mw'].values

        # Separate references for sgens & storages inside central controller
        sgens_cc = [
            child for child in central_controller.children
            if SimulatorAttributes.STATIC_GEN_ID in child.eid
        ]
        storages_cc = [
            child for child in central_controller.children
            if SimulatorAttributes.STORAGE_ID in child.eid
        ]
        loads_cc = [
            child for child in central_controller.children
            if SimulatorAttributes.LOAD_MODEL_STR in child.eid
        ]

        lines_cc = [child for child in central_controller.children if "Line" in child.eid]


        buses_cc = [child for child in central_controller.children if "Bus" in child.eid]


        # Create failure sim entities for sgens and storages
        failure_sgens_request = self._create_failure_entities(failure_sim=failure_sim_request, ders=sgens,
                                                               id_prefix=SimulatorAttributes.STATIC_GEN_ID,
                                                               der_states=der_states)
        failure_storages_request = self._create_failure_entities(failure_sim=failure_sim_request, ders=storages,
                                                               id_prefix=SimulatorAttributes.STORAGE_ID,
                                                               der_states=der_states)

        failure_sgens_response = self._create_failure_entities(failure_sim=failure_sim_response, ders=sgens,
                                                               id_prefix=SimulatorAttributes.STATIC_GEN_ID,
                                                               der_states=der_states)
        failure_storages_response = self._create_failure_entities(failure_sim=failure_sim_response, ders=storages,
                                                                  id_prefix=SimulatorAttributes.STORAGE_ID,
                                                                  der_states=der_states)

        return {
            "central_controller": central_controller,
            "failure_sgens_request": failure_sgens_request,
            "failure_storages_request": failure_storages_request,
            "failure_sgens_response": failure_sgens_response,
            "failure_storages_response": failure_storages_response,
            "cc_sim": cc_sim,
            "sgens_cc": sgens_cc,
            "storages_cc": storages_cc,
            "loads_grid": loads_grid,
            "loads_cc": loads_cc,
            "sgens_p_mw": sgens_p_mw,
            "storages_p_mw": storages_p_mw,
            "buses_cc": buses_cc,
            "lines_cc": lines_cc,
            "scenario_choser": kwargs.get("scenario_choser", None)
        }

    def connect_controllers(
            self,
            world: mosaik.World,
            grid: Any,
            controllers: Dict[str, Any],
            sgens: List[Any],
            storages: List[Any],
            afrr_target: Any,
            **kwargs: Any
    ) -> None:
        """
        Connect the central controller and any failure simulators to the grid
        and DERs.

        Args:
            world: The Mosaik World instance.
            grid: The grid entity created by `create_grid_entity`.
            controllers: A dictionary of references to central and failure controllers.
            sgens: The list of static generator entities.
            storages: The list of storage entities.
            afrr_target: An entity representing the aFRR target signals.
            **kwargs: Additional parameters (unused).
        """
        central_controller = controllers["central_controller"]
        failure_sgens_request = controllers["failure_sgens_request"]
        failure_storages_request = controllers["failure_storages_request"]
        failure_sgens_response = controllers["failure_sgens_response"]
        failure_storages_response = controllers["failure_storages_response"]
        sgens_cc = controllers["sgens_cc"]
        storages_cc = controllers["storages_cc"]
        loads_grid = controllers["loads_grid"]
        loads_cc = controllers["loads_cc"]
        sgens_p_mw = controllers["sgens_p_mw"]
        storages_p_mw = controllers["storages_p_mw"]
        output_entity = kwargs.get("output_entity")
        ext_grid = kwargs.get('ext_grid')
        buses_cc = controllers["buses_cc"]
        buses_grid = controllers["buses_grid"]
        lines_grid = controllers["lines_grid"]
        lines_cc = controllers["lines_cc"]
        scenario_choser = controllers["scenario_choser"]

        # Connect aFRR target signals to the grid and central controller
        world.connect(afrr_target, grid, SimulatorAttributes.AFRR_TARGET_STR)
        world.connect(afrr_target, central_controller, SimulatorAttributes.AFRR_TARGET_STR)

        world.connect(central_controller, output_entity, SimulatorAttributes.PREDICTED_FAILURE_STATES,
                      SimulatorAttributes.REAL_FAILURE_STATES)
        world.connect(ext_grid[0], central_controller, (SimulatorAttributes.POWER_CHANGE, "power_ext_grid"))

        # Connect grid's error signal to the central controller
        world.connect(grid, central_controller, SimulatorAttributes.ERROR)

        # Connect each load in the grid to the corresponding load in the controller

        if scenario_choser == "WLS":
            for i, load_entity in enumerate(loads_grid):
                world.connect(load_entity, loads_cc[i],SimulatorAttributes.POWER_CHANGE, "Q[MVar]")
            for i, line_entity in enumerate(lines_grid):
                world.connect(line_entity, lines_cc[i], "P[MW]to", "P[MW]from", "Q[MVar]to", "Q[MVar]from")
            for i, bus in enumerate(buses_grid):
                world.connect(bus, buses_cc[i], "VM_PU", SimulatorAttributes.POWER_CHANGE, "Q[MVar]")

        # Connect each sgen to the central controller and to the failure simulator
        _setup_der_connection_loop(sgens, world, sgens_cc, failure_sgens_request,failure_sgens_response, sgens_p_mw)

        # Connect each storage entity to the central controller and the failure simulator
        _setup_der_connection_loop(storages, world, storages_cc, failure_storages_request,failure_storages_response, storages_p_mw)

def _setup_der_connection_loop(
        der_list: List[Any],
        world: mosaik.World,
        der_cc: List[Any],
        failure_ders_request: List[Any],
        failure_ders_response: List[Any],
        base_values: List[float]
) -> None:
    """
    Helper function that connects each DER in `der_list` to the corresponding
    central controller entity and failure simulator.

    We pass the relevant power constraints from the DER to the central controller,
    then forward the POWER_CHANGE signals from the controller to the failure
    simulator, and from the failure simulator back to the DER.

    Args:
        der_list: The list of DER entities (sgen or storage).
        world: Mosaik World instance.
        der_cc: The corresponding list of DER entities inside the central controller.
        failure_ders: The list of failure simulator entities for the DERs.
    """
    for i, der_entity in enumerate(der_list):
        # Connect DER -> central controller (reduction, increase limits)
        world.connect(der_entity, failure_ders_response[i],SimulatorAttributes.POWER_CHANGE, "Q[MVar]")
        world.connect(failure_ders_response[i], der_cc[i], SimulatorAttributes.POWER_CHANGE, "Q[MVar]")

        world.connect(der_entity, der_cc[i], SimulatorAttributes.POWER_REDUCTION_LIMIT, SimulatorAttributes.POWER_INCREASE_LIMIT)

        # Connect central controller -> failure simulator (POWER_CHANGE)
        world.connect(
            der_cc[i],
            failure_ders_request[i],
            SimulatorAttributes.POWER_CHANGE,
            time_shifted=True,
            initial_data={SimulatorAttributes.POWER_CHANGE: base_values[i]}
        )

        # Connect failure simulator -> DER (POWER_CHANGE),
        # time-shifted with initial data = 0.0
        world.connect(
            failure_ders_request[i],
            der_entity,
            SimulatorAttributes.POWER_CHANGE
        )
