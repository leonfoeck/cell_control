"""
This module provides a CentralControllerSimulator class that interfaces with a DC-OPF
controller (DCOptimalPowerFlow) to manage and update power setpoints of generators,
storages, and loads. It also handles device failures (fully functional, device failure,
communication failure) and multi-scenario DC-OPF solutions.
"""

import heapq
import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional, Set

import mosaik_api_v3
import numpy as np
import pandapower as pp
import pandas as pd
from typing_extensions import override
from sklearn_extra.cluster import KMedoids
import pandapower.topology as top
from typing import List, Dict
import time as Time

from src.simulations.controllers.dc_opf_controller import DCOptimalPowerFlow
from src.simulations.utils.der_state import DERState
from src.simulations.utils.simulator_attributes import SimulatorAttributes


@dataclass
class DERInfo:
    real_state: DERState                    # current failure state
    predicted_state: DERState
    last_output: float                 # most recent REAL output
    predicted_old: float               # OPF‐predicted “old” setpoint
    predicted_new: float               # OPF‐predicted “new” setpoint

NOMINAL_STD = 0.0  # normal metering accuracy (≈1 %)


class CentralControllerSimulator(mosaik_api_v3.Simulator):
    """Central Controller simulator that orchestrates DC-OPF to manage DER setpoints.

    This simulator:
      - Tracks device failures and updates a DCOptimalPowerFlow instance accordingly.
      - Receives error signals (e.g., from the grid) and aFRR target signals.
      - Computes new setpoints for sgens and storages based on OPF results.
      - Handles multi-scenario logic if certain DERs fail with different states
        (device or communication failure).

    Attributes:
        _sid (str): Simulator ID assigned by Mosaik.
        _step_size (float): Simulation step size.
        time_resolution (float): Simulation time resolution in seconds.
        dc_opf_scenario (Optional[DCOptimalPowerFlow]): The DC-OPF object for computing setpoints.
        der_states (List[tuple]): Heap of (time, eid, DERState) indicating DER state changes.
        currently_failed_ders (Set[str]): The set of DER EIDs currently failed.
        _child_entities (Dict[str, Dict[str, float]]): Maintains a dictionary of DERs and their
            associated power change attributes, e.g. {eid -> {P[MW]: value}}.
        _last_error (float): The last error signal processed (for multi-scenario scoring).
        _last_failed (Set[str]): The last known set of failed DERs.
        _scenarios (Dict[int, Dict[str, DERState]]): Multi-scenario dictionary storing per-scenario
            states of DERs.
        _scenario_distribution (Dict[int, float]): Weighted distribution across scenario indices.
    """

    META = {
        "api_version": "3.0",
        "type": "time-based",
        "models": {
            SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL: {
                "public": True,
                "params": ["net", "der_states", "include_failures_in_dcopf", "objective_function", "base_values_grid",
                           "scenario_choser"],
                "attrs": [SimulatorAttributes.AFRR_TARGET_STR, SimulatorAttributes.ERROR,
                          SimulatorAttributes.PREDICTED_FAILURE_STATES, SimulatorAttributes.REAL_FAILURE_STATES,
                          "power_ext_grid"],
                "any_inputs": True,
            },
            SimulatorAttributes.STORAGE_MODEL_STR: {
                "public": True,
                "params": [],
                "attrs": [
                    SimulatorAttributes.POWER_CHANGE,
                    SimulatorAttributes.POWER_REDUCTION_LIMIT,
                    SimulatorAttributes.POWER_INCREASE_LIMIT,
                ],
                "any_inputs": True,
            },
            SimulatorAttributes.STATIC_GEN_MODEL_STR: {
                "public": True,
                "params": [],
                "attrs": [
                    SimulatorAttributes.POWER_CHANGE,
                    "Q[MVar]",
                    SimulatorAttributes.POWER_REDUCTION_LIMIT,
                    SimulatorAttributes.POWER_INCREASE_LIMIT,
                ],
                "any_inputs": True,
            },
            SimulatorAttributes.LOAD_MODEL_STR: {
                "public": True,
                "params": ["gamma"],
                "attrs": [SimulatorAttributes.POWER_CHANGE, "Q[MVar]"],
                "any_inputs": True,
            },

            "Bus": {
                "public": True,
                "params": [],
                "attrs": [SimulatorAttributes.POWER_CHANGE, "Q[MVar]"],
                "any_inputs": True
            },
            "Line": {
                "public": True,
                "params": [],
                "attrs": ["P[MW]from", "P[MW]to", "Q[MVar]from", "Q[MVar]to"],
                "any_inputs": True
            },
            "Trafo": {
                "public": True,
                "params": [],
                "attrs": ["P[MW]hv", "P[MW]lv", "Q[MVar]hv", "Q[MVar]lv"],
                "any_inputs": True
            }
        },
    }

    def __init__(self) -> None:
        """Initialize the CentralControllerSimulator with default settings."""
        super().__init__(self.META)
        self._sid: str = ""
        self._step_size: int = 1
        self.time_resolution: float = 1.0
        self.dc_opf_scenario: Optional[DCOptimalPowerFlow] = None

        # Data structures for DER states and tracking
        self.der_states: List[tuple] = []
        self.currently_failed_ders: Set[str] = set()
        self.currently_failed_measurement_points: Set[str] = set()
        self.real_failure_states: Dict[str, DERState] = {}

        # Child entities and aggregator
        self._child_entities: Dict[str, Dict[str, float]] = {}
        self._last_error: float = 0.0
        self._last_failed: Set[str] = set()
        self._scenarios: Dict[str, DERState] = {}
        self._base_value_ext_grid: float = 0.0
        self._last_outputs: Dict[str, float] = {}
        self._base_der_values = Dict[str, float]
        # --- New attributes for delayed scenario update ---
        # These hold the new (pending) scenario computed when an error/change is detected.
        # It will be applied one DC-OPF cycle later.
        self._pending_scenario_1: Dict[str, DERState] = {}
        self._pending_scenario_2: Dict[str, DERState] = {}
        self._pending_counter_1: int = 0
        self._pending_counter_2: int = 0
        self._pending_recovered_der_1: Set[str] = set()
        self._pending_recovered_der_2: Set[str] = set()
        self._pending_limits_1: list[tuple[str, float, float]] = []
        self._pending_limits_2: list[tuple[str, float, float]] = []
        self._predicted_change: Dict[str, Dict[str, float]] = {}
        self._wls_delay: set[str] = set()

        self._poi_value: float = 0.0
        self._last_poi_value: float = 0.0
        self.slack_sensitivities: Dict[str, Dict[str, float]] = {}

    def _der_is_active(self, eid: str) -> bool:
        """
        A DER is considered active (i.e. can receive OPF set-points) only if
        • it is NOT in the real-time failure list,
        • it is NOT still waiting for its delayed WLS limit,
        • and for non-WLS strategies it is NOT held back by a scenario entry.
        """
        return (
                eid not in self.currently_failed_ders and
                eid not in self._wls_delay and
                (self.scenario_choser == "WLS" or eid not in self._scenarios)
        )

    @override
    def init(self, sid: str, time_resolution: float = 1.0, **sim_params: Any) -> Dict[str, Any]:
        """Initialize the simulator.

        Args:
            sid: The simulator ID assigned by Mosaik.
            time_resolution: The time resolution of the simulation in seconds.
            **sim_params: Additional parameters such as step_size, net, der_states, etc.

        Returns:
            The metadata dictionary for this simulator.
        """
        self._sid = sid
        self._step_size = sim_params.get("step_size", 1.0)
        self.time_resolution = time_resolution
        self.scenario_choser = sim_params.get("scenario_choser", "normal")

        der_states_dict = sim_params.get("der_states", {})
        if der_states_dict is not None and sim_params.get("include_failures_in_dcopf", True):
            # Transform the dictionary format into a heap
            der_list = [
                (entry[0], der_id, entry[1])
                for der_id, state_list in der_states_dict.items()
                for entry in state_list
            ]
            heapq.heapify(der_list)
            self.der_states = der_list

        return self.meta

    @override
    def create(self, num: int, model: str, **model_params: Any) -> List[Dict[str, Any]]:
        """Create the central controller entity.

        Args:
            num: Number of entities to create (must be 1).
            model: Model name (should be the central controller).
            **model_params: Additional model params such as 'net', 'objective_function', etc.

        Raises:
            ValueError: If an unknown model type is requested or multiple entities are created.

        Returns:
            A list containing a single dict describing the created entity.
        """
        if model == SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL:
            if num != 1:
                raise ValueError("Only one Grid entity can be created.")
            return [self._create_controller_entity(**model_params)]
        raise ValueError(f"Unknown model type: {model}")

    def _create_controller_entity(self, net: Any, objective_function: str, base_values_grid) -> Dict[str, Any]:
        """Instantiate the DC OPF scenario and create child entities for the DERs.

        Args:
            net: pandapower network instance.
            objective_function: The OPF objective ('e_avg', 'e_max', etc.).

        Raises:
            ValueError: If a DCOPFScenario (dc_opf_scenario) is already created.

        Returns:
            A dictionary describing the central controller entity and its children.
        """
        if self.dc_opf_scenario is not None:
            raise ValueError("DCOPFScenario already created.")

        self._base_values_grid = base_values_grid

        self._same_base_values = all(x == base_values_grid[0] for x in base_values_grid)

        self._base_value_ext_grid = base_values_grid[0] if self._same_base_values else None

        self._net = net
        self._setup_wls_measurements()
        self.rng = np.random.default_rng(42)  # initialize once at the start of your script

        self.dc_opf_scenario = DCOptimalPowerFlow(
            net, objective=objective_function
        )
        child_entities = self._create_child_entities(net)

        self._precompute_der_distances()

        return {
            "eid": SimulatorAttributes.CENTRAL_CONTROLLER_EID,
            "type": SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL,
            "children": child_entities,
        }


    def _create_child_entities(self, net: pp.pandapowerNet) -> List[Dict[str, Any]]:
        """Create child entities for each SGen, Storage, and Load in the pandapower net.

        Args:
            net: A pandapowerNet object representing the grid.

        Returns:
            A list of dictionaries, each describing one child entity.
        """
        child_entities: List[Dict[str, Any]] = []

        # Static Generators
        for index, sgen in net.sgen.iterrows():
            eid = f"{SimulatorAttributes.STATIC_GEN_ID}-{index}"
            child_entities.append({"eid": eid, "type": SimulatorAttributes.STATIC_GEN_MODEL_STR})
            self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: sgen["p_mw"], "Q[MVar]": sgen["q_mvar"], SimulatorAttributes.POWER_INCREASE_LIMIT: 0.0, SimulatorAttributes.POWER_REDUCTION_LIMIT: 0.0}

        # Storages
        for index, storage in net.storage.iterrows():
            eid = f"{SimulatorAttributes.STORAGE_ID}-{index}"
            child_entities.append({"eid": eid, "type": SimulatorAttributes.STORAGE_MODEL_STR})
            self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: storage["p_mw"],  SimulatorAttributes.POWER_INCREASE_LIMIT: 0.0, SimulatorAttributes.POWER_REDUCTION_LIMIT: 0.0}

        # Loads
        for index, load in net.load.iterrows():
            eid = f"{SimulatorAttributes.LOAD_MODEL_STR}-{index}"
            child_entities.append({"eid": eid, "type": SimulatorAttributes.LOAD_MODEL_STR})
            self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: load["p_mw"], "Q[MVar]": load["q_mvar"]}

        for index, bus in net.bus.iterrows():
            eid = f"Bus-{index}"
            child_entities.append({"eid": eid, "type": "Bus"})
            self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: 0, "Q[MVar]":0, "VM_PU": 1.0}
        for index, line in net.line.iterrows():
            eid = f"Line-{index}"
            child_entities.append({"eid": eid, "type": "Line"})
            self._child_entities[eid] = {"P[MW]from": 0.0, "P[MW]to": 0.0, "Q[MVar]from": 0.0, "Q[MVar]to": 0.0}

        return child_entities

    @override
    def step(
            self,
            time: int,
            inputs: Dict[str, Dict[str, Dict[str, float]]],
            max_advance: int,
    ) -> int:
        """Advance the simulation by one step.

        This method checks for scheduled DER state changes (device/communication failures),
        updates the scenario distribution if the failed DER set changes, updates load or
        power limits if needed, and solves the DC-OPF. The OPF results are then used to set
        new power setpoints for storages and static generators.

        Args:
            time: Current simulation time step in Mosaik.
            inputs: A mapping from entity IDs to attribute values.
            max_advance: The maximum time step this simulator can advance.

        Returns:
            The next simulation time step.
        """
        # Check if any DER states are scheduled for this timestep

        self._handle_der_state_changes(time)

        self._process_der_inputs(time, inputs)

        # Recompute scenario distribution if new DERs failed

        if np.isclose((time * self.time_resolution) % 900, 0.0, atol=1e-9):
            if not self._same_base_values:
                step_idx = int((time * self.time_resolution) // 900)
                self._base_value_ext_grid = self._base_values_grid[step_idx]

        if np.isclose((time * self.time_resolution) % 4, 0.0, atol=1e-9):
            start_time = Time.time()  # record start time
            if self._pending_scenario_1 or self._pending_recovered_der_1 or self._pending_limits_1:
                self._pending_counter_1 -= 1
                if self._pending_counter_1 == 0:
                    self._scenarios = {**self._scenarios, **self._pending_scenario_1}
                    self._scenarios = {der: state for der, state in self._scenarios.items() if
                                       der not in self._pending_recovered_der_1}
                    self._pending_scenario_1 = {}
                    self._pending_recovered_der_1 = set()
                    for der, p_min, p_max in self._pending_limits_1:
                        self.dc_opf_scenario.update_power_limits(der, p_min, p_max)
                    self._wls_delay.difference_update({der for der, _, _ in self._pending_limits_1})
                    self._pending_limits_1.clear()
            if self._pending_scenario_2 or self._pending_recovered_der_2 or self._pending_limits_2:
                self._pending_counter_2 -= 1
                if self._pending_counter_2 == 0:
                    self._scenarios = {**self._scenarios, **self._pending_scenario_2}
                    self._scenarios = {der: state for der, state in self._scenarios.items() if
                                       der not in self._pending_recovered_der_2}
                    self._pending_scenario_2 = {}
                    self._pending_recovered_der_2 = set()
                    for der, p_min, p_max in self._pending_limits_2:
                        self.dc_opf_scenario.update_power_limits(der, p_min, p_max)
                    self._wls_delay.difference_update({der for der, _, _ in self._pending_limits_2})
                    self._pending_limits_2.clear()
            self._update_scenario_distribution_if_needed(time)
            #self._update_load_and_power_limits(inputs)
            #self.dc_opf_scenario.update_load_vector()
            afrr_target: Optional[float] = self._fetch_afrr_target(inputs)
            target_slack_injection = self._base_value_ext_grid - afrr_target

            # Solve DC-OPF using the (active) scenario data
            results = self.dc_opf_scenario.solve_dcopf(
                target_slack_injection,
                failed_der_states=self._scenarios,
                last_outputs=self._predicted_change
            )
            for eid, value in results["sgens"].items():
                if self._der_is_active(eid):
                    old_value = self._predicted_change[eid]["new"]
                    self._predicted_change[eid]["old"] = old_value
                    self._predicted_change[eid]["new"] = value
                    self._child_entities[eid][SimulatorAttributes.POWER_CHANGE] = value
                else:
                    self._child_entities[eid][SimulatorAttributes.POWER_CHANGE] = DERState.UNRESPONSIVE
            for eid, value in results["storages"].items():
                if self._der_is_active(eid):
                    old_value = self._predicted_change[eid]["new"]
                    self._predicted_change[eid]["old"] = old_value
                    self._predicted_change[eid]["new"] = value
                    self._child_entities[eid][SimulatorAttributes.POWER_CHANGE] = value
                else:
                    self._child_entities[eid][SimulatorAttributes.POWER_CHANGE] = DERState.UNRESPONSIVE
            self._last_poi_value = self._poi_value
            end_time = Time.time()  # record end time
            print(f"Time taken for DC-OPF: {end_time - start_time} seconds")

        return time + self._step_size

    def _process_der_inputs(self, time: float, inputs: Dict[str, Dict[str, Dict[str, float]]]) -> None:
        """Process the input data for DERs."""
        self._poi_value = 0.0
        base_der_values = {}
        for eid, attrs in inputs.items():
            if SimulatorAttributes.STATIC_GEN_MODEL_STR in eid or SimulatorAttributes.STORAGE_MODEL_STR in eid:
                for attr, values in attrs.items():
                    if attr == SimulatorAttributes.POWER_CHANGE:
                        if time == 0:
                            self._predicted_change[eid] = {"old": sum(values.values()), "new": sum(values.values())}
                            base_der_values[eid] = sum(values.values())
                        value = list(values.values())[0]
                        if value != DERState.UNRESPONSIVE:
                            if eid in self.currently_failed_ders:
                                self.currently_failed_ders.remove(eid)
                                self.currently_failed_measurement_points.remove(eid)
                            self._last_outputs[eid] = sum(values.values())
                            self._child_entities[eid][attr] = sum(values.values())
                        else:
                            self.currently_failed_ders.add(eid)
                            self.currently_failed_measurement_points.add(eid)
                    else:
                        value = list(values.values())[0]
                        if value != DERState.UNRESPONSIVE:
                            self._child_entities[eid][attr] = sum(values.values())
            elif eid == SimulatorAttributes.CENTRAL_CONTROLLER_EID:
                for attr, values in attrs.items():
                    if attr == "power_ext_grid":
                        self._poi_value = sum(values.values())
            else:
                for attr, values in attrs.items():
                    value = list(values.values())[0]
                    if value != DERState.UNRESPONSIVE:
                        if eid in self.currently_failed_measurement_points:
                            self.currently_failed_measurement_points.remove(eid)
                        self._child_entities[eid][attr] = sum(values.values())
                    else:
                        self.currently_failed_measurement_points.add(eid)
        if time == 0:
            self.dc_opf_scenario.set_der_base_values(base_der_values)

    def _handle_der_state_changes(self, time: int) -> None:
        """Pop DER state changes from the heap if they are scheduled for the current time."""
        if not self.der_states:
            return
        # -40 because of computation delay in centralized strategy
        while self.der_states and round(self.der_states[0][0] / self.time_resolution) <= time:
            _, eid, state = heapq.heappop(self.der_states)
            if state == DERState.FULLY_FUNCTIONAL and eid in self.real_failure_states:
                self.real_failure_states.pop(eid)
            elif SimulatorAttributes.STORAGE_ID in eid or SimulatorAttributes.STATIC_GEN_ID in eid:
                self.real_failure_states[eid] = state

    def _update_scenario_distribution_if_needed(self, time: int) -> None:
        """
        Recompute scenario distribution if the set of failed DERs has changed.

        Only update the failure states for DERs that are newly failed since the last check
        and remove those DERs that have recovered from the active scenario.
        The new scenario update is applied after a delay (e.g., 2 DC-OPF cycles).
        """
        # Only update at the scheduled interval and if there is any change
        if self.currently_failed_ders != self._last_failed:
            # Identify recovered DERs and newly failed DERs.
            recovered_ders = self._last_failed - self.currently_failed_ders
            newly_failed_ders = self.currently_failed_ders - self._last_failed

            # For newly failed DERs, generate failure scenarios.
            if (newly_failed_ders or recovered_ders) and self.scenario_choser == "WLS":

                # ------------------------------------------------------
                # 1. Update measurement values with latest SCADA data
                # ------------------------------------------------------
                self._update_wls_measurements()
                # ------------------------------------------------------
                # 2. Run weighted-least-squares state estimation
                # ------------------------------------------------------
                ok = pp.estimation.estimate(self._net, algorithm="wls", maximum_iterations=50)
                updates: list[tuple[str, float, float]] = []
                if not ok or self._net.res_bus_est.empty:
                    print("⚠️  WLS did not converge at t =", time)
                    best_new_scenario = {}
                else:
                    # 0) Helper ----------------------------------------------------------
                    def ders_on_bus(bus: int) -> list[str]:
                        """Return *all* DER EIDs that sit on `bus`."""
                        return (
                                [f"{SimulatorAttributes.LOAD_MODEL_STR}-{i}"
                                 for i in self._net.load[self._net.load.bus == bus].index]
                                + [f"{SimulatorAttributes.STATIC_GEN_ID}-{i}"
                                   for i in self._net.sgen[self._net.sgen.bus == bus].index]
                                + [f"{SimulatorAttributes.STORAGE_ID}-{i}"
                                   for i in self._net.storage[self._net.storage.bus == bus].index]
                        )

                    # 1) Map <bus → newly failed ders at that bus> -----------------------
                    bus_to_failed: dict[int, list[str]] = defaultdict(list)
                    for der in self.currently_failed_ders:
                        prefix, idx_str = der.split("-", 1)
                        idx = int(idx_str)
                        bus = int(
                            self._net.sgen.at[idx, "bus"]
                            if prefix == SimulatorAttributes.STATIC_GEN_ID
                            else self._net.storage.at[idx, "bus"]
                        )
                        bus_to_failed[bus].append(der)


                    # 3) Treat every bus with fresh outages independently ----------------
                    for bus, failed_ders in bus_to_failed.items():
                        # 3a) measured P-injection from the WLS table (fallback 0)
                        p_meas = self._net.res_bus_est.loc[bus, "p_mw"]

                        # 3b) active-power of *responsive* DERs on the same bus
                        p_other = 0.0
                        for eid in ders_on_bus(bus):
                            if eid not in failed_ders:
                                if ("Storage" in eid) or ("Load" in eid):
                                    p_other -= self._child_entities[eid][SimulatorAttributes.POWER_CHANGE]
                                else:
                                    p_other += self._child_entities[eid][SimulatorAttributes.POWER_CHANGE]

                        p_missing = p_meas + p_other
                        if SimulatorAttributes.STORAGE_MODEL_STR in failed_ders[0]:
                            updates.append((failed_ders[0], p_missing, p_missing))
                        else:
                            updates.append((failed_ders[0], -p_missing, -p_missing))

                        for i in range(len(failed_ders)):
                            if i == 0:
                                continue
                            updates.append((failed_ders[i], 0.0, 0.0))


                    for der in recovered_ders:
                        p_min = self._child_entities[der][SimulatorAttributes.POWER_REDUCTION_LIMIT]
                        p_max = self._child_entities[der][SimulatorAttributes.POWER_INCREASE_LIMIT]
                        updates.append((der, p_min, p_max))
                    # updates list has just been created
                    if updates:  # at least one DER affected
                        self._wls_delay.update(der for der, _, _ in updates)

                    best_new_scenario = {}
            elif newly_failed_ders:
                if self.scenario_choser == "normal":
                    # Compute delta_error for scenario scoring.
                    predicted_POI_change = 0.0
                    for eid, value in self._predicted_change.items():
                        if eid in self.currently_failed_ders:
                            predicted_POI_change += 0.0
                        else:
                            if SimulatorAttributes.STATIC_GEN_MODEL_STR in eid:
                                predicted_POI_change += value["old"] - value["new"]
                            else:
                                predicted_POI_change += value["new"] - value["old"]

                    delta_error = (self._last_poi_value + predicted_POI_change) - self._poi_value
                    new_scenarios = self.generate_failure_scenarios(list(newly_failed_ders))
                    min_scenario_score = np.Infinity
                    best_new_scenario = None
                    for scenario in new_scenarios:
                        total_active_power = 0.0
                        for der_eid, state in scenario.items():
                            if state == DERState.DEVICE_FAILURE:
                                if SimulatorAttributes.STATIC_GEN_MODEL_STR in der_eid:
                                    total_active_power -= self._last_outputs[der_eid]
                                elif SimulatorAttributes.STORAGE_MODEL_STR in der_eid:
                                    total_active_power += self._last_outputs[der_eid]
                            elif state == DERState.RESPONSE_FAILURE:  # maybe response
                                if SimulatorAttributes.STATIC_GEN_MODEL_STR in der_eid:
                                    total_active_power -= self._predicted_change[der_eid]["old"] - \
                                                          self._predicted_change[der_eid]["new"]
                                elif SimulatorAttributes.STORAGE_MODEL_STR in der_eid:
                                    total_active_power += self._predicted_change[der_eid]["old"] - \
                                                          self._predicted_change[der_eid]["new"]
                        scenario_score = abs(delta_error - total_active_power)
                        if scenario_score < min_scenario_score:
                            min_scenario_score = scenario_score
                            best_new_scenario = scenario

                elif self.scenario_choser == "device":
                    best_new_scenario = {}
                    for der in newly_failed_ders:
                        best_new_scenario[der] = DERState.DEVICE_FAILURE
                elif self.scenario_choser == "request":
                    best_new_scenario = {}
                    for der in newly_failed_ders:
                        best_new_scenario[der] = DERState.REQUEST_FAILURE
                elif self.scenario_choser == "response":
                    best_new_scenario = {}
                    for der in newly_failed_ders:
                        best_new_scenario[der] = DERState.RESPONSE_FAILURE
                elif self.scenario_choser == "random":
                    best_new_scenario = {}
                    for der in newly_failed_ders:
                        best_new_scenario[der] = self.rng.choice([DERState.DEVICE_FAILURE, DERState.REQUEST_FAILURE, DERState.RESPONSE_FAILURE])
                else:
                    best_new_scenario = {}

            else:
                best_new_scenario = {}

            # schedule like you already do with scenarios
            if self.scenario_choser == "WLS":  # guard!
                if not self._pending_limits_1:
                    self._pending_limits_1 = updates
                    if self._pending_counter_1 == 0:  # don’t clobber
                        self._pending_counter_1 = 1
                else:
                    self._pending_limits_2 = updates
                    if self._pending_counter_2 == 0:
                        self._pending_counter_2 = 1

            # If no update is pending in slot 1, schedule it there.
            if not self._pending_scenario_1 and not self._pending_recovered_der_1:
                self._pending_recovered_der_1 = recovered_ders
                self._pending_scenario_1 = best_new_scenario
                self._pending_counter_1 = 1  # Fixed delay of 2 steps
            else:
                # Otherwise, schedule the new change in slot 2.
                self._pending_recovered_der_2 = recovered_ders
                self._pending_scenario_2 = best_new_scenario
                self._pending_counter_2 = 1
            self._last_failed = self.currently_failed_ders.copy()

    @staticmethod
    def _fetch_afrr_target(inputs: Dict[str, Dict[str, Dict[str, float]]]
                           ) -> Optional[float]:
        """Fetch the aFRR target injection if provided in the inputs."""
        target_slack_injection = None
        cc_input = inputs.get(SimulatorAttributes.CENTRAL_CONTROLLER_EID, {})
        if SimulatorAttributes.AFRR_TARGET_STR in cc_input:
            target_slack_injection = sum(cc_input[SimulatorAttributes.AFRR_TARGET_STR].values())
        return target_slack_injection

    def _update_load_and_power_limits(self, inputs: Dict[str, Dict[str, Dict[str, float]]]) -> None:
        """Update loads and power limits for storages or static generators at 15-minute intervals."""
        for eid in self._child_entities.keys():
            if eid not in inputs:
                continue
            attrs = inputs[eid]
            if SimulatorAttributes.LOAD_MODEL_STR in eid:
                # Update load
                for attr, values in attrs.items():
                    value = list(values.values())[0]
                    if value != DERState.UNRESPONSIVE:
                        val_sum = sum(values.values())
                        self.dc_opf_scenario.update_load(eid, val_sum)
            elif SimulatorAttributes.STATIC_GEN_ID in eid or SimulatorAttributes.STORAGE_ID in eid:
                p_min = None
                p_max = None
                for attr, values in attrs.items():
                    if attr == SimulatorAttributes.POWER_REDUCTION_LIMIT:
                        p_min = sum(values.values())
                    elif attr == SimulatorAttributes.POWER_INCREASE_LIMIT:
                        p_max = sum(values.values())
                if p_min is not None and p_max is not None:
                    self.dc_opf_scenario.update_power_limits(eid, p_min, p_max)

    @override
    def get_data(self, outputs: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
        """Provide the power change data to connected simulators.

        Args:
            outputs: A dictionary mapping entity IDs to a list of requested attributes.

        Returns:
            A dictionary containing the requested attributes for each entity.
        """
        data: Dict[str, Dict[str, float]] = {}
        for eid, attrs in outputs.items():
            if eid == SimulatorAttributes.CENTRAL_CONTROLLER_EID:
                data[eid] = {}
                for attr in attrs:
                    if attr == SimulatorAttributes.PREDICTED_FAILURE_STATES:
                        if self._scenarios is not None and len(self._scenarios) > 0:
                            data[eid][attr] = self._scenarios
                        else:
                            data[eid][attr] = {}
                    elif attr == SimulatorAttributes.REAL_FAILURE_STATES:
                        if self.real_failure_states is not None and len(self.real_failure_states) > 0:
                            data[eid][attr] = self.real_failure_states
                        else:
                            data[eid][attr] = {}
            else:

                model = self._child_entities.get(eid, {})
                data[eid] = {}
                for attr in attrs:
                    if attr == SimulatorAttributes.POWER_CHANGE and attr in model:
                        data[eid][attr] = model[attr]
        return data

    def generate_failure_scenarios(self,
                                   der_list: List[str],
                                   feasible_free_der_limit: int = 12,
                                   zero_threshold: float = 1e-6):
        """
        Lazily generate failure scenarios to avoid MemoryError.
        Yields one scenario at a time.
        """
        fixed_states = {}
        restricted_der = []
        free_ders = []

        # Classify each DER
        for der in der_list:
            output = self._last_outputs.get(der, 0.0)
            prev_new = self._predicted_change.get(der, {}).get("new", 0.0)
            prev_old = self._predicted_change.get(der, {}).get("old", 0.0)
            if abs(output) <= zero_threshold:
                fixed_states[der] = DERState.DEVICE_FAILURE
            elif prev_new == prev_old:
                restricted_der.append(der)
            else:
                free_ders.append(der)

        # Helper to yield combined scenarios
        def small_enumeration():
            for free_combo in itertools.product(
                    [DERState.DEVICE_FAILURE, DERState.RESPONSE_FAILURE, DERState.REQUEST_FAILURE],
                    repeat=len(free_ders)):
                free_scenario = {d: s for d, s in zip(free_ders, free_combo)}
                for restricted_combo in itertools.product(
                        [DERState.DEVICE_FAILURE, DERState.REQUEST_FAILURE],
                        repeat=len(restricted_der)):
                    restricted_scenario = {d: s for d, s in zip(restricted_der, restricted_combo)}
                    yield {**fixed_states, **restricted_scenario, **free_scenario}

        # Decide enumeration or clustering
        small_count = 3 ** len(free_ders) * 2 ** len(restricted_der)
        if small_count <= 3 ** feasible_free_der_limit:
            yield from small_enumeration()
            return

        # Clustering fallback
        # Map each DER to bus
        der_bus = {
            f"{SimulatorAttributes.STORAGE_MODEL_STR}-{idx}": row.bus
            for idx, row in self._net.storage.iterrows()
        }
        der_bus.update({
            f"{SimulatorAttributes.STATIC_GEN_MODEL_STR}-{idx}": row.bus
            for idx, row in self._net.sgen.iterrows()
        })
        clustered = restricted_der + free_ders
        der_clusters = self.cluster_failed_ders_by_distance(
            clustered, feasible_free_der_limit, der_bus
        )

        # Lazy generation over cluster states
        for combo in itertools.product(
                [DERState.DEVICE_FAILURE, DERState.RESPONSE_FAILURE, DERState.REQUEST_FAILURE],
                repeat=len(der_clusters)):
            scenario = {}
            for label, state in enumerate(combo):
                for der in der_clusters[label]:
                    # enforce restricted mapping
                    if der in restricted_der and state == DERState.RESPONSE_FAILURE:
                        scenario[der] = DERState.REQUEST_FAILURE
                    else:
                        scenario[der] = state
            yield {**fixed_states, **scenario}

    # ------------------------------------------------------------------
    #  WLS state-estimation helpers
    # ------------------------------------------------------------------
    def _setup_wls_measurements(self) -> None:
        self._net.measurement.drop(self._net.measurement.index, inplace=True)

        pp.create_measurement(self._net, "p", "ext_grid", element=0,
                              value=0.0, std_dev=0.0)

        # ------------------------------------------------------------------
        # (a) BUS measurements – here you decide which buses are measured
        # ------------------------------------------------------------------
        def _bus_is_measured(bus_idx: int) -> bool:
            """Return True if this bus will get a measurement row."""
            return bus_idx % 3 != 0  # <-- your rule

        for bus_idx in self._net.bus.index:
            if _bus_is_measured(bus_idx):
                pp.create_measurement(self._net, "p", "bus", element=int(bus_idx),
                                      value=0.0, std_dev=0.0)
                pp.create_measurement(self._net, "v", "bus", element=int(bus_idx),
                                      value=0.0, std_dev=0.0)
                pp.create_measurement(self._net, "q", "bus", element=int(bus_idx),
                                      value=0.0, std_dev=0.0)

        # ------------------------------------------------------------------
        # (b) LINE measurements – add a row only if the *corresponding* bus
        #     is measured
        # ------------------------------------------------------------------
        for line_idx in self._net.line.index:
            from_bus = int(self._net.line.at[line_idx, "from_bus"])
            to_bus = int(self._net.line.at[line_idx, "to_bus"])

            if _bus_is_measured(from_bus):
                pp.create_measurement(self._net, "p", "line", element=int(line_idx),
                                      side="from", value=0.0, std_dev=0.0)
                pp.create_measurement(self._net, "q", "line", element=int(line_idx),
                                      side="from", value=0.0, std_dev=0.0)

            if _bus_is_measured(to_bus):
                pp.create_measurement(self._net, "p", "line", element=int(line_idx),
                                      side="to", value=0.0, std_dev=0.0)
                pp.create_measurement(self._net, "q", "line", element=int(line_idx),
                                      side="to", value=0.0, std_dev=0.0)


    # ---------------------------------------------------------------------------
    #  1) helper – update a measurement row in one shot
    # ---------------------------------------------------------------------------
    def _touch_measurement(
            self,
            mtype: str,  # "p" | "q" | "v"
            etype: str,  # "bus" | "line" | "sgen" | "load" | "ext_grid"
            element: int,
            side: str | None,  # "from" | "to" | None
            value: float | None,
            available: bool,
    ) -> None:
        """
        • If *available* is **False**  → drop the row (if it exists).
        • If *available* is **True**   → ensure the row exists (create with
          `pp.create_measurement` if needed) and update *value*/σ.

        """
        meas = self._net.measurement

        mask = (
                (meas.measurement_type == mtype) &
                (meas.element_type == etype) &
                (meas.element == element) &
                (
                    (meas.side == side)  # exact match
                    if side is not None  # or
                    else meas.side.isna()  # side == NaN
                )
        )

        # ---------------------------------------------------------------- drop ---
        if not available:
            if mask.any():
                meas.drop(meas.loc[mask].index, inplace=True)
            return

        # ------------------------------------------------ create if missing -------
        if not mask.any():
            kw = dict(
                net=self._net,
                meas_type=mtype,
                element_type=etype,
                element=int(element),
                value=0.0 if value is None else float(value),
                std_dev=NOMINAL_STD,
            )
            if side is not None:  # only relevant for line flows
                kw["side"] = side
            pp.create_measurement(**kw)
            # recompute mask for the newly added row
            mask = (
                    (meas.measurement_type == mtype) &
                    (meas.element_type == etype) &
                    (meas.element == element) &
                    (
                        (meas.side == side) if side is not None else meas.side.isna()
                    )
            )

        # -------------------------------------------------- update row ------------
        if value is not None:
            meas.loc[mask, "value"] = float(value)
        meas.loc[mask, "std_dev"] = NOMINAL_STD

    # ---------------------------------------------------------------------------
    #  2) slack / POI voltage and P-injection
    # ---------------------------------------------------------------------------
    def _update_wls_measurements(self) -> None:
        meas = self._net.measurement

        # helper: does the table currently contain *any* row for this bus?
        def _bus_row_exists(bus_idx: int) -> bool:
            return not meas[(meas.element_type == "bus") &
                            (meas.element == bus_idx)].empty

        def _bus_unresp(bus_idx: int) -> bool:
            eid_bus = f"Bus-{bus_idx}"
            return (self._child_entities[eid_bus][SimulatorAttributes.POWER_CHANGE]
                    is DERState.UNRESPONSIVE) or \
                (eid_bus in self.currently_failed_measurement_points)

        # ------------------------------------------------------------------
        # slack voltage and POI power stay unchanged …
        # ------------------------------------------------------------------

        # ---------- (c) LINE flows ----------------------------------------
        for line_idx in self._net.line.index:
            eid_line = f"Line-{line_idx}"
            p_from, p_to = (self._child_entities[eid_line][k]
                            for k in ("P[MW]from", "P[MW]to"))
            q_from, q_to = (self._child_entities[eid_line][k]
                            for k in ("Q[MVar]from", "Q[MVar]to"))

            from_bus = int(self._net.line.at[line_idx, "from_bus"])
            to_bus = int(self._net.line.at[line_idx, "to_bus"])

            avail_f = _bus_row_exists(from_bus) and not _bus_unresp(from_bus)
            avail_t = _bus_row_exists(to_bus) and not _bus_unresp(to_bus)

            self._touch_measurement("p", "line", line_idx, "from", p_from, avail_f)
            self._touch_measurement("q", "line", line_idx, "from", q_from, avail_f)
            self._touch_measurement("p", "line", line_idx, "to", p_to, avail_t)
            self._touch_measurement("q", "line", line_idx, "to", q_to, avail_t)

            # ---------- (d) BUS injections ------------------------------------
            for bus_idx in self._net.bus.index:
                if bus_idx % 3 != 0:  # measured buses only
                    eid_bus = f"Bus-{bus_idx}"
                    p_val = self._child_entities[eid_bus][SimulatorAttributes.POWER_CHANGE]
                    q_val = self._child_entities[eid_bus]["Q[MVar]"]
                    v_val = self._child_entities[eid_bus]["VM_PU"]

                    avail = (p_val is not DERState.UNRESPONSIVE) and \
                            (eid_bus not in self.currently_failed_measurement_points)

                    self._touch_measurement("p", "bus", bus_idx, None, p_val, avail)
                    self._touch_measurement("q", "bus", bus_idx, None, q_val, avail)
                    self._touch_measurement("v", "bus", bus_idx, None, v_val, avail)

            self._net.measurement.drop_duplicates(inplace=True)

    def cluster_failed_ders_by_distance(
            self,
            failed_ders: List[str],
            feasible_range: int,
            der_bus: Dict[str, int],
    ) -> List[List[str]]:
        """
        Cluster the failed DERs into groups according to a target size, based on
        precomputed distances between DERs.

        Args:
            failed_ders: List of DER IDs to cluster.
            feasible_range: Number of clusters to form.
            der_bus: Mapping from DER ID to the bus number where it is located.

        Returns:
            A list of clusters (each cluster is a list of DER IDs).
        """
        # 1) Map each DER to its index in the matrix
        der_idx = {der: i for i, der in enumerate(failed_ders)}
        n = len(failed_ders)

        # 2) Build the distance matrix from our cache
        dist_mat = np.full((n, n), np.inf)
        np.fill_diagonal(dist_mat, 0.0)
        for d1, i in der_idx.items():
            for d2, j in der_idx.items():
                if i == j:
                    continue
                # lookup in cache, default to inf if missing
                dist_mat[i, j] = self._der_distance.get((d1, d2), np.inf)

        # 3) Replace infinities with a large finite number for clustering
        finite_dm = np.where(np.isinf(dist_mat), 1e9, dist_mat)

        # 4) K-Medoids clustering on the precomputed matrix
        kmed = KMedoids(n_clusters=feasible_range, metric="precomputed", random_state=0)
        labels = kmed.fit_predict(finite_dm)

        # 5) Group DERs by cluster label
        clusters = {}
        for der, lab in zip(failed_ders, labels):
            clusters.setdefault(lab, []).append(der)
        clusters_list = list(clusters.values())

        # 6) Sort clusters by custom “weight” (optional, as before)
        def cluster_weight(cluster: List[str]) -> float:
            total = 0
            for eid in cluster:
                prefix, idx_str = eid.split("-", 1)
                idx = int(idx_str)
                if prefix == SimulatorAttributes.STATIC_GEN_ID:
                    total += 1 + idx
                elif prefix == SimulatorAttributes.STORAGE_ID:
                    total += 2 + idx
            return total

        clusters_list.sort(key=cluster_weight, reverse=True)
        return clusters_list

    def _precompute_der_distances(self) -> None:
        """
        Compute and cache shortest-path distances between every pair of DERs
        so we don't call top.calc_distance_to_bus repeatedly.
        """
        # Map each DER EID to its bus
        der_bus: Dict[str, int] = {}
        for eid in self._child_entities:
            # child_entities keys are like "StaticGen-3", "Storage-5", "Load-2"
            if eid.startswith(SimulatorAttributes.STATIC_GEN_ID):
                idx = int(eid.split('-', 1)[1])
                der_bus[eid] = int(self._net.sgen.at[idx, 'bus'])
            elif eid.startswith(SimulatorAttributes.STORAGE_ID):
                idx = int(eid.split('-', 1)[1])
                der_bus[eid] = int(self._net.storage.at[idx, 'bus'])
            # we skip loads here since clustering is only on failed DERs

        # For each unique bus, compute once the distance‐to‐all‐buses array
        bus_distances_cache: Dict[int, np.ndarray] = {}
        for bus in set(der_bus.values()):
            bus_distances_cache[bus] = top.calc_distance_to_bus(self._net, bus)

        # Build a full‐mesh cache: (eid1, eid2) → distance
        self._der_distance: Dict[tuple[str, str], float] = {}
        for eid1, eid2 in itertools.combinations(der_bus.keys(), 2):
            b1, b2 = der_bus[eid1], der_bus[eid2]
            dist = 0.0 if b1 == b2 else bus_distances_cache[b1][b2]
            # store both orderings for easy lookup
            self._der_distance[(eid1, eid2)] = dist
            self._der_distance[(eid2, eid1)] = dist
