"""
This module provides a FailureSimulator class that manages the operational states of
DERs (Distributed Energy Resources) and processes incoming control signals.

Depending on the scheduled DER state (e.g., fully functional, device failure, or
communication failure), the simulator adjusts the DER's output accordingly.
"""

import heapq
import itertools
from typing import Any, Dict, List

import mosaik_api_v3
import numpy as np
from typing_extensions import override

from src.simulations.utils.der_state import DERState
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class FailureSimulator(mosaik_api_v3.Simulator):
    """Simulator that transitions DERs between operational states (fully functional,
    device failure, communication failure) and modifies their outputs accordingly.

    The simulator:
      - Maintains a heap of scheduled DER state transitions (time, new_state).
      - Adjusts DER outputs based on their state.
        if False, the output is set to zero upon device failure.

    Attributes:
        sid (str): Simulator ID.
        time_resolution (float): Simulation time resolution in seconds.
        _step_size (float): Size of each simulation step.
        _entities (Dict[str, Dict[str, Any]]): Keeps track of each entity's state and attributes.
          - Includes `der_states` for scheduled state transitions.
          - Includes the current DERState and stored power/last power for each entity.
    """

    META = {
        "api_version": "3.0",
        "type": "time-based",
        "models": {
            SimulatorAttributes.FAILURE_SIM_MODEL: {
                "public": True,
                "params": ["der_states"],
                "attrs": [
                    SimulatorAttributes.POWER_CHANGE,
                    "VM_PU", "Q[MVar]"
                ],
            },
        },
    }

    def __init__(self) -> None:
        """Initialize the FailureSimulator with default metadata and parameters."""
        super().__init__(self.META)
        self.sid: str = ""
        self.time_resolution: float = 1.0
        self._step_size: int = 1

        # Each entity is stored in _entities, keyed by EID.
        self._entities: Dict[str, Dict[str, Any]] = {}
        self.eid_counters: Dict[str, Any] = {}
        self.centralized: bool = False
        self.request_channel: bool = True

    @override
    def init(self, sid: str, time_resolution: float = 1.0, **sim_params: Any) -> Dict[str, Any]:
        """Initialize the simulator with a unique ID and time resolution.

        Args:
            sid: Simulator ID.
            time_resolution: Simulation time resolution in seconds.

        Returns:
            The simulator's metadata dictionary.
        """
        self.sid = sid
        self.time_resolution = time_resolution
        self._step_size = sim_params.get("step_size", 1.0)
        self.request_channel = sim_params.get("request_channel", True)
        self.centralized = sim_params.get("centralized", False)
        return self.meta

    @override
    def create(self, num: int, model: str, **model_params: Any) -> List[Dict[str, str]]:
        """Create instances of the FailureSimulator model.

        Args:
            num: Number of entities to create.
            model: Name of the model being instantiated (e.g., 'FailureSimulator').
            **model_params: Additional parameters (e.g., 'der_states' describing future state transitions).

        Returns:
            A list of dictionaries describing the created entities (e.g., [{'eid': 'FailureSimulator_0', 'type': 'FailureSimulator'}]).
        """
        der_states = model_params.get("der_states", []).copy()

        if der_states:
            heapq.heapify(der_states)

        counter = self.eid_counters.setdefault(model, itertools.count())
        entities = []
        for _ in range(num):
            eid = f"{model}_{next(counter)}"
            self._entities[eid] = {
                "der_states": der_states,
                SimulatorAttributes.POWER_CHANGE: 0.0,
                "VM_PU": 0.0,
                "current_state": DERState.FULLY_FUNCTIONAL,
            }
            entities.append({"eid": eid, "type": model})

        return entities

    @override
    def step(
            self,
            time: int,
            inputs: Dict[str, Dict[str, Dict[str, float]]],
            max_advance: int,
    ) -> int:
        """Advance the simulation by one time step, updating DER states and processing inputs.

        Args:
            time: Current simulation time step.
            inputs: Incoming data from connected simulators (e.g., updated power signals).
            max_advance: Maximum allowed time advance (unused here).

        Returns:
            The next simulation time step.
        """
        for eid, data in self._entities.items():
            der_states = data["der_states"]
            # Update the DER's state if there's a transition scheduled for this time
            self._handle_scheduled_state_changes(time, der_states, data)

            # Process incoming attribute updates for this entity
            if eid in inputs:
                for attr, values in inputs[eid].items():
                    data[attr] = list(values.values())[0]
                # received_attrs = inputs[eid]
                # if self.centralized:
                #    if np.isclose(((time - 1) * self.time_resolution) % 4, 0.0, atol=1e-6) or time == 0:
                #        self._apply_received_attributes(data, received_attrs)
                # else:
                #    self._apply_received_attributes(data, received_attrs)

        return time + self._step_size

    @override
    def get_data(self, outputs: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
        """Provide simulation outputs based on the current states of the entities.

        Args:
            outputs: A dictionary of {entity_id: [list_of_requested_attributes]}.

        Returns:
            A dictionary with the requested attribute values for each entity.
        """
        data: Dict[str, Dict[str, Any]] = {}
        for eid, attrs in outputs.items():
            entity = self._entities[eid]
            current_state = entity["current_state"]
            data[eid] = {}

            for attr in attrs:
                data[eid][attr] = self._resolve_power_change(entity, current_state, attr)

        return data

    def _handle_scheduled_state_changes(
            self,
            current_time: int,
            der_states_heap: List[Any],
            entity_data: Dict[str, Any],
    ) -> None:
        """Pop scheduled DER state changes from the heap if the time has come."""
        while der_states_heap and der_states_heap[0][0] / self.time_resolution <= current_time:
            time_heap, new_state = heapq.heappop(der_states_heap)
            if self.request_channel and new_state == DERState.RESPONSE_FAILURE:
                heapq.heappush(der_states_heap, (time_heap + 0.1, DERState.REQUEST_FAILURE))
            ex_state = entity_data["current_state"]

            entity_data["current_state"] = new_state
            if ex_state == DERState.DEVICE_FAILURE and new_state == DERState.FULLY_FUNCTIONAL:
                entity_data[SimulatorAttributes.POWER_CHANGE] = 0.0

    def _resolve_power_change(
            self, entity_data: Dict[str, Any], current_state: DERState, attribute: str
    ):
        """Return the entity's current POWER_CHANGE attribute, adjusted for its operational state.

        If the entity is fully functional, return its stored POWER_CHANGE.
        If device failure:
            - Otherwise, set power output to 0.0.
        If communication failure:
            - Otherwise, hold the last known power output.

        Args:
            entity_data: The dictionary with the entity's state and attributes.
            current_state: The DER's current operational state.

        Returns:
            The adjusted or original power output.
        """
        if entity_data[attribute] == DERState.UNRESPONSIVE:
            return DERState.UNRESPONSIVE
        if current_state == DERState.DEVICE_FAILURE and self.request_channel:
            return DERState.DEVICE_FAILURE
        elif current_state == DERState.DEVICE_FAILURE and not self.request_channel:
            return DERState.UNRESPONSIVE
        elif current_state == DERState.RESPONSE_FAILURE and self.centralized and not self.request_channel:
            return DERState.UNRESPONSIVE
        elif current_state == DERState.REQUEST_FAILURE and self.centralized and self.request_channel:
            return DERState.COMMUNICATION_FAILURE
        elif current_state == DERState.REQUEST_FAILURE and not self.request_channel:
            return DERState.UNRESPONSIVE
        else:
            return entity_data[attribute]
