# src/simulations/simulators/pid_controller_simulator.py

"""
This module provides a Mosaik-based simulator (PIDControllerSimulator) that wraps
multiple PID controllers. It manages their creation and handles step-based updates
to produce control outputs, such as power adjustments, based on error signals
and optional limit constraints.
"""
import heapq
import itertools
from typing import Any, Dict, List, Optional, Set

import mosaik_api_v3
from typing_extensions import override

from src.simulations.controllers.pid_controller import PIDController
from src.simulations.utils.der_state import DERState
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class PIDControllerSimulator(mosaik_api_v3.Simulator):
    """
    Mosaik simulator for PID controllers.

    This simulator:
      - Creates multiple PID controllers with given gains (Kp, Ki, Kd).
      - Receives error inputs and min/max constraints from other simulators.
      - Updates each PID output at every simulation step.
      - Provides PID outputs back to connected simulators or entities.
    """

    META: Dict[str, Any] = {
        "api_version": "3.0",
        "type": "time-based",
        "models": {
            SimulatorAttributes.PID_SIM_MODEL: {
                "public": True,
                "params": ["kp", "ki", "kd", "power_change_control", "use_ramp_rate", "der_states", "sum_sgens", "sum_storages"],
                "attrs": [
                    SimulatorAttributes.ERROR,
                    SimulatorAttributes.POWER_CHANGE,
                    SimulatorAttributes.POWER_REDUCTION_LIMIT,
                    SimulatorAttributes.POWER_INCREASE_LIMIT,
                ],
                "any_inputs": True,
            }
        },
    }

    def __init__(self) -> None:
        """Initialize the PIDControllerSimulator with default metadata."""
        super().__init__(self.META)
        self._sid: Optional[str] = None
        self._step_size: float = 1.0

        # Track creation of simulator entities
        self.eid_counters: Dict[str, itertools.count] = {}
        # Store PIDController objects, keyed by entity ID
        self._entities: Dict[str, Dict[str]] = {}
        self.currently_failed_ders: Set[str] = set()

        self.time_resolution: float = 1.0
        self.power_change_control: bool = True
        self._der_states: List[str] = []

    @override
    def init(
        self,
        sid: str,
        time_resolution: float = 1.0,
        **sim_params: Any
    ) -> Dict[str, Any]:
        """
        Initialize the PID Controller Simulator for Mosaik.

        Args:
            sid: Unique simulator ID assigned by Mosaik.
            time_resolution: Simulation time resolution in seconds.
            sim_params: Additional parameters such as 'step_size', or
                        'power_change_control'.

        Returns:
            The simulator's metadata dictionary.
        """
        self._sid = sid
        self.time_resolution = time_resolution
        self._step_size = sim_params.get("step_size", 1.0)
        self.power_change_control = sim_params.get("power_change_control", True)
        self.use_ramp_rate = sim_params.get("use_ramp_rate", False)
        sum_sgens = sim_params.get("sum_sgens",1)
        sum_storages = sim_params.get("sum_storages",1)
        sgen_to_pid_mapping = {f"{SimulatorAttributes.STATIC_GEN_MODEL_STR}-{i}": f"{SimulatorAttributes.PID_SIM_MODEL}_{i}" for i in range(sum_sgens)}
        storage_to_pid_mapping = {f"{SimulatorAttributes.STORAGE_MODEL_STR}-{i}": f"{SimulatorAttributes.PID_SIM_MODEL}_{i+sum_sgens}" for i in range(sum_storages)}
        self.der_to_pid_mapping = {**sgen_to_pid_mapping, **storage_to_pid_mapping}
        der_states_dict = sim_params.get("der_states", {})
        if der_states_dict is not None and der_states_dict != {}:
            der_list = [
                (entry[0], der_id, entry[1])
                for der_id, state_list in der_states_dict.items()
                for entry in state_list
            ]
            heapq.heapify(der_list)
            self.der_states = der_list
        else:
            self.der_states = []
        return self.meta

    @override
    def create(
        self,
        num: int,
        model: str,
        **model_params: Any
    ) -> List[Dict[str, str]]:
        """
        Create one or more PIDController entities.

        Each entity is assigned a unique ID and instantiates an internal
        PIDController object with the specified parameters (Kp, Ki, Kd, etc.).

        Args:
            num: Number of PID controllers to create.
            model: The model name ('PIDController').
            model_params: PID gains and possibly other settings like dt or
                          power_change_control (passed to PIDController).

        Returns:
            A list of dictionaries describing the created entities.
        """
        counter = self.eid_counters.setdefault(model, itertools.count())
        entities_info = []

        for _ in range(num):
            eid = f"{model}_{next(counter)}"
            # The dt is time_resolution * step_size to scale controller updates
            pid_instance = PIDController(**model_params, dt=self.time_resolution * self._step_size)
            self._entities[eid] = {"instance": pid_instance, "state": DERState.FULLY_FUNCTIONAL}
            entities_info.append({"eid": eid, "type": model})

        return entities_info

    @override
    def step(
        self,
        time: int,
        inputs: Dict[str, Dict[str, Dict[str, float]]],
        max_advance: int
    ) -> int:
        """
        Advance the simulation by one time step, updating each PID controller
        according to received inputs.

        Args:
            time: Current simulation time step (in Mosaik).
            inputs: A nested dictionary mapping entity IDs to attribute values.
            max_advance: Mosaik-provided maximum time step increment (unused here).

        Returns:
            The next simulation time step (time + _step_size).
        """

        if len(self.der_states) > 0:
            while self.der_states and round(self.der_states[0][0] / self.time_resolution)-1 <= time:
                _, eid, state = heapq.heappop(self.der_states)
                if state == DERState.FULLY_FUNCTIONAL and eid in self.currently_failed_ders:
                    if self._entities[self.der_to_pid_mapping[eid]]["state"] == DERState.DEVICE_FAILURE:
                        self._entities[self.der_to_pid_mapping[eid]]["state"] = DERState.FULLY_FUNCTIONAL
                        self._entities[self.der_to_pid_mapping[eid]]["instance"].reset()
                        inputs[self.der_to_pid_mapping[eid]][SimulatorAttributes.ERROR] = {"": 0.0}
                    self.currently_failed_ders.remove(eid)
                elif state == DERState.DEVICE_FAILURE:
                    self._entities[self.der_to_pid_mapping[eid]]["state"] = state
                    self.currently_failed_ders.add(eid)
        for eid, controller_data in self._entities.items():
            if eid not in inputs:
                continue

            controller = controller_data["instance"]
            # If there's an error input, set it on the controller
            error_dict = inputs[eid].get(SimulatorAttributes.ERROR)
            if error_dict is not None:
                error_sum = sum(error_dict.values())
                controller.set_error(error_sum)
            attrs = inputs[eid]
            p_min, p_max = controller.get_actuator_limits()

            # Process limit attributes
            for attr, values in attrs.items():
                val_sum = sum(values.values())
                if attr == SimulatorAttributes.POWER_REDUCTION_LIMIT:
                    p_min = val_sum
                elif attr == SimulatorAttributes.POWER_INCREASE_LIMIT:
                    p_max = val_sum

            controller.set_actuator_limits(p_min, p_max)

            # Update the PID controller with the current simulation time
            # (or simply pass time as the 'elapsed_time' reference).
            controller.update(time * self.time_resolution)

        return time + int(self._step_size)

    @override
    def get_data(
        self,
        outputs: Dict[str, List[str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Provide PID controller outputs to connected simulators.

        Args:
            outputs: A mapping of entity IDs to lists of requested attributes.

        Raises:
            ValueError: If an unknown attribute is requested.

        Returns:
            A dictionary: {entity_id: {attr_name: attr_value}}
        """
        data: Dict[str, Dict[str, float]] = {}

        for eid, attrs in outputs.items():
            if eid not in self._entities:
                # No data for unknown or uncreated entity
                data[eid] = {}
                continue

            pid_controller = self._entities[eid]["instance"]
            data[eid] = {}
            for attr in attrs:
                # Validate attribute presence
                if attr not in self.meta["models"][SimulatorAttributes.PID_SIM_MODEL]["attrs"]:
                    raise ValueError(f'Unknown output attribute "{attr}" for PIDController.')

                # Provide the control output for 'POWER_CHANGE'
                if attr == SimulatorAttributes.POWER_CHANGE:
                    data[eid][attr] = pid_controller.get_control_output()

        return data
