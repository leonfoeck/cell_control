# src/simulations/simulators/limit_sign_switcher_simulator.py

"""
This module provides a simulator (LimitSignSwitcher) that adapts the sign convention
for power limits. In many contexts, pandapower considers discharging of a storage
device as negative power, whereas controllers (like PID) might consider the same
action as a positive power change. This simulator inverts relevant inputs to unify
those conventions.
"""

import itertools
from typing import Any, Dict, List, Optional

import mosaik_api_v3
from typing_extensions import override

from src.simulations.utils.simulator_attributes import SimulatorAttributes


class LimitSignSwitcher(mosaik_api_v3.Simulator):
    """
    Mosaik simulator that flips the sign of power limits for storage units.

    In particular, it receives reduction and increase limits as positive
    values but outputs them with the opposite sign, matching the convention
    that charging power is positive and discharging is negative.
    """

    META = {
        "api_version": "3.0",
        "type": "time-based",
        "models": {
            SimulatorAttributes.LIMIT_SIGN_SWITCHER_MODEL: {
                "public": True,
                "params": [],
                "attrs": [
                    SimulatorAttributes.POWER_REDUCTION_LIMIT,
                    SimulatorAttributes.POWER_INCREASE_LIMIT
                ],
            },
        },
    }

    def __init__(self) -> None:
        """Initialize the LimitSignSwitcher with default metadata."""
        super().__init__(self.META)
        self.sid: Optional[str] = None
        self._step_size: float = 1.0
        self.eid_counters: Dict[str, itertools.count] = {}
        self._entities: Dict[str, Dict[str, float]] = {}

    @override
    def init(
            self,
            sid: str,
            time_resolution: float = 1.0,
            **sim_params: Any
    ) -> Dict[str, Any]:
        """
        Initialize the LimitSignSwitcher simulator.

        Args:
            sid: Simulator ID assigned by Mosaik.
            time_resolution: Simulation time resolution in seconds (unused here).
            sim_params: Additional parameters (like 'step_size').

        Returns:
            The simulator's metadata dictionary.
        """
        self.sid = sid
        self._step_size = sim_params.get("step_size", 1.0)
        return self.meta

    @override
    def create(
            self,
            num: int,
            model: str,
            **model_params: Any
    ) -> List[Dict[str, Any]]:
        """
        Create one or more LimitSignSwitcher entities.

        Args:
            num: Number of sign switchers to create.
            model: The type of model to instantiate (must match
                   `SimulatorAttributes.LIMIT_SIGN_SWITCHER_MODEL`).
            model_params: Additional entity parameters (unused).

        Returns:
            A list of dictionaries describing the created entity(ies).
        """
        # Ensure we keep track of each model's creation count
        counter = self.eid_counters.setdefault(model, itertools.count())
        entities = []
        for _ in range(num):
            eid = f"{model}_{next(counter)}"
            # Initialize each entity's values
            self._entities[eid] = {
                SimulatorAttributes.POWER_REDUCTION_LIMIT: 0.0,
                SimulatorAttributes.POWER_INCREASE_LIMIT: 0.0,
            }
            entities.append({"eid": eid, "type": model})
        return entities

    @override
    def step(
            self,
            time: int,
            inputs: Dict[str, Dict[str, Dict[str, float]]],
            max_advance: int
    ) -> int:
        """
        Advance the simulation by one step, flipping sign conventions for
        power reduction/increase limits.

        Args:
            time: Current simulation time step (in Mosaik steps).
            inputs: A nested dictionary of {entity_id -> {attr: {src_id: val}}}.
            max_advance: The maximum time step the simulator can advance
                         (unused here).

        Returns:
            The next simulation time step (time + _step_size).
        """
        # For each local entity, check for new inputs
        for eid, entity_data in self._entities.items():
            if eid not in inputs:
                continue

            received_attrs = inputs[eid]
            temp_min = entity_data[SimulatorAttributes.POWER_REDUCTION_LIMIT]
            temp_max = entity_data[SimulatorAttributes.POWER_INCREASE_LIMIT]

            # Aggregate input values
            for attr, values in received_attrs.items():
                val_sum = sum(values.values())
                if attr == SimulatorAttributes.POWER_REDUCTION_LIMIT:
                    temp_min = val_sum
                elif attr == SimulatorAttributes.POWER_INCREASE_LIMIT:
                    temp_max = val_sum

            # Invert logic: The sign convention for storage (charging vs. discharging)
            # is opposite. So we flip the min and max.
            entity_data[SimulatorAttributes.POWER_REDUCTION_LIMIT] = -temp_max
            entity_data[SimulatorAttributes.POWER_INCREASE_LIMIT] = -temp_min

        return time + int(self._step_size)

    @override
    def get_data(
            self,
            outputs: Dict[str, List[str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Provide inverted limit data from the sign switchers.

        Args:
            outputs: Mapping of entity IDs to requested attributes.

        Returns:
            A dictionary of {entity_id: {attr: val}} containing the
            requested sign-switched limit values.
        """
        data: Dict[str, Dict[str, float]] = {}
        for eid, attrs in outputs.items():
            entity_data = self._entities.get(eid, {})
            data[eid] = {
                attr: entity_data[attr] for attr in attrs if attr in entity_data
            }
        return data
