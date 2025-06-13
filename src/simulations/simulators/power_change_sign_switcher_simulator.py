# src/simulations/simulators/power_change_sign_switcher_simulator.py

"""
This module provides a Mosaik simulator (PowerChangeSignSwitcher) that adapts
the sign convention for power changes. For instance, pandapower may treat
storage discharging as negative power, whereas a controller (like a PID)
could consider discharging as a positive change. This simulator flips the
sign of POWER_CHANGE inputs accordingly.
"""

import itertools
from typing import Any, Dict, List, Optional

import mosaik_api_v3
from typing_extensions import override

from src.simulations.utils.simulator_attributes import SimulatorAttributes


class PowerChangeSignSwitcher(mosaik_api_v3.Simulator):
    """
    Mosaik simulator that flips the sign of POWER_CHANGE for storage units.

    Many controllers treat an increase in power output as positive, while
    pandapower might interpret that same increase as negative (e.g., discharging).
    This simulator inverts the sign of POWER_CHANGE so the receiving component
    sees the correct sign for charging vs. discharging.
    """

    META: Dict[str, Any] = {
        "api_version": "3.0",
        "type": "time-based",
        "models": {
            SimulatorAttributes.POWER_CHANGE_SIGN_SWITCHER_MODEL: {
                "public": True,
                "params": [],
                "attrs": [SimulatorAttributes.POWER_CHANGE],
            },
        },
    }

    def __init__(self) -> None:
        """Initialize the PowerChangeSignSwitcher with default metadata."""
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
        Initialize the PowerChangeSignSwitcher simulator.

        Args:
            sid: Simulator ID assigned by Mosaik.
            time_resolution: Simulation time resolution in seconds (unused here).
            sim_params: Additional parameters (e.g., 'step_size').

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
    ) -> List[Dict[str, str]]:
        """
        Create one or more sign-switcher entities.

        Args:
            num: Number of sign switchers to create.
            model: The type of model to instantiate.
            model_params: Additional entity parameters (unused).

        Returns:
            A list of dictionaries describing the created entity(ies).
        """
        counter = self.eid_counters.setdefault(model, itertools.count())
        entities_info = []

        for _ in range(num):
            eid = f"{model}_{next(counter)}"
            # Initialize each entity with POWER_CHANGE = 0.0
            self._entities[eid] = {SimulatorAttributes.POWER_CHANGE: 0.0}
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
        Advance the simulation by one step, flipping the sign of POWER_CHANGE.

        Args:
            time: Current simulation time step (in Mosaik).
            inputs: A nested dictionary {entity_id -> {attr -> {src_id -> val}}}.
            max_advance: The maximum time step the simulator can advance
                         (unused here).

        Returns:
            The next simulation time step (time + _step_size).
        """
        for eid, entity_data in self._entities.items():
            if eid not in inputs:
                continue

            # Gather new POWER_CHANGE values and invert them
            temp_ctrl_val = entity_data[SimulatorAttributes.POWER_CHANGE]
            for attr, src_value_dict in inputs[eid].items():
                if attr == SimulatorAttributes.POWER_CHANGE:
                    val_sum = sum(src_value_dict.values())
                    temp_ctrl_val = val_sum

            # Flip sign for storage logic
            entity_data[SimulatorAttributes.POWER_CHANGE] = -temp_ctrl_val

        return time + int(self._step_size)

    @override
    def get_data(
        self,
        outputs: Dict[str, List[str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Provide the inverted POWER_CHANGE data to connected simulators.

        Args:
            outputs: Mapping of entity IDs to requested attributes.

        Returns:
            A dictionary {entity_id: {attr: val}} with the sign-switched data.
        """
        data: Dict[str, Dict[str, float]] = {}
        for eid, attrs in outputs.items():
            # If no entity data is found, return empty
            entity_data = self._entities.get(eid, {})
            data[eid] = {}
            for attr in attrs:
                if attr in entity_data:
                    data[eid][attr] = entity_data[attr]
        return data
