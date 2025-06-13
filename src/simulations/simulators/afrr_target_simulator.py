"""
This module provides an AFRRTargetSimulator class that generates aFRR (Automatic Frequency
Restoration Reserve) target signals over time. The target can remain steady or vary within
a specified range. The simulation time resolution and step size are configurable.
"""

from typing import Any, Dict, List

import mosaik_api_v3
from typing_extensions import override

from src.simulations.utils.simulator_attributes import SimulatorAttributes


class AFRRTargetSimulator(mosaik_api_v3.Simulator):
    """Simulates aFRR (Automatic Frequency Restoration Reserve) target signals over time.

    This simulator can produce a random sequence of target values or keep the target
    value steady. Each step in the simulation updates the current aFRR target based
    on an internal list of targets.

    Attributes:
        aFRR_target (float): The current aFRR target value.
        aFRR_targets (List[float]): Precomputed sequence of aFRR target values.
        _step_size (float): The simulation step size.
        sid (str): The simulator ID assigned by Mosaik.
        base_value_of_grid_in_mw (float): Base power level for the grid in MW.
        power_range_of_grid_in_mw (float): Range around the base power for random variation.
        time_resolution (float): Time resolution in seconds for the simulation.
    """

    META = {
        "api_version": "3.0",
        "type": "time-based",
        "models": {
            SimulatorAttributes.AFRR_TARGET_SIM_MODEL: {
                "public": True,
                "params": ["afrr_setpoints"],
                "attrs": [SimulatorAttributes.AFRR_TARGET_STR],
            },
        },
    }

    def __init__(self) -> None:
        """Initialize the AFRRTargetSimulator with default settings."""
        super().__init__(self.META)
        self.aFRR_target: float = 0.0
        self._step_size: int = 1
        self.sid: str = ""
        self.base_value_of_grid_in_mw: float = 0.0
        self.power_range_of_grid_in_mw: float = 0.0
        self.time_resolution: float = 1.0
        self.afrr_setpoints: List[float] = []

    @override
    def init(self, sid: str, time_resolution: float = 1.0, **sim_params: Any) -> Dict[str, Any]:
        """Initialize the AFRR target simulator.

        Args:
            sid: Simulator ID assigned by Mosaik.
            time_resolution: The simulation time resolution in seconds.
            **sim_params: Additional simulator parameters (e.g., 'step_size').

        Returns:
            The simulator's metadata dictionary.
        """
        self.sid = sid
        self.time_resolution = time_resolution
        self._step_size = sim_params.get("step_size", 1.0)
        return self.meta

    @override
    def create(self, num: int, model: str, **model_params: Any) -> List[Dict[str, str]]:
        """Create a single AFRRTargetSimulator entity.

        Args:
            num: Number of entities to create (must be 1).
            model: Name of the model (e.g., 'aFRRTargetSimulator').
            **model_params: Model-specific parameters such as 'base_value_of_grid_in_mw',
                'power_range_of_grid_in_mw', 'end_time', etc.

        Raises:
            ValueError: If more than one entity is requested.

        Returns:
            A list with a single dictionary describing the created entity.
        """
        if num != 1:
            raise ValueError("Only one aFRR Target Simulator entity can be created.")


        self.afrr_setpoints = model_params.get("afrr_setpoints")
        eid = f"{model}_0"
        return [{"eid": eid, "type": model}]

    @override
    def step(self, time: int, inputs: Dict[str, Any], max_advance: int) -> int:
        """Advance the AFRR target simulation by one step.

        The index in the `aFRR_targets` list is computed based on the simulation
        time and step size. If the computed index exceeds the length of the target
        list, the index is pinned to the last valid entry.

        Args:
            time: Current simulation time step.
            inputs: Input data from connected entities (not used here).
            max_advance: The maximum time step the simulator can advance.

        Returns:
            The next simulation time step.
        """
        index = round(time / self._step_size)
        if index >= len(self.afrr_setpoints):
            index = len(self.afrr_setpoints) - 1

        self.aFRR_target = self.afrr_setpoints[index]
        return time + self._step_size

    @override
    def get_data(self, outputs: Dict[str, List[str]]) -> Dict[str, Dict[str, float]]:
        """Provide aFRR target data to other simulators.

        Args:
            outputs: Mapping of entity IDs to the list of requested attributes.

        Returns:
            A dictionary with aFRR target values requested by connected entities.
        """
        data: Dict[str, Dict[str, float]] = {}
        for eid, attrs in outputs.items():
            if eid == f"{SimulatorAttributes.AFRR_TARGET_SIM_MODEL}_0":
                data[eid] = {}
                for attr in attrs:
                    if attr == SimulatorAttributes.AFRR_TARGET_STR:
                        data[eid][attr] = self.aFRR_target
        return data
