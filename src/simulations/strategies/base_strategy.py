# File: src/simulations/strategies/base_strategy.py

"""
This module defines a base (abstract) control strategy interface for Mosaik
simulations. The `BaseControlStrategy` class specifies the minimal methods
necessary for creating and connecting controllers and the grid entity within
a Mosaik scenario. Implementations should subclass `BaseControlStrategy`
to provide specific strategies (e.g., centralized DC-OPF, decentralized PID).
"""

import abc
from typing import Any, Dict, List, Optional, Tuple

import mosaik
from mosaik.scenario import ModelFactory
import pandapower as pp
from pandas import DataFrame


class BaseControlStrategy(metaclass=abc.ABCMeta):
    """
    An abstract base class defining the interface for creating and connecting
    control-related simulators/entities in a Mosaik scenario.

    Concrete subclasses must provide implementations for:
      - create_grid_entity(...)
      - create_controllers(...)
      - connect_controllers(...)
    """

    @abc.abstractmethod
    def create_grid_entity(
        self,
        grid_sim: ModelFactory,
        net: pp.pandapowerNet,
        base_values_grid: List[float],
        profile_data: Optional[Tuple[Dict[Tuple[str, str], DataFrame], int]] = None,
        **kwargs: Any
    ) -> Any:
        """
        Create the grid entity for the simulation using the specified pandapower
        network (`net`). This is typically done by calling the `grid_sim`
        (Mosaik simulator) with relevant parameters.

        Args:
            grid_sim: A Mosaik `ModelFactory` referencing the grid simulator.
            net: The pandapower network to be simulated.
            profile_data: An optional tuple of (profile_dict, time_offset) to apply
              time-series load/generation data.
            base_values_grid: A list of base values for the grid entity.
            **kwargs: Additional strategy-specific parameters.

        Returns:
            A reference (or handle) to the created grid entity.
        """
        raise NotImplementedError(
            "Subclasses must implement `create_grid_entity()`."
        )

    @abc.abstractmethod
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
        Create simulator entities such as PID controllers, central controllers,
        or failure simulators, and return references in a dictionary.

        Args:
            world: The Mosaik `World` instance for the scenario.
            net: The pandapower network (if needed for referencing).
            sgens: A list of static generator entities to be managed or controlled.
            storages: A list of storage entities to be managed or controlled.
            der_states: Optional dictionary describing DER (Distributed Energy Resource)
              state schedules or failures, keyed by entity ID.
            time_resolution: The simulation's time resolution (seconds per step).
            step_sizes: Dictionary of step sizes for different simulators.
            **kwargs: Additional strategy-specific parameters.

        Returns:
            A dictionary of references to newly created simulators/entities.
        """
        raise NotImplementedError(
            "Subclasses must implement `create_controllers()`."
        )

    @abc.abstractmethod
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
        Connect newly created control simulators to the grid, DERs (sgens/storages),
        and the aFRR target (if applicable). This wiring defines how data flows
        between simulators in the scenario.

        Args:
            world: The Mosaik `World` instance for the scenario.
            grid: Reference to the grid entity created by `create_grid_entity()`.
            controllers: Dictionary of references to newly created controllers
              and related simulators.
            sgens: A list of static generator entities in the scenario.
            storages: A list of storage entities in the scenario.
            afrr_target: Reference to the aFRR target entity (if used).
            **kwargs: Additional strategy-specific parameters.

        Returns:
            None
        """
        raise NotImplementedError(
            "Subclasses must implement `connect_controllers()`."
        )


    def _create_failure_entities(
        self,
        failure_sim: ModelFactory,
        ders: List[Any],
        id_prefix: str,
        der_states: Optional[Dict[str, List[Tuple[float, Any]]]] = None
    ) -> List[Any]:
        """
        Create multiple failure simulator entities for a list of DERs, each
        optionally configured with a portion of the DER failure states.

        Args:
            failure_sim: A Mosaik `ModelFactory` for the failure simulator.
            ders: List of DER entities (sgens or storages).
            id_prefix: A short identifier (e.g., "StaticGen" or "Storage") to help
              locate relevant der_states.
            der_states: Optional dictionary specifying states for each DER.

        Returns:
            A list of created failure simulator entities corresponding to each DER.
        """
        failure_entities = []
        for idx, _ in enumerate(ders):
            der_id = f"{id_prefix}-{idx}"
            states = der_states.get(der_id, None) if der_states else None
            fsim = self._create_failure_entity(failure_sim, states)
            failure_entities.append(fsim)
        return failure_entities

    @staticmethod
    def _create_failure_entity(failure_sim: ModelFactory,
                               der_states: Optional[Dict[str, List[Tuple[float, Any]]]] = None
                               ) -> Any:
        """
        Create a failure simulator instance, optionally loading DER failure states.

        Args:
            failure_sim: A Mosaik `ModelFactory` referencing a failure simulator.
            der_states: Optional dictionary specifying state changes for DERs.

        Returns:
            A newly created failure simulator entity.
        """
        if der_states:
            return failure_sim.FailureSimulator(der_states=der_states)
        return failure_sim.FailureSimulator()
