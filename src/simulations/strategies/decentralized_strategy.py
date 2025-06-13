# File: src/simulations/strategies/decentralized_strategy.py

"""
This module defines a decentralized control strategy (DecentralizedStrategy)
that implements a PID-based approach. It sets up the grid entity to handle
dynamic power changes, creates PID controllers (one per DER), manages failure
simulators, and optionally includes additional sign switchers for adjusting
power limit directions and sign conventions.
"""

from typing import Any, Dict, List, Optional, Tuple

import mosaik
import numpy as np
import pandapower as pp
from mosaik.scenario import ModelFactory
from pandas import DataFrame

from src.simulations.strategies.base_strategy import BaseControlStrategy
from src.simulations.utils.net_checker import reset_grid
from src.simulations.utils.profiles import apply_profiles
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class DecentralizedStrategy(BaseControlStrategy):
    """
    A strategy class for a PID-based (decentralized) control approach.

    Responsibilities:
      - Create a grid entity configured for dynamic power changes and/or ramp rates.
      - Create PID controllers for static generators and storage units,
        plus optional sign switchers and failure simulators.
      - Connect all these simulators to the Mosaik world entities (grid, aFRR target, etc.).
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
        Create the grid entity for the simulation, enabling dynamic power changes
        and optional ramp rate enforcement.

        Args:
            grid_sim: A Mosaik ModelFactory referencing the grid simulator.
            net: The pandapower network to be simulated.
            profile_data: An optional tuple (profile_dict, time_offset) for load/generation profiles.
            base_values_grid: A list of base values for the grid entity.
            **kwargs: Additional parameters such as 'power_change_control', 'use_ramp_rate'.

        Returns:
            A reference to the created Grid entity.
        """
        power_change_control = kwargs.get("power_change_control", True)
        use_ramp_rate = kwargs.get("use_ramp_rate", False)
        s_nom = kwargs.get("s_nom")

        if profile_data is None:
            return grid_sim.Grid(
                net=net,
                take_power_values_dynamic=power_change_control,
                use_ramp_rate=use_ramp_rate,
                base_values_grid=base_values_grid, centralized=False,
                s_nom=s_nom
            )
        return grid_sim.Grid(
            net=net,
            take_power_values_dynamic=power_change_control,
            use_ramp_rate=use_ramp_rate,
            base_values_grid=base_values_grid,
            profiles=profile_data[0],
            time_offset=profile_data[1], s_nom=s_nom, centralized=False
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
        Create simulator entities for the decentralized strategy.

        This typically involves:
          - PID controllers for static generators (sgens) and storages.
          - Failure simulators (if any DER states are defined).
          - Sign switchers for limit and power change signals, if needed.

        Args:
            world: Mosaik world instance for starting and managing simulators.
            net: The pandapower network (unused here but provided for consistency).
            sgens: List of static generator entities from the grid.
            storages: List of storage entities from the grid.
            der_states: Optional dictionary describing DER failures or states.
            time_resolution: The simulation time resolution (seconds per step).
            step_sizes: A dictionary of step sizes for each simulator type.
            **kwargs: Additional parameters such as 'pid_gains_sgen' and
                      'pid_gains_storage' for PID creation, or 'power_change_control'.

        Returns:
            A dictionary with references to the PID simulators, failure simulators,
            sign switchers, etc.
        """
        pid_gains_sgen = kwargs.get("pid_gains_sgen", [])
        pid_gains_storage = kwargs.get("pid_gains_storage", [])
        power_change_control = kwargs.get("power_change_control", True)
        use_ramp_rate = kwargs.get("use_ramp_rate", False)
        base_values_grid = kwargs.get("base_values_grid")
        profile_data = kwargs.get("profile_data")

        # Retrieve step sizes
        pid_sim_step_size = step_sizes[SimulatorAttributes.PID_SIM_ID]
        failure_sim_step_size = step_sizes[SimulatorAttributes.FAILURE_SIM_ID]
        limit_sign_switcher_step_size = step_sizes[SimulatorAttributes.LIMIT_SIGN_SWITCHER_ID]
        power_change_sign_switcher_step_size = step_sizes[SimulatorAttributes.POWER_CHANGE_SIGN_SWITCHER_ID]

        # Start the PID simulator
        pidsim = world.start(
            SimulatorAttributes.PID_SIM_ID,
            step_size=pid_sim_step_size,
            power_change_control=power_change_control,
            use_ramp_rate=use_ramp_rate,
            der_states=der_states,
            sum_storages=len(pid_gains_storage),
            sum_sgens=len(pid_gains_sgen)
        )

        # Start the failure simulator
        failure_sim = world.start(
            SimulatorAttributes.FAILURE_SIM_ID,
            step_size=failure_sim_step_size,
            power_change_control=power_change_control,
            centralized=False,
            request_channel=True
        )

        # Start sign switcher simulators
        limit_sign_switcher_sim = world.start(
            SimulatorAttributes.LIMIT_SIGN_SWITCHER_ID,
            step_size=limit_sign_switcher_step_size
        )
        power_change_sign_switcher_sim = world.start(
            SimulatorAttributes.POWER_CHANGE_SIGN_SWITCHER_ID,
            step_size=power_change_sign_switcher_step_size
        )

        if profile_data is not None:
            apply_profiles(net, profile_data[0], profile_data[1])
        reset_grid(net)

        # Create actual PID controllers
        pid_controllers_sgens = self._create_pid_controllers(pidsim, pid_gains_sgen)
        pid_controllers_storages = self._create_pid_controllers(pidsim, pid_gains_storage)

        # Create failure sim entities for sgens and storages
        failure_sgens = self._create_failure_entities(failure_sim=failure_sim, ders=sgens,
                                                               id_prefix=SimulatorAttributes.STATIC_GEN_ID,
                                                               der_states=der_states)
        failure_storages = self._create_failure_entities(failure_sim=failure_sim, ders=storages,
                                                               id_prefix=SimulatorAttributes.STORAGE_ID,
                                                               der_states=der_states)

        # Create sign switcher entities for storages
        limit_sign_switchers = limit_sign_switcher_sim.LimitSignSwitcher.create(len(storages))
        power_change_sign_switchers = power_change_sign_switcher_sim.PowerChangeSignSwitcher.create(len(storages))

        return {
            "pidsim": pidsim,
            "pid_controllers_sgens": pid_controllers_sgens,
            "pid_controllers_storages": pid_controllers_storages,
            "failure_sim": failure_sim,
            "failure_sgens": failure_sgens,
            "failure_storages": failure_storages,
            "limit_sign_switchers": limit_sign_switchers,
            "power_change_sign_switchers": power_change_sign_switchers,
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
        Connect all simulators together in the Mosaik scenario, including:
          - aFRR target signals
          - PID controllers
          - Sign switchers
          - Failure simulators

        Args:
            world: Mosaik world instance.
            grid: The grid entity from `create_grid_entity()`.
            controllers: Dictionary containing references to PID controllers,
                         failure simulators, and sign switchers.
            sgens: List of static generator entities.
            storages: List of storage entities.
            afrr_target: The entity providing aFRR target signals.
            **kwargs: Additional arguments, such as 'power_change_control'.
        """

        pid_controllers_sgens = controllers["pid_controllers_sgens"]
        pid_controllers_storages = controllers["pid_controllers_storages"]
        failure_sgens = controllers["failure_sgens"]
        failure_storages = controllers["failure_storages"]
        limit_sign_switchers = controllers["limit_sign_switchers"]
        power_change_sign_switchers = controllers["power_change_sign_switchers"]

        # 1) Connect the aFRR target to the grid
        world.connect(afrr_target, grid, SimulatorAttributes.AFRR_TARGET_STR)

        # 2) Connect sgen PID controllers
        for i, pid_ctrl in enumerate(pid_controllers_sgens):
            # Connect the grid's error to each PID, with time shift for realistic feedback
            world.connect(
                grid, pid_ctrl,
                (SimulatorAttributes.FREQUENCY_DEVIATION, SimulatorAttributes.ERROR))
            # Provide power limit constraints from each sgen to the PID
            world.connect(
                sgens[i], pid_ctrl,
                SimulatorAttributes.POWER_REDUCTION_LIMIT,
                SimulatorAttributes.POWER_INCREASE_LIMIT)

            # PID output goes to the failure simulator
            world.connect(pid_ctrl, failure_sgens[i], SimulatorAttributes.POWER_CHANGE, time_shifted=True,
                          initial_data={SimulatorAttributes.POWER_CHANGE: 0.0})

            # The failure simulator output goes back to the sgen
            world.connect(failure_sgens[i], sgens[i], SimulatorAttributes.POWER_CHANGE)

        # 3) Connect storage PID controllers
        for i, pid_ctrl in enumerate(pid_controllers_storages):
            # Connect the grid's error to the PID
            world.connect(
                grid, pid_ctrl,
                (SimulatorAttributes.FREQUENCY_DEVIATION, SimulatorAttributes.ERROR))

            # Limit sign switchers (managing reduction/increase signals)
            world.connect(
                storages[i],
                limit_sign_switchers[i],
                SimulatorAttributes.POWER_REDUCTION_LIMIT,
                SimulatorAttributes.POWER_INCREASE_LIMIT)

            world.connect(
                limit_sign_switchers[i],
                pid_ctrl,
                SimulatorAttributes.POWER_REDUCTION_LIMIT,
                SimulatorAttributes.POWER_INCREASE_LIMIT
            )

            # Power change sign switchers (managing the actual power change sign)
            world.connect(pid_ctrl, power_change_sign_switchers[i], SimulatorAttributes.POWER_CHANGE)
            world.connect(power_change_sign_switchers[i], failure_storages[i], SimulatorAttributes.POWER_CHANGE,
                          time_shifted=True, initial_data={SimulatorAttributes.POWER_CHANGE: 0.0})

            # Provide the last known power from storage to the failure simulator

            # Finally, feed the adjusted power change from the failure simulator back to storage
            world.connect(failure_storages[i], storages[i], SimulatorAttributes.POWER_CHANGE)

    @staticmethod
    def _create_pid_controllers(
            pidsim: ModelFactory,
            pid_gains: List[Tuple[float, float, float]]
    ) -> List[Any]:
        """
        Create PID controllers for DERs based on provided PID gains.

        Args:
            pidsim: Mosaik ModelFactory referencing the PID simulator.
            pid_gains: A list of (Kp, Ki, Kd) tuples for each controller to be created.

        Returns:
            A list of newly created PID controller entities.
        """
        controllers = []
        for i, (kp, ki, kd) in enumerate(pid_gains):
            ctrl = pidsim.PIDController(kp=kp, ki=ki, kd=kd)
            controllers.append(ctrl)
        return controllers
