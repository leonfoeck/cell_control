# src/simulations/simulators/grid_simulator.py

"""
This module provides a Mosaik-Pandapower integration simulator for electrical grids.
It defines the GridSimulator class, which manages a pandapower network and interacts
with the Mosaik co-simulation environment by implementing the required methods:
init(), create(), step(), and get_data().

The GridSimulator applies load/generation profiles at specified intervals, processes
inputs from PID controllers or other simulators, runs power flow calculations, and
provides outputs (e.g., error signals) back to Mosaik.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
)

import numpy as np
import pandas as pd
import pandapower as pp
import mosaik_api_v3
from gurobipy import Model
from mosaik_api_v3.types import ModelDescription, Meta
from typing_extensions import override

from src.simulations.utils.der_state import DERState
from src.simulations.utils.net_checker import reset_grid
from src.simulations.utils.profiles import apply_profiles
from src.simulations.utils.simulator_attributes import SimulatorAttributes


##############################################################################
# Dataclasses for Handling Attributes and Model Specs
##############################################################################

@dataclass
class InputAttrSpec:
    """Maps an input attribute to a pandapower column, aggregator, etc."""
    column: str
    target_elem: Optional[str] = None
    idx_fn: Callable[[int, mosaik_api_v3.Simulator], int] = lambda idx, _sim: idx
    aggregator: Callable[[Iterable[Any]], Any] = sum


@dataclass
class ModelToElementSpec:
    """Defines how a Mosaik model maps to a pandapower element."""
    elem: str
    input_attr_specs: Dict[str, InputAttrSpec]
    out_attr_to_column: Dict[str, str]


MODEL_TO_ELEMENT_SPECS: Dict[str, ModelToElementSpec] = {
    SimulatorAttributes.LOAD_MODEL_STR: ModelToElementSpec(
        elem="load",
        input_attr_specs={},
        out_attr_to_column={
            SimulatorAttributes.POWER_CHANGE: "p_mw",
            "Q[MVar]": "q_mvar",
        },
    ),
    SimulatorAttributes.STATIC_GEN_MODEL_STR: ModelToElementSpec(
        elem="sgen",
        input_attr_specs={
            SimulatorAttributes.POWER_CHANGE: InputAttrSpec(column="p_mw"),
            "Q[MVar]": InputAttrSpec(column="q_mvar"),
        },
        out_attr_to_column={
            SimulatorAttributes.POWER_CHANGE: "p_mw",
            "Q[MVar]": "q_mvar",
            SimulatorAttributes.POWER_REDUCTION_LIMIT: None,
            SimulatorAttributes.POWER_INCREASE_LIMIT: None,
        },
    ),
    SimulatorAttributes.STORAGE_MODEL_STR: ModelToElementSpec(
        elem="storage",
        input_attr_specs={
            SimulatorAttributes.POWER_CHANGE: InputAttrSpec(column="p_mw"),
            "Q[MVar]": InputAttrSpec(column="q_mvar"),
        },
        out_attr_to_column={
            SimulatorAttributes.POWER_CHANGE: "p_mw",
            "Q[MVar]": "q_mvar",
            "soc_percent": "soc_percent",
            SimulatorAttributes.POWER_REDUCTION_LIMIT: None,
            SimulatorAttributes.POWER_INCREASE_LIMIT: None,
        },
    ),
    SimulatorAttributes.EXTERNAL_GRID_MODEL_STR: ModelToElementSpec(
        elem="ext_grid",
        input_attr_specs={},
        out_attr_to_column={
            SimulatorAttributes.POWER_CHANGE: "p_mw",
            "Q[MVar]": "q_mvar",
        },
    ),
    "Bus": ModelToElementSpec(
        elem="bus",
        input_attr_specs={},
        out_attr_to_column={
            SimulatorAttributes.POWER_CHANGE: "p_mw",
            "Q[MVar]": "q_mvar",
            "VM_PU": "vm_pu"
        }
    ),
    "Line": ModelToElementSpec(
        elem="line",
        input_attr_specs={},
        out_attr_to_column={
            "P[MW]from": "p_from_mw",
            "P[MW]to": "p_to_mw",
            "Q[MVar]from": "q_from_mvar",
            "Q[MVar]to": "q_to_mvar",
        }
    ),
    "Trafo": ModelToElementSpec(
        elem="trafo",
        input_attr_specs={},
        out_attr_to_column={
            "P[MW]hv": "p_hv_mw",
            "P[MW]lv": "p_lv_mw",
            "Q[MVar]hv": "q_hv_mvar",
            "Q[MVar]lv": "q_lv_mvar",
        }
    )
}

ELEM_META_MODELS: Dict[str, ModelDescription] = {
    model: {
        "public": True,
        "params": [],
        "attrs": list(spec.input_attr_specs.keys())
                 + list(spec.out_attr_to_column.keys()),
        "any_inputs": False,
    }
    for model, spec in MODEL_TO_ELEMENT_SPECS.items()
}

META: Meta = {
    "api_version": "3.0",
    "type": "time-based",
    "models": {
        SimulatorAttributes.GRID_MODEL_STR: {
            "public": True,
            "params": [
                "net",
                "profiles",
                "time_offset",
                "take_power_values_dynamic",
                "use_ramp_rate",
                "base_values_grid",
                "centralized",
                "s_nom"
            ],
            "attrs": [SimulatorAttributes.AFRR_TARGET_STR, SimulatorAttributes.ERROR,
                      SimulatorAttributes.CURRENT_AFRR_DELIVERED, SimulatorAttributes.FREQUENCY_DEVIATION,
                      SimulatorAttributes.FREQUENCY_DEVIATION_NO_FB],
            "any_inputs": False,
        },
        **ELEM_META_MODELS,
    },
    "extra_methods": ["get_net"],
}


##############################################################################
# Main Simulator Class
##############################################################################

class GridSimulator(mosaik_api_v3.Simulator):
    """
    A Mosaik simulator that manages and simulates a pandapower network.

    This simulator:
      - Loads and holds a `pandapowerNet`.
      - Applies load/generation profiles at certain time intervals.
      - Receives control inputs from other simulators (e.g., PID controllers).
      - Runs power flow computations with pandapower.
      - Exposes attributes such as the difference between the grid's external
        power output and an aFRR target.
    """

    NOMINAL_FREQUENCY: float = 50.0
    NOMINAL_ANGLE_SPEED: float = 314.0
    HOUR_TO_SECONDS: float = 3600.0

    def __init__(self) -> None:
        """Initialize the GridSimulator with default metadata and attributes."""
        super().__init__(META)
        self._sid: str = ""
        self._step_size: Optional[int] = None
        self._net: Optional[pp.pandapowerNet] = None
        self._profiles: Optional[Dict] = None
        self._time_offset: Optional[int] = None

        self._aFRR_target: float = 0.0
        self._last_afrr_target: float = 0.0
        self._error: float = 0.0
        self.time_resolution: float = 1.0

        self._der_limit_data: Dict[str, Dict[str, float]] = {}
        self._take_power_values_dynamic: bool = False
        self._use_ramp_rate: bool = False

        # For storing intermediate data (if needed)
        self._data: Dict[str, Any] = {}
        self._current_frequency: float = 50.0
        self._frequency_deviation: float = 0.0
        # "No Feedback" frequency tracking
        self._current_frequency_no_fb: float = 50.0
        self._frequency_deviation_no_fb: float = 0.0
        self._power_error_no_feedback: float = 0.0

        # For aFRR delivered calculations
        self._current_afrr_at_new_setpoint = 0.0
        self._current_afrr_delivered: float = 0.0

        self._base_values: Dict[str, Dict[int, float]] = {
            SimulatorAttributes.STATIC_GEN_MODEL_STR: {},
            SimulatorAttributes.STORAGE_MODEL_STR: {},
        }

    # -------------------------------------------------------------------------
    #  Mosaik API overrides
    # -------------------------------------------------------------------------

    @override
    def init(
            self,
            sid: str,
            time_resolution: float = 1.0,
            step_size: int = 900,
            **unused_params: Any
    ) -> Dict[str, Any]:
        """
        Initialize the GridSimulator with the given parameters.

        Args:
            sid: Simulator ID assigned by Mosaik.
            time_resolution: Simulation time resolution in seconds.
            step_size: The number of simulation steps after which the simulator
                       is called (in Mosaik scheduling).
            unused_params: Additional unused parameters (to maintain Mosaik API compatibility).

        Returns:
            The simulator's metadata dictionary (including model definitions).
        """
        self._sid = sid
        self.time_resolution = time_resolution
        self._step_size = step_size
        return self.meta

    @override
    def create(
            self,
            num: int,
            model: str,
            **model_params: Any
    ) -> List[Dict[str, Any]]:
        """
        Create one or more simulation entities.

        We only allow the creation of a single Grid entity in this simulator.

        Args:
            num: Number of entities to create (must be 1).
            model: The type of model to create (e.g. 'Grid').
            model_params: Additional parameters passed to the model.

        Raises:
            ValueError: If the requested model is unknown or if more
                        than one grid entity is created.

        Returns:
            A list of dictionaries describing the created entity(ies).
        """
        if model == SimulatorAttributes.GRID_MODEL_STR:
            if num != 1:
                raise ValueError("Only one Grid entity can be created.")
            return [self._create_grid_entity(**model_params)]
        raise ValueError(f"Unknown model type: {model}")

    @override
    def step(
            self,
            time: int,
            inputs: Dict[str, Dict[str, Dict[str, float]]],
            max_advance: Optional[int]
    ) -> int:
        """
        Advance the simulation by one time step.

        - Optionally applies load/generation profiles.
        - Processes input data (control signals).
        - Runs power flow calculations.
        - Computes the difference between external grid output and aFRR target.
        - Updates DER saturation limits if needed.

        Args:
            time: Current Mosaik simulation time.
            inputs: Data from connected simulators or entities.
            max_advance: Unused. Mosaik-specified maximum time advancement.

        Returns:
            The next time step at which to be called, i.e., time + self._step_size.
        """
        self._apply_profiles_if_needed(time)
        if np.isclose(time, 0.0, rtol=1e-9, atol=1e-9):
            reset_grid(self._net)
            for idx, row in self._net.sgen.iterrows():
                # Store its initial p_mw as the base value:
                self._base_values[SimulatorAttributes.STATIC_GEN_MODEL_STR][idx] = row["p_mw"]

            for idx, row in self._net.storage.iterrows():
                self._base_values[SimulatorAttributes.STORAGE_MODEL_STR][idx] = row["p_mw"]
        self._process_inputs(inputs)
        self._update_storage_soc()

        # Run power flow
        if self._net is not None:
            pp.runpp(self._net)

        # Calculate the error (grid output - aFRR target)
        if self._centralized:
            self._compute_error()
        else:
            self._compute_frequency(time)

        # Update DER constraints every 900 real-time seconds
        # or each step if we're taking dynamic power values.
        if self._centralized:
            self._calculate_der_saturation_limits()
        elif not self._take_power_values_dynamic and not self._use_ramp_rate:
            if np.isclose((time * self.time_resolution) % 900, 0.0, atol=1e-9, rtol=1e-9):
                self._calculate_der_saturation_limits()
        else:
            self._calculate_der_saturation_limits()

        return time + self._step_size

    @override
    def get_data(
            self,
            outputs: Dict[str, List[str]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Provide requested data to Mosaik.

        Args:
            outputs: A mapping from entity IDs to a list of requested attributes.

        Returns:
            A nested dictionary keyed by entity ID, then attribute name, with
            float values.
        """
        data_dict: Dict[str, Dict[str, float]] = {}

        for eid, requested_attrs in outputs.items():
            if eid == SimulatorAttributes.GRID_MODEL_STR:
                data_dict[eid] = {}
                for attr in requested_attrs:
                    if attr == SimulatorAttributes.ERROR:
                        data_dict[eid][attr] = self._error
                    elif attr == SimulatorAttributes.CURRENT_AFRR_DELIVERED:
                        data_dict[eid][attr] = self._current_afrr_delivered
                    elif attr == SimulatorAttributes.FREQUENCY_DEVIATION:
                        data_dict[eid][attr] = self._frequency_deviation
                    elif attr == SimulatorAttributes.FREQUENCY_DEVIATION_NO_FB:
                        data_dict[eid][attr] = self._frequency_deviation_no_fb
            else:
                data_dict[eid] = self._get_entity_data(eid, requested_attrs)

        return data_dict

    # -------------------------------------------------------------------------
    #  Public getter
    # -------------------------------------------------------------------------

    def get_net(self) -> pp.pandapowerNet:
        """
        Retrieve the underlying pandapower network.

        Returns:
            A reference to the current pandapowerNet instance.

        Raises:
            RuntimeError: If the pandapowerNet is not yet loaded.
        """
        if self._net is None:
            raise RuntimeError("No pandapower network has been loaded.")
        return self._net

    # -------------------------------------------------------------------------
    #  Private: Entity Creation & Setup
    # -------------------------------------------------------------------------

    def _create_grid_entity(
            self,
            net: pp.pandapowerNet,
            base_values_grid: List[float],
            centralized: bool = False,
            take_power_values_dynamic: bool = False,
            s_nom: int = 45,
            profiles: Optional[Dict] = None,
            time_offset: Optional[int] = None,
            use_ramp_rate: bool = False
    ) -> Dict[str, Any]:
        """
        Helper method to set up the Grid entity and child components.

        Args:
            net: The pandapower network object.
            take_power_values_dynamic: Whether to interpret certain attribute
                                       changes (e.g., 'p_mw') as deltas (True) or
                                       absolute values (False).
            profiles: (Optional) Load/generation profile data.
            time_offset: An optional offset step for applying profiles.
            use_ramp_rate: If True, certain DER constraints may be restricted by
                           a ramp rate.

        Raises:
            ValueError: If a Grid entity is already created.

        Returns:
            A dictionary describing the newly created Grid entity (including
            child entities).
        """
        if self._net is not None:
            raise ValueError("A Grid entity is already created for this simulator.")

        self._net = net
        self._profiles = profiles
        self._time_offset = time_offset
        self._take_power_values_dynamic = take_power_values_dynamic
        self._use_ramp_rate = use_ramp_rate
        self._base_values_grid = base_values_grid
        self._centralized = centralized
        self._s_nom = s_nom

        self._same_base_values = all(x == base_values_grid[0] for x in base_values_grid)

        self._base_value_ext_grid = base_values_grid[0] if self._same_base_values else None

        child_entities: List[Dict[str, Any]] = self._create_child_entities()

        return {
            "eid": SimulatorAttributes.GRID_MODEL_STR,
            "type": SimulatorAttributes.GRID_MODEL_STR,
            "children": child_entities
        }

    def _create_child_entities(self) -> List[Dict[str, Any]]:
        """
        Build child entities for each element in the pandapower net.

        The specification for which elements become child entities is
        determined by MODEL_TO_ELEMENT_SPECS.

        Raises:
            RuntimeError: If the pandapower network is not initialized.

        Returns:
            A list of dictionaries describing each child entity.
        """
        if self._net is None:
            raise RuntimeError("Net is not initialized before creating child entities.")

        child_entities: List[Dict[str, Any]] = []
        for child_model, spec in MODEL_TO_ELEMENT_SPECS.items():
            for elem_tuple in self._net[spec.elem].itertuples():
                entity_id = f"{child_model}-{elem_tuple.Index}"
                child_entities.append({"type": child_model, "eid": entity_id})
        return child_entities

    # -------------------------------------------------------------------------
    #  Private: Profile & Input Handling
    # -------------------------------------------------------------------------

    def _apply_profiles_if_needed(self, time: int) -> None:
        """
        Apply load/generation profiles at 15-minute intervals if configured.

        Profiles are applied every 900 seconds. Also resets the grid at t=0.

        Args:
            time: Current simulation time in Mosaik steps.
        """
        if not self._profiles or self._net is None:
            return

        # Check if it's time to apply profiles (every 900 real-time seconds).
        if np.isclose((time * self.time_resolution) % 900, 0.0, atol=1e-9):
            step_idx = int((time * self.time_resolution) // 900)
            if not self._same_base_values:
                self._base_value_ext_grid = self._base_values_grid[step_idx]
            step_idx += self._time_offset or 0
            apply_profiles(self._net, self._profiles, step_idx)

    def _process_inputs(
            self,
            inputs: Dict[str, Dict[str, Dict[str, float]]]
    ) -> None:
        """
        Handle incoming data from other simulators.

        - Updates aFRR target if present.
        - For each child entity, processes attribute changes.

        Args:
            inputs: A dictionary where:
                    key = entity ID,
                    value = {attribute_name: {src_eid: value}}
        """
        # Update aFRR target if provided
        if (SimulatorAttributes.GRID_MODEL_STR in inputs and
                SimulatorAttributes.AFRR_TARGET_STR in
                inputs[SimulatorAttributes.GRID_MODEL_STR]):
            target_data = inputs[SimulatorAttributes.GRID_MODEL_STR][
                SimulatorAttributes.AFRR_TARGET_STR
            ].values()
            self._aFRR_target = sum(target_data)

        # Process all other entity inputs
        for entity_id, attr_dict in inputs.items():
            if entity_id == SimulatorAttributes.GRID_MODEL_STR:
                # Already handled the aFRR target
                continue
            self._process_entity_inputs(entity_id, attr_dict)

    def _process_entity_inputs(
            self,
            eid: str,
            data: Dict[str, Dict[str, float]]
    ) -> None:
        """
        Apply control signals to the appropriate element in the pandapower network.

        Args:
            eid: The entity ID string (e.g., "Storage-1").
            data: Mapping of attribute -> {src_entity: attribute_value}.
        """
        model, idx = self._get_model_and_idx(eid)
        spec = MODEL_TO_ELEMENT_SPECS.get(model)
        if spec is None:
            raise ValueError(
                f"Received inputs for unknown model '{model}' (entity: {eid})."
            )

        if self._net is None:
            return

        for attr, src_value_dict in data.items():
            if attr not in spec.input_attr_specs:
                raise ValueError(
                    f"Attribute '{attr}' not defined in specs for model '{model}'."
                )

            attr_spec = spec.input_attr_specs[attr]
            if model in (SimulatorAttributes.STATIC_GEN_MODEL_STR,
                         SimulatorAttributes.STORAGE_MODEL_STR) and attr == SimulatorAttributes.POWER_CHANGE:
                value = list(src_value_dict.values())[0]
                if value == DERState.DEVICE_FAILURE:
                    self._net[attr_spec.target_elem or spec.elem].at[
                        attr_spec.idx_fn(idx, self),
                        attr_spec.column
                    ] = 0.0
                    continue
                elif value == DERState.COMMUNICATION_FAILURE:
                    continue
                elif value == DERState.UNRESPONSIVE:
                    continue

            delta_val = attr_spec.aggregator(src_value_dict.values())

            # If dynamic, interpret the new value as a delta from the current.
            if self._take_power_values_dynamic and (
                    model in (SimulatorAttributes.STATIC_GEN_MODEL_STR,
                              SimulatorAttributes.STORAGE_MODEL_STR)
                    and attr == SimulatorAttributes.POWER_CHANGE
            ):
                current_val = self._net[attr_spec.target_elem or spec.elem].at[
                    attr_spec.idx_fn(idx, self), attr_spec.column
                ]
                new_val = current_val + delta_val
            else:
                if not self._centralized:
                    base_val = self._base_values[model][idx]
                    new_val = base_val + delta_val
                else:
                    new_val = delta_val

            # Clip the new value according to min/max constraints
            p_min, p_max = self._calculate_constraints(model, idx)
            clipped_val = np.clip(new_val, p_min, p_max)
            # Update in the pandapower net
            self._net[attr_spec.target_elem or spec.elem].at[
                attr_spec.idx_fn(idx, self),
                attr_spec.column
            ] = clipped_val

    # -------------------------------------------------------------------------
    #  Private: Simulation Step Calculations
    # -------------------------------------------------------------------------

    def _compute_error(self) -> None:
        """
        Compute the difference between the external grid output and the aFRR target.
        """
        if self._net is None:
            self._error = 0.0
            return
        self._current_afrr_delivered = self._base_value_ext_grid - self._net.res_ext_grid["p_mw"].sum()
        self._error = self._aFRR_target - self._current_afrr_delivered

    def _compute_frequency(self, time):
        """
        Compute frequency deviation in two ways:

        1) Actual system-based approach (self._frequency_deviation).
           - Updated every step with the *current* power error.

        2) No-feedback approach (self._frequency_deviation_no_fb).
           - Uses only the "frozen" power error from the last setpoint time,
             so it changes only when a new setpoint arrives.
        """
        if self._net is None:
            self._error = 0.0
            return

        # 1) Normal aFRR delivered and error
        self._current_afrr_delivered = self._base_value_ext_grid - self._net.res_ext_grid["p_mw"].sum()
        self._error = self._aFRR_target - self._current_afrr_delivered
        power_error = - self._error  # if error = (target - actual), power_error = actual - target

        # 2) Check if a new setpoint time has arrived
        #    (example: every 4 seconds, or adapt to your logic)
        if np.isclose(time % round(4 / self.time_resolution), 0.0, rtol=1e-9, atol=1e-9) and (
                np.isclose(time, 0.0, rtol=1e-09, atol=1e-09) or self._aFRR_target != self._last_afrr_target):
            # Freeze the power error at these setpoint intervals
            self._current_afrr_at_new_setpoint = self._current_afrr_delivered
            self._power_error_no_feedback = self._aFRR_target - self._current_afrr_at_new_setpoint
            self._last_afrr_target = self._aFRR_target

        # Next do Euler integration for each frequency version:
        # Common parameters
        D_p = 6.0  # Damping coefficient (per unit)
        H = 5.0  # Inertia constant (seconds)
        S_nom = self._s_nom  # MVA for Grid value of Ext_Grid when sgen is 0 storage is 0 and load is max

        # J is the approximate moment of inertia => 2·S_nom·H / (ω_nom^2)
        J = (2 * S_nom * H) / (self.NOMINAL_ANGLE_SPEED ** 2)

        # (A) Actual frequency integration
        damping_term = self._frequency_deviation * D_p
        damped_error = power_error + damping_term
        freq_derivative = (1 / (2 * math.pi)) * (damped_error / (J * self.NOMINAL_ANGLE_SPEED))
        self._current_frequency += freq_derivative * self.time_resolution
        self._frequency_deviation = self.NOMINAL_FREQUENCY - self._current_frequency

        # (B) No-feedback frequency integration
        damping_term_no_fb = self._frequency_deviation_no_fb * D_p
        damped_error_no_fb = self._power_error_no_feedback + damping_term_no_fb
        freq_derivative_no_fb = (1 / (2 * math.pi)) * (damped_error_no_fb / (J * self.NOMINAL_ANGLE_SPEED))
        self._current_frequency_no_fb += freq_derivative_no_fb * self.time_resolution
        self._frequency_deviation_no_fb = self.NOMINAL_FREQUENCY - self._current_frequency_no_fb

    def _update_storage_soc(self) -> None:
        """
        Update storage state of charge based on p_mw, time, and SoC constraints.
        """
        if self._net is None:
            return

        delta_t_hours = self.time_resolution / self.HOUR_TO_SECONDS
        for idx, storage_row in self._net.storage.iterrows():
            power_mw = storage_row.p_mw
            energy_change = power_mw * delta_t_hours
            current_energy = (storage_row.soc_percent / 100.0) * storage_row.max_e_mwh

            new_energy = np.clip(
                current_energy + energy_change,
                storage_row.min_e_mwh,
                storage_row.max_e_mwh,
            )
            new_soc = (new_energy / storage_row.max_e_mwh) * 100.0
            self._net.storage.at[idx, "soc_percent"] = new_soc

    # -------------------------------------------------------------------------
    #  Private: DER Constraint Handling
    # -------------------------------------------------------------------------

    def _calculate_der_saturation_limits(self) -> None:
        """
        Compute dynamic reduction/increase limits for DERs.
        """
        if self._net is None:
            return

        der_limits: Dict[str, Dict[str, float]] = {}

        # Compute for each static generator
        for idx, sgen_row in self._net.sgen.iterrows():
            if pd.isna(sgen_row["name"]):
                continue
            red_limit, inc_limit = self._calculate_sgen_constraints(idx)
            der_limits[f"{SimulatorAttributes.STATIC_GEN_MODEL_STR}-{idx}"] = {
                SimulatorAttributes.POWER_REDUCTION_LIMIT: red_limit,
                SimulatorAttributes.POWER_INCREASE_LIMIT: inc_limit,
            }

        # Compute for each storage
        for idx, storage_row in self._net.storage.iterrows():
            if pd.isna(storage_row["name"]):
                continue
            red_limit, inc_limit = self._calculate_storage_constraints(idx)
            der_limits[f"{SimulatorAttributes.STORAGE_MODEL_STR}-{idx}"] = {
                SimulatorAttributes.POWER_REDUCTION_LIMIT: red_limit,
                SimulatorAttributes.POWER_INCREASE_LIMIT: inc_limit,
            }

        self._der_limit_data = der_limits

    def _calculate_sgen_constraints(self, idx: int) -> Tuple[float, float]:
        """
        Calculate permissible delta range for controlling a static generator.

        The resulting range is [reduction_limit, increase_limit], where each
        is a signed value indicating how much we can move from 0 in either direction.

        Args:
            idx: The pandapower sgen index.

        Raises:
            ValueError: If required sgen fields are missing or NaN.

        Returns:
            A tuple (reduction_limit, increase_limit).
        """
        if self._net is None:
            return 0.0, 0.0

        sgen = self._net.sgen.loc[idx]
        if (pd.isna(sgen.max_p_mw) or pd.isna(sgen.min_p_mw) or
                pd.isna(sgen.p_mw)):
            raise ValueError(f"Static generator at index {idx} has invalid or missing fields.")

        current_power = sgen.p_mw if self._take_power_values_dynamic and not self._centralized else 0.0
        if not self._take_power_values_dynamic and not self._centralized:
            base_value = self._base_values[SimulatorAttributes.STATIC_GEN_MODEL_STR][idx]
        else:
            base_value = 0.0
        p_max = sgen.max_p_mw - current_power - base_value
        p_min = sgen.min_p_mw - current_power - base_value

        if self._use_ramp_rate:
            p_min, p_max = self._apply_ramp_rate(sgen, p_min, p_max)

        return p_min, p_max

    def _calculate_storage_constraints(self, idx: int) -> Tuple[float, float]:
        """
        Calculate permissible delta range for a storage unit's active power.

        Incorporates SoC constraints, min_p_mw, max_p_mw, plus optional ramp rate.

        Args:
            idx: The pandapower storage index.

        Raises:
            ValueError: If required storage fields are missing or NaN.

        Returns:
            A tuple (reduction_limit, increase_limit).
        """
        if self._net is None:
            return 0.0, 0.0

        storage = self._net.storage.loc[idx]
        required_cols = ["max_p_mw", "min_p_mw", "p_mw", "max_e_mwh", "min_e_mwh", "soc_percent"]
        if any(pd.isna(storage[col]) for col in required_cols):
            raise ValueError(f"Storage at index {idx} has invalid or missing fields.")

        # Base SoC-based min/max
        p_min, p_max = self._calculate_static_storage_constraints(idx)

        # Convert to delta range if dynamic
        current_power = storage.p_mw if self._take_power_values_dynamic and not self._centralized else 0.0
        if not self._take_power_values_dynamic and not self._centralized:
            base_value = self._base_values[SimulatorAttributes.STORAGE_MODEL_STR][idx]
        else:
            base_value = 0.0
        p_min -= (current_power + base_value)
        p_max -= (current_power + base_value)

        if self._use_ramp_rate:
            p_min, p_max = self._apply_ramp_rate(storage, p_min, p_max)

        if p_min > p_max:
            p_min = p_max

        return p_min, p_max

    def _calculate_constraints(
            self,
            model: str,
            idx: int
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Obtain the current min/max bounds for a DER based on its model type.

        Args:
            model: A string representing the model type (e.g. "StaticGen" or "Storage").
            idx: The element index in the corresponding DataFrame.

        Returns:
            A tuple (p_min_current, p_max_current). If the model is unknown,
            returns (None, None).
        """
        if self._net is None:
            return None, None

        if model == SimulatorAttributes.STATIC_GEN_MODEL_STR:
            sgen = self._net.sgen.loc[idx]
            return sgen.min_p_mw, sgen.max_p_mw
        elif model == SimulatorAttributes.STORAGE_MODEL_STR:
            return self._calculate_static_storage_constraints(idx)

        return None, None

    def _calculate_static_storage_constraints(self, idx: int) -> Tuple[float, float]:
        """
        Calculate absolute min/max power for a storage unit based on SoC.

        This is used both for direct clipping and to inform the dynamic range
        computations when take_power_values_dynamic is True.

        Args:
            idx: The storage index in net.storage.

        Returns:
            A tuple (p_min_current, p_max_current) in absolute MW.
        """
        if self._net is None:
            return 0.0, 0.0

        storage = self._net.storage.loc[idx]
        delta_t = self.time_resolution / self.HOUR_TO_SECONDS
        max_e_mwh = storage.max_e_mwh
        min_e_mwh = storage.min_e_mwh
        current_e_mwh = (storage.soc_percent / 100.0) * max_e_mwh

        p_min = storage.min_p_mw
        p_max = storage.max_p_mw
        if p_min > p_max:
            p_min, p_max = p_max, p_min  # Swap if incorrectly ordered

        # SoC-based constraints
        min_p_soc = (min_e_mwh - current_e_mwh) / delta_t
        max_p_soc = (max_e_mwh - current_e_mwh) / delta_t

        # Intersection of user-defined power limits and SoC-based constraints
        p_min_current = max(p_min, min_p_soc)
        p_max_current = min(p_max, max_p_soc)

        if p_min_current > p_max_current:
            p_min_current = p_max_current

        return p_min_current, p_max_current

    def _apply_ramp_rate(
            self,
            der: pd.Series,
            p_min: float,
            p_max: float
    ) -> Tuple[float, float]:
        """
        Apply a simple ramp rate limit to reduce/increase feasible range.

        For demonstration, we use a fixed ramp rate of 2 MW/min (2/60 MW/s).
        If take_power_values_dynamic is False, we interpret the current power
        as zero to avoid double offset.

        Args:
            der: The Series representing the DER row (sgen or storage).
            p_min: The unconstrained negative direction (delta from zero).
            p_max: The unconstrained positive direction (delta from zero).

        Returns:
            A tuple (adjusted_p_min, adjusted_p_max) incorporating the ramp rate.
        """
        current_power = der.p_mw if not self._take_power_values_dynamic else 0.0
        ramp_rate_mw_per_step_size = round(der.max_p_mw * self.time_resolution, 3)
        ramp_min = current_power - ramp_rate_mw_per_step_size
        ramp_max = current_power + ramp_rate_mw_per_step_size
        return max(p_min, ramp_min), min(p_max, ramp_max)

    # -------------------------------------------------------------------------
    #  Private: Data Retrieval
    # -------------------------------------------------------------------------

    def _get_entity_data(
            self,
            eid: str,
            attrs: List[str]
    ) -> Dict[str, float]:
        """
        Retrieve the requested data attributes for a specific child entity.

        Args:
            eid: The entity ID (e.g. 'Storage-0').
            attrs: The list of requested attribute names.

        Returns:
            A dictionary mapping attribute names to the corresponding float values.
        """
        model, idx = self._get_model_and_idx(eid)
        spec = MODEL_TO_ELEMENT_SPECS.get(model)
        if spec is None or self._net is None:
            return {}

        result: Dict[str, float] = {}
        elem_table = self._net[f"res_{spec.elem}"]

        for attr in attrs:
            if attr in (SimulatorAttributes.POWER_REDUCTION_LIMIT,
                        SimulatorAttributes.POWER_INCREASE_LIMIT):
                # Provide dynamic limit data
                if eid in self._der_limit_data:
                    result[attr] = self._der_limit_data[eid][attr]
                else:
                    # If for some reason the DER limits aren't computed yet,
                    # fallback to 0.0
                    result[attr] = 0.0
            else:
                column = spec.out_attr_to_column[attr]
                result[attr] = float(elem_table.at[idx, column])

        return result

    # -------------------------------------------------------------------------
    #  Private: Utility (Static)
    # -------------------------------------------------------------------------

    @staticmethod
    def _get_model_and_idx(eid: str) -> Tuple[str, int]:
        """
        Extract model type and index from a child entity ID.

        The format of `eid` must be "Model-Index".

        Args:
            eid: The entity ID string (e.g., "StaticGen-0").

        Returns:
            A tuple (model_name, element_index).
        """
        model_str, idx_str = eid.split("-")
        return model_str, int(idx_str)
