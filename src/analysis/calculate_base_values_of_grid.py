import copy
import math
from datetime import datetime
from typing import Dict, Optional

import pandapower as pp
from pandapower import LoadflowNotConverged

from src.simulations.utils.net_checker import check_for_correct_values_and_add_missing_values
from src.simulations.utils.profiles import apply_profiles



def set_opf_constraints(net: pp.pandapowerNet):
    """
    Set or update constraints on buses, ext_grid, lines, and trafos
    so we can call runopp (AC-OPF) afterwards.

    Adjust these constraints as needed for your specific model.
    """


    net.sgen['controllable'] = True
    net.storage['controllable'] = True
    net.load['controllable'] = False

    # Lines: make sure they have max_loading_percent
    if not net.line.empty:
        if 'max_loading_percent' not in net.line.columns:
            net.line['max_loading_percent'] = 100.0
        else:
            net.line.fillna({"max_loading_percent": 100.0}, inplace=True)


    # Transformers: ensure max_loading_percent
    if not net.trafo.empty:
        if 'max_loading_percent' not in net.trafo.columns:
            net.trafo['max_loading_percent'] = 100.0
        else:
            net.trafo.fillna({"max_loading_percent": 100.0}, inplace=True)


def set_grid_50_percent(net: pp.pandapowerNet) -> None:
    """
    Reset the grid to 'base' scenario values:
      - Static generators (sgen): Set power to half of max capacity.
      - Storage: Set power to 0.0 and state of charge (SoC) to 50%.
      - Transformers: Reset shift_degree to 0.
    """
    if not net.sgen.empty and 'max_p_mw' in net.sgen.columns:
        net.sgen['p_mw'] = net.sgen['max_p_mw'] / 2
    else:
        net.sgen['p_mw'] = 0.0

    if not net.storage.empty:
        net.storage['p_mw'] = 0.0
        net.storage['soc_percent'] = 50.0

    if not net.trafo.empty and 'shift_degree' in net.trafo.columns:
        net.trafo['shift_degree'] = 0.0




def calculate_grid_values(net: pp.pandapowerNet) -> float:
    """
    Runs a power flow on `net`. Optionally checks feasibility with an AC-OPF.
    If AC-OPF is infeasible and `do_iterative_adjustments` is True,
    tries to adjust generation in small steps until feasible or until the
    iteration limit is reached.

    Args:
        net: The pandapower network object.
        raise_on_error: If True, raises an exception on loadflow not converged.
        check_ac_opf_feasibility: If True, tries a single AC-OPF to see if feasible.
        do_iterative_adjustments: If True and AC-OPF is infeasible, attempts
                                  iterative generation adjustments to find feasibility.

    Returns:
        Sum of ext_grid active power (float).
        If PF fails or OPF is infeasible, returns None (unless raise_on_error is True).
    """
    # Try normal power flow first

    set_opf_constraints(net)
    try:
        pp.rundcopp(net)
    except LoadflowNotConverged:
        msg = "Power flow did not converge."
        raise LoadflowNotConverged(msg)


    # Sum of ext_grid active power
    sum_output_ext_grid = net.res_ext_grid['p_mw'].sum() if not net.res_ext_grid.empty else 0.0

    return sum_output_ext_grid



def calculate_base_values(grid: pp.pandapowerNet,
                          start_time: datetime,
                          end_time: datetime,
                          s_nom: float,
                          profiles: Optional[Dict] = None,
                          offset: Optional[int] = 0):
    """
    Calculates the ext_grid power (and derived aFRR ranges) in three scenarios:
        1) No output scenario
        2) Full output scenario
        3) Base (50%) scenario

    Then calculates the negative/positive aFRR range by comparing the base
    to the full and no-output scenarios.

    Args:
        grid:       The original pandapower network.
        start_time: Start time for the simulation.
        end_time:   End time for the simulation.
        profiles:   Time series profiles to apply to sgen/storage.
        offset:     Time index offset for those profiles.

    Returns:
        (list, list, list) corresponding to:
          - sum_ext_grid_base
          - negative_afrr_demand
          - positive_afrr_demand

        Each is a list over the time steps (1 or many).
    """

    # --- Scenario 1) "No output" scenario
    grid_no_output = copy.deepcopy(grid)
    pp.create_poly_cost(grid_no_output, 0, "ext_grid",cp1_eur_per_mw=-1)
    if profiles is not None:
        apply_profiles(grid_no_output, profiles, offset)
    check_for_correct_values_and_add_missing_values(grid_no_output)
    sum_ext_grid_no = calculate_grid_values(grid_no_output)

    # We'll generate results for multiple timesteps if profiles is not None,
    # or just single-snapshot otherwise.
    time_steps = 1
    if profiles is not None:
        # e.g. assume 15-minute intervals:
        total_seconds = (end_time - start_time).total_seconds()
        time_steps = math.ceil(total_seconds / 900.0)

    sum_ext_grid_base = []
    sum_ext_grid_full = []

    for i in range(time_steps):
        # --- Scenario 2) "Full output"
        grid_full_output = copy.deepcopy(grid)
        pp.create_poly_cost(grid_full_output, element=0, et="ext_grid", cp1_eur_per_mw=1)
        if profiles is not None:
            apply_profiles(grid_full_output, profiles, offset + i)
        check_for_correct_values_and_add_missing_values(grid_full_output)


        ext_grid_full = calculate_grid_values(grid_full_output)
        sum_ext_grid_full.append(ext_grid_full)

        # --- Scenario 3) "Base" (50%)
        # If sum_ext_grid_no > 0.0 and ext_grid_full < 0.0, set base = 0.0
        #   (per your original logic). Otherwise, do "50%".

        grid_base_output = copy.deepcopy(grid)
        if profiles is not None:
            apply_profiles(grid_base_output, profiles, offset + i)
        check_for_correct_values_and_add_missing_values(grid_base_output)
        set_grid_50_percent(grid_base_output)

        pp.runpp(grid_base_output)
        base_val = grid_base_output.res_ext_grid['p_mw'].sum()
        sum_ext_grid_base.append(base_val)

    # Compute aFRR: difference from base to full or no
    positive_afrr_demand = []
    negative_afrr_demand = []

    for i in range(len(sum_ext_grid_base)):
        base_i = sum_ext_grid_base[i]
        full_i = sum_ext_grid_full[i]
        no_i = sum_ext_grid_no

        # Positive aFRR: difference (base - full)
        positive_afrr_demand.append(min(base_i - full_i, s_nom))

        # Negative aFRR: difference (base - no)
        #  (use abs(...) if you want to treat it as a magnitude)
        negative_afrr_demand.append(min(abs(base_i - no_i),s_nom))

    return sum_ext_grid_base, negative_afrr_demand, positive_afrr_demand
