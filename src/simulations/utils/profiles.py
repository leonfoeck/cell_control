from typing import Any, Dict
import pandapower as pp
import logging

logger = logging.getLogger(__name__)


def apply_profiles(net: pp.pandapowerNet, profiles: Dict, step: int):
    """
    Apply element profiles for the given step to the pandapower network.

    Args:
        net: pandapower network to which the profiles should be applied.
        profiles: Dictionary mapping (elm, param) -> time series data.
        step: Current time step index at which profiles should be applied.

    This function updates parameters in the pandapower net elements
    based on the given profiles. For example, if profiles contain (sgen, 'max_p_mw')
    then we set net.sgen['max_p_mw'] at the current step.
    """
    # Example logic:
    # Check each profile and apply the value at 'step' to the corresponding net element
    for (elm, param), series in profiles.items():
        if elm == 'storage':
            # Storage might be fully controlled and might not need profiles
            continue
        if elm == 'sgen':
            # If sgen, also update 'max_p_mw' parameter cause the sgen cant produce more than the new values for 'p_mw'
            net[elm].update(series.loc[step].rename('max_p_mw'))
        net[elm].update(series.loc[step].rename(param))
