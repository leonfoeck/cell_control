import pandapower as pp
import pandapower.networks as pn
import simbench as sb

from src.simulations.utils.net_checker import check_for_correct_values_and_add_missing_values
from src.simulations.utils.profiles import apply_profiles

benchmark = "simbench"

# 1. Create the SimBench network
if benchmark == "simbench":
    net = sb.get_simbench_net("1-MV-urban--2-no_sw")
    base_value = 0.0
    net.ext_grid["max_p_mw"] = [9999]
    net.ext_grid["min_p_mw"] = [0.0]
    net.ext_grid["max_q_mvar"] = [9999]
    net.ext_grid["min_q_mvar"] = [-9999]
else:
    net = pn.create_cigre_network_mv(with_der="all")
    net.sgen["min_q_mvar"] = -1.0
    net.sgen["max_q_mvar"] = 1.0
    net.storage["min_q_mvar"] = -1.0
    net.storage["max_q_mvar"] = 1.0
    base_value = 43.8
    net.ext_grid["max_p_mw"] = base_value
    net.ext_grid["min_p_mw"] = base_value

# 2. Set feasible P/Q bounds for ext_grid (if needed)

net.sgen["controllable"] = True
net.storage["controllable"] = True
net.load["controllable"] = False
net.ext_grid["controllable"] = True




if benchmark == "simbench":
    # 3. Create a polynomial cost function for the external grid
    pp.create_poly_cost(net, 0, "ext_grid",cp0_eur=0.0,cp1_eur_per_mw=50, cp2_eur_per_mw2=100)
    #pp.create_poly_cost(net, element=0, et="ext_grid", cp1_eur_per_mw=-1, cp0_eur=-0.01)
    profiles_all = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    # Filter out empty DataFrames and structure profiles as {(type, id): DataFrame}
    profiles = {
        (elm, col): df
        for (elm, col), df in profiles_all.items()
        if not df.empty
    }

    apply_profiles(net,profiles,15504)
check_for_correct_values_and_add_missing_values(net)
pp.runopp(net,verbose=True)

print(net.res_sgen)
print(net.res_ext_grid)

