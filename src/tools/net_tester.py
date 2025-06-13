import pandapower.networks as pn
import simbench as sn

from src.simulations.utils.net_checker import check_for_correct_values_and_add_missing_values

net = pn.create_cigre_network_mv(with_der="all")
net_simbench = sn.get_simbench_net("1-MV-urban--2-no_sw")


check_for_correct_values_and_add_missing_values(net)
check_for_correct_values_and_add_missing_values(net_simbench)