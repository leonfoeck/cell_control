import pandapower as pp
import pandas as pd
import pandapower.networks as pn
import simbench as sb

from src.simulations.utils.net_checker import check_for_correct_values_and_add_missing_values

# Create a sample pandapower grid

simbench_grid_code = "1-MV-urban--2-sw"
net = sb.csv2pp("../../data/benchmark_grids/1-MV-urban--2-sw")

check_for_correct_values_and_add_missing_values(net)

print(net.sgen.head())

# Define the path for the JSON file
csv_file_path_cigre = "../../data/benchmark_grids/cigre_mv_network_all_der.json"
csv_folder_path_simbench = "data/benchmark_grids/simbench_network_all_der"


# Save the pandapower grid to a JSON file
sb.pp2csv(net, csv_folder_path_simbench, True)

print(f"Grid saved to {csv_folder_path_simbench}")
