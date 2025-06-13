import pandapower as pp
import pandapower.networks as pn
import simbench
from pandapower import opf_task

from src.simulations.utils.net_checker import check_for_correct_values_and_add_missing_values
from src.simulations.utils.profiles import apply_profiles

# Create a sample pandapower grid
simbench_grid_code = "1-MV-urban--2-no-sw"
net = simbench.get_simbench_net(simbench_grid_code)
#net = pn.create_cigre_network_mv(with_der="all")

# Function to print units in a structured format
def print_unit(component_name, df):
    """
    Prints the details of a pandapower component's DataFrame in a structured format.
    """
    if df.empty:
        print(f"\n{component_name.capitalize()} Units: None")
        return  # Skip if no elements of this type exist

    print(f"\n{component_name.capitalize()} Units:")
    for idx, row in df.iterrows():
        row_data = ', '.join([f"{col}: {val}" for col, val in row.items()])
        print(f"Index: {idx}, {row_data}")

# Function to print the unit with the largest value of a column
def print_max_unit(component_name, df, column):
    """
    Prints the unit with the largest value of a specific column.
    """
    if df.empty or column not in df.columns:
        print(f"\n{component_name.capitalize()} Units: None or column '{column}' missing")
        return

    max_value = df[column].max()
    max_unit = df[df[column] == max_value].iloc[0]
    print(f"\n{component_name.capitalize()} Unit with Max {column}:")
    row_data = ', '.join([f"{col}: {val}" for col, val in max_unit.items()])
    print(f"Index: {max_unit.name}, {row_data}")

# Iterate over main pandapower components and print their data
components = {
    "bus": net.bus,
    "load": net.load,
    "sgen": net.sgen,
    "gen": net.gen,
    "storage": net.storage,
    "line": net.line,
    "trafo": net.trafo
}


check_for_correct_values_and_add_missing_values(net)
apply_profiles(net)
pp.opf_task(net)
pp.runopp(net, delta=1e-16)

# List of components to include in the check
include_components = {"sgen", "gen", "storage"}

for component_name, df in components.items():
    # Apply the conditional check
    if component_name in include_components:
        print_unit(component_name, df)
        # Print the unit with the largest p_mw if it exists
        if 'p_mw' in df.columns:
            print_max_unit(component_name, df, 'p_mw')
        # Print the unit with the largest sn_mva if it exists (for nominal power)
        if 'sn_mva' in df.columns:
            print_max_unit(component_name, df, 'sn_mva')
