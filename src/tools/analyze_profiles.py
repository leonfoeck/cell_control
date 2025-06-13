import simbench as sb
import pandas as pd
import pandapower as pp

from src.simulations.utils.profiles import apply_profiles

# Load the SimBench network
net = sb.get_simbench_net('1-MV-urban--2-no_sw')

# --- Process the load profiles ---

# Make a copy of the load profile DataFrame and preserve the time column
load_profiles = net.profiles['load'].copy()
if 'time' in load_profiles.columns:
    time_index = load_profiles['time']
    load_profiles = load_profiles.drop(columns=['time'])

# Drop reactive power columns (keep only active power profiles)
load_profiles = load_profiles.drop(columns=[col for col in load_profiles.columns if 'qload' in col.lower()])

# Ensure all values are numeric
load_profiles = load_profiles.apply(pd.to_numeric, errors='coerce')

# --- Create a mapping from profile name to total nominal load ---
# For each load in net.load, the actual load at each time step is:
#   normalized_profile_value * (p_mw * scaling)
profile_nominals = {}
# Loop over unique profile names used in the load elements
for profile in net.load['profile'].unique():
    # Sum the nominal load contributions for this profile:
    # (p_mw * scaling) over all loads that use this profile.
    loads_for_profile = net.load[net.load['profile'] == profile]
    total_nominal = (loads_for_profile['p_mw'] * loads_for_profile['scaling']).sum()
    profile_nominals[profile] = total_nominal

# --- Compute the aggregated load time series ---
# The column names in load_profiles are assumed to follow the convention: "{profile}_pload"
# Multiply each normalized profile by the corresponding total nominal load and sum all profiles.
total_load_time_series = pd.Series(0, index=load_profiles.index, dtype=float)
for col in load_profiles.columns:
    if col.endswith('_pload'):
        # Extract the profile name from the column name
        profile_name = col[:-len('_pload')]
        if profile_name in profile_nominals:
            total_load_time_series += profile_nominals[profile_name] * load_profiles[col]
        else:
            print(f"Warning: Profile '{profile_name}' not found in net.load.")

# --- Determine the time step with the maximum aggregated load ---
max_load_index = total_load_time_series.idxmax()
max_load_timestep = time_index.loc[max_load_index]
max_load_value = total_load_time_series.loc[max_load_index]

# --- Apply profiles to the network using the correct time offset ---
# Make sure to parse the date correctly (using dayfirst=True)
st_dt = pd.to_datetime(max_load_timestep, dayfirst=True)
# Here, adjust the reference start date if necessary
prof_dt = pd.to_datetime("2016-01-01 00:00:00")
time_offset_for_profiles = (st_dt - prof_dt).total_seconds() / (15 * 60)  # 15-min increments

# Retrieve absolute profiles and apply them (see SimBench utilities)
profiles_all = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
profiles = {
    (elm, col): df
    for (elm, col), df in profiles_all.items()
    if not df.empty
}

apply_profiles(net, profiles, int(time_offset_for_profiles))

# Set distributed generation and storage to zero to isolate the grid contribution
net.sgen['p_mw'] = 0.0
net.storage['p_mw'] = 0.0

# Run the power flow simulation
pp.runpp(net)

# Print the external grid injection (p_mw) needed at this time step
print("External grid injection (p_mw):", sum(net.res_ext_grid['p_mw']))

# Print results about the peak load time step
print("The time step with the highest total load is:", max_load_timestep)
print("Maximum total load at that time step (in MW):", max_load_value)
