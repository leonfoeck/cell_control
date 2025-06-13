import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Define the phases clearly once, avoiding repetition:
PHASES = {
    'Failure Onset': (60, 560),
    'Sustained Failure': (560, 1500),
    'Recovery': (1500, 2060),
    'Normal Operation': (2060, 3000)
}


# Adjust the phases based on failure type:
def get_phases(failure_type):
    if "distributed" not in failure_type:
        return {
            'Failure Onset': (60, 120),
            'Sustained Failure': (120, 1500),
            'Recovery': (1500, 1560),
            'Normal Operation': (1560, 3000)
        }
    return PHASES


# Helper function to average values across phases
def average_phase_values(df, time_col, value_col, phases):
    phase_means = {}
    for phase, (start, end) in phases.items():
        mask = (df[time_col] >= start) & (df[time_col] < end)
        phase_means[phase] = df.loc[mask, value_col].mean()
    return phase_means


def calculate_differnce_graphs():
    benchmarks = ["simbench", "cigre"]
    percentages = [15, 30, 50]
    failure_types = ["", "_mixed_distributed", "_mixed", "_comm", "_device", "_comm_distributed", "_device_distributed"]
    seasons = ["", "_summer", "_winter", "_fall", "_spring"]

    base_dir = r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"

    # Initialize a list to collect phase averages
    phase_results = []

    for percentage in percentages:
        for failure_type in failure_types:
            power_losses = []
            power_errors = []
            phases = get_phases(failure_type)  # dynamically adjust phases based on failure type
            found_files = []
            for benchmark in benchmarks:
                for season in seasons:
                    dir_centralized = os.path.join(
                        base_dir, "centralized", benchmark,
                        f"{percentage}%_failure{failure_type}{season}",
                        "dataframes", "simulation_results.csv"
                    )

                    # Adjust labels for "comm" failure types if needed:
                    if "comm" in failure_type:
                        percentage_label = 0
                        failure_type_label = ""
                    else:
                        percentage_label = percentage
                        failure_type_label = failure_type

                    dir_decentralized = os.path.join(
                        base_dir, "decentralized", benchmark,
                        f"{percentage_label}%_failure{failure_type_label}{season}",
                        "dataframes", "simulation_results.csv"
                    )

                    # Skip if files are missing
                    if not os.path.isfile(dir_centralized) or not os.path.isfile(dir_decentralized):
                        # print(f"Missing files for {benchmark}, {percentage}%, {failure_type}, {season}")
                        continue

                    found_files.extend([dir_centralized.split('simulation_results')[1],
                                        dir_decentralized.split('simulation_results')[1]])

                    df_centralized = pd.read_csv(dir_centralized)
                    df_decentralized = pd.read_csv(dir_decentralized)

                    # Calculate differences
                    power_losses.append(abs(df_centralized["losses"]) - abs(
                        df_decentralized["losses"]))
                    power_errors.append(
                        abs(df_centralized["real_error"]) - abs(
                            df_decentralized["real_error"]))
            print(failure_type, percentage)
            for file in found_files:
                print(file)


            # Check if lists contain data
            if power_losses and power_errors:
                # Average across scenarios first

                avg_power_losses = pd.concat(power_losses, axis=1).mean(axis=1)
                avg_power_errors = pd.concat(power_errors, axis=1).mean(axis=1)

                # Construct a time index, assuming all dataframes have same indexing/time
                time_index = df_centralized.index

                # Create averaged DataFrame to simplify phase calculations
                avg_df = pd.DataFrame({
                    'time': time_index,
                    'avg_power_losses': avg_power_losses,
                    'avg_power_errors': avg_power_errors
                })



                # Compute phase-wise averages for each phase
                for phase, (start, end) in phases.items():
                    # Create a mask for the current phase
                    mask = (avg_df['time'] >= start) & (avg_df['time'] < end)
                    time_values = avg_df.loc[mask, 'time']
                    losses_values = avg_df.loc[mask, 'avg_power_losses']
                    errors_values = avg_df.loc[mask, 'avg_power_errors']

                    # Calculate the area under the curve for losses and errors using trapezoidal integration
                    auc_losses = np.trapz(losses_values, x=time_values)
                    auc_errors = np.trapz(errors_values, x=time_values)

                    # Determine the phase duration
                    phase_duration = time_values.iloc[-1] - time_values.iloc[0]

                    # Normalize the AUC by the phase duration to get the average value
                    norm_losses = auc_losses / phase_duration
                    norm_errors = auc_errors / phase_duration

                    print(f"{phase}: Normalized Losses = {norm_losses:.4f}, Normalized Errors = {norm_errors:.4f}")

                    phase_results.append({
                        'percentage': percentage,
                        'failure_type': failure_type,
                        'phase': phase,
                        'losses': norm_losses,
                        'errors': norm_errors
                    })

    # Create DataFrame from results for easy viewing
    phase_results_df = pd.DataFrame(phase_results)

    # List of phases for which we want graphs
    phases_to_plot = ["Failure Onset", "Sustained Failure", "Recovery", "Normal Operation"]

    # Loop over each phase and generate graphs split by distributed vs. non-distributed
    for phase in phases_to_plot:
        df_phase = phase_results_df[phase_results_df["phase"] == phase].copy()
        if df_phase.empty:
            continue

        # Split the data into Distributed and Non-Distributed groups
        groups = {
            'Distributed': df_phase[df_phase['failure_type'].str.contains("distributed", case=False, na=False)],
            'Non-Distributed': df_phase[~df_phase['failure_type'].str.contains("distributed", case=False, na=False)]
        }

        for group_name, df_group in groups.items():
            if df_group.empty:
                continue

            # Create a new column that combines failure_type and percentage.
            # Replace empty failure_type with "Standard" for clarity.
            df_group["scenario"] = df_group.apply(
                lambda row: f"{'Standard' if row['failure_type'] == '' else row['failure_type']} {row['percentage']}%",
                axis=1
            )
            df_group.set_index("scenario", inplace=True)

            type_order_map = {
                "Standard": 0,
                "_mixed": 5,
                "_device": 9,
                "_comm": 1,
                "_mixed_distributed": 5,
                "_device_distributed": 9,
                "_comm_distributed": 1,
            }
            perc_order_map = {
                "0%": 0,
                "15%": 1,
                "30%": 2,
                "50%": 3
            }
            sort_dict = {}
            for key_type, value_type in type_order_map.items():
                for key_perc, value_perc in perc_order_map.items():
                    sort_dict[f"{key_type} {key_perc}"] = int(value_type) + int(value_perc)
            df_group = df_group.sort_index(key=lambda x: x.map(sort_dict))

            # Determine appropriate figure width based on number of scenarios
            n_groups = len(df_group)
            fig_width = max(min(n_groups * 0.4, 18), 6)

            # Plot for power losses
            fig, ax = plt.subplots(figsize=(fig_width, 5))

            if group_name == "Distributed":
                ax.set_ylim(-0.01, 0)
            else:
                ax.set_ylim(-0.008, 0.001)


            df_group["losses"].plot(kind="bar", ax=ax, edgecolor="black", width=0.8, rot=90)
            ax.set_ylabel("Power loss difference [MW]")
            ax.set_xlabel("Failure Scenario (Failure Type + Failure Percentage)")
            ax.set_title(f"Difference in Power losses ({phase} - {group_name})")
            plt.tight_layout()
            out_filename = os.path.join(f"difference_in_power_losses_{phase}_{group_name}.pdf")
            plt.savefig(out_filename)

            # Plot for power errors
            fig, ax = plt.subplots(figsize=(fig_width, 5))
            if group_name == "Distributed":
                ax.set_ylim(0, 0.8)
            else:
                ax.set_ylim(0, 3)
            df_group["errors"].plot(kind="bar", ax=ax, edgecolor="black", width=0.8, rot=90)
            ax.set_ylabel("Power error difference [MW]")
            ax.set_xlabel("Failure Scenario (Failure Type + Failure Percentage)")
            ax.set_title(f"Difference in Power errors ({phase} - {group_name})")
            plt.tight_layout()
            out_filename = os.path.join(f"difference_in_power_error_{phase}_{group_name}.pdf")
            plt.savefig(out_filename)


if __name__ == '__main__':
    calculate_differnce_graphs()
