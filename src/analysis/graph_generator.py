import os

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import ticker
from matplotlib.ticker import MultipleLocator
from pandas import DataFrame

from src.simulations.utils.simulator_attributes import SimulatorAttributes


class GraphGenerator:
    """
    Class responsible for generating and saving plots from a simulation DataFrame.
    Assumes columns like 'abs_error', 'upper_threshold', etc. are already present
    if they are needed.
    """

    @staticmethod
    def generate_all_graphs(df: DataFrame, failure_distribution: str, output_dir: str):
        GraphGenerator.generate_activated_power_graph(df, output_dir)
        GraphGenerator.generate_delivered_afrr_graph(df, failure_distribution, output_dir)
        GraphGenerator.generate_power_error_graph(df, output_dir)
        GraphGenerator.generate_power_losses_per_time_step(df, output_dir)

    @staticmethod
    def _apply_improved_time_axis(ax: plt.Axes):
        """
        Adjust x-axis so that:
          - Major ticks are every 8 seconds (labeled).
          - Minor ticks are every 4 seconds (unlabeled).
          - Grid lines appear for both major and minor ticks.
          - X-axis labels are rotated to avoid overlap.
        """
        # Major ticks every 8 seconds
        ax.xaxis.set_major_locator(MultipleLocator(8))
        # Minor ticks every 4 seconds
        ax.xaxis.set_minor_locator(MultipleLocator(4))

        # Grid lines for major and minor ticks
        ax.grid(which='major', linestyle='-', linewidth=1.0, alpha=0.7)
        ax.grid(which='minor', linestyle='--', linewidth=0.5, alpha=0.7)

        # Rotate x-axis labels
        plt.setp(ax.get_xticklabels(), rotation=90, ha='center')

    @staticmethod
    def generate_pid_graphs(df: DataFrame, id: int, file_prefix: str = 'pid_graph'):
        """
        Example graph for a PID controller's power output,
        plus optional limit lines.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(df[SimulatorAttributes.TIME_COLUMN],
                df[SimulatorAttributes.PID_POWER_COLUMN.format(id)],
                label='PID Power', color='blue', linewidth=2)

        # Example: Check if SGEN columns exist, else fallback to Storage columns
        if SimulatorAttributes.SGEN_REDUCTION_LIMIT_COLUMN.format(id) in df.columns:
            ax.plot(df[SimulatorAttributes.TIME_COLUMN],
                    df[SimulatorAttributes.SGEN_REDUCTION_LIMIT_COLUMN.format(id)].shift(1),
                    label=f'Reduction Limit SGEN-{id}', color='red', linewidth=2)
            ax.plot(df[SimulatorAttributes.TIME_COLUMN],
                    df[SimulatorAttributes.SGEN_INCREASE_LIMIT_COLUMN.format(id)].shift(1),
                    label=f'Increase Limit SGEN-{id}', color='red', linewidth=2)
        else:
            # If not SGEN, assume it's Storage
            counter = -1
            count_back_id = id
            while SimulatorAttributes.SGEN_REDUCTION_LIMIT_COLUMN.format(count_back_id) not in df.columns:
                count_back_id -= 1
                counter += 1
            ax.plot(df[SimulatorAttributes.TIME_COLUMN],
                    df[SimulatorAttributes.STORAGE_REDUCTION_LIMIT_COLUMN.format(counter)].shift(1),
                    label=f'Reduction Limit Storage-{counter}', color='red', linewidth=2)
            ax.plot(df[SimulatorAttributes.TIME_COLUMN],
                    df[SimulatorAttributes.STORAGE_INCREASE_LIMIT_COLUMN.format(counter)].shift(1),
                    label=f'Increase Limit Storage-{counter}', color='red', linewidth=2)

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Power Change (MW)')
        ax.set_title(f'Control Outputs of PID Controller {id}')
        ax.legend()

        # Apply improved time axis
        GraphGenerator._apply_improved_time_axis(ax)

        GraphGenerator.save_and_close_figure(fig, f'{file_prefix}_{id}.svg')

    @staticmethod
    def generate_power_losses_per_time_step(df: DataFrame, output_dir: str):
        """
        Plot the power losses per time step.
        """

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df[SimulatorAttributes.TIME_COLUMN], df['losses'] * 1000,
                label='losses', color='blue', linewidth=2)

        # ax.set_ylim(48.3, 50.3)
        ax.set_xlim(0, 150)

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Power Losses [kW]')
        ax.set_title('Power Losses')
        plt.tight_layout()
        ax.legend()

        # Apply improved time axis here too
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig, 'power_losses.svg', output_dir)

    @staticmethod
    def generate_storage_graph(df: DataFrame, idx: int):
        """
        Plot the power output of a storage unit identified by 'idx'.
        """
        os.makedirs(os.path.join(GraphGenerator.output_dir, 'storage'), exist_ok=True)
        GraphGenerator.generate_graph_from_df(
            y_variable=SimulatorAttributes.STORAGE_POWER_COLUMN.format(idx),
            y_label=f'Power Output Storage-{idx} (MW)',
            df=df,
            title=f'Power Output of Storage-{idx}',
            label='Storage Power',
            file_prefix=f'storage/storage_graph_{idx}'
        )

    @staticmethod
    def generate_sgen_graph(df: DataFrame, idx: int):
        """
        Plot the power output of a static generator identified by 'idx'.
        """
        os.makedirs(os.path.join(GraphGenerator.output_dir, 'sgen'), exist_ok=True)
        GraphGenerator.generate_graph_from_df(
            y_variable=SimulatorAttributes.SGEN_POWER_COLUMN.format(idx),
            y_label=f'Power Output SGen-{idx} (MW)',
            df=df,
            title=f'Power Output of SGen-{idx}',
            label='SGEN Power',
            file_prefix=f'sgen/sgen_graph_{idx}'
        )

    @staticmethod
    def generate_ext_grid_graph(df: DataFrame):
        """
        Plot the power output of the external grid.
        """
        GraphGenerator.generate_graph_from_df(
            y_variable=SimulatorAttributes.P_EXT_GRID_COLUMN,
            y_label='Power Output External Grid (MW)',
            df=df,
            title='Power Output of External Grid',
            label='External Grid Power',
            file_prefix='ext_grid_graph'
        )

    @staticmethod
    def generate_abs_power_error_graph(df: DataFrame, output_dir: str):
        """
        Plots the already-calculated 'abs_error' over time.
        Assumes 'abs_error' is pre-computed (in the DataDocumenter).
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df[SimulatorAttributes.TIME_COLUMN], df['abs_error'],
                label='Power Error', color='blue', linewidth=2)

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Absolute Power Error (MW)')
        ax.set_title('Active Power Error between aFRR setpoint and delivered aFRR')
        ax.legend()

        # Apply improved time axis
        GraphGenerator._apply_improved_time_axis(ax)

        GraphGenerator.save_and_close_figure(fig, 'abs_power_error_graph.svg', output_dir)

    @staticmethod
    def custom_symlog_locator(linthresh, ticks_below, ticks_over, start, end):
        """
        Custom function to generate tick locations for symlog scale.
        """
        major_ticks = list(np.arange(-ticks_below, linthresh + ticks_below, ticks_below))
        major_ticks += list(np.arange(start, end + ticks_over, ticks_over))
        major_ticks += list(np.arange(-linthresh, -ticks_below, ticks_below))
        major_ticks += list(np.arange(-end, -start + ticks_over, ticks_over))
        return major_ticks

    @staticmethod
    def symlog_format(x, pos):
        """
        Custom formatter for symlog scale.
        """
        return f"{x:.2f}" if x % 1 != 0 else f"{int(x)}"

    @staticmethod
    def generate_power_error_graph(df: DataFrame, output_dir: str):
        """
        Plots the already-calculated 'error' over time.
        Assumes 'error' is pre-computed (in the DataDocumenter).
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df[SimulatorAttributes.TIME_COLUMN], df['real_error'],
                label='Power Error', color='blue', linewidth=2)

        plt.rcParams.update({
            'font.size': 14,
            'axes.titlesize': 16,
            'axes.labelsize': 14,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 11
        })

        # ax.set_ylim(-2.5, 1.5)
        # linthresh = 0.2
        # ax.set_yscale("symlog", linthresh=linthresh)
        # ax.yaxis.set_major_locator(ticker.FixedLocator(GraphGenerator.custom_symlog_locator(linthresh, 0.05, 0.5, 0.2, 3)))
        # ax.yaxis.set_major_formatter(ticker.FuncFormatter(GraphGenerator.symlog_format))
        ax.set_xlim(0, 150)

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Power Error [MW]')
        ax.set_title('Active Power Error between the aFRR request and delivered aFRR')
        ax.legend()

        plt.tight_layout()

        # Apply improved time axis
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig, 'power_error_graph.svg', output_dir)

    @staticmethod
    def generate_frequency_deviation_graph(df: DataFrame):
        """
        Plot the frequency deviation column if decentralized strategy is used.
        """
        GraphGenerator.generate_graph_from_df(
            y_variable=SimulatorAttributes.FREQUENCY_DEVIATION_COLUMN,
            y_label='Frequency Deviation (Hz)',
            df=df,
            title='Frequency Deviation from 50 Hz',
            label='Frequency Deviation',
            file_prefix='frequency_deviation_graph'
        )

    @staticmethod
    def generate_frequency_deviation_no_fb_graph(df: DataFrame):
        """
        Plot the frequency deviation (no-feedback) column if decentralized strategy is used.
        """
        GraphGenerator.generate_graph_from_df(
            y_variable=SimulatorAttributes.FREQUENCY_DEVIATION_NO_FB_COLUMN,
            y_label='Frequency Deviation (Hz)',
            df=df,
            title='Frequency Deviation (No Feedback) from 50 Hz',
            label='Frequency Deviation',
            file_prefix='frequency_deviation_no_fb_graph'
        )

    @staticmethod
    def generate_delivered_afrr_graph(df: DataFrame, distributed: str, output_dir: str):
        """
        Plot the delivered aFRR vs. the target, including pre-computed
        upper and lower thresholds (with any delay logic already applied).
        """
        time_col = SimulatorAttributes.TIME_COLUMN
        target_col = SimulatorAttributes.POI_TARGET_COLUMN
        delivered_col = SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN

        fig, ax = plt.subplots(figsize=(10, 6))


        if distributed is not None:
            ax.axvline(x=8, color='black', linestyle='--', linewidth=1.5, label='Separating lines between the phases')
            if distributed == "distributed":
                ax.axvline(x=56, color='black', linestyle='--', linewidth=1.5)
            else:
                ax.axvline(x=16, color='black', linestyle='--', linewidth=1.5)

            ax.axvline(x=80, color='black', linestyle='--', linewidth=1.5)

            if distributed == "distributed":
                ax.axvline(x=136, color='black', linestyle='--', linewidth=1.5)
            else:
                ax.axvline(x=88, color='black', linestyle='--', linewidth=1.5)

        plt.rcParams.update({
            'font.size': 14,
            'axes.titlesize': 16,
            'axes.labelsize': 16,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 14
        })

        # Plot TSO-requested points only every 4 seconds
        df_4s = df[df[time_col] % 4 == 0]
        ax.plot(df_4s[time_col], df_4s['afrr_requested'],
                'gx', label='aFRR requested from TSO', markersize=4)
        ax.plot(df_4s[time_col], df_4s['afrr_requested'].shift(1),
                'ro', label='aFRR requested (latest)', markersize=4)

        # Plot target, thresholds, delivered signal
        ax.plot(df[time_col], df[target_col],
                label='Optimal delivered aFRR signal', color='black')
        ax.plot(df[time_col], df['upper_threshold'],
                label='Tolerance band', color='red', linestyle='--')
        ax.plot(df[time_col], df['lower_threshold'], color='red', linestyle='--')
        ax.plot(df[time_col], df[delivered_col],
                label='Delivered aFRR', color='blue')

        ax.set_xlim(0, 150)
        # ax.set_ylim(-1.27,1.7)

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Active aFRR Power [MW]')
        ax.set_title('Delivered aFRR, TSO aFRR Request, and Tolerance Band', pad=73)

        # Apply improved time axis (removes dense labeling but keeps 4s grid)
        GraphGenerator._apply_improved_time_axis(ax)

        # Move legend below the plot
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, 1.27),
            ncol=2
        )
        plt.tight_layout()

        GraphGenerator.save_and_close_figure(fig, 'delivered_afrr_graph.svg', output_dir)

    @staticmethod
    def generate_delivered_afrr_normalized_graph(df: DataFrame):
        time_col = SimulatorAttributes.TIME_COLUMN
        fig, ax = plt.subplots(figsize=(10, 6))

        df_4s = df[df[time_col] % 4 == 0]
        ax.plot(df_4s[time_col], df_4s['afrr_requested_normalized'], 'gx',
                label='aFRR requested from TSO (normalized)', markersize=4)
        ax.plot(df_4s[time_col], df_4s['afrr_requested_normalized'].shift(2), 'ro',
                label='aFRR requested (latest) (normalized)', markersize=4)
        ax.plot(df[time_col], df['target_normalized'],
                label='Optimal delivered aFRR (normalized)', color='black')
        ax.plot(df[time_col], df['upper_threshold_normalized'],
                label='Upper bound tolerance (normalized)', color='red', linestyle='--')
        ax.plot(df[time_col], df['lower_threshold_normalized'],
                label='Lower bound tolerance (normalized)', color='red', linestyle='--')
        ax.plot(df[time_col], df['delivered_normalized'],
                label='Delivered aFRR (normalized)', color='blue')

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Active aFRR Power (MW) (Normalized)')
        ax.set_title('Delivered aFRR, TSO Request, and Tolerance Band (normalized)')

        # Apply improved time axis
        GraphGenerator._apply_improved_time_axis(ax)

        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.2),
            fancybox=True,
            shadow=True,
            ncol=2
        )

        GraphGenerator.save_and_close_figure(fig, 'delivered_afrr_normalized_graph.svg')

    @staticmethod
    def generate_absolute_power_error_normalized_graph(df: DataFrame):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df[SimulatorAttributes.TIME_COLUMN], df['abs_error_normalized'],
                label='Normalized Error', color='blue', linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Normalized Power Error')
        ax.set_title('Normalized Active Power Error between aFRR setpoint and delivered aFRR')
        ax.legend()

        # Apply improved time axis
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig, 'abs_power_error_normalized_graph.svg')

    @staticmethod
    def generate_power_error_normalized_graph(df: DataFrame):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df[SimulatorAttributes.TIME_COLUMN], df['real_error_normalized'],
                label='Normalized Error', color='blue', linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Normalized Power Error')
        ax.set_title('Normalized Active Power Error between aFRR setpoint and delivered aFRR')
        ax.legend()

        # Apply improved time axis
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig, 'power_error_normalized_graph.svg')

    @staticmethod
    def generate_graph_from_df(y_variable: str, y_label: str,
                               df: DataFrame, label: str,
                               title: str, file_prefix: str, output_dir: str):
        """
        Generic helper to plot one column (y_variable) vs. the time column.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df[SimulatorAttributes.TIME_COLUMN], df[y_variable],
                label=label, color='blue', linewidth=2)

        ax.set_xlabel('Time (s)')
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.legend()

        # Apply improved time axis here too
        GraphGenerator._apply_improved_time_axis(ax)

        GraphGenerator.save_and_close_figure(fig, f'{file_prefix}.svg', output_dir=output_dir)

    @staticmethod
    def save_and_close_figure(fig: plt.Figure, filename: str, output_dir: str):
        """
        Helper method to save and close a figure.
        """
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, format='svg')
        plt.close(fig)
        print(f"Saved figure to {filepath}")

    @staticmethod
    def plot_difference_graphs():
        benchmarks = ["simbench", "cigre"]
        percentages = [50, 0, 15, 30]
        failure_types = ["", "_mixed_distributed", "_mixed", "_comm", "_device", "_comm_distributed",
                         "_device_distributed"]
        seasons = ["", "_summer", "_winter", "_fall", "_spring"]

        base_dir = r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"

        plt.rcParams.update({
            'font.size': 14,
            'axes.titlesize': 16,
            'axes.labelsize': 14,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 11
        })

        for benchmark in benchmarks:
            for percentage in percentages:
                for failure_type in failure_types:
                    for season in seasons:

                        dir_centralized = os.path.join(base_dir, "centralized", benchmark,
                                                       f"{percentage}%_failure{failure_type}{season}",
                                                       "dataframes", "simulation_results.csv")

                        dir_decentralized = os.path.join(base_dir, "decentralized", benchmark,
                                                         f"{percentage}%_failure{failure_type}{season}",
                                                         "dataframes", "simulation_results.csv")

                        # Skip if files are missing
                        if not os.path.isfile(dir_centralized) or not os.path.isfile(dir_decentralized):
                            print(f"Missing files for {benchmark}, {percentage}%, {failure_type}, {season}")
                            continue

                        df_centralized = pd.read_csv(dir_centralized)
                        df_decentralized = pd.read_csv(dir_decentralized)

                        # Calculate differences
                        diff_power_loss = abs(df_centralized["losses"]) - abs(df_decentralized["losses"])
                        diff_power_error = abs(df_centralized["real_error"]) - abs(df_decentralized["real_error"])

                        time_values = df_centralized[SimulatorAttributes.TIME_COLUMN]

                        # Create output directory
                        output_diff_dir = os.path.join(base_dir, "differences", benchmark,
                                                       f"{percentage}%_failure{failure_type}{season}")
                        os.makedirs(output_diff_dir, exist_ok=True)

                        # Plot Difference in Power Loss
                        fig, ax = plt.subplots(figsize=(10, 6))
                        ax.plot(time_values, diff_power_loss, label='Difference (Centralized - Decentralized)',
                                color='blue', linewidth=2)
                        if percentage != 0:
                            ax.axvline(x=6, color='black', linestyle='--', linewidth=1.5,
                                       label='Start of Failure Onset Phase')
                            if "distributed" in failure_type:
                                ax.axvline(x=56, color='grey', linestyle='--', linewidth=1.5,
                                           label='End of Failure Onset Phase and Start of Sustained-Failure Phase')
                            else:
                                ax.axvline(x=12, color='grey', linestyle='--', linewidth=1.5,
                                           label='End of Failure Onset Phase and Start of Sustained-Failure Phase')

                            ax.axvline(x=80, color='red', linestyle='--', linewidth=1.5,
                                       label='End of Sustained-Failure Phase and Start of Recovery Phase')

                            if "distributed" in failure_type:
                                ax.axvline(x=136, color='green', linestyle='--', linewidth=1.5,
                                           label='End of Recovery Phase and Start of Normal Operation')
                            else:
                                ax.axvline(x=88, color='green', linestyle='--', linewidth=1.5,
                                           label='End of Recovery Phase and Start of Normal Operation')

                        ax.axhline(0, color='black', linewidth=1, linestyle='--')
                        ax.set_xlim(0, 150)
                        ax.set_xlabel('Time [s]')
                        ax.set_ylabel('Power Loss Difference [MW]')
                        ax.set_title('Difference in Power Loss: Centralized vs. Decentralized')
                        ax.legend()
                        GraphGenerator._apply_improved_time_axis(ax)
                        plt.tight_layout()

                        power_loss_fig_name = f'power_loss_diff_{benchmark}_{percentage}percent{failure_type}{season}.svg'
                        GraphGenerator.save_and_close_figure(fig, os.path.join(output_diff_dir, power_loss_fig_name))

                        # Plot Difference in Power Error
                        fig, ax = plt.subplots(figsize=(10, 6))
                        ax.plot(time_values, diff_power_error, label='Difference (Centralized - Decentralized)',
                                color='blue', linewidth=2)
                        ax.axhline(0, color='black', linewidth=1, linestyle='--')
                        ax.set_xlim(0, 150)
                        ax.set_xlabel('Time [s]')
                        ax.set_ylabel('Power Error Difference [MW]')
                        ax.set_title('Difference in Power Error: Centralized vs. Decentralized')
                        if percentage != 0:
                            ax.axvline(x=6, color='black', linestyle='--', linewidth=1.5,
                                       label='Start of Failure Onset Phase')
                            if "distributed" in failure_type:
                                ax.axvline(x=56, color='grey', linestyle='--', linewidth=1.5,
                                           label='End of Failure Onset Phase and Start of Sustained-Failure Phase')
                            else:
                                ax.axvline(x=12, color='grey', linestyle='--', linewidth=1.5,
                                           label='End of Failure Onset Phase and Start of Sustained-Failure Phase')

                            ax.axvline(x=80, color='red', linestyle='--', linewidth=1.5,
                                       label='End of Sustained-Failure Phase and Start of Recovery Phase')

                            if "distributed" in failure_type:
                                ax.axvline(x=136, color='green', linestyle='--', linewidth=1.5,
                                           label='End of Recovery Phase and Start of Normal Operation')
                            else:
                                ax.axvline(x=88, color='green', linestyle='--', linewidth=1.5,
                                           label='End of Recovery Phase and Start of Normal Operation')

                        ax.legend()
                        GraphGenerator._apply_improved_time_axis(ax)
                        plt.tight_layout()

                        power_error_fig_name = f'power_error_diff_{benchmark}_{percentage}percent{failure_type}{season}.svg'
                        GraphGenerator.save_and_close_figure(fig, os.path.join(output_diff_dir, power_error_fig_name))

    @staticmethod
    def generate_activated_power_graph(df: DataFrame, output_dir: str):
        GraphGenerator.generate_graph_from_df(
            y_variable="row_flex_sum",
            y_label='Activated Power [MW]',
            df=df,
            title='Activated Power Graph',
            label='Activated Power',
            file_prefix='activated_power', output_dir=output_dir
        )

    @staticmethod
    def regenerate_graphs() -> None:
        # Define file paths (ensure these point to the actual CSV files)
        decentralized_nd_path = (
            r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
            r"\decentralized\simbench\50%_failure_mixed_summer\dataframes\simulation_results.csv"
        )
        centralized_nd_path = (
            r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
            r"\centralized\simbench\50%_failure_mixed_summer\dataframes\simulation_results.csv"
        )
        decentralized_distributed_path = (
            r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
            r"\decentralized\simbench\50%_failure_mixed_distributed_summer\dataframes\simulation_results.csv"
        )
        centralized_distributed_path = (
            r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
            r"\centralized\simbench\50%_failure_mixed_distributed_summer\dataframes\simulation_results.csv"
        )

        # Read CSV data
        df_decentralized_d = pd.read_csv(decentralized_distributed_path)
        df_centralized_d = pd.read_csv(centralized_distributed_path)
        df_decentralized_nd = pd.read_csv(decentralized_nd_path)
        df_centralized_nd = pd.read_csv(centralized_nd_path)

        # Use the time column from one of the datasets (assumed to be the same)
        time_column = df_decentralized_d[SimulatorAttributes.TIME_COLUMN]

        # Extract power error data
        p_error_decent_d = df_decentralized_d['real_error']
        p_error_cent_d = df_centralized_d['real_error']
        p_error_decent_nd = df_decentralized_nd['real_error']
        p_error_cent_nd = df_centralized_nd['real_error']

        # Extract power loss data (convert to kW by multiplying by 1000)
        p_loss_decent_d = df_decentralized_d['losses'] * 1000
        p_loss_cent_d = df_centralized_d['losses'] * 1000
        p_loss_decent_nd = df_decentralized_nd['losses'] * 1000
        p_loss_cent_nd = df_centralized_nd['losses'] * 1000

        plt.rcParams.update({
            'font.size': 14,
            'axes.titlesize': 16,
            'axes.labelsize': 16,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 14
        })

        # --- Graph 1: Distributed Power Error Differences ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axvline(x=6, color='black', linestyle='--', linewidth=1.5, label='Separating lines between the phases')
        ax.axvline(x=56, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=80, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=136, color='black', linestyle='--', linewidth=1.5)
        ax.plot(time_column, p_error_decent_d, label='Decentralized Distributed', color='blue', linewidth=2)
        ax.plot(time_column, p_error_cent_d, label='Centralized Distributed', color='red', linewidth=2)
        ax.fill_between(time_column, p_error_decent_d, p_error_cent_d,
                        where=(abs(p_error_decent_d) < abs(p_error_cent_d)), interpolate=True,
                        color='blue', alpha=0.5, label="Decentralized lower error")
        ax.fill_between(time_column, p_error_decent_d, p_error_cent_d,
                        where=(abs(p_error_decent_d) > abs(p_error_cent_d)), interpolate=True,
                        color='red', alpha=0.5, label="Centralized lower error")

        ax.set_ylim(-2.5, 1.5)
        linthresh = 0.2
        ax.set_yscale("symlog", linthresh=linthresh)
        ax.yaxis.set_major_locator(
            ticker.FixedLocator(GraphGenerator.custom_symlog_locator(linthresh, 0.05, 0.5, 0.2, 3)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(GraphGenerator.symlog_format))
        ax.set_xlim(0, 150)

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Power Error [MW]')
        ax.set_title('Active Power Error Difference  Centralized and Decentralized Distributed Cases',
                     pad=73)
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, 1.27),
            ncol=2
        )
        plt.tight_layout()
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig, 'power_error_graph.svg')

        # --- Graph 2: ND Power Error Differences ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axvline(x=6, color='black', linestyle='--', linewidth=1.5, label='Separating lines between the phases')

        ax.axvline(x=12, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=80, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=88, color='black', linestyle='--', linewidth=1.5)
        ax.plot(time_column, p_error_decent_nd, label='Decentralized ND', color='blue', linewidth=2)
        ax.plot(time_column, p_error_cent_nd, label='Centralized ND', color='red', linewidth=2)
        ax.fill_between(time_column, p_error_decent_nd, p_error_cent_nd,
                        where=(abs(p_error_decent_nd) < abs(p_error_cent_nd)), interpolate=True,
                        color='blue', alpha=0.5, label="Decentralized lower error")
        ax.fill_between(time_column, p_error_decent_nd, p_error_cent_nd,
                        where=(abs(p_error_decent_nd) > abs(p_error_cent_nd)), interpolate=True,
                        color='red', alpha=0.5, label="Centralized lower error")

        ax.set_ylim(-2.5, 1.5)
        ax.set_yscale("symlog", linthresh=linthresh)
        ax.yaxis.set_major_locator(
            ticker.FixedLocator(GraphGenerator.custom_symlog_locator(linthresh, 0.05, 0.5, 0.2, 3)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(GraphGenerator.symlog_format))
        ax.set_xlim(0, 150)

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Power Error [MW]')
        ax.set_title('Active Power Error Difference Centralized and Decentralized not Distributed Cases', pad=73)
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, 1.27),
            ncol=2
        )
        plt.tight_layout()
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig,
                                             '../../data/graphs/idk/power_error_graph_comparison_50percent_mixed_not_distributed_summer.svg')

        # --- Graph 3: Distributed Power Loss Differences ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axvline(x=6, color='black', linestyle='--', linewidth=1.5, label='Separating lines between the phases')
        ax.axvline(x=56, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=80, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=136, color='black', linestyle='--', linewidth=1.5)
        ax.plot(time_column, p_loss_decent_d, label='Decentralized Distributed Loss', color='blue', linewidth=2)
        ax.plot(time_column, p_loss_cent_d, label='Centralized Distributed Loss', color='red', linewidth=2)
        ax.fill_between(time_column, p_loss_decent_d, p_loss_cent_d,
                        where=(abs(p_loss_decent_d) < abs(p_loss_cent_d)), interpolate=True,
                        color='blue', alpha=0.5, label="Decentralized lower loss")
        ax.fill_between(time_column, p_loss_decent_d, p_loss_cent_d,
                        where=(abs(p_loss_decent_d) > abs(p_loss_cent_d)), interpolate=True,
                        color='red', alpha=0.5, label="Centralized lower loss")

        ax.set_xlim(0, 150)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Power Loss [kW]')
        ax.set_title('Power Loss Differences Centralized and Decentralized Distributed Cases', pad=73)
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, 1.27),
            ncol=2
        )
        plt.tight_layout()
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig,
                                             '../../data/graphs/idk/power_loss_graph_comparison_50percent_mixed_distributed_summer.svg')

        # --- Graph 4: ND Power Loss Differences ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axvline(x=6, color='black', linestyle='--', linewidth=1.5,
                   label='Separating lines between the phases')

        ax.axvline(x=12, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=80, color='black', linestyle='--', linewidth=1.5)

        ax.axvline(x=88, color='black', linestyle='--', linewidth=1.5)
        ax.plot(time_column, p_loss_decent_nd, label='Decentralized Loss', color='blue', linewidth=2)
        ax.plot(time_column, p_loss_cent_nd, label='Centralized Loss', color='red', linewidth=2)
        ax.fill_between(time_column, p_loss_decent_nd, p_loss_cent_nd,
                        where=(abs(p_loss_decent_nd) < abs(p_loss_cent_nd)), interpolate=True,
                        color='blue', alpha=0.5, label="Decentralized lower loss")
        ax.fill_between(time_column, p_loss_decent_nd, p_loss_cent_nd,
                        where=(abs(p_loss_decent_nd) > abs(p_loss_cent_nd)), interpolate=True,
                        color='red', alpha=0.5, label="Centralized lower loss")

        ax.set_xlim(0, 150)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Power Loss [kW]')
        ax.set_title('Power Loss Differences Centralized and Decentralized not Distributed Cases', pad=73)
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, 1.27),
            ncol=2
        )
        plt.tight_layout()
        GraphGenerator._apply_improved_time_axis(ax)
        GraphGenerator.save_and_close_figure(fig,
                                             '../../data/graphs/idk/power_loss_graph_comparison_50percent_mixed_not_distributed_summer.svg')


if __name__ == "__main__":
    graph_generator = GraphGenerator("", 'decentralized')
    graph_generator.regenerate_graphs()

    decentralized_nd_path = (
        r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
        r"\decentralized\simbench\50%_failure_mixed_summer\dataframes\simulation_results.csv"
    )
    centralized_nd_path = (
        r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
        r"\centralized\simbench\50%_failure_mixed_summer\dataframes\simulation_results.csv"
    )
    decentralized_distributed_path = (
        r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
        r"\decentralized\simbench\50%_failure_mixed_distributed_summer\dataframes\simulation_results.csv"
    )
    centralized_distributed_path = (
        r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
        r"\centralized\simbench\50%_failure_mixed_distributed_summer\dataframes\simulation_results.csv"
    )

    graph_generator = GraphGenerator("", 'decentralized')

    paths = [decentralized_nd_path, centralized_nd_path, decentralized_distributed_path, centralized_distributed_path]
    for path in paths:
        df = pd.read_csv(path)
        if "decentralized" in path:
            strategy = "decentralized"
        else:
            strategy = "centralized"
        if "distributed" in path:
            distributed = "distributed"
        else:
            distributed = "not_distributed"
        graph_generator.generate_delivered_afrr_graph(df, distributed=distributed, strategy=strategy)
