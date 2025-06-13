# src/simulations/utils/controller_tester.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any

from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks

from src.analysis.key_performance_indicators import calculate_IAE
from src.simulations.simulation_runner import SimulationRunner
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class ControllerTester:
    """
    A class to systematically test different controller strategies (P, PI, PD, PID)
    and different sets of gains using Ziegler-Nichols tuning for each strategy.
    Runs simulations, evaluates performance (ITAE), and plots comparison graphs.
    """

    def __init__(
        self,
        run_stability_test: bool = True,
        output_dir: str = "../../../data/results/controller_testing_Ziegler_Nichols_results",
    ):
        """
        Initialize the ControllerTester.

        Args:
            run_stability_test: Whether to run the stability test to find K_u and T_u values.
            output_dir: Directory where results (CSVs and plots) will be saved.
        """
        # Setup simulation runner and scenario configuration
        self.runner = SimulationRunner(
            strategy='decentralized',
            benchmark='cigre',
            scenario=1
        )
        self.scenario_config = self.runner.get_scenario()

        # Store output directory for results
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Strategies for testing
        self.strategies = ["power_change", "absolute_power"]

        # Default placeholders (will be updated after searching for K_u and T_u, if enabled)
        self.strategy_params = {
            "power_change": {"K_u": 361.175, "T_u": 0.2},
            "absolute_power": {"K_u": 40, "T_u": 1},
        }

        # Dict to hold final PID parameters for each strategy & controller type
        self.controller_params: Dict[str, Dict[str, Dict[str, Any]]] = {}

        if run_stability_test:
            self.determine_stability_and_oscillation_for_strategies(
                kp_start=0.01, kp_end=5.0, step=0.01
            )

        # Compute final controller parameters from K_u and T_u
        self.set_controller_params()

    ###############################
    #    HELPER METHODS
    ###############################
    def _apply_control_strategy(self, strategy: str) -> None:
        """
        Configure the scenario for the given strategy.
        """
        # absolute_power => power_change_control = False
        # power_change => power_change_control = True
        is_power_change = (strategy == "power_change")
        self.scenario_config.set('power_change_control', is_power_change)

    def _get_ramp_rate_str(self) -> str:
        """
        Return a string indicating whether the scenario uses a ramp rate.
        """
        return 'with_ramp_rate' if self.scenario_config.get('use_ramp_rate') else 'without_ramp_rate'

    def _get_output_path_for_strategy(self, strategy: str) -> str:
        """
        Build the path where results for a particular strategy (and the ramp rate setting)
        should be stored.
        """
        sub_dir = os.path.join(
            self.output_dir,
            strategy,
            self._get_ramp_rate_str(),
            f'K_u_{self.strategy_params[strategy]["K_u"]}_T_u_{self.strategy_params[strategy]["T_u"]}'
        )
        os.makedirs(sub_dir, exist_ok=True)
        return sub_dir

    def _save_results_to_csv(self, df: pd.DataFrame, filename: str) -> None:
        """
        Save a simulation result DataFrame to CSV in the main output directory.
        """
        filepath = os.path.join(self.output_dir, filename)
        df.to_csv(filepath, index=False)

    def _load_results_from_csv(self, controller_type: str, strategy: str) -> pd.DataFrame:
        """
        Load a simulation result DataFrame from CSV in the main output directory.
        """
        filepath = os.path.join(self.output_dir, f"{controller_type}_{strategy}_results.csv")
        return pd.read_csv(filepath)

    def _remove_results_csv(self, controller_type: str, strategy: str) -> None:
        """
        Remove a results CSV file from the main output directory.
        """
        filepath = os.path.join(self.output_dir, f"{controller_type}_{strategy}_results.csv")
        if os.path.isfile(filepath):
            os.remove(filepath)

    ###############################
    #    DETERMINING K_u AND T_u
    ###############################
    def determine_stability_and_oscillation_for_strategies(
        self, kp_start=0.1, kp_end=5.0, step=0.1
    ):
        """
        Determine K_u and T_u for both strategies by searching for stable oscillations.
        Updates self.strategy_params with the found values.
        """
        for strategy in self.strategies:
            K_u, T_u = self._determine_stability_and_oscillation_for_strategy(
                strategy, kp_start, kp_end, step
            )
            if K_u is not None and T_u is not None:
                self.strategy_params[strategy]["K_u"] = K_u
                self.strategy_params[strategy]["T_u"] = T_u
            else:
                print(f"Warning: Could not find K_u, T_u for strategy '{strategy}'. Using defaults.")
        # Once we've found K_u and T_u, set the controller parameters
        self.set_controller_params()

    def _determine_stability_and_oscillation_for_strategy(
        self, strategy: str, kp_start=0.1, kp_end=5.0, step=0.1
    ) -> tuple[Any, Any] | tuple[None, None]:
        """
        Determine K_u and T_u for a single strategy by incrementally increasing Kp
        until stable oscillations are found. Returns (K_u, T_u) or (None, None) if not found.
        """
        self._apply_control_strategy(strategy)
        best_K_u = None
        best_T_u = None

        for kp in np.arange(kp_start, kp_end, step):
            pid_gains = [kp, 0.0, 0.0]
            df = self.runner.run_simulation(pid_gains)

            if SimulatorAttributes.ERROR_COLUMN not in df.columns:
                print(f"Kp={kp}: No error column found in results.")
                break

            error = df[SimulatorAttributes.ERROR_COLUMN].values
            time = df[SimulatorAttributes.TIME_COLUMN].values

            # Check for divergence
            if np.max(np.abs(error)) > 1e6:
                # Divergent behavior
                break

            # Check for oscillations
            peaks, _ = find_peaks(error)
            # Example threshold: requires a sufficient number of peaks
            if len(peaks) >= 40:
                peak_values = error[peaks]
                # Analyze last few peaks for stable amplitude
                if len(peak_values) > 5:
                    peak_values = peak_values[-5:]

                amplitude_std = np.std(peak_values)
                amplitude_mean = np.mean(np.abs(peak_values))

                # If amplitude variation is small, we assume stable limit cycle
                if amplitude_mean > 0 and amplitude_std < 0.1 * amplitude_mean:
                    peak_times = time[peaks]
                    if len(peak_times) > 2:
                        periods = np.diff(peak_times)
                        T_u_est = np.mean(periods)
                        best_K_u = kp
                        best_T_u = T_u_est
                        return best_K_u, best_T_u

        return None, None

    ###############################
    #    SETTING CONTROLLER PARAMS
    ###############################
    def set_controller_params(self):
        """
        Set the controller parameters based on the found K_u and T_u using Ziegler-Nichols formulas.
        """
        self.controller_params.clear()
        for strategy in self.strategies:
            K_u = self.strategy_params[strategy]["K_u"]
            T_u = self.strategy_params[strategy]["T_u"]

            self.controller_params[strategy] = {
                "P": {
                    "params": (0.5 * K_u, 0.0, 0.0),
                    "description": f"P(Kp={round(0.5 * K_u, 5)})"
                },
                "I": {
                    # Example arbitrary Ki (pure integral isn't part of standard Z-N, but shown here)
                    "params": (0.0, 10, 0.0),
                    "description": f"I(Ki=10)"
                },
                "PI": {
                    "params": (0.45 * K_u, (0.54 * K_u / T_u), 0.0),
                    "description": f"PI(Kp={round(0.45 * K_u, 5)}, Ki={round(0.54 * K_u / T_u, 5)})"
                },
                "PD": {
                    "params": (0.8 * K_u, 0.0, 0.1 * K_u * T_u),
                    "description": f"PD(Kp={round(0.8 * K_u, 5)}, Kd={round(0.1 * K_u * T_u, 5)})"
                },
                "PID": {
                    "params": (0.6 * K_u, 1.2 * (K_u / T_u), 0.075 * K_u * T_u),
                    "description": (
                        f"PID(Kp={round(0.6 * K_u, 5)}, "
                        f"Ki={round(1.2 * K_u / T_u, 5)}, "
                        f"Kd={round(0.075 * K_u * T_u, 5)})"
                    ),
                },
            }

    ###############################
    #    RUNNING TESTS
    ###############################
    def run_tests(self) -> None:
        """
        Run tests for all controller types and strategies. For each combination:
            - run a simulation
            - evaluate ITAE
            - store results & summary
        """
        full_results = []

        for strategy in self.strategies:
            self._apply_control_strategy(strategy)
            results_for_strategy = []

            for controller_type, info in self.controller_params[strategy].items():
                # Skip the pure I controller for power_change strategy (example choice)
                if strategy == "power_change" and controller_type == "I":
                    continue

                pid_gains = list(info["params"])
                df = self.runner.run_simulation(pid_gains)
                itae = calculate_IAE(df)

                # Save raw simulation result
                filename = f"{controller_type}_{strategy}_results.csv"
                self._save_results_to_csv(df, filename)

                # Store summary info
                results_for_strategy.append({
                    "controller_type": controller_type,
                    "strategy": strategy,
                    "K_u": self.strategy_params[strategy]["K_u"],
                    "T_u": self.strategy_params[strategy]["T_u"],
                    "time_resolution": self.scenario_config.get('time_resolution'),
                    "duration": self.scenario_config.get('duration'),
                    "Kp": pid_gains[0],
                    "Ki": pid_gains[1],
                    "Kd": pid_gains[2],
                    "ITAE": itae,
                    "description": info["description"]
                })

            # Write out a summary CSV for this strategy
            summary_df = pd.DataFrame(results_for_strategy)
            summary_output_path = os.path.join(
                self._get_output_path_for_strategy(strategy),
                "summary_results.csv"
            )
            summary_df.to_csv(summary_output_path, index=False)

            full_results.extend(results_for_strategy)

        # Finally, generate plots that compare the controllers for each strategy
        self.generate_comparison_plots(full_results)

    def generate_comparison_plots(self, results: List[Dict[str, Any]]) -> None:
        """
        Generate comparison plots that show how each controller type performed
        for a given strategy (overlay of P_EXT_GRID vs time, and the target).
        """
        for strategy in self.strategies:
            group_results = [res for res in results if res['strategy'] == strategy]
            if not group_results:
                continue  # No results for this strategy, skip

            # Prepare figure
            fig, ax = plt.subplots(figsize=(12, 6))
            # Set 0.1s steps for the x-axis
            ax.xaxis.set_major_locator(MultipleLocator(1))  # Major ticks at 1-second intervals
            ax.xaxis.set_minor_locator(MultipleLocator(0.1))  # Minor ticks at 0.1-second intervals

            # Enable gridlines for both major and minor ticks
            ax.grid(which='major', linestyle='-', linewidth=0.75)
            ax.grid(which='minor', linestyle='--', linewidth=0.5)
            ax.set_title(
                f"Comparison of Controllers - Strategy: {strategy}\n"
                f"K_u: {self.strategy_params[strategy]['K_u']:.2f}, "
                f"T_u: {self.strategy_params[strategy]['T_u']:.2f}, "
                f"Time Res: {self.scenario_config.get('time_resolution')}s"
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Power of External Grid (kW)")

            # Plot the target value from the first results file
            first_ctrl_type = group_results[0]['controller_type']
            df_first = self._load_results_from_csv(first_ctrl_type, strategy)
            ax.plot(
                df_first[SimulatorAttributes.TIME_COLUMN],
                df_first[SimulatorAttributes.POI_TARGET_COLUMN],
                label='Target Value at POI', color='black', linewidth=2
            )

            # Plot each controller's external grid power
            for res in group_results:
                df_res = self._load_results_from_csv(res['controller_type'], strategy)
                ax.plot(
                    df_res[SimulatorAttributes.TIME_COLUMN],
                    df_res[SimulatorAttributes.CURRENT_AFRR_DELIVERED_COLUMN],
                    label=(
                        f"{res['controller_type']} - {res['description']} "
                        f"- ITAE: {res['ITAE']:.2f}"
                    ),
                )
                # Remove the CSV after plotting to avoid clutter
                self._remove_results_csv(res['controller_type'], strategy)

            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
            plt.tight_layout()
            ax.grid(True)

            # Save the comparison plot
            output_file = os.path.join(
                self._get_output_path_for_strategy(strategy),
                "comparison.svg"
            )
            fig.savefig(output_file, format='svg')
            plt.close(fig)
            print(f"Saved comparison plot for strategy '{strategy}' to {output_file}")


if __name__ == '__main__':
    tester = ControllerTester(run_stability_test=False)
    tester.run_tests()
