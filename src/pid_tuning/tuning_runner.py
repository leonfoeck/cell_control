# src/pid_tuning/tuning_runner.py
import math
import os
import json
import time
import matplotlib.pyplot as plt

import numpy as np
import yaml
from mealpy import FloatVar
from mealpy.swarm_based.GWO import OriginalGWO
from mealpy.swarm_based.PSO import OriginalPSO
from mealpy.swarm_based.WOA import OriginalWOA
from mealpy.utils import io

from src.pid_tuning.optimizer.acgwo_optimizer import ACGWO
from src.simulations.simulation_runner import SimulationRunner
from src.analysis.key_performance_indicators import calculate_ISE

from typing import List


def create_starting_solutions_with_tent_map(dim: int, pop_size: int, lb: List[float], ub: List[float]) -> np.ndarray:
    rng = np.random.default_rng(seed=42)
    lambda_param = 0.5
    epsilon = 1e-8  # Small perturbation to prevent zeros

    # Step 1: Initialize solutions array with uniform random values in [0, 1]
    solutions = np.empty((pop_size, dim))
    solutions[0] = rng.uniform(0, 1, size=dim)

    # Step 2: Generate tent map values using vectorized operations
    x_prev = solutions[0].copy()
    for i in range(1, pop_size):
        solutions[i] = np.where(
            x_prev < lambda_param,
            (x_prev / lambda_param) + epsilon,
            ((1 - x_prev) / (1 - lambda_param)) + epsilon
        )
        x_prev = solutions[i]

    # Step 3: Scale solutions to [lb, ub] using broadcasting
    lb = np.array(lb)
    ub = np.array(ub)
    solutions_scaled = lb + (ub - lb) * solutions

    # Step 4: Clip the scaled solutions to ensure bounds
    return np.clip(solutions_scaled, lb, ub)


class TuningRunner:

    def __init__(self, benchmark: str, scenario: int):
        self._simulation_runner = SimulationRunner(benchmark=benchmark, scenario=scenario,
                                                   tuning=True)
        self.benchmark = benchmark
        self.scenario = scenario
        self._scenario_config = self._simulation_runner.get_scenario()

    def objective_function(self, pid_gains):
        """
        Objective function that computes the ITAE for given PID gains.
        """
        df = self._simulation_runner.run_simulation(pid_gains)
        return calculate_ISE(df)

    def tune_pid_gains(self, output_folder: str):

        tuning_algorithm = self._scenario_config.get("tuning_algorithm", "GWO")

        epoch = self._scenario_config.get("epoch", 5)
        pop_size = self._scenario_config.get("pop_size", 5)

        output_folder = os.path.join(output_folder, self.benchmark, f"tuning_scenario_{self.scenario}")
        os.makedirs(output_folder, exist_ok=True)

        lb = [0.0, 0.0, 0.0]
        ub = self._scenario_config.get("ub")

        save_population = self._scenario_config.get("save_population", False)

        problem_dict = {
            "bounds": FloatVar(lb=lb, ub=ub),
            "minmax": "min",
            "obj_func": self.objective_function,
            "save_population": save_population  # Disable if not needed to save memory & improve speed
        }

        # Define termination criteria, including early stopping
        termination_criteria = {
            "max_epoch": 200,  # Maximum number of epochs
            "max_early_stop": 30,  # Stop if no improvement after 30 epochs
            "epsilon": 1e-9  # Minimum improvement threshold
        }

        if tuning_algorithm == "GWO":
            optimizer = OriginalGWO(epoch=epoch, pop_size=pop_size)
        elif tuning_algorithm == "WOA":
            optimizer = OriginalWOA(epoch=epoch, pop_size=pop_size)
        elif tuning_algorithm == "PSO":
            optimizer = OriginalPSO(epoch=epoch, pop_size=pop_size)
        elif tuning_algorithm == "ACGWO":
            starting_solutions = create_starting_solutions_with_tent_map(dim=len(lb), pop_size=pop_size, lb=lb, ub=ub)
            optimizer = ACGWO(epoch=epoch, pop_size=pop_size)
        else:
            optimizer = OriginalPSO(epoch=epoch, pop_size=pop_size)
        start_time = time.time()
        if tuning_algorithm == "ACGWO":
            best_solution = optimizer.solve(problem_dict,
                                            mode='single',
                                            termination=termination_criteria,
                                            starting_solutions=starting_solutions
                                            )
        else:
            best_solution = optimizer.solve(problem_dict,
                                            mode='single',
                                            termination=termination_criteria
                                            )
        end_time = time.time()

        # Save the trained model
        model_file = os.path.join(output_folder, "model.pkl")
        io.save_model(optimizer, model_file)

        # Extract history information
        history = optimizer.history

        # Helper function to safely convert arrays and replace NaN
        def safe_convert(values):
            if hasattr(values, 'tolist'):
                values = values.tolist()
            if isinstance(values, list):
                return [
                    (None if (isinstance(v, float) and math.isnan(v)) else v)
                    for v in values
                ]
            return values

        # Helper function to convert Agent objects to a JSON-serializable dictionary
        def convert_agent(agent):
            # agent.solution: np.ndarray, convert to list
            solution = agent.solution.tolist() if hasattr(agent.solution, 'tolist') else agent.solution
            fitness = agent.target.fitness
            objectives = agent.target.objectives.tolist() if hasattr(agent.target.objectives,
                                                                     'tolist') else agent.target.objectives
            return {
                "id": agent.ID,
                "solution": solution,
                "fitness": fitness,
                "objectives": objectives
            }

        # Convert lists of agents to lists of dicts
        def convert_list_of_agents_list(list_of_agents):
            return [convert_agent_list(a) for a in list_of_agents] if list_of_agents else []

        def convert_agent_list(agent_list):
            return [convert_agent(a) for a in agent_list] if agent_list else []

        data_to_save = {
            "best_solution": safe_convert(best_solution.solution),
            "best_fitness": best_solution.target.fitness,

            # Some of these lists contain Agent objects, we must convert them
            "list_global_best": convert_agent_list(history.list_global_best),
            "list_current_best": convert_agent_list(history.list_current_best),
            "list_global_best_fit": safe_convert(history.list_global_best_fit),
            "list_current_best_fit": safe_convert(history.list_current_best_fit),
            "list_epoch_time": safe_convert(history.list_epoch_time),
            "list_diversity": safe_convert(history.list_diversity),

            # Replace NaNs and handle None values for exploration and exploitation
            "list_exploration": safe_convert(history.list_exploration),
            "list_exploitation": safe_convert(history.list_exploitation),

            # If these attributes exist, convert them similarly
            "list_global_worst": convert_agent_list(history.list_global_worst),
            "list_current_worst": convert_agent_list(history.list_current_worst),
            "list_population": convert_list_of_agents_list(history.list_population) if save_population else [],
            "runtime": end_time - start_time
        }

        results_file = os.path.join(output_folder, "results.json")
        with open(results_file, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        scenario_info_file = os.path.join(output_folder, "scenario_info.yaml")
        with open(scenario_info_file, "w") as f:
            yaml.dump(self._scenario_config.get_dict(), f, default_flow_style=False)

        history.save_global_objectives_chart(filename=os.path.join(output_folder, "global_objective"))
        history.save_local_objectives_chart(filename=os.path.join(output_folder, "local_objective"))
        history.save_global_best_fitness_chart(filename=os.path.join(output_folder, "global_best_fitness"))
        history.save_local_best_fitness_chart(filename=os.path.join(output_folder, "local_best_fitness"))
        history.save_runtime_chart(filename=os.path.join(output_folder, "runtime"))
        history.save_diversity_chart(filename=os.path.join(output_folder, "diversity"))
        history.save_exploration_exploitation_chart(filename=os.path.join(output_folder, "exploration_exploitation"))
        if save_population:
            history.save_trajectory_chart(list_agent_idx=[i for i in range(1, min(pop_size, 10))],
                                          selected_dimensions=[3],
                                          filename=os.path.join(output_folder, "trajectory"))

        return best_solution.solution


def print_and_visualize_tent_map(array: np.ndarray):
    # Print the array neatly with row numbers
    print("\nTent Map Solutions:")
    for i, row in enumerate(array):
        print(f"Row {i + 1}: {', '.join([f'{value:.4f}' for value in row])}")

    # Extract x and y coordinates for plotting
    x_coords, y_coords = array[:, 0], array[:, 1]

    # Scatter Plot for Tent Map Solutions
    plt.figure(figsize=(8, 6))
    plt.scatter(x_coords, y_coords, c='blue', marker='o', label='Tent Map Solutions')

    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.title("Tent Map Solutions - Scatter Plot")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Optimize PID gains
    for benchmark in ["simbench"]:
        for i in [2]:
            print(f"Running Scenario {i} benchmark {benchmark}")
            tuning_runner = TuningRunner(benchmark=benchmark, scenario=i)
            optimized_gains = tuning_runner.tune_pid_gains("../../data/results/pid_tuning_results")
            print(f"Optimized PID Gains for Scenario {i}: {optimized_gains}")
