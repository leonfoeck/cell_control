import math
from typing import List
import numpy as np
import statistics
import logging
import matplotlib.pyplot as plt
from mealpy.optimizer import Optimizer
from mealpy import FloatVar, GWO, PSO
from mealpy.utils.agent import Agent


# Define Benchmark Functions
def sphere_function(solution: np.ndarray) -> float:
    """Sphere Function: f(x) = sum(x_i^2)"""
    return np.sum(solution ** 2)


def rosenbrock_function(solution: np.ndarray) -> float:
    """Rosenbrock Function: f(x) = sum[100*(x_{i+1} - x_i^2)^2 + (x_i - 1)^2]"""
    return np.sum(100.0 * (solution[1:] - solution[:-1] ** 2) ** 2 + (solution[:-1] - 1) ** 2)


def rastrigin_function(solution: np.ndarray) -> float:
    """Rastrigin Function: f(x) = 10*n + sum[x_i^2 - 10*cos(2*pi*x_i)]"""
    return 10 * len(solution) + np.sum(solution ** 2 - 10 * np.cos(2 * np.pi * solution))


def ackley_function(solution: np.ndarray) -> float:
    """Ackley Function"""
    n = len(solution)
    return (
            -20 * np.exp(-0.2 * np.sqrt(np.sum(solution ** 2) / n))
            - np.exp(np.sum(np.cos(2 * np.pi * solution)) / n)
            + 20
            + math.e
    )


def griewank_function(solution: np.ndarray) -> float:
    """Griewank Function: f(x) = 1 + (1/4000)*sum(x_i^2) - product(cos(x_i / sqrt(i)))"""
    sum_term = np.sum(solution ** 2) / 4000
    product_term = np.prod(np.cos(solution / np.sqrt(np.arange(1, len(solution) + 1))))
    return sum_term - product_term + 1


def levy_function(solution: np.ndarray) -> float:
    """Levy Function"""
    w = 1 + (solution - 1) / 4
    term1 = np.sin(math.pi * w[0]) ** 2
    term3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * math.pi * (w[-1] - 1)) ** 2)
    term2 = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(math.pi * w[:-1] + 1) ** 2))
    return term1 + term2 + term3


def michalewicz_function(solution: np.ndarray, m: int = 10) -> float:
    """Michalewicz Function"""
    return -np.sum(np.sin(solution) * (np.sin(np.arange(1, len(solution) + 1) * solution ** 2 / np.pi)) ** (2 * m))


def create_starting_solutions_with_tent_map(dim: int, pop_size: int, lb: List[float],
                                            ub: List[float]) -> np.ndarray:
    rng = np.random.default_rng()
    solutions = np.zeros((pop_size, dim))
    lambda_param = 0.5

    # Initialize the first solution in [0,1]
    solutions[0] = rng.uniform(0, 1, size=dim)

    # Generate subsequent solutions using the tent map
    for i in range(1, pop_size):
        for j in range(dim):
            x_prev = solutions[i - 1, j]
            if x_prev < lambda_param:
                solutions[i, j] = x_prev / lambda_param
            else:
                solutions[i, j] = (1 - x_prev) / (1 - lambda_param)

    # Now scale all solutions from [0,1] to [lb, ub]
    solutions_scaled = np.zeros_like(solutions)
    for j in range(dim):
        solutions_scaled[:, j] = lb[j] + (ub[j] - lb[j]) * solutions[:, j]

    return solutions_scaled


class ACGWO(Optimizer):
    """
    Adaptive Chaotic Grey Wolf Optimizer (ACGWO)
    """

    def __init__(self, epoch: int = 10000, pop_size: int = 100, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = False

    def evolve(self, epoch):
        # Adaptive a parameter
        a = 2 - 2. * (math.exp((epoch / self.epoch) - 1)) / (math.e - 1)
        _, list_best, _ = self.get_special_agents(self.pop, n_best=3, minmax=self.problem.minmax)
        pop_new = []
        for idx in range(0, self.pop_size):
            A1 = a * (2 * self.generator.random(self.problem.n_dims) - 1)
            A2 = a * (2 * self.generator.random(self.problem.n_dims) - 1)
            A3 = a * (2 * self.generator.random(self.problem.n_dims) - 1)
            C1 = 2 * self.generator.random(self.problem.n_dims)
            C2 = 2 * self.generator.random(self.problem.n_dims)
            C3 = 2 * self.generator.random(self.problem.n_dims)
            X1 = list_best[0].solution - A1 * np.abs(C1 * list_best[0].solution - self.pop[idx].solution)
            X2 = list_best[1].solution - A2 * np.abs(C2 * list_best[1].solution - self.pop[idx].solution)
            X3 = list_best[2].solution - A3 * np.abs(C3 * list_best[2].solution - self.pop[idx].solution)
            obj_X1 = list_best[0].target.fitness
            obj_X2 = list_best[1].target.fitness
            obj_X3 = list_best[2].target.fitness
            obj_X2 = obj_X2 if obj_X2 != 0 else 1e-9
            obj_X3 = obj_X3 if obj_X3 != 0 else 1e-9
            pos_new = (X1 * (obj_X1 / obj_X2) + X2 * (obj_X2 / obj_X3) + X3) / 3.0
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(agent, self.pop[idx], self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)


def run_multiple_optimizers(optimizer_list, problem_dict, ub, lb, num_runs=20, benchmark=None):
    """Run multiple optimizers on a given problem and collect results."""
    results = []
    for optimizer_class in optimizer_list:
        fitness_list, best_solution_list = [], []
        optimizer = optimizer_class(epoch=200, pop_size=80)

        if optimizer_class == ACGWO and benchmark is not None:
            starting_solutions = create_starting_solutions_with_tent_map(benchmark["dimensions"], 80,
                                                                         ub=ub, lb=lb)
        else:
            starting_solutions = None

        for _ in range(num_runs):
            if starting_solutions is not None:
                best_solution = optimizer.solve(problem_dict, starting_solutions=starting_solutions)
            else:
                best_solution = optimizer.solve(problem_dict)
            fitness_list.append(best_solution.target.fitness)
            best_solution_list.append(best_solution.solution)

        optimizer_name = optimizer.get_name()
        mean_fitness = statistics.mean(fitness_list)
        std_fitness = statistics.stdev(fitness_list) if len(fitness_list) > 1 else 0.0
        avg_best_solution = np.mean(best_solution_list, axis=0)

        print(f"{optimizer_name} Mean Fitness: {mean_fitness} ± {std_fitness}")
        print(f"{optimizer_name} Avg Best Solution: {avg_best_solution}")

        results.append({
            "name": optimizer_name,
            "mean": mean_fitness,
            "std": std_fitness,
            "solutions": avg_best_solution
        })
    return results


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    num_runs = 20
    benchmark_functions = [
        {"name": "Sphere", "func": sphere_function, "bounds": (-10.0, 10.0), "dimensions": 20, "minmax": "min", "optimal_fitness": 0.0, "optimal_solution": np.zeros(20)},
        {"name": "Rosenbrock", "func": rosenbrock_function, "bounds": (-5.0, 10.0), "dimensions": 20, "minmax": "min", "optimal_fitness": 0.0, "optimal_solution": np.ones(20)},
        {"name": "Rastrigin", "func": rastrigin_function, "bounds": (-5.12, 5.12), "dimensions": 20, "minmax": "min", "optimal_fitness": 0.0, "optimal_solution": np.zeros(20)},
        {"name": "Ackley", "func": ackley_function, "bounds": (-32.768, 32.768), "dimensions": 20, "minmax": "min", "optimal_fitness": 0.0, "optimal_solution": np.zeros(20)},
        {"name": "Griewank", "func": griewank_function, "bounds": (-600.0, 600.0), "dimensions": 20, "minmax": "min", "optimal_fitness": 0.0, "optimal_solution": np.zeros(20)},
        {"name": "Levy", "func": levy_function, "bounds": (-10.0, 10.0), "dimensions": 20, "minmax": "min", "optimal_fitness": 0.0, "optimal_solution": np.ones(20)},
        # Michalewicz global optimum is complicated and depends on dimension; let's omit optimal line
        {"name": "Michalewicz", "func": lambda x: michalewicz_function(x, m=10), "bounds": (0.0, math.pi),
         "dimensions": 30, "minmax": "min", "optimal_fitness": None, "optimal_solution": None},
    ]

    optimizer_list = [ACGWO, GWO.OriginalGWO, PSO.OriginalPSO]

    for benchmark in benchmark_functions:
        print(f"\nOptimizing {benchmark['name']} Function with {num_runs} Runs")

        ub = (benchmark["bounds"][1],) * benchmark["dimensions"]
        lb = (benchmark["bounds"][0],) * benchmark["dimensions"]
        problem_dict = {
            "bounds": FloatVar(
                lb=lb,
                ub=ub,
                name="delta",
            ),
            "minmax": benchmark["minmax"],
            "obj_func": benchmark["func"],
        }



        results = run_multiple_optimizers(optimizer_list, problem_dict, ub=ub, lb=lb, num_runs=num_runs, benchmark=benchmark)

        # Plot results
        plt.figure(figsize=(10, 6))
        optimizer_names = [r["name"] for r in results]
        means = [r["mean"] for r in results]
        stds = [r["std"] for r in results]
        solutions = [r["solutions"] for r in results]

        if benchmark["optimal_solution"] is not None:
            distance_to_solution = [np.linalg.norm(benchmark["optimal_solution"] - s) for s in solutions]
            print(f"Distance to Optimal Solution: {distance_to_solution}")



        # Bar plot with error bars
        x = np.arange(len(optimizer_names))
        plt.bar(x, means, yerr=stds, align='center', alpha=0.7, ecolor='black', capsize=10)
        plt.xticks(x, optimizer_names)
        plt.ylabel('Mean Fitness')
        plt.title(f"Comparison of Optimizers on {benchmark['name']}")

        # If optimal fitness known and is a numeric value, show a horizontal line
        if benchmark["optimal_fitness"] is not None:
            plt.axhline(y=benchmark["optimal_fitness"], color='r', linestyle='--', label='Global Optimum')

        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
