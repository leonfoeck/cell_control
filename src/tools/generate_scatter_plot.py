import json
import os
import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import alpha


def read_datapoints_for_scenario_choser(root_directory: str, scenario_choser: str, rows: list):
    """
    Walks through a directory, reads 'kpi_data_not_normalized.json' files,
    extracts relevant metrics, and appends them to 'rows' as dictionaries.
    """
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == "kpi_data_not_normalized.json":
                tokens = dirpath.split("\\")
                if tokens[-1] in [
                    "0%_failure", "0%_failure_fall", "0%_failure_winter",
                    "0%_failure_spring", "0%_failure_summer"
                ]:
                    continue

                benchmark = "cigre" if "cigre" in tokens else "simbench"
                last_token = tokens[-1]

                if "15%" in last_token:
                    failure_percentage = 15
                elif "30%" in last_token:
                    failure_percentage = 30
                elif "50%" in last_token:
                    failure_percentage = 50
                else:
                    failure_percentage = None

                if "comm" in last_token:
                    failure_type = "comm"
                elif "device" in last_token:
                    failure_type = "device"
                elif "mixed" in last_token:
                    failure_type = "mixed"
                else:
                    failure_type = None

                failure_distribution = (
                    "distributed" if "distributed" in last_token else "not distributed"
                )

                if "fall" in last_token:
                    failure_time = "fall"
                elif "winter" in last_token:
                    failure_time = "winter"
                elif "spring" in last_token:
                    failure_time = "spring"
                elif "summer" in last_token:
                    failure_time = "summer"
                else:
                    failure_time = ""

                full_path = os.path.join(dirpath, filename)
                if os.path.exists(full_path):
                    with open(full_path, "r") as f:
                        data = json.load(f)
                else:
                    data = {}

                d_95 = abs(data.get("D_95", 0)) * 100
                e_dev = data.get("E_dev", 0) * 1000
                e_dev_elia = data.get("E_dev_elia", 0) * 1000
                cm = data.get("confusion_matrix", {})

                TP = cm.get("COMMUNICATION_FAILURE", {}).get("COMMUNICATION_FAILURE", 0)
                FP = cm.get("DEVICE_FAILURE", {}).get("COMMUNICATION_FAILURE", 0)
                FN = cm.get("COMMUNICATION_FAILURE", {}).get("DEVICE_FAILURE", 0)
                TN = cm.get("DEVICE_FAILURE", {}).get("DEVICE_FAILURE", 0)

                total = TP + FP + FN + TN
                ACC = (TP + TN) / total if total > 0 else 0

                row = {
                    "D_95": d_95,
                    "ACC": ACC,
                    "E_dev": e_dev,
                    "E_dev_Elia": e_dev_elia,
                    "scenario_choser": scenario_choser,
                    "benchmark": benchmark,
                    "failure_percentage": failure_percentage,
                    "failure_type": failure_type,
                    "failure_distribution": failure_distribution,
                    "failure_time": failure_time
                }
                rows.append(row)


if __name__ == '__main__':
    # 1) Read data for each scenario into a DataFrame
    output_dir = r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\random_centralized\graphs"
    os.makedirs(output_dir, exist_ok=True)

    scenario_chosers = ["random", "communication", "device", "normal"]
    rows = []
    for scenario_choser in scenario_chosers:
        if scenario_choser == "normal":
            root_directory = r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results\centralized"
        else:
            root_directory = fr"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\random_centralized\{scenario_choser}\centralized"
        read_datapoints_for_scenario_choser(root_directory, scenario_choser, rows)

    df = pd.DataFrame(rows)
    print(df.head())

    # 2) Define color mapping, markers, and sizes (highlighting "normal" as baseline)
    colors = {
        "random": "#003f5c",  # Dark Blue
        "communication": "#2f9e44",  # Bright Green
        "device": "#ff6b00",  # Vivid Orange
        "normal": "#ff00ff"  # Neon Pink (Highly noticeable)
    }

    label_for_kpi = {
        "D_95": "95th Percentile Relative Deviation [%]",
        "E_dev": "Transient Energy Deviation [kWh]",
        "E_dev_Elia": "Energy Deviation [kWh]",
        "ACC": "Accuracy of State Prediction [%]"
    }

    markers = {
        "random": "o",
        "communication": "o",
        "device": "o",
        "normal": "D"  # Diamond marker for baseline
    }
    marker_sizes = {
        "random": 60,
        "communication": 60,
        "device": 60,
        "normal": 80  # Slightly larger for baseline
    }

    alphas = {
        "random": 0.7,
        "communication": 0.7,
        "device": 0.7,
        "normal": 1
    }

    # 3) List of metrics (KPIs) for plotting
    metrics = ["D_95","E_dev_Elia", "ACC"]

    sns.set_style("whitegrid")

    # Increase font sizes for better visibility
    plt.rcParams.update({
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 12
    })

    # Ensure "normal" is plotted last by sorting groups
    scenarios_sorted = sorted(df["scenario_choser"].unique(), key=lambda x: x != "normal")

    # Scatter plots: ACC vs. each metric
    for metric in metrics:
        plt.figure(figsize=(8, 6))

        for scenario in scenarios_sorted:
            group = df[df["scenario_choser"] == scenario]
            plt.scatter(
                group["ACC"],
                group[metric],
                color=colors[scenario],
                marker=markers[scenario],
                s=marker_sizes[scenario],
                alpha=alphas[scenario],
                edgecolors='k',
                label=scenario,
                zorder=3 if scenario == "normal" else 2  # Higher zorder for "normal"
            )

        plt.xlabel("Accuracy of State Prediction [%]")
        plt.ylabel(label_for_kpi[metric])
        if metric == "D_95":
            metric_label = "95th Percentile Relative Deviation"
        elif metric == "E_dev_Elia":
            metric_label = "Energy Deviation"
        elif metric == "ACC":
            metric_label = "Accuracy of State Prediction"
        plt.title(f"ACC vs. {metric_label}")
        plt.legend(loc="best")
        plt.tight_layout()

        # Save scatter plot as PDF
        save_path = os.path.join(output_dir, f"ACC_vs_{metric}.svg")
        plt.savefig(save_path, format="svg")
        plt.close()

    # Boxplots for each metric across classification strategies
    # Define the desired order and corresponding x positions
    order = ["device", "communication", "normal", "random"]
    positions = [1, 2, 3, 4]

    for metric in metrics:
        plt.figure(figsize=(8, 6))
        for pos, group in zip(positions, order):
            # Filter the data for the current group
            data = df[df["scenario_choser"] == group][metric]
            # Create a boxplot for the group at the specified position
            plt.boxplot(
                data,
                positions=[pos],
                patch_artist=True,
                widths=0.6,
                boxprops=dict(facecolor=colors[group], color="black"),
                medianprops=dict(color="black")
            )
        plt.xticks(positions, order)
        plt.xlabel("Classification Strategy")
        plt.ylabel(label_for_kpi[metric])
        if metric == "D_95":
            metric_label = "95th Percentile Relative Deviation"
        elif metric == "E_dev_Elia":
            metric_label = "Energy Deviation"
        elif metric == "ACC":
            metric_label = "Accuracy of State Prediction"

        plt.title(f"{metric_label} for Classification Strategies")
        plt.tight_layout()

        # Save boxplot as PDF
        save_path = os.path.join(output_dir, f"{metric}_boxplot.svg")
        plt.savefig(save_path, format="svg")
        plt.close()
