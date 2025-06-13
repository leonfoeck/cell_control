import json
import os
import re
import math

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, ticker

import matplotlib as mpl
from matplotlib.pyplot import title
from matplotlib.ticker import LogLocator, LogFormatter
from numpy.core.defchararray import title

# OPTIONAL: set a style for the plots
plt.style.use('seaborn-v0_8-whitegrid')

# OPTIONAL: global font-size and other defaults
mpl.rcParams["axes.labelsize"] = 14
mpl.rcParams["axes.titlesize"] = 16
mpl.rcParams["xtick.labelsize"] = 13
mpl.rcParams["ytick.labelsize"] = 12
mpl.rcParams["legend.fontsize"] = 12
mpl.rcParams["figure.dpi"] = 100


# Custom color palette for the bars (we use the first two colors for ACC plots)
bar_colors = ["#E69F00", "#56B4E9", "#009E73", "#F0E442"]


def extract_tokens(full_path: str) -> set:
    """
    Given a full path (for a file such as "kpi_data_normalized.json" or "kpi_data_not_normalized.json"),
    extract a set of lower-case tokens from its directory components.
    """
    parts = os.path.normpath(full_path).split(os.sep)
    tokens = set()
    if parts and parts[-1].lower().startswith("kpi_data_"):
        parts = parts[:-1]
    for part in parts:
        lower_part = part.lower()
        tokens.add(lower_part)
        if "_" in lower_part:
            tokens.update(lower_part.split("_"))
    return tokens


def average_kpis(root_directory: str, filter_str: str = "", filename_option: str = "normalized",
                 selected_kpis=None) -> dict:
    """
    Walk through the directory tree starting at root_directory, find all files named
    either "kpi_data_normalized.json" or "kpi_data_not_normalized.json" (depending on filename_option).

    If filter_str is provided (terms separated by '+'), only keep files whose extracted token set
    contains each filter term. Special logic applies for certain terms.

    Loads the KPI JSONs and averages over all numeric keys (or only the specified ones).
    Additionally, if a confusion matrix is present (only for centralized data),
    its counts are summed (not averaged) and stored under the key "confusion_matrix".
    """
    if filename_option.lower() == "not_normalized":
        target_filename = "kpi_data_not_normalized.json"
    else:
        target_filename = "kpi_data_normalized.json"

    filter_terms = [term.strip().lower() for term in filter_str.split('+')] if filter_str else []

    # Check for special “distributed” or “not_distributed” tokens.
    require_distributed = "distributed" in filter_terms
    require_not_distributed = "not_distributed" in filter_terms

    filter_terms = [t for t in filter_terms if t not in ("distributed", "not_distributed")]
    kpi_files = []
    for dirpath, _, filenames in os.walk(root_directory):
        for filename in filenames:
            if filename == target_filename:
                full_path = os.path.join(dirpath, filename)
                tokens = extract_tokens(full_path)
                if require_distributed and "distributed" not in tokens:
                    continue
                if require_not_distributed and "distributed" in tokens:
                    continue
                include_file = True
                for term in filter_terms:
                    if term not in tokens:
                        include_file = False
                        break
                if include_file:
                    kpi_files.append(full_path)

    if not kpi_files:
        print("No matching KPI files found.")
        print("Filter terms:", filter_terms)
        print(require_distributed, require_not_distributed)
        return {}

    for file in kpi_files:
        try:
            rel = file.split(os.sep + "simulation_results" + os.sep)[1]
        except IndexError:
            rel = file
        # print("Selected file:", rel)

    aggregated = {}
    aggregated_cm = {}  # to aggregate confusion matrix counts
    count = 0
    for file in kpi_files:
        try:
            with open(file, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue

        # Process numeric KPIs
        if selected_kpis is not None:
            for key in selected_kpis:
                if key in data and isinstance(data[key], (int, float)):
                    aggregated[key] = aggregated.get(key, 0) + data[key]
        else:
            for key, value in data.items():
                if isinstance(value, (int, float)):
                    aggregated[key] = aggregated.get(key, 0) + value

        # Aggregate confusion matrix if present.
        if "confusion_matrix" in data:
            cm = data["confusion_matrix"]
            for true_class, pred_dict in cm.items():
                if true_class not in aggregated_cm:
                    aggregated_cm[true_class] = {}
                for pred_class, cnt in pred_dict.items():
                    aggregated_cm[true_class][pred_class] = aggregated_cm[true_class].get(pred_class, 0) + cnt

        count += 1

    averaged = {key: val / count for key, val in aggregated.items()}
    if aggregated_cm:
        averaged["confusion_matrix"] = aggregated_cm

    return averaged


def sum_confusion_matrices(cm1: dict, cm2: dict) -> dict:
    """
    Sums two confusion matrices of the form:
      {
          "COMMUNICATION_FAILURE": {"COMMUNICATION_FAILURE": x, "DEVICE_FAILURE": y},
          "DEVICE_FAILURE": {"COMMUNICATION_FAILURE": z, "DEVICE_FAILURE": w}
      }
    """
    combined = {}
    for true_class in set(cm1.keys()) | set(cm2.keys()):
        combined[true_class] = {}
        for pred_class in set(cm1.get(true_class, {}).keys()) | set(cm2.get(true_class, {}).keys()):
            val1 = cm1.get(true_class, {}).get(pred_class, 0)
            val2 = cm2.get(true_class, {}).get(pred_class, 0)
            combined[true_class][pred_class] = val1 + val2
    return combined


def compute_classification_metrics(cm: dict) -> dict:
    """
    Given a confusion matrix, compute class-specific metrics for:
      - Device Failure (DF)
      - Communication Failure (CF)
    Also compute global performance indicators.

      {
          "COMMUNICATION_FAILURE": {"COMMUNICATION_FAILURE": x, "DEVICE_FAILURE": y},
          "DEVICE_FAILURE": {"COMMUNICATION_FAILURE": z, "DEVICE_FAILURE": w}
      }
    """
    TP_CF = cm.get("COMMUNICATION_FAILURE", {}).get("COMMUNICATION_FAILURE", 0)
    FP_CF = cm.get("DEVICE_FAILURE", {}).get("COMMUNICATION_FAILURE", 0)
    FN_CF = cm.get("COMMUNICATION_FAILURE", {}).get("DEVICE_FAILURE", 0)
    TN_CF = cm.get("DEVICE_FAILURE", {}).get("DEVICE_FAILURE", 0)

    TP_DF = cm.get("DEVICE_FAILURE", {}).get("DEVICE_FAILURE", 0)
    FP_DF = cm.get("COMMUNICATION_FAILURE", {}).get("DEVICE_FAILURE", 0)
    FN_DF = cm.get("DEVICE_FAILURE", {}).get("COMMUNICATION_FAILURE", 0)
    TN_DF = cm.get("COMMUNICATION_FAILURE", {}).get("COMMUNICATION_FAILURE", 0)

    def safe_div(n, d):
        return n / d if d != 0 else 0

    precision_DF = safe_div(TP_DF, TP_DF + FP_DF)
    recall_DF = safe_div(TP_DF, TP_DF + FN_DF)
    F1_DF = safe_div(2 * precision_DF * recall_DF, precision_DF + recall_DF)

    precision_CF = safe_div(TP_CF, TP_CF + FP_CF)
    recall_CF = safe_div(TP_CF, TP_CF + FN_CF)
    F1_CF = safe_div(2 * precision_CF * recall_CF, precision_CF + recall_CF)

    total = TP_CF + FP_CF + FN_CF + TN_CF
    ACC = safe_div(TP_CF + TN_CF, total) if total > 0 else 0
    balanced_accuracy = (recall_CF + recall_DF) / 2

    denom = (TP_CF + FP_CF) * (TP_CF + FN_CF) * (TN_CF + FP_CF) * (TN_CF + FN_CF)
    MCC = (TP_CF * TN_CF - FP_CF * FN_CF) / math.sqrt(denom) if denom > 0 else 0

    return {
        "TP_DF": TP_DF,
        "FP_DF": FP_DF,
        "FN_DF": FN_DF,
        "TN_DF": TN_DF,
        "precision_DF": precision_DF,
        "recall_DF": recall_DF,
        "F1_DF": F1_DF,
        "TP_CF": TP_CF,
        "FP_CF": FP_CF,
        "FN_CF": FN_CF,
        "TN_CF": TN_CF,
        "precision_CF": precision_CF,
        "recall_CF": recall_CF,
        "F1_CF": F1_CF,
        "ACC": ACC,
        "balanced_accuracy": balanced_accuracy,
        "MCC": MCC
    }


def custom_symlog_locator(linthresh, ticks_below, ticks_over, start, end):
    """
    Custom function to generate tick locations for symlog scale.
    """
    major_ticks = list(np.arange(0, linthresh + ticks_below, ticks_below))
    major_ticks += list(np.arange(start, end + ticks_over, ticks_over))
    return major_ticks


def symlog_format(x, pos):
    """
    Custom formatter for symlog scale.
    """
    return f"{x:.1f}" if x % 1 != 0 else f"{int(x)}"


if __name__ == "__main__":
    root_directory = r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results"
    output_dir = r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\result_analysis\presentation"
    os.makedirs(output_dir, exist_ok=True)

    # Define the four KPIs and the four percentage levels.
    kpi_list = ["E_dev", "E_dev_elia", "E_loss", "D_95", "ACC"]
    percentages = ["0%", "15%", "30%", "50%"]

    # Define failure types and categories.
    failure_types = ["device", "comm", "mixed"]
    categories = ["summer", "winter", "spring", "fall", "cigre"]

    groups = [(ftype, cat) for ftype in failure_types for cat in categories]


    # Helper function: retrieve a KPI value.
    def get_kpi_value(root_dir, filter_str, kpi):
        res = average_kpis(root_dir, filter_str=filter_str, filename_option="not_normalized")
        return res.get(kpi, np.nan)


    # Generate graphs for KPIs other than ACC.
    for kpi in kpi_list:
        if kpi == "ACC":
            continue

        for perc in percentages:
            data = {}
            group_labels = []

            for (ftype, cat) in groups:
                if ftype == "mixed":
                    ftype_label = "Mixed"
                elif ftype == "comm":
                    ftype_label = "Comm"
                elif ftype == "device":
                    ftype_label = "Device"
                if cat == "cigre":
                    cat_label = "CIGRE"
                elif cat in ["spring", "summer", "fall", "winter"]:
                    cat_label = f"SB {cat.capitalize()}"
                #group_label = f"{perc} - {ftype_label} - {cat_label}"
                group_label = f"{ftype_label} - {cat_label}"
                group_labels.append(group_label)
                vals = {}
                for strat in ["centralized", "decentralized"]:
                    if cat == "cigre":
                        if perc == "0%":
                            fs = f"cigre+{strat}+0%"
                        elif perc == "50%" and ftype == "mixed":
                            fs = None
                        else:
                            if strat == "decentralized" and ftype == "comm":
                                fs = f"cigre+{strat}+0%"
                            else:
                                fs = f"cigre+{strat}+{perc}+{ftype}"
                        val = np.nan
                        if fs is not None:
                            val = get_kpi_value(root_directory, fs, kpi)
                        vals[f"{strat.capitalize()} - Without Failure Distribution"] = val
                    else:
                        for dist in ["distributed", "not_distributed"]:
                            if perc == "0%":
                                fs = f"simbench+{strat}+{cat}+0%"
                            else:
                                if strat == "decentralized" and ftype == "comm":
                                    fs = f"simbench+{strat}+{cat}+0%"
                                else:
                                    fs = f"simbench+{strat}+{cat}+{perc}+{ftype}"
                                    fs += "+distributed" if dist == "distributed" else "+not_distributed"
                            val = get_kpi_value(root_directory, fs, kpi)
                            if dist == "distributed":
                                vals[f"{strat.capitalize()} - With Failure Distribution"] = val
                            else:
                                vals[f"{strat.capitalize()} - Without Failure Distribution"] = val

                #if perc == "0%":
                #    group_label = f"0% - {cat_label}"
                data[group_label] = vals

            df_graph = pd.DataFrame.from_dict(data, orient="index")
            df_graph = df_graph[["Centralized - With Failure Distribution", "Centralized - Without Failure Distribution",
                                 "Decentralized - With Failure Distribution",
                                 "Decentralized - Without Failure Distribution"]]
            """
    
            df_cent_not_dist = {"Comm - CIGRE": [], "Mixed - CIGRE": [], "Device - CIGRE": [], "Comm - SB Spring": [],
                                "Mixed - SB Spring": [], "Device - SB Spring": [], "Comm - SB Summer": [],
                                "Mixed - SB Summer": [], "Device - SB Summer": [], "Comm - SB Fall": [],
                                "Mixed - SB Fall": [], "Device - SB Fall": [], "Comm - SB Winter": [],
                                "Mixed - SB Winter": [], "Device - SB Winter": []}
            df_cent_dist = {"Comm - CIGRE": [], "Mixed - CIGRE": [], "Device - CIGRE": [], "Comm - SB Spring": [],
                                "Mixed - SB Spring": [], "Device - SB Spring": [], "Comm - SB Summer": [],
                                "Mixed - SB Summer": [], "Device - SB Summer": [], "Comm - SB Fall": [],
                                "Mixed - SB Fall": [], "Device - SB Fall": [], "Comm - SB Winter": [],
                                "Mixed - SB Winter": [], "Device - SB Winter": []}
    
            df_decent_not_dist = {"Comm - CIGRE": [], "Mixed - CIGRE": [], "Device - CIGRE": [], "Comm - SB Spring": [],
                            "Mixed - SB Spring": [], "Device - SB Spring": [], "Comm - SB Summer": [],
                            "Mixed - SB Summer": [], "Device - SB Summer": [], "Comm - SB Fall": [],
                            "Mixed - SB Fall": [], "Device - SB Fall": [], "Comm - SB Winter": [],
                            "Mixed - SB Winter": [], "Device - SB Winter": []}
    
            df_decent_dist = {"Comm - CIGRE": [], "Mixed - CIGRE": [], "Device - CIGRE": [], "Comm - SB Spring": [],
                            "Mixed - SB Spring": [], "Device - SB Spring": [], "Comm - SB Summer": [],
                            "Mixed - SB Summer": [], "Device - SB Summer": [], "Comm - SB Fall": [],
                            "Mixed - SB Fall": [], "Device - SB Fall": [], "Comm - SB Winter": [],
                            "Mixed - SB Winter": [], "Device - SB Winter": []}
    
            if kpi == "D_95":
                multiplier = 100
            else:
                multiplier = 1000
    
            for index, row in df_graph.iterrows():
                new_index = index.split("% - ")[1]
                if "Device" not in new_index and "Comm" not in new_index and "Mixed" not in new_index:
                    for key in df_cent_not_dist.keys():
                        if new_index in key:
                            df_cent_not_dist[key].append(row["Centralized - Without Failure Distribution"] * multiplier if not np.isnan(row["Centralized - Without Failure Distribution"]) else np.nan)
                            df_cent_dist[key].append(row["Centralized - With Failure Distribution"] * multiplier if not np.isnan(row["Centralized - With Failure Distribution"]) else np.nan)
                            df_decent_not_dist[key].append(row["Decentralized - Without Failure Distribution"] * multiplier if not np.isnan(row["Decentralized - Without Failure Distribution"]) else np.nan)
                            df_decent_dist[key].append(row["Decentralized - With Failure Distribution"] * multiplier if not np.isnan(row["Decentralized - With Failure Distribution"]) else np.nan)
                else:
                    df_cent_not_dist[new_index].append(row["Centralized - Without Failure Distribution"] * multiplier if not np.isnan(row["Centralized - Without Failure Distribution"]) else np.nan)
                    df_cent_dist[new_index].append(row["Centralized - With Failure Distribution"] * multiplier if not np.isnan(row["Centralized - With Failure Distribution"]) else np.nan)
                    df_decent_not_dist[new_index].append(row["Decentralized - Without Failure Distribution"] * multiplier if not np.isnan(row["Decentralized - Without Failure Distribution"]) else np.nan)
                    df_decent_dist[new_index].append(row["Decentralized - With Failure Distribution"] * multiplier if not np.isnan(row["Decentralized - With Failure Distribution"]) else np.nan)
    
            print(f"df_cent_dist: {df_cent_dist}")
            df_cent_dist = pd.DataFrame(df_cent_dist).dropna(axis=1, how='all')
            df_cent_dist = df_cent_dist.rename(index={0: "0%", 1: "15%", 2: "30%", 3: "50%"})
    
            df_cent_not_dist = pd.DataFrame(df_cent_not_dist).dropna(axis=1, how='all')
            df_cent_not_dist = df_cent_not_dist.rename(index={0: "0%", 1: "15%", 2: "30%", 3: "50%"})
    
            df_decent_dist = pd.DataFrame(df_decent_dist).dropna(axis=1, how='all')
            df_decent_dist = df_decent_dist.rename(index={0: "0%", 1: "15%", 2: "30%", 3: "50%"})
    
            df_decent_not_dist = pd.DataFrame(df_decent_not_dist).dropna(axis=1, how='all')
            df_decent_not_dist = df_decent_not_dist.rename(index={0: "0%", 1: "15%", 2: "30%", 3: "50%"})
    
            df_cent_dist.to_html(f"df_cent_dist_{kpi}.html")
            df_cent_not_dist.to_html(f"df_cent_not_dist_{kpi}.html")
            df_decent_dist.to_html(f"df_decent_dist_{kpi}.html")
            df_decent_not_dist.to_html(f"df_decent_not_dist_{kpi}.html")
            
            perc_order_map = {
            "0%": 0,
            "15%": 1,
            "30%": 2,
            "50%": 3
        }
            
            
            cat_order_map = {
                "CIGRE": 12,
                "SB Spring": 24,
                "SB Summer": 36,
                "SB Fall": 48,
                "SB Winter": 60
            }
            scenario_order_map = {
                "Comm": 0,
                "Mixed": 4,
                "Device": 8
            }
            sort_dict = {}
            for key_perc, value_perc in perc_order_map.items():
                for key_cat, value_cat in cat_order_map.items():
                    for key_scen, value_scen in scenario_order_map.items():
                        if key_perc == "0%":
                            sort_dict[f"{key_perc} - {key_cat}"] = int(value_perc)+ int(value_cat)
                        else:
                            sort_dict[f"{key_perc} - {key_scen} - {key_cat}"] = int(value_cat) + int(value_scen) + int(
                                value_perc)
            df_graph = df_graph.sort_index(key=lambda x: x.map(sort_dict))
            
            """

            cat_order_map = {
                "CIGRE": 12,
                "SB Spring": 24,
                "SB Summer": 36,
                "SB Fall": 48,
                "SB Winter": 60
            }
            scenario_order_map = {
                "Comm": 0,
                "Mixed": 4,
                "Device": 8
            }
            sort_dict = {}
            for key_cat, value_cat in cat_order_map.items():
                for key_scen, value_scen in scenario_order_map.items():
                    sort_dict[f"{key_scen} - {key_cat}"] = int(value_cat) + int(value_scen)
            df_graph = df_graph.sort_index(key=lambda x: x.map(sort_dict))

            if kpi == "D_95":
                df_graph *= 100
                y_axes_label = "95th Percentile Relative Deviation [%]"
            elif kpi == "E_loss":
                y_axes_label = "Total Energy Loss [kWh]"
                df_graph *= 1000
            elif kpi == "E_dev":
                y_axes_label = "Transient Energy Deviation [kWh]"
                df_graph *= 1000
            elif kpi == "E_dev_elia":
                y_axes_label = "Energy Deviation [kWh]"
                df_graph *= 1000

            if kpi == "D_95":
                df_graph[np.abs(df_graph) < 0.01] = 0

            smallest_non_zero = (df_graph.copy().replace(0, np.nan).min().min())
            min_val = 1e-12

            df_plot = df_graph.copy().fillna(min_val)
            df_plot = df_plot.replace(0, min_val)

            n_groups = len(df_graph)
            fig_width = max(min(n_groups * 0.5, 18), 8)

            fig, ax = plt.subplots(figsize=(fig_width, 6))



            df_plot.plot(
                kind="bar",
                ax=ax,
                color=bar_colors,
                edgecolor="black",
                width=0.8,
                rot=90
            )

            # after df_plot.plot(...)
            #ax.set_xticks(range(len(df_plot.index)))  # or use `ax.set_xticks(ax.get_xticks())`
            #ax.set_xticklabels(
            #    [label.split(" - ")[0] for label in df_plot.index]
            #)

            if kpi == "D_95":
                ax.set_ylim(0, 70)
                linthresh = 3
                ax.set_yscale("symlog", linthresh=linthresh)
                ax.yaxis.set_major_locator(ticker.FixedLocator(custom_symlog_locator(linthresh, 1, 20, 10, 100)))
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(symlog_format))
            elif kpi == "E_loss":
                pass
            elif kpi == "E_dev":
                ax.set_ylim(0, 0.7)
            elif kpi == "E_dev_elia":
                ax.set_ylim(0, 12)
                linthresh = 2
                ax.set_yscale("symlog", linthresh=linthresh)
                ax.yaxis.set_major_locator(ticker.FixedLocator(custom_symlog_locator(linthresh, 0.2, 2, 2, 10)))
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(symlog_format))

            for col_idx, container in enumerate(ax.containers):
                original_series = df_graph.iloc[:, col_idx].values
                for bar_idx, rect in enumerate(container):
                    orig_val = original_series[bar_idx]
                    if pd.isna(orig_val) or abs(orig_val) < 1e-12:
                        label = "/" if pd.isna(orig_val) else "0"
                        x_center = rect.get_x() + rect.get_width() / 2
                        if kpi == "D_95":
                            y_pos = 0.01
                        elif kpi == "E_loss":
                            y_pos = 0.01
                        elif kpi == "E_dev_elia":
                            y_pos = 0.01
                        else:
                            y_pos = 0.01
                        ax.text(x_center, y_pos, label, ha='center', va='bottom', fontsize=11, color='black')

            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.2),
                fancybox=True,
                shadow=True,
                ncol=2
            )


            ax.set_ylabel(y_axes_label)
            ax.set_xlabel("Failure Scenario (Failure Percentage + Failure Type + Benchmark/Network Condition)")

            if kpi == "E_loss":
                title = "Total Energy Loss"
                positions = [
                    ('SimBench Summer', 3.5, -1.75),
                    ('SimBench Winter', 13.5, -1.75),
                    ('|', -0.5, -1.75),
                    ('|', -0.5, -1.25),
                    ('|', 9.5,-1.75),
                    ('|', 0.5, -1.25),
                    ('Comm', 1.5, -1.25),
                    ('|', 3.5, -1.25),
                    ('Mixed', 4.5, -1.25),
                    ('|', 6.5, -1.25),
                    ('Device', 7.5, -1.25),
                    ('|', 9.5, -1.25),
                    ('|', 10.5, -1.25),
                    ('Comm', 11.5, -1.25),
                    ('|', 13.5, -1.25),
                    ('Mixed', 14.5, -1.25),
                    ('|', 16.5, -1.25),
                    ('Device', 17.5, -1.25),
                    ('|', 19.5, -1.25),
                    ('|', 19.5, -1.75),
                ]
            elif kpi == "E_dev_elia":
                title = "Energy Deviation"
                positions = [
                    ('SimBench Summer', 3.5, -0.7),
                    ('SimBench Winter', 13.5, -0.7),
                    ('|', -0.5, -0.7),
                    ('|', -0.5, -0.5),
                    ('|', 9.5,-0.7),
                    ('|', 0.5, -0.5),
                    ('Comm', 1.5, -0.5),
                    ('|', 3.5, -0.5),
                    ('Mixed', 4.5, -0.5),
                    ('|', 6.5, -0.5),
                    ('Device', 7.5, -0.5),
                    ('|', 9.5, -0.5),
                    ('|', 10.5, -0.5),
                    ('Comm', 11.5, -0.5),
                    ('|', 13.5, -0.5),
                    ('Mixed', 14.5, -0.5),
                    ('|', 16.5, -0.5),
                    ('Device', 17.5, -0.5),
                    ('|', 19.5, -0.5),
                    ('|', 19.5, -0.7),
                ]
            elif kpi == "D_95":
                title = "95th Percentile Relative Deviation"
                positions = [
                    ('SimBench Summer', 3.5, -1.4),
                    ('SimBench Winter', 13.5, -1.4),
                    ('|', -0.5, -1.4),
                    ('|', -0.5, -1),
                    ('|', 9.5, -1.4),
                    ('|', 0.5, -1),
                    ('Comm', 1.5, -1),
                    ('|', 3.5, -1),
                    ('Mixed', 4.5, -1),
                    ('|', 6.5, -1),
                    ('Device', 7.5, -1),
                    ('|', 9.5, -1),
                    ('|', 10.5, -1),
                    ('Comm', 11.5, -1),
                    ('|', 13.5, -1),
                    ('Mixed', 14.5, -1),
                    ('|', 16.5, -1),
                    ('Device', 17.5, -1),
                    ('|', 19.5, -1),
                    ('|', 19.5, -1.4),
                ]
            else:
                title = "Transient Energy Deviation"
                positions = []

            ax.set_title(f"{title} (Failure Level: {perc})", pad=40)




            #for label, x, y in positions:
            #    ax.text(x, y, label, fontsize=12, va='center')

            plt.subplots_adjust(top=0.82, bottom=0.15)
            plt.tight_layout()

            out_filename = os.path.join(output_dir, f"{kpi}_{perc.replace('%', 'percent')}_comparison.svg")
            plt.savefig(out_filename)
            plt.close()
            #print(f"Saved graph: {out_filename}")

    
    # --- Create ACC graphs for centralized strategy (15%, 30%, 50%) ---
    # ACC is computed from the confusion matrix.
    def get_accuracy(root_dir, filter_str):
        res = average_kpis(root_dir, filter_str=filter_str, filename_option="not_normalized")
        if res and "confusion_matrix" in res:
            metrics = compute_classification_metrics(res["confusion_matrix"])
            return metrics["ACC"]
        return np.nan


    accuracy_percentages = ["15%", "30%", "50%"]

    data = {}  # Each group will store two values (for simbench) or a single value (replicated for CIGRE)
    for perc in accuracy_percentages:
        for (ftype, cat) in groups:
            if ftype == "mixed":
                ftype_label = "Mixed"
            elif ftype == "comm":
                ftype_label = "Comm"
            elif ftype == "device":
                ftype_label = "Device"

            if cat == "cigre":
                cat_label = "CIGRE"
            else:
                cat_label = f"SB {cat.capitalize()}"
            group_label = f"{perc} - {ftype_label} - {cat_label}"

            vals = {}
            if cat == "cigre":
                # For CIGRE, use one filter string and replicate the value.
                if perc == "50%" and ftype == "mixed":
                    fs = None
                else:
                    fs = f"cigre+centralized+{perc}+{ftype}"
                acc_val = np.nan
                if fs is not None:
                    acc_val = get_accuracy(root_directory, fs)
                vals["Centralized - With Failure Distribution"] = acc_val * 100 if not pd.isna(acc_val) else np.nan
                vals["Centralized - Without Failure Distribution"] = acc_val * 100 if not pd.isna(acc_val) else np.nan
            else:
                # For simbench, differentiate between distributed and not distributed.
                fs_distributed = f"simbench+centralized+{cat}+{perc}+{ftype}+distributed"
                fs_not_distributed = f"simbench+centralized+{cat}+{perc}+{ftype}+not_distributed"
                acc_val_dist = get_accuracy(root_directory, fs_distributed)
                acc_val_not_dist = get_accuracy(root_directory, fs_not_distributed)
                vals["Centralized - With Failure Distribution"] = acc_val_dist * 100 if not pd.isna(
                    acc_val_dist) else np.nan
                vals["Centralized - Without Failure Distribution"] = acc_val_not_dist * 100 if not pd.isna(
                    acc_val_not_dist) else np.nan

            data[group_label] = vals

    df_acc = pd.DataFrame.from_dict(data, orient="index")
    df_acc = df_acc[["Centralized - With Failure Distribution", "Centralized - Without Failure Distribution"]]

    perc_order_map = {
        "15%": 0,
        "30%": 1,
        "50%": 2
    }
    cat_order_map = {
        "SB Summer": 0,
        "SB Winter": 9
    }
    scenario_order_map = {
        "Comm": 0,
        "Mixed": 3,
        "Device": 6
    }
    sort_dict = {}
    for key_perc, value_perc in perc_order_map.items():
        for key_cat, value_cat in cat_order_map.items():
            for key_scen, value_scen in scenario_order_map.items():
                if key_perc == "0%":
                    sort_dict[f"{key_perc} - {key_cat}"] = int(value_perc) + int(value_cat)
                else:
                    sort_dict[f"{key_perc} - {key_scen} - {key_cat}"] = int(value_cat) + int(value_scen) + int(
                        value_perc)
    df_acc = df_acc.sort_index(key=lambda x: x.map(sort_dict))

    n_groups = len(df_acc)
    fig_width = max(min(n_groups * 0.4, 18), 6)
    fig, ax = plt.subplots(figsize=(fig_width, 5))
    df_acc.plot(
        kind="bar",
        ax=ax,
        color=bar_colors[:2],
        edgecolor="black",
        width=0.8,
        rot=90
    )

    ax.set_xticks(range(len(df_acc.index)))  # or use `ax.set_xticks(ax.get_xticks())`
    ax.set_xticklabels(
        [label.split(" - ")[0] for label in df_acc.index]
    )

    smallest_non_zero = (df_acc.copy().replace(0, np.nan).min().min())
    min_val = 1e-12

    for col_idx, container in enumerate(ax.containers):
        original_series = df_acc.iloc[:, col_idx].values
        for bar_idx, rect in enumerate(container):
            orig_val = original_series[bar_idx]
            if pd.isna(orig_val) or abs(orig_val) < 1e-12:
                label = "/" if pd.isna(orig_val) else "0"
                x_center = rect.get_x() + rect.get_width() / 2
                y_pos = min_val * 1.5
                ax.text(x_center, y_pos, label, ha='center', va='bottom', fontsize=11, color='black')

    positions = [
            ('SimBench Summer', 2.5, -24),
            ('SimBench Winter', 11.5, -24),
            ('|', -0.5, -24),
            ('|', -0.5, -17),
            ('|', 8.5, -24),
            ('Comm', 0.5, -17),
            ('|', 2.5, -17),
            ('Mixed', 3.5, -17),
            ('|', 5.5, -17),
            ('Device', 6.5, -17),
            ('|', 8.5, -17),
            ('Comm', 9.5, -17),
            ('|', 11.5, -17),
            ('Mixed', 12.5, -17),
            ('|', 14.5, -17),
            ('Device', 15.5, -17),
            ('|', 17.5, -17),
            ('|', 17.5, -24),
        ]

    for label, x, y in positions:
        ax.text(x, y, label, fontsize=12, va='center')

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        fancybox=True,
        shadow=True,
    )
    plt.subplots_adjust(top=0.82, bottom=0.15)
    ax.set_ylabel("Accuracy [%]")
    ax.set_xlabel("Failure Scenario (Failure Type + Benchmark/Network Condition)", labelpad=35)
    ax.set_title(f"Centralized Accuracy", pad=30)

    plt.tight_layout()
    out_filename = os.path.join(output_dir, f"ACC_comparison.svg")
    plt.savefig(out_filename)
    plt.close()
    print(f"Saved graph: {out_filename}")

    """

    

    # Define the standard KPI keys.
    kpis = ["D_max", "E_dev", "E_dev_elia", "ISE", "D_95", "E_loss", "mean_abs_deviation"]

    # Scenarios dictionary (outer keys: strategies, inner keys: benchmarks)
    scenarios = {
        "centralized": {
            "cigre": {
                "failure_percentage": [
                    {"name": "0%", "filter": "cigre+centralized+0%"},
                    {"name": "15%", "filter": "cigre+centralized+15%"},
                    {"name": "30%", "filter": "cigre+centralized+30%"},
                    {"name": "50%", "filter": "cigre+centralized+50%"}
                ],
                "failure_type": [
                    {"name": "0%", "filter": "cigre+centralized+0%"},
                    {"name": "comm", "filter": "cigre+centralized+comm"},
                    {"name": "mixed", "filter": "cigre+centralized+mixed"},
                    {"name": "device", "filter": "cigre+centralized+device"}
                ],
                "failure_type_percentage_mixed": [
                    {"name": "0%", "filter": "cigre+centralized+0%"},
                    {"name": "15%_comm", "filter": "cigre+centralized+comm+15%"},
                    {"name": "15%_mixed", "filter": "cigre+centralized+mixed+15%"},
                    {"name": "15%_device", "filter": "cigre+centralized+device+15%"},
                    {"name": "30%_comm", "filter": "cigre+centralized+comm+30%"},
                    {"name": "30%_mixed", "filter": "cigre+centralized+mixed+30%"},
                    {"name": "30%_device", "filter": "cigre+centralized+device+30%"},
                    {"name": "50%_comm", "filter": "cigre+centralized+comm+50%"},
                    {"name": "50%_device", "filter": "cigre+centralized+device+50%"}
                ]
            },
            "simbench": {
                "failure_percentage": [
                    {"name": "0%", "filter": "simbench+centralized+0%"},
                    {"name": "15%", "filter": "simbench+centralized+15%"},
                    {"name": "30%", "filter": "simbench+centralized+30%"},
                    {"name": "50%", "filter": "simbench+centralized+50%"}
                ],

                "distributed": [
                    {"name": "distributed", "filter": "simbench+centralized+distributed"},
                    {"name": "not_distributed", "filter": "simbench+centralized+not_distributed"}
                ],

                "failure_percentage_distributed_mixed": [
                    {"name": "0%", "filter": "simbench+centralized+0%"},
                    {"name": "15%_distributed", "filter": "simbench+centralized+15%+distributed"},
                    {"name": "15%_not_distributed", "filter": "simbench+centralized+not_distributed+15%"},
                    {"name": "30%_distributed", "filter": "simbench+centralized+30%+distributed"},
                    {"name": "30%_not_distributed", "filter": "simbench+centralized+not_distributed+30%"},
                    {"name": "50%_distributed", "filter": "simbench+centralized+50%+distributed"},
                    {"name": "50%_not_distributed", "filter": "simbench+centralized+not_distributed+50%"},
                ],

                "season_distributed_mixed": [
                    {"name": "spring_distributed", "filter": "simbench+centralized+spring+distributed"},
                    {"name": "spring_not_distributed", "filter": "simbench+centralized+spring+not_distributed"},
                    {"name": "summer_distributed", "filter": "simbench+centralized+summer+distributed"},
                    {"name": "summer_not_distributed", "filter": "simbench+centralized+summer+not_distributed"},
                    {"name": "fall_distributed", "filter": "simbench+centralized+fall+distributed"},
                    {"name": "fall_not_distributed", "filter": "simbench+centralized+fall+not_distributed"},
                    {"name": "winter_distributed", "filter": "simbench+centralized+winter+distributed"},
                    {"name": "winter_not_distributed", "filter": "simbench+centralized+winter+not_distributed"}],

                "season_distributed_failure_type":[
                    {"name": "spring_comm_distributed", "filter": "simbench+centralized+spring+comm+distributed"},
                    {"name": "spring_comm_not_distributed", "filter": "simbench+centralized+spring+comm+not_distributed"},
                    {"name": "spring_mixed_distributed", "filter": "simbench+centralized+spring+mixed+distributed"},
                    {"name": "spring_mixed_not_distributed", "filter": "simbench+centralized+spring+mixed+not_distributed"},
                    {"name": "spring_device_distributed", "filter": "simbench+centralized+spring+device+distributed"},
                    {"name": "spring_device_not_distributed", "filter": "simbench+centralized+spring+device+not_distributed"},
                    {"name": "summer_comm_distributed", "filter": "simbench+centralized+summer+comm+distributed"},
                    {"name": "summer_comm_not_distributed", "filter": "simbench+centralized+summer+comm+not_distributed"},
                    {"name": "summer_mixed_distributed", "filter": "simbench+centralized+summer+mixed+distributed"},
                    {"name": "summer_mixed_not_distributed", "filter": "simbench+centralized+summer+mixed+not_distributed"},
                    {"name": "summer_device_distributed", "filter": "simbench+centralized+summer+device+distributed"},
                    {"name": "summer_device_not_distributed", "filter": "simbench+centralized+summer+device+not_distributed"},
                    {"name": "fall_comm_distributed", "filter": "simbench+centralized+fall+comm+distributed"},
                    {"name": "fall_comm_not_distributed", "filter": "simbench+centralized+fall+comm+not_distributed"},
                    {"name": "fall_mixed_distributed", "filter": "simbench+centralized+fall+mixed+distributed"},
                    {"name": "fall_mixed_not_distributed", "filter": "simbench+centralized+fall+mixed+not_distributed"},
                    {"name": "fall_device_distributed", "filter": "simbench+centralized+fall+device+distributed"},
                    {"name": "fall_device_not_distributed", "filter": "simbench+centralized+fall+device+not_distributed"},
                    {"name": "winter_comm_distributed", "filter": "simbench+centralized+winter+comm+distributed"},
                    {"name": "winter_comm_not_distributed", "filter": "simbench+centralized+winter+comm+not_distributed"},
                    {"name": "winter_mixed_distributed", "filter": "simbench+centralized+winter+mixed+distributed"},
                    {"name": "winter_mixed_not_distributed", "filter": "simbench+centralized+winter+mixed+not_distributed"},
                    {"name": "winter_device_distributed", "filter": "simbench+centralized+winter+device+distributed"},
                    {"name": "winter_device_not_distributed", "filter": "simbench+centralized+winter+device+not_distributed"}
                ],
                "failure_type": [
                    {"name": "0%", "filter": "simbench+centralized+0%"},
                    {"name": "comm", "filter": "simbench+centralized+comm"},
                    {"name": "mixed", "filter": "simbench+centralized+mixed"},
                    {"name": "device", "filter": "simbench+centralized+device"},
                    {"name": "comm_distributed", "filter": "simbench+centralized+comm+distributed"},
                    {"name": "mixed_distributed", "filter": "simbench+centralized+mixed+distributed"},
                    {"name": "device_distributed", "filter": "simbench+centralized+device+distributed"}
                ],
                "failure_type_percentage_mixed": [
                    {"name": "0%", "filter": "simbench+centralized+0%"},
                    {"name": "15%_comm", "filter": "simbench+centralized+15%+comm"},
                    {"name": "15%_mixed", "filter": "simbench+centralized+mixed+15%"},
                    {"name": "15%_device", "filter": "simbench+centralized+device+15%"},
                    {"name": "15%_comm_distributed", "filter": "simbench+centralized+15%+comm+distributed"},
                    {"name": "15%_mixed_distributed", "filter": "simbench+centralized+mixed+distributed+15%"},
                    {"name": "15%_device_distributed", "filter": "simbench+centralized+device+distributed+15%"},
                    {"name": "30%_comm", "filter": "simbench+centralized+30%+comm"},
                    {"name": "30%_mixed", "filter": "simbench+centralized+mixed+30%"},
                    {"name": "30%_device", "filter": "simbench+centralized+device+30%"},
                    {"name": "30%_comm_distributed", "filter": "simbench+centralized+30%+comm+distributed"},
                    {"name": "30%_mixed_distributed", "filter": "simbench+centralized+mixed+distributed+30%"},
                    {"name": "30%_device_distributed", "filter": "simbench+centralized+device+distributed+30%"},
                    {"name": "50%_comm", "filter": "simbench+centralized+50%+comm"},
                    {"name": "50%_mixed", "filter": "simbench+centralized+mixed+50%"},
                    {"name": "50%_device", "filter": "simbench+centralized+device+50%"},
                    {"name": "50%_comm_distributed", "filter": "simbench+centralized+50%+comm+distributed"},
                    {"name": "50%_mixed_distributed", "filter": "simbench+centralized+mixed+distributed+50%"},
                    {"name": "50%_device_distributed", "filter": "simbench+centralized+device+distributed+50%"}
                ],

                "seasons_failure_types": [
                    {"name": "spring_comm", "filter": "simbench+centralized+spring+comm"},
                    {"name": "spring_mixed", "filter": "simbench+centralized+spring+mixed"},
                    {"name": "spring_device", "filter": "simbench+centralized+spring+device"},
                    {"name": "spring_comm_distributed", "filter": "simbench+centralized+spring+comm+distributed"},
                    {"name": "spring_mixed_distributed", "filter": "simbench+centralized+spring+mixed+distributed"},
                    {"name": "spring_device_distributed", "filter": "simbench+centralized+spring+device+distributed"},
                    {"name": "summer_comm", "filter": "simbench+centralized+summer+comm"},
                    {"name": "summer_mixed", "filter": "simbench+centralized+summer+mixed"},
                    {"name": "summer_device", "filter": "simbench+centralized+summer+device"},
                    {"name": "summer_comm_distributed", "filter": "simbench+centralized+summer+comm+distributed"},
                    {"name": "summer_mixed_distributed", "filter": "simbench+centralized+summer+mixed+distributed"},
                    {"name": "summer_device_distributed", "filter": "simbench+centralized+summer+device+distributed"},
                    {"name": "fall_comm", "filter": "simbench+centralized+fall+comm"},
                    {"name": "fall_mixed", "filter": "simbench+centralized+fall+mixed"},
                    {"name": "fall_device", "filter": "simbench+centralized+fall+device"},
                    {"name": "fall_comm_distributed", "filter": "simbench+centralized+fall+comm+distributed"},
                    {"name": "fall_mixed_distributed", "filter": "simbench+centralized+fall+mixed+distributed"},
                    {"name": "fall_device_distributed", "filter": "simbench+centralized+fall+device+distributed"},
                    {"name": "winter_comm", "filter": "simbench+centralized+winter+comm"},
                    {"name": "winter_mixed", "filter": "simbench+centralized+winter+mixed"},
                    {"name": "winter_device", "filter": "simbench+centralized+winter+device"},
                    {"name": "winter_comm_distributed", "filter": "simbench+centralized+winter+comm+distributed"},
                    {"name": "winter_mixed_distributed", "filter": "simbench+centralized+winter+mixed+distributed"},
                    {"name": "winter_device_distributed", "filter": "simbench+centralized+winter+device+distributed"}
                ],
                "seasons_failure_percentage_mixed": [{"name": "spring_0%", "filter": "simbench+centralized+spring+0%"},
                                                     {"name": "spring_15%",
                                                      "filter": "simbench+centralized+spring+15%"},
                                                     {"name": "spring_30%",
                                                      "filter": "simbench+centralized+spring+30%"},
                                                     {"name": "spring_50%",
                                                      "filter": "simbench+centralized+spring+50%"},
                                                     {"name": "summer_0%", "filter": "simbench+centralized+summer+0%"},
                                                     {"name": "summer_15%",
                                                      "filter": "simbench+centralized+summer+15%"},
                                                     {"name": "summer_30%",
                                                      "filter": "simbench+centralized+summer+30%"},
                                                     {"name": "summer_50%",
                                                      "filter": "simbench+centralized+summer+50%"},
                                                     {"name": "fall_0%", "filter": "simbench+centralized+fall+0%"},
                                                     {"name": "fall_15%", "filter": "simbench+centralized+fall+15%"},
                                                     {"name": "fall_30%", "filter": "simbench+centralized+fall+30%"},
                                                     {"name": "fall_50%", "filter": "simbench+centralized+fall+50%"},
                                                     {"name": "winter_0%", "filter": "simbench+centralized+winter+0%"},
                                                     {"name": "winter_15%",
                                                      "filter": "simbench+centralized+winter+15%"},
                                                     {"name": "winter_30%",
                                                      "filter": "simbench+centralized+winter+30%"},
                                                     {"name": "winter_50%",
                                                      "filter": "simbench+centralized+winter+50%"}],

                "seasons": [
                    {"name": "spring", "filter": "simbench+centralized+spring"},
                    {"name": "summer", "filter": "simbench+centralized+summer"},
                    {"name": "fall", "filter": "simbench+centralized+fall"},
                    {"name": "winter", "filter": "simbench+centralized+winter"}
                ],
                "failure_type_percentage_season_mixed": [
                    {"name": "0%_spring", "filter": "simbench+centralized+0%+spring"},
                    {"name": "0%_summer", "filter": "simbench+centralized+0%+summer"},
                    {"name": "0%_fall", "filter": "simbench+centralized+0%+fall"},
                    {"name": "0%_winter", "filter": "simbench+centralized+0%+winter"},
                    {"name": "15%_comm_spring", "filter": "simbench+centralized+15%+comm+spring"},
                    {"name": "15%_mixed_spring", "filter": "simbench+centralized+mixed+15%+spring"},
                    {"name": "15%_device_spring", "filter": "simbench+centralized+device+15%+spring"},
                    {"name": "15%_comm_distributed_spring",
                     "filter": "simbench+centralized+15%+comm+distributed+spring"},
                    {"name": "15%_mixed_distributed_spring",
                     "filter": "simbench+centralized+mixed+distributed+15%+spring"},
                    {"name": "15%_device_distributed_spring",
                     "filter": "simbench+centralized+device+distributed+15%+spring"},
                    {"name": "15%_comm_summer", "filter": "simbench+centralized+15%+summer"},
                    {"name": "15%_mixed_summer", "filter": "simbench+centralized+mixed+15%+summer"},
                    {"name": "15%_device_summer", "filter": "simbench+centralized+device+15%+summer"},
                    {"name": "15%_comm_distributed_summer",
                     "filter": "simbench+centralized+15%+comm+distributed+summer"},
                    {"name": "15%_mixed_distributed_summer",
                     "filter": "simbench+centralized+mixed+distributed+15%+summer"},
                    {"name": "15%_device_distributed_summer",
                     "filter": "simbench+centralized+device+distributed+15%+summer"},
                    {"name": "15%_comm_fall", "filter": "simbench+centralized+15%+comm+fall"},
                    {"name": "15%_mixed_fall", "filter": "simbench+centralized+mixed+15%+fall"},
                    {"name": "15%_device_fall", "filter": "simbench+centralized+device+15%+fall"},
                    {"name": "15%_comm_distributed_fall", "filter": "simbench+centralized+15%+comm+distributed+fall"},
                    {"name": "15%_mixed_distributed_fall", "filter": "simbench+centralized+mixed+distributed+15%+fall"},
                    {"name": "15%_device_distributed_fall",
                     "filter": "simbench+centralized+device+distributed+15%+fall"},
                    {"name": "15%_comm_winter", "filter": "simbench+centralized+15%+comm+winter"},
                    {"name": "15%_mixed_winter", "filter": "simbench+centralized+mixed+15%+winter"},
                    {"name": "15%_device_winter", "filter": "simbench+centralized+device+15%+winter"},
                    {"name": "15%_comm_distributed_winter",
                     "filter": "simbench+centralized+15%+comm+distributed+winter"},
                    {"name": "15%_mixed_distributed_winter",
                     "filter": "simbench+centralized+mixed+distributed+15%+winter"},
                    {"name": "15%_device_distributed_winter",
                     "filter": "simbench+centralized+device+distributed+15%+winter"},
                    {"name": "30%_comm_spring", "filter": "simbench+centralized+30%+comm+spring"},
                    {"name": "30%_mixed_spring", "filter": "simbench+centralized+mixed+30%+spring"},
                    {"name": "30%_device_spring", "filter": "simbench+centralized+device+30%+spring"},
                    {"name": "30%_comm_distributed_spring",
                     "filter": "simbench+centralized+30%+comm+distributed+spring"},
                    {"name": "30%_mixed_distributed_spring",
                     "filter": "simbench+centralized+mixed+distributed+30%+spring"},
                    {"name": "30%_device_distributed_spring",
                     "filter": "simbench+centralized+device+distributed+30%+spring"},
                    {"name": "30%_comm_summer", "filter": "simbench+centralized+30%+comm+summer"},
                    {"name": "30%_mixed_summer", "filter": "simbench+centralized+mixed+30%+summer"},
                    {"name": "30%_device_summer", "filter": "simbench+centralized+device+30%+summer"},
                    {"name": "30%_comm_distributed_summer",
                     "filter": "simbench+centralized+30%+comm+distributed+summer"},
                    {"name": "30%_mixed_distributed_summer",
                     "filter": "simbench+centralized+mixed+distributed+30%+summer"},
                    {"name": "30%_device_distributed_summer",
                     "filter": "simbench+centralized+device+distributed+30%+summer"},
                    {"name": "30%_comm_fall", "filter": "simbench+centralized+30%+comm+fall"},
                    {"name": "30%_mixed_fall", "filter": "simbench+centralized+mixed+30%+fall"},
                    {"name": "30%_device_fall", "filter": "simbench+centralized+device+30%+fall"},
                    {"name": "30%_comm_distributed_fall", "filter": "simbench+centralized+30%+comm+distributed+fall"},
                    {"name": "30%_mixed_distributed_fall", "filter": "simbench+centralized+mixed+distributed+30%+fall"},
                    {"name": "30%_device_distributed_fall",
                     "filter": "simbench+centralized+device+distributed+30%+fall"},
                    {"name": "30%_comm_winter", "filter": "simbench+centralized+30%+comm+winter"},
                    {"name": "30%_mixed_winter", "filter": "simbench+centralized+mixed+30%+winter"},
                    {"name": "30%_device_winter", "filter": "simbench+centralized+device+30%+winter"},
                    {"name": "30%_comm_distributed_winter",
                     "filter": "simbench+centralized+30%+comm+distributed+winter"},
                    {"name": "30%_mixed_distributed_winter",
                     "filter": "simbench+centralized+mixed+distributed+30%+winter"},
                    {"name": "30%_device_distributed_winter",
                     "filter": "simbench+centralized+device+distributed+30%+winter"},
                    {"name": "50%_comm_spring", "filter": "simbench+centralized+50%+comm+spring"},
                    {"name": "50%_mixed_spring", "filter": "simbench+centralized+mixed+50%+spring"},
                    {"name": "50%_device_spring", "filter": "simbench+centralized+device+50%+spring"},
                    {"name": "50%_comm_distributed_spring",
                     "filter": "simbench+centralized+50%+comm+distributed+spring"},
                    {"name": "50%_mixed_distributed_spring",
                     "filter": "simbench+centralized+mixed+distributed+50%+spring"},
                    {"name": "50%_device_distributed_spring",
                     "filter": "simbench+centralized+device+distributed+50%+spring"},
                    {"name": "50%_comm_summer", "filter": "simbench+centralized+50%+comm+summer"},
                    {"name": "50%_mixed_summer", "filter": "simbench+centralized+mixed+50%+summer"},
                    {"name": "50%_device_summer", "filter": "simbench+centralized+device+50%+summer"},
                    {"name": "50%_comm_distributed_summer",
                     "filter": "simbench+centralized+50%+comm+distributed+summer"},
                    {"name": "50%_mixed_distributed_summer",
                     "filter": "simbench+centralized+mixed+distributed+50%+summer"},
                    {"name": "50%_device_distributed_summer",
                     "filter": "simbench+centralized+device+distributed+50%+summer"},
                    {"name": "50%_comm_fall", "filter": "simbench+centralized+50%+comm+fall"},
                    {"name": "50%_mixed_fall", "filter": "simbench+centralized+mixed+50%+fall"},
                    {"name": "50%_device_fall", "filter": "simbench+centralized+device+50%+fall"},
                    {"name": "50%_comm_distributed_fall", "filter": "simbench+centralized+50%+comm+distributed+fall"},
                    {"name": "50%_mixed_distributed_fall", "filter": "simbench+centralized+mixed+distributed+50%+fall"},
                    {"name": "50%_device_distributed_fall",
                     "filter": "simbench+centralized+device+distributed+50%+fall"},
                    {"name": "50%_comm_winter", "filter": "simbench+centralized+50%+comm+winter"},
                    {"name": "50%_mixed_winter", "filter": "simbench+centralized+mixed+50%+winter"},
                    {"name": "50%_device_winter", "filter": "simbench+centralized+device+50%+winter"},
                    {"name": "50%_comm_distributed_winter",
                     "filter": "simbench+centralized+50%+comm+distributed+winter"},
                    {"name": "50%_mixed_distributed_winter",
                     "filter": "simbench+centralized+mixed+distributed+50%+winter"},
                    {"name": "50%_device_distributed_winter",
                     "filter": "simbench+centralized+device+distributed+50%+winter"}
                ]
            }
        },
        "decentralized": {
            "cigre": {
                "failure_percentage": [
                    {"name": "0%", "filter": "cigre+decentralized+0%"},
                    {"name": "15%", "filter": "cigre+decentralized+15%"},
                    {"name": "30%", "filter": "cigre+decentralized+30%"},
                    {"name": "50%", "filter": "cigre+decentralized+50%"}
                ],
                "failure_type": [
                    {"name": "0%", "filter": "cigre+decentralized+0%"},
                    {"name": "comm", "filter": "cigre+decentralized+0%"},
                    {"name": "mixed", "filter": "cigre+decentralized+mixed"},
                    {"name": "device", "filter": "cigre+decentralized+device"}
                ],
                "failure_type_percentage_mixed": [
                    {"name": "0%", "filter": "cigre+decentralized+0%"},
                    {"name": "15%_comm", "filter": "cigre+decentralized+0%"},
                    {"name": "15%_mixed", "filter": "cigre+decentralized+mixed+15%"},
                    {"name": "15%_device", "filter": "cigre+decentralized+device+15%"},
                    {"name": "30%_comm", "filter": "cigre+decentralized+0%"},
                    {"name": "30%_mixed", "filter": "cigre+decentralized+mixed+30%"},
                    {"name": "30%_device", "filter": "cigre+decentralized+device+30%"},
                    {"name": "50%_comm", "filter": "cigre+decentralized+0%"},
                    {"name": "50%_device", "filter": "cigre+decentralized+device+50%"}
                ]
            },
            "simbench": {
                "failure_percentage": [
                    {"name": "0%", "filter": "simbench+decentralized+0%"},
                    {"name": "15%", "filter": "simbench+decentralized+15%"},
                    {"name": "30%", "filter": "simbench+decentralized+30%"},
                    {"name": "50%", "filter": "simbench+decentralized+50%"}
                ],
                "failure_type": [
                    {"name": "0%", "filter": "simbench+decentralized+0%"},
                    {"name": "comm", "filter": "simbench+decentralized+comm"},
                    {"name": "mixed", "filter": "simbench+decentralized+mixed"},
                    {"name": "device", "filter": "simbench+decentralized+device"},
                    {"name": "comm_distributed", "filter": "simbench+decentralized+0%"},
                    {"name": "mixed_distributed", "filter": "simbench+decentralized+mixed+distributed"},
                    {"name": "device_distributed", "filter": "simbench+decentralized+device+distributed"}
                ],
                "failure_type_percentage_mixed": [
                    {"name": "0%", "filter": "simbench+decentralized+0%"},
                    {"name": "15%_comm", "filter": "simbench+decentralized+0%"},
                    {"name": "15%_mixed", "filter": "simbench+decentralized+mixed+15%"},
                    {"name": "15%_device", "filter": "simbench+decentralized+device+15%"},
                    {"name": "15%_comm_distributed", "filter": "simbench+decentralized+0%"},
                    {"name": "15%_mixed_distributed", "filter": "simbench+decentralized+mixed+distributed+15%"},
                    {"name": "15%_device_distributed", "filter": "simbench+decentralized+device+distributed+15%"},
                    {"name": "30%_comm", "filter": "simbench+decentralized+0%"},
                    {"name": "30%_mixed", "filter": "simbench+decentralized+mixed+30%"},
                    {"name": "30%_device", "filter": "simbench+decentralized+device+30%"},
                    {"name": "30%_comm_distributed", "filter": "simbench+decentralized+0%"},
                    {"name": "30%_mixed_distributed", "filter": "simbench+decentralized+mixed+distributed+30%"},
                    {"name": "30%_device_distributed", "filter": "simbench+decentralized+device+distributed+30%"},
                    {"name": "50%_comm", "filter": "simbench+decentralized+0%"},
                    {"name": "50%_mixed", "filter": "simbench+decentralized+mixed+50%"},
                    {"name": "50%_device", "filter": "simbench+decentralized+device+50%"},
                    {"name": "50%_comm_distributed", "filter": "simbench+decentralized+0%"},
                    {"name": "50%_mixed_distributed", "filter": "simbench+decentralized+mixed+distributed+50%"},
                    {"name": "50%_device_distributed", "filter": "simbench+decentralized+device+distributed+50%"}
                ],
                "seasons": [
                    {"name": "spring", "filter": "simbench+decentralized+spring"},
                    {"name": "summer", "filter": "simbench+decentralized+summer"},
                    {"name": "fall", "filter": "simbench+decentralized+fall"},
                    {"name": "winter", "filter": "simbench+decentralized+winter"}
                ],

                "distributed": [
                    {"name": "distributed", "filter": "simbench+decentralized+distributed"},
                    {"name": "not_distributed", "filter": "simbench+decentralized+not_distributed"}
                ],

                "failure_percentage_distributed_mixed": [
                    {"name": "0%", "filter": "simbench+decentralized+0%"},
                    {"name": "15%_distributed", "filter": "simbench+decentralized+15%+distributed"},
                    {"name": "15%_not_distributed", "filter": "simbench+decentralized+not_distributed+15%"},
                    {"name": "30%_distributed", "filter": "simbench+decentralized+30%+distributed"},
                    {"name": "30%_not_distributed", "filter": "simbench+decentralized+not_distributed+30%"},
                    {"name": "50%_distributed", "filter": "simbench+decentralized+50%+distributed"},
                    {"name": "50%_not_distributed", "filter": "simbench+decentralized+not_distributed+50%"},
                ],

                "season_distributed_mixed": [
                    {"name": "spring_distributed", "filter": "simbench+decentralized+spring+distributed"},
                    {"name": "spring_not_distributed", "filter": "simbench+decentralized+spring+not_distributed"},
                    {"name": "summer_distributed", "filter": "simbench+decentralized+summer+distributed"},
                    {"name": "summer_not_distributed", "filter": "simbench+decentralized+summer+not_distributed"},
                    {"name": "fall_distributed", "filter": "simbench+decentralized+fall+distributed"},
                    {"name": "fall_not_distributed", "filter": "simbench+decentralized+fall+not_distributed"},
                    {"name": "winter_distributed", "filter": "simbench+decentralized+winter+distributed"},
                    {"name": "winter_not_distributed", "filter": "simbench+decentralized+winter+not_distributed"}],

                "seasons_failure_types": [
                    {"name": "spring_comm", "filter": "simbench+decentralized+spring+0%"},
                    {"name": "spring_mixed", "filter": "simbench+decentralized+spring+mixed"},
                    {"name": "spring_device", "filter": "simbench+decentralized+spring+device"},
                    {"name": "spring_comm_distributed", "filter": "simbench+decentralized+spring+0%"},
                    {"name": "spring_mixed_distributed", "filter": "simbench+decentralized+spring+mixed+distributed"},
                    {"name": "spring_device_distributed", "filter": "simbench+decentralized+spring+device+distributed"},
                    {"name": "summer_comm", "filter": "simbench+decentralized+summer+0%"},
                    {"name": "summer_mixed", "filter": "simbench+decentralized+summer+mixed"},
                    {"name": "summer_device", "filter": "simbench+decentralized+summer+device"},
                    {"name": "summer_comm_distributed", "filter": "simbench+decentralized+summer+0%"},
                    {"name": "summer_mixed_distributed", "filter": "simbench+decentralized+summer+mixed+distributed"},
                    {"name": "summer_device_distributed", "filter": "simbench+decentralized+summer+device+distributed"},
                    {"name": "fall_comm", "filter": "simbench+decentralized+fall+0%"},
                    {"name": "fall_mixed", "filter": "simbench+decentralized+fall+mixed"},
                    {"name": "fall_device", "filter": "simbench+decentralized+fall+device"},
                    {"name": "fall_comm_distributed", "filter": "simbench+decentralized+fall+0%"},
                    {"name": "fall_mixed_distributed", "filter": "simbench+decentralized+fall+mixed+distributed"},
                    {"name": "fall_device_distributed", "filter": "simbench+decentralized+fall+device+distributed"},
                    {"name": "winter_comm", "filter": "simbench+decentralized+winter+0%"},
                    {"name": "winter_mixed", "filter": "simbench+decentralized+winter+mixed"},
                    {"name": "winter_device", "filter": "simbench+decentralized+winter+device"},
                    {"name": "winter_comm_distributed", "filter": "simbench+decentralized+winter+0%"},
                    {"name": "winter_mixed_distributed", "filter": "simbench+decentralized+winter+mixed+distributed"},
                    {"name": "winter_device_distributed", "filter": "simbench+decentralized+winter+device+distributed"}
                ],
                "seasons_failure_percentage_mixed": [
                    {"name": "spring_0%", "filter": "simbench+decentralized+spring+0%"},
                    {"name": "spring_15%",
                     "filter": "simbench+decentralized+spring+15%"},
                    {"name": "spring_30%",
                     "filter": "simbench+decentralized+spring+30%"},
                    {"name": "spring_50%",
                     "filter": "simbench+decentralized+spring+50%"},
                    {"name": "summer_0%", "filter": "simbench+decentralized+summer+0%"},
                    {"name": "summer_15%",
                     "filter": "simbench+decentralized+summer+15%"},
                    {"name": "summer_30%",
                     "filter": "simbench+decentralized+summer+30%"},
                    {"name": "summer_50%",
                     "filter": "simbench+decentralized+summer+50%"},
                    {"name": "fall_0%", "filter": "simbench+decentralized+fall+0%"},
                    {"name": "fall_15%", "filter": "simbench+decentralized+fall+15%"},
                    {"name": "fall_30%", "filter": "simbench+decentralized+fall+30%"},
                    {"name": "fall_50%", "filter": "simbench+decentralized+fall+50%"},
                    {"name": "winter_0%", "filter": "simbench+decentralized+winter+0%"},
                    {"name": "winter_15%",
                     "filter": "simbench+decentralized+winter+15%"},
                    {"name": "winter_30%",
                     "filter": "simbench+decentralized+winter+30%"},
                    {"name": "winter_50%",
                     "filter": "simbench+decentralized+winter+50%"}],
                "failure_type_percentage_season_mixed": [
                    {"name": "0%_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "0%_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "0%_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "0%_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "15%_comm_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "15%_mixed_spring", "filter": "simbench+decentralized+mixed+15%+spring"},
                    {"name": "15%_device_spring", "filter": "simbench+decentralized+device+15%+spring"},
                    {"name": "15%_comm_distributed_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "15%_mixed_distributed_spring",
                     "filter": "simbench+decentralized+mixed+distributed+15%+spring"},
                    {"name": "15%_device_distributed_spring",
                     "filter": "simbench+decentralized+device+distributed+15%+spring"},
                    {"name": "15%_comm_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "15%_mixed_summer", "filter": "simbench+decentralized+mixed+15%+summer"},
                    {"name": "15%_device_summer", "filter": "simbench+decentralized+device+15%+summer"},
                    {"name": "15%_comm_distributed_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "15%_mixed_distributed_summer",
                     "filter": "simbench+decentralized+mixed+distributed+15%+summer"},
                    {"name": "15%_device_distributed_summer",
                     "filter": "simbench+decentralized+device+distributed+15%+summer"},
                    {"name": "15%_comm_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "15%_mixed_fall", "filter": "simbench+decentralized+mixed+15%+fall"},
                    {"name": "15%_device_fall", "filter": "simbench+decentralized+device+15%+fall"},
                    {"name": "15%_comm_distributed_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "15%_mixed_distributed_fall",
                     "filter": "simbench+decentralized+mixed+distributed+15%+fall"},
                    {"name": "15%_device_distributed_fall",
                     "filter": "simbench+decentralized+device+distributed+15%+fall"},
                    {"name": "15%_comm_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "15%_mixed_winter", "filter": "simbench+decentralized+mixed+15%+winter"},
                    {"name": "15%_device_winter", "filter": "simbench+decentralized+device+15%+winter"},
                    {"name": "15%_comm_distributed_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "15%_mixed_distributed_winter",
                     "filter": "simbench+decentralized+mixed+distributed+15%+winter"},
                    {"name": "15%_device_distributed_winter",
                     "filter": "simbench+decentralized+device+distributed+15%+winter"},
                    {"name": "30%_comm_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "30%_mixed_spring", "filter": "simbench+decentralized+mixed+30%+spring"},
                    {"name": "30%_device_spring", "filter": "simbench+decentralized+device+30%+spring"},
                    {"name": "30%_comm_distributed_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "30%_mixed_distributed_spring",
                     "filter": "simbench+decentralized+mixed+distributed+30%+spring"},
                    {"name": "30%_device_distributed_spring",
                     "filter": "simbench+decentralized+device+distributed+30%+spring"},
                    {"name": "30%_comm_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "30%_mixed_summer", "filter": "simbench+decentralized+mixed+30%+summer"},
                    {"name": "30%_device_summer", "filter": "simbench+decentralized+device+30%+summer"},
                    {"name": "30%_comm_distributed_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "30%_mixed_distributed_summer",
                     "filter": "simbench+decentralized+mixed+distributed+30%+summer"},
                    {"name": "30%_device_distributed_summer",
                     "filter": "simbench+decentralized+device+distributed+30%+summer"},
                    {"name": "30%_comm_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "30%_mixed_fall", "filter": "simbench+decentralized+mixed+30%+fall"},
                    {"name": "30%_device_fall", "filter": "simbench+decentralized+device+30%+fall"},
                    {"name": "30%_comm_distributed_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "30%_mixed_distributed_fall",
                     "filter": "simbench+decentralized+mixed+distributed+30%+fall"},
                    {"name": "30%_device_distributed_fall",
                     "filter": "simbench+decentralized+device+distributed+30%+fall"},
                    {"name": "30%_comm_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "30%_mixed_winter", "filter": "simbench+decentralized+mixed+30%+winter"},
                    {"name": "30%_device_winter", "filter": "simbench+decentralized+device+30%+winter"},
                    {"name": "30%_comm_distributed_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "30%_mixed_distributed_winter",
                     "filter": "simbench+decentralized+mixed+distributed+30%+winter"},
                    {"name": "30%_device_distributed_winter",
                     "filter": "simbench+decentralized+device+distributed+30%+winter"},
                    {"name": "50%_comm_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "50%_mixed_spring", "filter": "simbench+decentralized+mixed+50%+spring"},
                    {"name": "50%_device_spring", "filter": "simbench+decentralized+device+50%+spring"},
                    {"name": "50%_comm_distributed_spring", "filter": "simbench+decentralized+0%+spring"},
                    {"name": "50%_mixed_distributed_spring",
                     "filter": "simbench+decentralized+mixed+distributed+50%+spring"},
                    {"name": "50%_device_distributed_spring",
                     "filter": "simbench+decentralized+device+distributed+50%+spring"},
                    {"name": "50%_comm_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "50%_mixed_summer", "filter": "simbench+decentralized+mixed+50%+summer"},
                    {"name": "50%_device_summer", "filter": "simbench+decentralized+device+50%+summer"},
                    {"name": "50%_comm_distributed_summer", "filter": "simbench+decentralized+0%+summer"},
                    {"name": "50%_mixed_distributed_summer",
                     "filter": "simbench+decentralized+mixed+distributed+50%+summer"},
                    {"name": "50%_device_distributed_summer",
                     "filter": "simbench+decentralized+device+distributed+50%+summer"},
                    {"name": "50%_comm_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "50%_mixed_fall", "filter": "simbench+decentralized+mixed+50%+fall"},
                    {"name": "50%_device_fall", "filter": "simbench+decentralized+device+50%+fall"},
                    {"name": "50%_comm_distributed_fall", "filter": "simbench+decentralized+0%+fall"},
                    {"name": "50%_mixed_distributed_fall",
                     "filter": "simbench+decentralized+mixed+distributed+50%+fall"},
                    {"name": "50%_device_distributed_fall",
                     "filter": "simbench+decentralized+device+distributed+50%+fall"},
                    {"name": "50%_comm_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "50%_mixed_winter", "filter": "simbench+decentralized+mixed+50%+winter"},
                    {"name": "50%_device_winter", "filter": "simbench+decentralized+device+50%+winter"},
                    {"name": "50%_comm_distributed_winter", "filter": "simbench+decentralized+0%+winter"},
                    {"name": "50%_mixed_distributed_winter",
                     "filter": "simbench+decentralized+mixed+distributed+50%+winter"},
                    {"name": "50%_device_distributed_winter",
                     "filter": "simbench+decentralized+device+distributed+50%+winter"}
                ]
            }
        }
    }

    # ----------------------------------------------------------------------------
    # Per-Group Analysis: Process each scenario and generate DataFrames and plots.
    # ----------------------------------------------------------------------------
    analysis_results = {}
    for strategy, bench_dict in scenarios.items():
        analysis_results[strategy] = {}
        for benchmark, cat_dict in bench_dict.items():
            analysis_results[strategy][benchmark] = {}
            for category, scenario_list in cat_dict.items():
                group_output_dir = os.path.join(output_dir, strategy, benchmark)
                category_output_dir = os.path.join(group_output_dir, category)
                os.makedirs(group_output_dir, exist_ok=True)
                os.makedirs(category_output_dir, exist_ok=True)
                rows = []
                for sc in scenario_list:
                    print(f"Processing scenario: {strategy} / {benchmark} / {category} - {sc['name']}")
                    result = average_kpis(
                        root_directory,
                        filter_str=sc["filter"],
                        filename_option="not_normalized",  # or "normalized"
                        selected_kpis=None
                    )
                    row = {"scenario": sc["name"]}
                    row.update(result)
                    # For centralized data, if a confusion matrix is available,
                    # compute additional scenario-prediction performance KPIs.
                    if strategy == "centralized" and "confusion_matrix" in result:
                        pred_metrics = compute_classification_metrics(result["confusion_matrix"])
                        row.update(pred_metrics)
                    rows.append(row)
                df = pd.DataFrame(rows)
                df_csv_path = os.path.join(category_output_dir, f"{category}_results.csv")
                df.to_csv(df_csv_path, index=False)
                print(f"Saved DataFrame CSV to: {df_csv_path}")
                plots = {}
                # Generate plots for standard KPIs.
                for kpi in kpis:
                    if kpi in df.columns:
                        label = df["scenario"].unique()
                        n_labels = len(label)
                        width_per_label = 0.35
                        max_width = 18
                        width = max(min(n_labels * width_per_label, max_width), 8)
                        plt.figure(figsize=(width, 6))
                        plt.bar(df["scenario"], df[kpi])
                        plt.title(f"{strategy} / {benchmark} / {category} - {kpi}")
                        plt.xticks(rotation=90)
                        plt.ylabel(kpi)
                        plt.tight_layout()
                        bar_path = os.path.join(category_output_dir, f"{kpi}.png")
                        plt.savefig(bar_path)
                        plt.close()
                        plots[kpi] = bar_path

                # For centralized data, also generate plots for classification metrics.
                if strategy == "centralized":
                    classification_kpis = [
                        "precision_DF", "recall_DF", "F1_DF",
                        "precision_CF", "recall_CF", "F1_CF",
                        "ACC", "balanced_accuracy", "MCC"
                    ]
                    for metric in classification_kpis:
                        if metric in df.columns:
                            label = df["scenario"].unique()
                            n_labels = len(label)
                            width_per_label = 0.35
                            max_width = 18
                            width = max(min(n_labels * width_per_label, max_width), 8)
                            plt.figure(figsize=(width, 6))
                            plt.bar(df["scenario"], df[metric])
                            plt.title(f"{strategy} / {benchmark} / {category} - {metric}")
                            plt.xticks(rotation=90, fontsize=10)
                            plt.ylabel(metric)
                            plt.tight_layout()
                            metric_path = os.path.join(category_output_dir, f"classification_{metric}.png")
                            plt.savefig(metric_path)
                            plt.close()
                            plots[metric] = metric_path

                    plt.scatter(df["ACC"], df["D_95"], color="blue", marker="o")
                    plt.xlabel("Accuracy of state prediction")
                    plt.ylabel("D_95")
                    plt.title(f"{strategy} / {benchmark} / {category}")
                    plt.legend()
                    plt.tight_layout()
                    scatter_path = os.path.join(category_output_dir, "scatter_ACC_D_95.png")
                    plt.savefig(scatter_path)
                    plt.close()

                    plt.scatter(df["ACC"], df["E_loss"], color="blue", marker="o")
                    plt.xlabel("Accuracy of state prediction")
                    plt.ylabel("E_loss")
                    plt.title(f"{strategy} / {benchmark} / {category}")
                    plt.legend()
                    plt.tight_layout()
                    scatter_path = os.path.join(category_output_dir, "scatter_ACC_e_loss.png")
                    plt.savefig(scatter_path)
                    plt.close()

                analysis_results[strategy][benchmark][category] = {"df": df, "plots": plots}

    # ----------------------------------------------------------------------------
    # Combine per-strategy results across both benchmarks (cigre + simbench),
    # store them in subdirectories (one for each category),
    # and if strategy == "centralized", also sum confusion matrices & compute metrics.
    # ----------------------------------------------------------------------------

    for strategy in scenarios.keys():
        # Create a "combined" subdirectory for each strategy
        combined_dir = os.path.join(output_dir, strategy, "combined")
        os.makedirs(combined_dir, exist_ok=True)

        # We'll store combined results under analysis_results[strategy]["combined"]
        analysis_results[strategy]["combined"] = {}

        # Ensure both "cigre" and "simbench" exist
        if "cigre" not in analysis_results[strategy] or "simbench" not in analysis_results[strategy]:
            continue

        # Find categories that exist in both benchmarks for this strategy
        categories_cigre = set(analysis_results[strategy]["cigre"].keys())
        categories_simbench = set(analysis_results[strategy]["simbench"].keys())
        common_categories = categories_cigre & categories_simbench

        for category in common_categories:
            # Subfolder for each category
            category_dir = os.path.join(combined_dir, category)
            os.makedirs(category_dir, exist_ok=True)

            df_cigre = analysis_results[strategy]["cigre"][category]["df"]
            df_simbench = analysis_results[strategy]["simbench"][category]["df"]

            # Find scenarios that appear in both
            common_scenarios = set(df_cigre["scenario"]) & set(df_simbench["scenario"])
            if not common_scenarios:
                print(
                    f"[COMBINED] No common scenarios for {strategy}, category='{category}' across cigre+simbench. Skipping.")
                continue

            # Filter to just those scenarios
            df_cigre_common = df_cigre[df_cigre["scenario"].isin(common_scenarios)].copy()
            df_simbench_common = df_simbench[df_simbench["scenario"].isin(common_scenarios)].copy()

            # Merge them on 'scenario' so each row lines up
            merged = pd.merge(
                df_cigre_common,
                df_simbench_common,
                on="scenario",
                suffixes=("_cigre", "_simbench")
            )

            # Build a new list of combined rows
            new_rows = []
            for _, row in merged.iterrows():
                scenario = row["scenario"]
                combined_row = {"scenario": scenario}

                # 1) Average the numeric KPIs
                for kpi in kpis:
                    cigre_col = kpi + "_cigre"
                    simbench_col = kpi + "_simbench"
                    if cigre_col in row and simbench_col in row:
                        combined_row[kpi] = (row[cigre_col] + row[simbench_col]) / 2.0
                    elif cigre_col in row:
                        combined_row[kpi] = row[cigre_col]
                    elif simbench_col in row:
                        combined_row[kpi] = row[simbench_col]
                    # else: it’s missing in both → skip

                # 2) If strategy == "centralized", sum confusion matrices & compute classification metrics
                if strategy == "centralized":
                    cm_cigre = row.get("confusion_matrix_cigre")
                    cm_simbench = row.get("confusion_matrix_simbench")
                    if isinstance(cm_cigre, dict) and isinstance(cm_simbench, dict):
                        combined_cm = sum_confusion_matrices(cm_cigre, cm_simbench)
                        combined_row["confusion_matrix"] = combined_cm

                        # Re-use your existing function to compute classification metrics
                        combined_metrics = compute_classification_metrics(combined_cm)
                        combined_row.update(combined_metrics)

                new_rows.append(combined_row)

            # Turn into a DataFrame
            df_combined = pd.DataFrame(new_rows)

            # Save it in analysis_results
            analysis_results[strategy]["combined"][category] = {"df": df_combined}

            # Write combined CSV
            csv_path = os.path.join(category_dir, f"{category}_combined_results.csv")
            df_combined.to_csv(csv_path, index=False)
            print(f"[COMBINED] Saved combined results for {strategy}/{category} to: {csv_path}")

            # 3) Create bar plots for the numeric KPIs
            for kpi in kpis:
                if kpi in df_combined.columns:
                    labels = df_combined["scenario"].unique()
                    n_labels = len(labels)
                    width_per_label = 0.35
                    max_width = 18
                    width = max(min(n_labels * width_per_label, max_width), 8)

                    plt.figure(figsize=(width, 5))
                    plt.bar(df_combined["scenario"], df_combined[kpi])
                    plt.title(f"[Combined] {strategy} - {category} - {kpi} (cigre+simbench)")
                    plt.xticks(rotation=90)
                    plt.ylabel(kpi)
                    plt.tight_layout()
                    plot_filename = os.path.join(category_dir, f"{category}_combined_{kpi}.png")
                    plt.savefig(plot_filename)
                    plt.close()
                    print(f"[COMBINED] Saved combined KPI plot for {strategy}/{category}/{kpi} to: {plot_filename}")

            # 4) If centralized, also create bar plots for classification metrics
            if strategy == "centralized":
                classification_kpis = [
                    "precision_DF", "recall_DF", "F1_DF",
                    "precision_CF", "recall_CF", "F1_CF",
                    "ACC", "balanced_accuracy", "MCC"
                ]
                for metric in classification_kpis:
                    if metric in df_combined.columns:
                        labels = df_combined["scenario"].unique()
                        n_labels = len(labels)
                        width_per_label = 0.35
                        max_width = 18
                        width = max(min(n_labels * width_per_label, max_width), 8)

                        plt.figure(figsize=(width, 5))
                        plt.bar(df_combined["scenario"], df_combined[metric])
                        plt.title(f"[Combined] {strategy} - {category} - {metric} (cigre+simbench)")
                        plt.xticks(rotation=90)
                        if metric == "ACC":
                            ylabel = "Accuracy [%]"
                        else:
                            ylabel = metric
                        plt.ylabel(ylabel)
                        if category == "failure_types":
                            xlabel = "Failure Type"
                        else:
                            xlabel = "Scenario"
                        plt.xlabel(xlabel)
                        plt.tight_layout()
                        metric_plot_filename = os.path.join(category_dir, f"{category}_combined_{metric}.png")
                        plt.savefig(metric_plot_filename)
                        plt.close()
                        print(
                            f"[COMBINED] Saved combined classification metric plot for {strategy}/{category}/{metric} "
                            f"to: {metric_plot_filename}")

                plt.scatter(df_combined["ACC"], df_combined["E_dev_elia"], color="blue", marker="o")
                plt.xlabel("Accuracy of state prediction")
                plt.ylabel("E_dev_elia")
                plt.title(f"{strategy} / {category}")
                plt.legend()
                plt.tight_layout()
                scatter_path = os.path.join(category_dir, "scatter_ACC_E_dev_elia.png")
                plt.savefig(scatter_path)
                plt.close()

    # ----------------------------------------------------------------------------
    # Cross-Strategy Comparison for each Benchmark:
    # Compare centralized vs. decentralized for each benchmark.
    # ----------------------------------------------------------------------------
    comp_categories = ["failure_percentage", "failure_type", "failure_type_percentage_mixed", "seasons",
                       "failure_type_percentage_season_mixed", "distributed", "failure_percentage_distributed_mixed",
                       "season_distributed_mixed", "seasons_failure_types", "seasons_failure_percentage_mixed"]
    strategy_comparison = {}  # keys: benchmark -> category -> DataFrame
    for benchmark in ["cigre", "simbench"]:
        for category in comp_categories:
            if (category in analysis_results.get("centralized", {}).get(benchmark, {}) and
                    category in analysis_results.get("decentralized", {}).get(benchmark, {})):
                df_cent = analysis_results["centralized"][benchmark][category]["df"].copy()
                df_decent = analysis_results["decentralized"][benchmark][category]["df"].copy()
                # Retain only common scenarios between strategies for this benchmark.
                common = set(df_cent["scenario"]) & set(df_decent["scenario"])
                if not common:
                    print(f"No common scenarios for benchmark {benchmark} / {category}; skipping.")
                    continue
                df_cent_common = df_cent[df_cent["scenario"].isin(common)].copy()
                df_decent_common = df_decent[df_decent["scenario"].isin(common)].copy()
                df_cent_common["strategy"] = "centralized"
                df_decent_common["strategy"] = "decentralized"
                df_compare = pd.concat([df_cent_common, df_decent_common], ignore_index=True)
                strategy_comparison.setdefault(benchmark, {})[category] = df_compare

                comp_dir = os.path.join(output_dir, "comparison", category, benchmark)
                os.makedirs(comp_dir, exist_ok=True)
                for kpi in kpis:
                    if kpi in df_compare.columns:
                        try:
                            pivot_df = df_compare.pivot_table(index="scenario", columns="strategy", values=kpi,
                                                              aggfunc="first")
                            label = df_compare["scenario"].unique()
                            n_labels = len(label)
                            width_per_label = 0.35
                            max_width = 18
                            width = max(min(n_labels * width_per_label, max_width), 8)
                            ax = pivot_df.plot(kind="bar", figsize=(width, 6),
                                               title=f"{benchmark.capitalize()} - {category} - {kpi}")
                            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
                            plt.ylabel(kpi)
                            plt.xticks(rotation=90, fontsize=10)
                            plt.tight_layout()
                            comp_filename = os.path.join(comp_dir, f"comparison_{benchmark}_{category}_{kpi}.png")
                            plt.savefig(comp_filename)
                            plt.close()
                            print(
                                f"Saved strategy comparison plot for benchmark {benchmark} / {category} / {kpi} to: {comp_filename}")
                        except Exception as e:
                            print(
                                f"Could not create strategy comparison plot for {kpi} in {category} ({benchmark}): {e}")
                comp_csv_path = os.path.join(comp_dir, f"comparison_{benchmark}_{category}_results.csv")
                df_compare.to_csv(comp_csv_path, index=False)
                print(f"Saved strategy comparison CSV for benchmark {benchmark} / {category} to: {comp_csv_path}")

    # ----------------------------------------------------------------------------
    # Overall Strategy Comparison (Averaging over Benchmarks):
    # For each category, average the KPI values over benchmarks for each strategy,
    # but only use scenarios that exist in both benchmarks (cigre and simbench)
    # for each strategy. Then compare centralized vs. decentralized.
    # ----------------------------------------------------------------------------
    overall_comparison = {}
    for category in comp_categories:
        # First, get the set of scenarios that appear in both benchmarks for each strategy.
        if category in analysis_results["centralized"].get("cigre", {}) and category in analysis_results[
            "centralized"].get("simbench", {}):
            common_centralized = (set(analysis_results["centralized"]["cigre"][category]["df"]["scenario"]) &
                                  set(analysis_results["centralized"]["simbench"][category]["df"]["scenario"]))
        else:
            common_centralized = set()
        if category in analysis_results["decentralized"].get("cigre", {}) and category in analysis_results[
            "decentralized"].get("simbench", {}):
            common_decentralized = (set(analysis_results["decentralized"]["cigre"][category]["df"]["scenario"]) &
                                    set(analysis_results["decentralized"]["simbench"][category]["df"]["scenario"]))
        else:
            common_decentralized = set()
        # Then, only use scenarios that are common for both strategies.
        common_scenarios = common_centralized & common_decentralized

        if not common_scenarios:
            print(f"No common scenarios for overall comparison in category {category}; skipping.")
            continue

        dfs = []
        # For each strategy and benchmark, take only rows with these common scenarios.
        for strategy in ["centralized", "decentralized"]:
            for benchmark in ["cigre", "simbench"]:
                if category in analysis_results[strategy].get(benchmark, {}):
                    df_temp = analysis_results[strategy][benchmark][category]["df"].copy()
                    df_temp = df_temp[df_temp["scenario"].isin(common_scenarios)]
                    df_temp["strategy"] = strategy
                    df_temp["benchmark"] = benchmark
                    dfs.append(df_temp)
        if not dfs:
            print(f"No data available for overall comparison in category {category}; skipping.")
            continue

        df_all = pd.concat(dfs, ignore_index=True)
        # Group by scenario and strategy to average the KPI values over benchmarks.
        df_overall = df_all.groupby(["scenario", "strategy"], as_index=False)[kpis].mean()
        overall_comparison[category] = df_overall

        comp_dir = os.path.join(output_dir, "comparison", category, "overall")
        os.makedirs(comp_dir, exist_ok=True)
        for kpi in kpis:
            if kpi in df_overall.columns:
                try:
                    pivot_df = df_overall.pivot_table(index="scenario", columns="strategy", values=kpi, aggfunc="first")
                    label = df_compare["scenario"].unique()
                    n_labels = len(label)
                    width_per_label = 0.35
                    max_width = 18
                    width = max(min(n_labels * width_per_label, max_width), 8)
                    ax = pivot_df.plot(kind="bar", figsize=(width, 5),
                                       title=f"Overall Comparison - {category} - {kpi}")
                    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
                    plt.ylabel(kpi)
                    plt.xticks(rotation=90, fontsize=10)
                    plt.tight_layout()
                    comp_filename = os.path.join(comp_dir, f"overall_comparison_{category}_{kpi}.png")
                    plt.savefig(comp_filename)
                    plt.close()
                    print(f"Saved overall strategy comparison plot for {category} / {kpi} to: {comp_filename}")
                except Exception as e:
                    print(f"Could not create overall comparison plot for {kpi} in {category}: {e}")
        comp_csv_path = os.path.join(comp_dir, f"overall_comparison_{category}_results.csv")
        df_overall.to_csv(comp_csv_path, index=False)
        print(f"Saved overall strategy comparison CSV for {category} to: {comp_csv_path}")


    # Optionally, print summaries.
    for strategy, bench_dict in analysis_results.items():
        for benchmark, cat_dict in bench_dict.items():
            for category, results in cat_dict.items():
                print(f"\nGroup: {strategy} / {benchmark} / {category}")
                print("DataFrame:")
                print(results["df"])
                print("Saved files:")
                for plot_key, path in results["plots"].items():
                    print(f"  {plot_key}: {path}")

    if overall_comparison:
        for category, df_comp in overall_comparison.items():
            print(f"\nOverall Comparison Group: {category}")
            print("Comparison DataFrame:")
            print(df_comp)
            
    """
