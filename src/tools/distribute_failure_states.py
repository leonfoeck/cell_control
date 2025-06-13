import os
import random
import re
import yaml
from pathlib import Path
from enum import Enum

from src.simulations.utils.der_state import DERState

# --- Custom Dumper to Disable Aliases and Force Flow Style for Tuples ---

class NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True

# --- YAML Constructors ---

def derstate_constructor(loader, node):
    """
    YAML constructor for !DERState.
    Converts the scalar value into a DERState enum member.
    """
    value = loader.construct_scalar(node)
    try:
        return DERState[value]
    except KeyError:
        raise ValueError(f"Invalid DERState value: {value}")

def tuple_constructor(loader, node):
    """
    YAML constructor for !tuple.
    Converts the YAML sequence into a Python tuple.
    """
    value = loader.construct_sequence(node)
    return tuple(value)

# Register the constructors with PyYAML's SafeLoader.
yaml.SafeLoader.add_constructor('!DERState', derstate_constructor)
yaml.SafeLoader.add_constructor('!tuple', tuple_constructor)

# --- YAML Representers ---

def derstate_representer(dumper, data):
    """
    Represent a DERState enum as a scalar with the tag !DERState.
    We set style='' in an attempt to force plain style.
    """
    return dumper.represent_scalar('!DERState', data.name, style='')

def tuple_representer(dumper, data):
    """
    Represent a tuple as a YAML sequence with the tag !tuple.
    Force inline (flow) style for the tuple.
    """
    return dumper.represent_sequence('!tuple', list(data), flow_style=True)

# Register the representers with our custom NoAliasDumper.
NoAliasDumper.add_representer(DERState, derstate_representer)
NoAliasDumper.add_representer(tuple, tuple_representer)

# --- Helper Function to Update Failure Times ---

def update_failure_events(failures):
    """
    For each failure entry in the failures dictionary, update the timing values:
      - The failure event time (first tuple element) is replaced with a random integer
        between 6 and 50 (converted to float, e.g., 48.0).
      - The recovery event time (second tuple element) is replaced with a random integer
        between 150 and 200 (converted to float, e.g., 172.0).

    Args:
        failures (dict): A dictionary where each key maps to a list of two tuples.

    Returns:
        dict: The updated failures dictionary.
    """
    for key, events in failures.items():
        if isinstance(events, list) and len(events) >= 2:
            # Update the failure event time.
            # Each event is a tuple like (time, DERState)
            _, failure_state = events[0]
            new_failure_time = float(random.randint(6, 50))  # integer then cast to float (e.g., 48.0)
            events[0] = (new_failure_time, failure_state)

            # Update the recovery event time.
            _, recovery_state = events[1]
            new_recovery_time = float(random.randint(150, 200))  # integer then cast to float (e.g., 172.0)
            events[1] = (new_recovery_time, recovery_state)
        else:
            print(f"Warning: The entry for '{key}' does not have at least two events.")
    return failures

# --- Function to Remove Quotes from DERState Values ---

def remove_quotes_from_derstate(yaml_str):
    """
    Remove single quotes around DERState values in the dumped YAML.
    This searches for patterns like: !DERState 'VALUE'
    and replaces them with: !DERState VALUE
    """
    pattern = r"(!DERState )'([^']+)'"
    return re.sub(pattern, r"\1\2", yaml_str)

# --- Main Script ---

def main(directory, filename):
    """
    Loads a YAML file, updates its failure event times with random integer values
    (formatted as floats), dumps it, post-processes the output to remove quotes around
    DERState values, and writes the updated YAML to a new file.

    Args:
        directory (str): The directory where the YAML file is located.
        filename (str): The name of the YAML file.
    """
    # Construct the full path to the YAML file.
    yaml_file_path = Path(os.path.join(directory, filename))
    if not yaml_file_path.exists():
        raise FileNotFoundError(f"YAML file not found: {yaml_file_path.resolve()}")

    # Load the YAML file.
    with yaml_file_path.open("r") as stream:
        data = yaml.safe_load(stream)

    # Ensure the YAML contains a top-level "failures" key.
    if "failures" not in data:
        raise KeyError("The YAML file does not contain a top-level 'failures' key.")

    # Update the failure and recovery times.
    data["failures"] = update_failure_events(data["failures"])

    # Dump the data using our custom dumper.
    yaml_string = yaml.dump(data, Dumper=NoAliasDumper, default_flow_style=False)
    # Post-process the string to remove single quotes around DERState values.
    yaml_string = remove_quotes_from_derstate(yaml_string)

    # Create the new filename.
    base, ext = os.path.splitext(filename)
    new_filename = f"{base}_distributed{ext}"
    new_file_path = os.path.join(directory, new_filename)

    # Write the final YAML string to the new file.
    with open(new_file_path, "w") as out_stream:
        out_stream.write(yaml_string)

if __name__ == "__main__":
    # For reproducible results during testing you can uncomment the next line.
    # random.seed(42)
    percent = ['15', '30', '50']
    failure_type = ['comm', 'device', 'mixed']
    for p in percent:
        for t in failure_type:
            main('../../scenarios/simbench/failure_scenarios', f'{p}%_{t}.yaml')
