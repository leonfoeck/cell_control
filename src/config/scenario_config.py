from pathlib import Path
from typing import Any, Optional
import yaml

from src.simulations.utils.der_state import DERState


class ScenarioConfig:
    """
    Handles configuration for various simulation scenarios.
    """

    def __init__(self,base_directory: str, benchmark: str, strategy: Optional[str] = None, failure_percent: Optional[int] = 0,
                 failure_type: Optional[str] = None,
                 season: Optional[str] = None,
                 scenario_choser: Optional[str] = None,
                 tuning: bool = False, scenario: Optional[int] = None, root_name: str = "ba_cellcontrol", seed: Optional[int] = None):
        """
        Initializes the scenario configuration.

        Args:
            config_file (str): Path to the configuration file.
            config_dict (dict): Dictionary to load configuration from. If provided, it overrides config_file.
            root_name (str): The name of the root directory for path resolution.
        """
        self._config = {}
        self.root_name = root_name

        yaml.SafeLoader.add_constructor('!DERState', self._derstate_constructor)
        yaml.SafeLoader.add_constructor('!tuple', self._tuple_constructor)

        base_config_file_path = Path(base_directory) / 'scenarios' / f'base_config_data_{strategy}_strategy.yaml'
        with base_config_file_path.open() as file:
            base_config = yaml.safe_load(file)
        base_benchmark_file_path = Path(base_directory) / 'scenarios' / benchmark / f'base_{benchmark}_data.yaml'
        with base_benchmark_file_path.open() as file:
            base_benchmark = yaml.safe_load(file)
        scenario_config = None
        if tuning:
            tuning_file_path = Path(base_directory) / 'scenarios' / benchmark / 'tuning_scenarios' / f'tuning_scenario_{scenario}.yaml'
            with tuning_file_path.open() as file:
                scenario_config = yaml.safe_load(file)
        else:
            if benchmark == 'cigre':
                if failure_percent != 0:
                    scenario_file_path = Path(
                        base_directory) / 'scenarios' / benchmark / 'failure_scenarios' / f'{failure_percent}%_{failure_type}' / f'{failure_percent}%_{failure_type}_{seed}.yaml'
                    with scenario_file_path.open() as file:
                        scenario_config = yaml.safe_load(file)
            else:
                scenario_file_path = Path(base_directory) / 'scenarios' / benchmark / 'day_scenarios' / f'{season}.yaml'
                with scenario_file_path.open() as file:
                    scenario_config = yaml.safe_load(file)
                if failure_percent != 0:
                    failure_file_path = Path(
                        base_directory) / 'scenarios' / benchmark / 'failure_scenarios' / f'{failure_percent}%_{failure_type}' / f'{failure_percent}%_{failure_type}_{seed}.yaml'
                    with failure_file_path.open() as file:
                        failure_config = yaml.safe_load(file)
                    deep_merge(scenario_config, failure_config)

        deep_merge(base_config, base_benchmark)
        if scenario_config is not None:
            deep_merge(base_config, scenario_config)

        self._config = base_config

        if 'net_file' in self._config:
            net_file_path = Path(self._config['net_file'])

            resolved_net_file = (Path(base_directory) / net_file_path).resolve()
            if not resolved_net_file.exists():
                raise FileNotFoundError(f"Net file not found: {resolved_net_file}")

            self._config['net_file'] = str(resolved_net_file)

    def _derstate_constructor(self, loader, node):
        """YAML constructor for DERState."""
        value = loader.construct_scalar(node)
        return DERState[value]

    def _tuple_constructor(self, loader, node):
        """YAML constructor for tuple."""
        value = loader.construct_sequence(node)
        return tuple(value)

    def get_dict(self) -> dict:
        """
        Returns the configuration as a dictionary.

        Returns:
            dict: The configuration dictionary.
        """
        return self._config

    def get(self, parameter_name: str, default: Any = None) -> Any:
        """
        Retrieves a parameter value from the configuration.

        Args:
            parameter_name (str): The name of the parameter.
            default (Any, optional): The default value to return if the parameter is not found. Defaults to None.

        Returns:
            Any: The value of the parameter, or the default if not found.
        """
        return self._config.get(parameter_name, default)

    def set(self, parameter_name: str, value: Any):
        """
        Sets a parameter value in the configuration.

        Args:
            parameter_name (str): The name of the parameter.
            value (Any): The value to set.
        """
        self._config[parameter_name] = value

    def get_required(self, parameter_name: str) -> Any:
        """
        Retrieve a required parameter from the configuration or raise an error if missing.

        Args:
            parameter_name (str): The name of the required parameter.

        Raises:
            KeyError: If the parameter is not found in the configuration.

        Returns:
            Any: The value of the required parameter.
        """
        if parameter_name not in self._config:
            raise KeyError(f"Required parameter '{parameter_name}' is missing from the configuration.")
        return self._config[parameter_name]


def deep_merge(dict1, dict2):
    for key, value in dict2.items():
        if isinstance(value, dict) and key in dict1 and isinstance(dict1[key], dict):
            deep_merge(dict1[key], value)
        else:
            dict1[key] = value
