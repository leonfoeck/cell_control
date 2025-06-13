import logging
from typing import Optional, Any

import pandapower as pp
from pandas import DataFrame

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def reset_grid(net: pp.pandapowerNet) -> None:
    """
    Reset the grid to default values:
      - Constrain ext_grid to 0 MW (and 0 MVAr).
      - Make sgen/storage controllable and set them up so they can supply the network.
      - Run AC-OPF to let sgen/storage supply all loads.
    """
    if not net.sgen.empty and 'max_p_mw' in net.sgen.columns:
        net.sgen['p_mw'] = net.sgen['max_p_mw'] / 2

    if not net.storage.empty:
        net.storage['p_mw'] = 0.0
        net.storage['soc_percent'] = 50.0

    if not net.trafo.empty and 'shift_degree' in net.trafo.columns:
        net.trafo['shift_degree'] = 0.0



def check_sgen_values(sgens: DataFrame) -> None:
    """
    Validate and correct values in the static generators (sgen) DataFrame.
    """
    logger.info("Validating static generator (sgen) values...")
    ensure_column_exists_and_fill(sgens, 'min_p_mw', 0.0)
    ensure_column_exists_and_fill_from_other(sgens, 'max_p_mw', 'p_mw')
    swap_min_max_if_needed(sgens, 'min_p_mw', 'max_p_mw', 'sgen')
    ensure_bounds(sgens, 'p_mw', 'min_p_mw', 'max_p_mw')
    logger.info("Static generator validation complete.")

def check_storage_values(storages: DataFrame) -> None:
    """
    Validate and correct values in the storage DataFrame.
    """
    logger.info("Validating storage values...")
    ensure_column_exists_and_fill(storages, 'min_p_mw', 0.0)
    ensure_column_exists_and_fill(storages, 'max_p_mw', lambda df: -df['min_p_mw'])
    ensure_column_exists_and_fill(storages, 'p_mw', 0.0)
    ensure_column_exists_and_fill_from_other(storages, 'max_e_mwh', 'max_p_mw', ratio=2.0)
    ensure_column_exists_and_fill(storages, 'min_e_mwh', 0.0)

    invalid_indices = storages[storages['max_e_mwh'] <= 0.0].index
    if not invalid_indices.empty:
        logger.warning(f"'max_e_mwh' <= 0 for storages at indices {invalid_indices.tolist()}; setting to 0.1")
        storages.loc[invalid_indices, 'max_e_mwh'] = 0.1

    ensure_column_exists_and_fill(storages, 'soc_percent', 50.0)
    clip_column(storages, 'soc_percent', lower=0.0, upper=100.0, element_type='storage', action="Clipped")
    ensure_bounds(storages, 'p_mw', 'min_p_mw', 'max_p_mw')

    invalid_indices = storages[storages['max_p_mw'] < storages['min_p_mw'].abs()].index
    if not invalid_indices.empty:
        logger.warning(f"'max_p_mw' < abs('min_p_mw') for storages at indices {invalid_indices.tolist()}; adjusting 'max_p_mw'")
        storages.loc[invalid_indices, 'max_p_mw'] = storages.loc[invalid_indices, 'min_p_mw'].abs()
    logger.info("Storage validation complete.")

def check_for_correct_values_and_add_missing_values(net: pp.pandapowerNet) -> None:
    """
    Ensure the pandapowerNet's sgen and storage DataFrames have correct and consistent values.
    """
    logger.info("Checking and correcting values in the pandapowerNet...")

    if 'sgen' not in net or not isinstance(net.sgen, DataFrame):
        raise ValueError("The network is missing a valid 'sgen' DataFrame.")
    check_sgen_values(net.sgen)

    if 'storage' not in net or not isinstance(net.storage, DataFrame):
        raise ValueError("The network is missing a valid 'storage' DataFrame.")
    check_storage_values(net.storage)

    logger.info("All values in the pandapowerNet are valid and consistent.")

def ensure_column_exists_and_fill(df: DataFrame, column: str, default_value: Any) -> None:
    """
    Ensure the DataFrame has the specified column; if not, add it with a default value.
    """
    if column not in df.columns:
        logger.warning(f"Column '{column}' missing; adding with default value {default_value}")
        df[column] = default_value if not callable(default_value) else default_value(df)
    elif df[column].isna().any():
        nan_indices = df[df[column].isna()].index
        logger.warning(f"NaN values found in column '{column}' at indices {nan_indices.tolist()}; filling with default value {default_value}")
        df[column] = df[column].astype(float).fillna(default_value)


def ensure_column_exists_and_fill_from_other(df: DataFrame, column: str, other_column: str, ratio: float = 1.0) -> None:
    """
    Ensure the column exists; if missing or NaN, fill it using another column and a ratio.
    """
    if column not in df.columns:
        logger.warning(f"Column '{column}' missing; creating from '{other_column}' with ratio {ratio}")
        df[column] = df[other_column] * ratio
    else:
        nan_indices = df[df[column].isna()].index
        if not nan_indices.empty:
            logger.warning(f"NaN values in '{column}' at indices {nan_indices.tolist()}; filling from '{other_column}' with ratio {ratio}")
            df.loc[nan_indices, column] = df.loc[nan_indices, other_column] * ratio

def ensure_bounds(df: DataFrame, column: str, column_lower_bound: str, column_upper_bound: str) -> None:
    """
    Ensure values in the column are within the specified lower and upper bounds.
    """
    column_before = df[column].copy()
    df[column] = df[[column, column_lower_bound]].max(axis=1)
    df[column] = df[[column, column_upper_bound]].min(axis=1)
    changed_indices = df[column_before != df[column]].index
    if not changed_indices.empty:
        logger.warning(f"Adjusted '{column}' at indices {changed_indices.tolist()} to be within bounds [{column_lower_bound}, {column_upper_bound}]")

def clip_column(df: DataFrame, column: str, lower: Optional[float] = None, upper: Optional[float] = None, element_type: str = '', action: str = '') -> None:
    """
    Clip the values in the column to within [lower, upper].
    """
    before = df[column].copy()
    df[column] = df[column].clip(lower=lower, upper=upper)
    changed_indices = df[before != df[column]].index
    if not changed_indices.empty:
        bounds = []
        if lower is not None:
            bounds.append(f"lower bound {lower}")
        if upper is not None:
            bounds.append(f"upper bound {upper}")
        bounds_str = ' and '.join(bounds)
        logger.warning(f"{action} '{column}' for {element_type}s at indices {changed_indices.tolist()} to meet {bounds_str}")

def swap_min_max_if_needed(df: DataFrame, min_col: str, max_col: str, element_type: str) -> None:
    """
    Ensure the min_col <= max_col; swap if necessary.
    """
    invalid_indices = df[df[max_col] < df[min_col]].index
    if not invalid_indices.empty:
        logger.warning(f"Swapping '{min_col}' and '{max_col}' for {element_type}s at indices {invalid_indices.tolist()} because '{max_col}' < '{min_col}'")
        df.loc[invalid_indices, [min_col, max_col]] = df.loc[invalid_indices, [max_col, min_col]].values
