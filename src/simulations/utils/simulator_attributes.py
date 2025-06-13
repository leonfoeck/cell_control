# src/simulations/utils/simulator_attributes.py

class SimulatorAttributes:
    # Simulator IDs
    LIMIT_SIGN_SWITCHER_ID = "LimitSignSwitcher"
    POWER_CHANGE_SIGN_SWITCHER_ID = "PowerChangeSignSwitcher"
    FAILURE_SIM_ID = "FailureSimulator"
    PID_SIM_ID = "PIDSim"
    OUTPUT_SIM_ID = "OutputSim"
    AFRR_TARGET_SIM_ID = "AFRRTargetSimulator"
    GRID_SIM_ID = "Pandapower"
    STATIC_GEN_ID = "StaticGen"
    STORAGE_ID = "Storage"
    EXTERNAL_GRID_ID = "ExternalGrid"
    CENTRAL_CONTROLLER_EID = "CentralController"

    # Attribute names
    EXT_GRID_VALUE = "ExtGrid_P"
    POWER_CHANGE = "P[MW]"
    POWER_REDUCTION_LIMIT = "reduction_limit_P[MW]"
    POWER_INCREASE_LIMIT = "increase_limit_P[MW]"
    CONTROL_OUTPUT = "control_output"
    ERROR = "error"
    FREQUENCY_DEVIATION_NO_FB = "frequency_deviation_no_fb"
    FREQUENCY_DEVIATION = "frequency_deviation"
    AFRR_TARGET_STR = "aFRR_target"

    # Model names
    AFRR_TARGET_SIM_MODEL = "aFRRTargetSimulator"
    FAILURE_SIM_MODEL = "FailureSimulator"
    BUS_MODEL_STR = "Bus"
    GRID_MODEL_STR = "Grid"
    STORAGE_MODEL_STR = "Storage"
    STATIC_GEN_MODEL_STR = "StaticGen"
    LOAD_MODEL_STR = "Load"
    TRAFO_MODEL_STR = "Trafo"
    LINE_MODEL_STR = "Line"
    EXTERNAL_GRID_MODEL_STR = "ExternalGrid"
    PID_SIM_MODEL = "PIDController"
    LIMIT_SIGN_SWITCHER_MODEL = "LimitSignSwitcher"
    POWER_CHANGE_SIGN_SWITCHER_MODEL = "PowerChangeSignSwitcher"
    CENTRAL_CONTROLLER_SIM_MODEL = "CentralControllerSimulator"

    # Column names
    TIME_COLUMN = "Time"
    POI_TARGET_COLUMN = f'{AFRR_TARGET_SIM_MODEL}_0: {AFRR_TARGET_STR}'
    ERROR_COLUMN = f'{GRID_MODEL_STR}: {ERROR}'

    P_EXT_GRID_COLUMN = f'{EXTERNAL_GRID_MODEL_STR}-0: P[MW]'
    PID_POWER_COLUMN = 'PIDController_{}: P[MW]'

    STORAGE_POWER_COLUMN = 'Storage-{}: P[MW]'
    SGEN_POWER_COLUMN = 'StaticGen-{}: P[MW]'
    SGEN_REDUCTION_LIMIT_COLUMN = 'StaticGen-{}: reduction_limit_P[MW]'
    SGEN_INCREASE_LIMIT_COLUMN = 'StaticGen-{}: increase_limit_P[MW]'
    STORAGE_REDUCTION_LIMIT_COLUMN = 'Storage-{}: reduction_limit_P[MW]'
    STORAGE_INCREASE_LIMIT_COLUMN = 'Storage-{}: increase_limit_P[MW]'
    ERROR_COLUMN = f'{GRID_MODEL_STR}: {ERROR}'
    CURRENT_AFRR_DELIVERED = 'Current_aFRR_delivered'
    CURRENT_AFRR_DELIVERED_COLUMN = f'{GRID_MODEL_STR}: {CURRENT_AFRR_DELIVERED}'
    FREQUENCY_DEVIATION_COLUMN = f'{GRID_MODEL_STR}: {FREQUENCY_DEVIATION}'
    FREQUENCY_DEVIATION_NO_FB_COLUMN = f'{GRID_MODEL_STR}: {FREQUENCY_DEVIATION_NO_FB}'
    PREDICTED_FAILURE_STATES = 'Predicted_failure_states'
    REAL_FAILURE_STATES = 'Real_failure_states'



