# File: src/simulations/utils/der_state.py

from enum import Enum, auto


class DERState(Enum):
    """
    Enumeration of possible states for Distributed Energy Resources (DERs).

    Attributes:
        FULLY_FUNCTIONAL (DERState): The DER is operating normally without any issues.
        REQUEST_FAILURE (DERState): The request to the DER has failed.
        RESPONSE_FAILURE (DERState): The response from the DER has failed.
        DEVICE_FAILURE (DERState): The DER has a hardware or software failure.
        COMMUNICATION_FAILURE (DERState): The DER upper class for request and response failures.
    """
    FULLY_FUNCTIONAL = auto()
    REQUEST_FAILURE = auto()
    RESPONSE_FAILURE = auto()
    DEVICE_FAILURE = auto()
    COMMUNICATION_FAILURE = auto()
    UNRESPONSIVE = auto()
