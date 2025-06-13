"""
This module provides a PIDController class implementing a classical PID control algorithm.
"""

from typing import Optional, Tuple
import numpy as np
from deepdiff.helper import times


class PIDController:
    """A Proportional-Integral-Derivative (PID) controller that calculates a control
    output based on an error signal and updates its internal integral term, with
    clamping to prevent integral windup.

    Attributes:
        kp (float): Proportional gain.
        ki (float): Integral gain.
        kd (float): Derivative gain.
        dt (float): Time step in seconds.
        _output_limits (Tuple[Optional[float], Optional[float]]):
            Minimum and maximum output limits for clamping.
        _error (float): Current error input to the PID controller.
        _control_output (float): The computed control output.
        _integral (float): Accumulated integral term.
        _previous_error (float): Error from the previous update step.
    """

    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.5,
        kd: float = 0.1,
        dt: float = 1.0,
    ) -> None:
        """Initialize a PIDController instance with the specified gains and time step.

        Args:
            kp (float, optional): Proportional gain. Defaults to 1.0.
            ki (float, optional): Integral gain. Defaults to 0.5.
            kd (float, optional): Derivative gain. Defaults to 0.1.
            dt (float, optional): Time step in seconds. Defaults to 1.0.

        Raises:
            ValueError: If dt is non-positive.
        """
        if dt <= 0:
            raise ValueError("The time step 'dt' must be a positive number.")

        self.kp: float = kp
        self.ki: float = ki
        self.kd: float = kd
        self.dt: float = dt

        self._output_limits: Tuple[float, float] = (0.0, 0.0)
        self._error: float = 0.0
        self._control_output: float = 0.0
        self._integral: float = 0.0
        self._previous_error: float = 0.0
        self._filtered_derivative: float = 0.0
        self._last_clamped:bool = False

    def update(self, elapsed_time: float) -> None:
        """Update the PID controller output based on the current error input.

        This method also applies anti-windup clamping. If `elapsed_time` is close
        to zero, the previous error is reset to the current error to avoid large
        derivative spikes at the start.

        Args:
            elapsed_time (float): The current simulation or process time.
        """

        elapsed_time = round(elapsed_time, 1)
        if False and np.isclose(elapsed_time, 0.0, rtol=1e-9, atol=1e-9):
            self._previous_error = self._error

        p_term: float = self.kp * self._error
        i_term: float = self._integral + (self.ki * self._error * self.dt)
        # Filtered derivative term

        d_term: float = self.kd * (self._error - self._previous_error) / self.dt

        raw_output: float = p_term + i_term + d_term

        min_output, max_output = self._output_limits
        clamped_output: float = raw_output

        if min_output is not None:
            clamped_output = max(clamped_output, min_output)
        if max_output is not None:
            clamped_output = min(clamped_output, max_output)



        if self._control_output > clamped_output and self._error > 0 and self._last_clamped:
            pass
        elif self._control_output < clamped_output and self._error < 0 and self._last_clamped:
            pass
        else:
            self._control_output = clamped_output

        self._previous_error = self._error

        # Anti-windup: update integral only if we did not clamp.
        if (i_term >= max_output and self._error > 0) or (i_term <= min_output and self._error < 0):
            self._last_clamped = True
        else:
            self._integral = i_term


    def reset(self) -> None:
        """Reset the PID controller's internal state."""
        self._error = 0.0
        self._control_output = 0.0
        self._integral = 0.0
        self._previous_error = 0.0



    def set_actuator_limits(
        self,
        min_output: Optional[float],
        max_output: Optional[float]
    ) -> None:
        """Set the clamping limits for the control output.

        Args:
            min_output (Optional[float]): The minimum output limit.
            max_output (Optional[float]): The maximum output limit.
        """
        self._output_limits = (min_output, max_output)

    def get_actuator_limits(self) -> Tuple[Optional[float], Optional[float]]:
        """Retrieve the current clamping limits.

        Returns:
            Tuple[Optional[float], Optional[float]]:
                The (min_output, max_output) tuple of clamping limits.
        """
        return self._output_limits

    def set_error(self, error: float) -> None:
        """Set the current error input for the PID controller.

        Args:
            error (float): The error signal (e.g., setpoint - measured_value).
        """
        self._error = error

    def get_error(self) -> float:
        """Retrieve the current error input.

        Returns:
            float: The current error value.
        """
        return self._error

    def get_control_output(self) -> float:
        """Retrieve the most recent control output computed by this controller.

        Returns:
            float: The current control output.
        """
        return self._control_output

    def __repr__(self) -> str:
        """Return a string representation of the PIDController instance.

        Returns:
            str: String containing gains, time step, and current output limits.
        """
        return (
            f"{self.__class__.__name__}(kp={self.kp}, ki={self.ki}, kd={self.kd}, "
            f"dt={self.dt}, output_limits={self._output_limits}, control_output={self._control_output}), integral={self._integral}, previous_error={self._previous_error}"
        )
