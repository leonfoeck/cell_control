import numpy as np
import math

def simulate_vsg_step_response(
    S_nom=50.0,
    H=5.0,
    D_p=6.0,
    power_step=1.0,         # [MW] magnitude of the step (positive = load increase)
    t_step=0.0,             # [s] time at which the step is applied
    total_time=30.0,        # [s] total simulation time
    dt=0.1,                 # [s] integration time step
    f_nom=50.0,             # nominal frequency [Hz]
    w_nom=2.0*math.pi*50.0, # nominal angular speed [rad/s] -> 314
):
    """
    Simulate a simple "lumped" VSG frequency response to a step in power.

    Equation of motion (simplified):
      J * d(omega)/dt = (power_error + D_p*(f_nom - f)) / (2 * pi)
                            * 1 / w_nom

      but we do it in the form:
        freq_deriv = (power_error + D_p*(f_nom - f)) / [ J * w_nom * (2*pi) ]

    where J = 2 * S_nom * H / w_nom^2

    Args:
      S_nom:   "Virtual" rated power [MVA]
      H:       Inertia constant [s]
      D_p:     Damping coefficient [dimensionless or PU-ish]
      power_step:  Size of the active-power step in MW
      t_step:      When the step is applied
      total_time:  Total sim duration in seconds
      dt:          Integration step
      f_nom:       Nominal frequency in Hz
      w_nom:       Nominal angular speed in rad/s (2*pi*f_nom)

    Returns:
      time:  array of time points [s]
      freq:  array of frequency [Hz] at each time
      rocof: array of df/dt [Hz/s] at each time
    """

    # Calculate moment of inertia J from S_nom, H, w_nom
    #    J in [kg*m^2], but we keep it abstract (units must be consistent)
    J = (2.0 * S_nom * H) / (w_nom**2)

    n_steps = int(total_time / dt) + 1
    time = np.linspace(0, total_time, n_steps)

    freq = np.zeros(n_steps)
    freq[0] = f_nom  # start at nominal
    rocof = np.zeros(n_steps)

    for i in range(n_steps - 1):
        t = time[i]
        # power_error(t): 0 before t_step, then power_step (MW) after
        if t < t_step:
            p_err = 0.0
        else:
            p_err = power_step

        # Damping part: D_p*(f_nom - freq[i])
        damping_term = D_p * (f_nom - freq[i])
        # Summation
        sum_term = p_err + damping_term
        # freq derivative [Hz/s] (approx) => using a "swing eq." approach
        freq_deriv = sum_term / (J * w_nom * (2.0 * math.pi))

        rocof[i] = freq_deriv
        # Euler integration:
        freq[i + 1] = freq[i] + freq_deriv * dt

    rocof[-1] = rocof[-2]  # for convenience
    return time, freq, rocof


def compute_vsg_kpis(
    time: np.ndarray,
    freq: np.ndarray,
    rocof: np.ndarray,
    f_nom: float = 50.0,
    settle_epsilon: float = 0.0001,
    settle_time_window: float = 1.0
):
    """
    Compute some key performance indicators for the frequency response:
      1) Max absolute RoCoF [Hz/s]
      2) Frequency nadir (min frequency) or peak (max freq) - depending on sign of step
      3) Settling time - time by which freq stays within +/- settle_epsilon Hz of nominal
      4) Peak deviation from nominal [Hz]

    Args:
      time: time array [s]
      freq: frequency array [Hz]
      rocof: derivative of freq array [Hz/s]
      f_nom: nominal frequency
      settle_epsilon: margin [Hz] for "within nominal"
      settle_time_window: time window [s] we check if freq remains within band

    Returns:
      A dict with KPI values
    """
    # 1) max RoCoF
    max_rocof = np.max(np.abs(rocof))

    # 2) frequency nadir (if the step is load increase, freq will dip)
    f_min = np.min(freq)
    f_max = np.max(freq)
    # We can store both
    freq_nadir = f_min
    freq_peak = f_max

    # 3) Settling time
    # We define it as: the earliest time t_s such that after t_s,
    # the freq is within [f_nom +/- settle_epsilon] for >= settle_time_window seconds
    t_settle = None
    f_end = freq[-1]
    for i in range(len(time)):
        if (freq[i] >= f_end - settle_epsilon) and (freq[i] <= f_end + settle_epsilon):
            # check if freq remains in band for next settle_time_window
            t_test = time[i]
            # find index up to which time is < t_test + settle_time_window
            future_mask = time >= t_test
            # or find the time[i + k] that is t_test + settle_time_window
            end_time = t_test + settle_time_window

            # check if all freq within that future window is in the band
            # we only do the check if the window is within time range
            if end_time <= time[-1]:
                within_band = True
                for j in range(i, len(time)):
                    if time[j] <= end_time:
                        if not (f_end - settle_epsilon <= freq[j] <= f_end + settle_epsilon):
                            within_band = False
                            break
                    else:
                        # beyond the end_time
                        break
                if within_band:
                    t_settle = t_test
                    break

    # 4) peak deviation from nominal
    peak_deviation = np.max(np.abs(freq - f_nom))

    return {
        "max_rocof": max_rocof,
        "freq_nadir": freq_nadir,
        "freq_peak": freq_peak,
        "settling_time": t_settle if t_settle is not None else np.nan,
        "peak_deviation": peak_deviation,
    }


def main():
    # Example usage: test multiple sets of (S_nom, H, D_p)
    scenarios = [
        {"S_nom": 50, "H": 5, "D_p": 5, "power_step": +1.0},   # typical
        {"S_nom": 2.6, "H": 3, "D_p": 10, "power_step": +1.0}, # small S_nom
        {"S_nom": 2.6, "H": 60, "D_p": 6, "power_step": +1.0},# artificially big H
        {"S_nom": 100, "H": 3, "D_p": 10, "power_step": +1.0},# bigger S_nom
        {"S_nom": 100, "H": 5, "D_p": 6, "power_step": +1.0}
    ]

    for params in scenarios:
        time, freq, rocof = simulate_vsg_step_response(
            S_nom=params["S_nom"],
            H=params["H"],
            D_p=params["D_p"],
            power_step=params["power_step"],
            total_time=30.0,
            dt=0.1,
        )
        kpis = compute_vsg_kpis(time, freq, rocof, f_nom=50.0)
        print(f"Scenario: {params}")
        for k, v in kpis.items():
            print(f"  {k}: {v:.10f}")
        print()

        # Optional: Plot if desired
        import matplotlib.pyplot as plt
        plt.figure()
        plt.title(f"S_nom={params['S_nom']}, H={params['H']}, D_p={params['D_p']}")
        plt.plot(time, freq, label='freq [Hz]')
        plt.xlabel('Time [s]')
        plt.ylabel('Frequency [Hz]')
        plt.grid(True)
        plt.legend()
        plt.show()


if __name__ == "__main__":
    main()
