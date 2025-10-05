import numpy as np

## all these functions take in the simulation dictionary and use it to compute the relevant metrics
# NOTE: distinguish between metrics (instantaneuos raw values) and KPIs, which collects raw metric values over whole mission
# i.e. cross track error as a given time is a metric, but the absolute sum of cross track error over the whole mission is a KPI
"""
Split into 3 categories of metrics:
1. Setpoing regulation metrics used on individual subcontrollers
2. Tracking metrics used on individual subcontrollers
3. Metrics used to analyse the full controller (sailing or DP) for a mission (max turn or docking)
1 and 2 can be considered controller metrics, while 3 can be considered mission metrics
"""
class ControllerMetrics:

    def __init__(self):
        pass
    
    # Setpoint regulation metrics
    def rise_time(self, t_list, state_list, state_ref, start_percentage=0.1, end_percentage=0.9):
        """
        Calculate the rise time of the system — the time taken for the system output to rise 
        from start_percentage to end_percentage of the reference value.

        Parameters:
            t_list (list or np.array): Time values
            state_list (list or np.array): Measured state values (e.g. velocity or heading)
            state_ref (float): Final reference value the system is trying to reach
            start_percentage (float): Lower threshold (default 10%)
            end_percentage (float): Upper threshold (default 90%)

        Returns:
            float: Rise time in seconds (end_time - start_time), or None if not computable
        """

        start_val = state_ref * start_percentage
        end_val = state_ref * end_percentage

        start_time = None
        end_time = None

        for t, x in zip(t_list, state_list):
            if start_time is None and x >= start_val:
                start_time = t
            if start_time is not None and x >= end_val:
                end_time = t
                break  # Stop once we've hit the end threshold

        if start_time is not None and end_time is not None:
            return end_time - start_time
        else:
            return None  # Rise time not computable
        
    def settling_time(self, t_list, state_list, state_ref, tolerance_percentage=0.02):
        """
        Calculate the settling time of the system — the time after which the system output
        remains within a specified percentage band around the reference value.

        Parameters:
            t_list (list or np.array): Time values
            state_list (list or np.array): Measured state values (e.g., velocity or heading)
            state_ref (float): Final reference value the system is trying to reach
            tolerance_percentage (float): Acceptable error band as a fraction (e.g., 0.02 for ±2%)

        Returns:
            float: Settling time in seconds (from t=0 to first time output stays within band), or None
        """

        lower_bound = state_ref * (1 - tolerance_percentage)
        upper_bound = state_ref * (1 + tolerance_percentage)

        settled_index = None
        for i in range(len(state_list)):
            if all(lower_bound <= x <= upper_bound for x in state_list[i:]):
                settled_index = i
                break

        if settled_index is not None:
            return t_list[settled_index] - t_list[0]
        else:
            return None  # System never settles
        
    def overshoot(self, state_list, state_ref):
        """
        Calculate the percentage overshoot of the system — the amount by which the system output
        exceeds the reference value, expressed as a percentage of the reference.

        Parameters:
            state_list (list or np.array): Measured state values (e.g., velocity or heading)
            state_ref (float): Final reference value the system is trying to reach

        Returns:
            float: Percentage overshoot , or 0.0 if no overshoot occurs
        """

        max_val = np.max(state_list)
        overshoot_value = max_val - state_ref

        if overshoot_value <= 0:
            return 0.0  # No overshoot
        else:
            return (overshoot_value / abs(state_ref))
        
    def steady_state_error(self, state_list, state_ref, window_size=10):
        """
        Calculate the steady-state error of the system — the difference between the final
        system output and the reference value, averaged over the last few samples.

        Parameters:
            state_list (list or np.array): Measured state values (e.g., velocity or heading)
            state_ref (float): Final reference value
            window_size (int): Number of samples to average at the end (default = 10)

        Returns:
            float: Steady-state error (signed)
        """

        if len(state_list) < window_size:
            avg_final_output = np.mean(state_list)
        else:
            avg_final_output = np.mean(state_list[-window_size:])

        return avg_final_output - state_ref

    # tracking metrics (dynamic setpoint regulation)
    def root_mean_squared_error(self, state_list, state_ref_list):
        """
        Calculate the root mean squared error (RMSE) between the system output and the reference values.

        Parameters:
            state_list (list or np.array): Measured state values (e.g., velocity or heading)
            state_ref_list (list or np.array): Reference values

        Returns:
            float: RMSE value
        """

        return np.sqrt(np.mean((state_list - state_ref_list) ** 2))

    def maximum_error(self, state_list, state_ref_list):
        """
        Calculate the maximum absolute error between the system output and the reference values.

        Parameters:
            state_list (list or np.array): Measured state values (e.g., velocity or heading)
            state_ref_list (list or np.array): Reference values

        Returns:
            float: Maximum error value
        """

        return np.max(np.abs(state_list - state_ref_list))
    
    def phase_lag(self, t_list, state_list, ref_list):
        """
        Estimate phase lag (in degrees) between reference and system output.
        Works for periodic signals (e.g., sine wave).
        
        Parameters:
            t_list (array-like): Time values
            ref_list (array-like): Reference signal values (must be periodic)
            state_list (array-like): System response signal values

        Returns:
            float: Estimated phase lag in degrees (positive = lag)
        """
        from scipy.signal import find_peaks

        # Find peaks of the reference and output
        ref_peaks, _ = find_peaks(ref_list)
        out_peaks, _ = find_peaks(state_list)

        if len(ref_peaks) < 2 or len(out_peaks) == 0:
            return None  # Not enough peaks to estimate

        # Estimate period of the reference
        T = t_list[ref_peaks[1]] - t_list[ref_peaks[0]]

        # Find first matching pair of peaks
        for rp in ref_peaks:
            for op in out_peaks:
                dt = t_list[op] - t_list[rp]
                if dt >= 0:
                    phi = (dt / T) * 360
                    phi = np.deg2rad(phi)
                    return phi  # in rads

        return None  # No valid peak match found
    
    def amplitude_error(self, ref_list, output_list):
        """
        Calculate the amplitude error between a periodic reference and the system output.
        Assumes both signals are roughly sinusoidal and centered around the same mean.

        Parameters:
            ref_list (array-like): Reference signal values (periodic, e.g., sine)
            output_list (array-like): Output signal values (periodic)

        Returns:
            float: Amplitude error as a percentage of reference amplitude
        """

        # Estimate amplitudes using half the peak-to-peak range
        amp_ref = (np.max(ref_list) - np.min(ref_list)) / 2
        amp_out = (np.max(output_list) - np.min(output_list)) / 2

        if amp_ref == 0:
            return None  # Avoid divide by zero

        amp_error = abs(amp_out - amp_ref) / amp_ref # percentage error

        return amp_error
    
    def correlation_coefficient(self, ref_list, output_list):
        """
        Compute the Pearson correlation coefficient between the reference signal
        and the system output signal.

        Parameters:
            ref_list (array-like): Reference signal values
            output_list (array-like): Output signal values

        Returns:
            float: Correlation coefficient in the range [-1, 1]
                (1 = perfect positive correlation,
                    0 = no correlation,
                -1 = perfect negative correlation)
        """

        # Ensure inputs are numpy arrays
        ref = np.array(ref_list)
        out = np.array(output_list)

        if len(ref) != len(out):
            raise ValueError("Reference and output lists must have the same length.")

        # Compute correlation matrix and return the off-diagonal value
        corr_matrix = np.corrcoef(ref, out)
        return corr_matrix[0, 1]
    
    # mission metrics
    def cross_track_error(self, desired_trajectory, actual_trajectory):
        """
        desired_trajectory: list of [x, y] waypoints
        actual_trajectory: list of [x, y] positions at each timestep
        Returns list of cross-track errors
        """
        errors = []
        for pos in actual_trajectory:
            px, py, _ = pos
            min_error = float('inf')
            for i in range(len(desired_trajectory) - 1):
                x1, y1, _, _ = desired_trajectory[i]
                x2, y2, _, _ = desired_trajectory[i + 1]

                # Vector from A to B and from A to P
                AB = np.array([x2 - x1, y2 - y1])
                AP = np.array([px - x1, py - y1])
                norm_AB2 = np.dot(AB, AB)
                if norm_AB2 == 0:
                    continue  # Skip degenerate segment

                # Projection scalar
                t = np.dot(AP, AB) / norm_AB2
                t = np.clip(t, 0, 1)
                proj = np.array([x1, y1]) + t * AB

                # Distance from P to projected point
                error = np.linalg.norm(np.array([px, py]) - proj)
                min_error = min(min_error, error)

            errors.append(min_error)

        return errors
    
    def speed_error(self, desired_speed, actual_velocity, simulation):
        """
        desired_trajectory: list of [x, y, psi, velocity] waypoints
        actual_velocity: list of [vx, vy, r] velocities at each timestep
        Returns list of velocity errors
        """
        actual_speed = []
        for i in range(len(actual_velocity)):
            actual_speed.append(np.linalg.norm(actual_velocity[i][:2]))

        speed_error = []
        for i in range(len(desired_speed)):
            speed_error.append(desired_speed[i] - actual_speed[i])

        # for speed error, only compute when using sailing controller
        try:
            t_sailing_start = simulation['results']['switching_times'][0]
            t_sailing_end = simulation['results']['switching_times'][1]
            t_sailing_start_idx = np.where(np.array(simulation['results']['time_series']) == t_sailing_start)[0]
            t_sailing_end_idx = np.where(np.array(simulation['results']['time_series']) == t_sailing_end)[0]
        except IndexError:
            # If no switching times, set to 0
            t_sailing_start_idx = [0]
            t_sailing_end_idx = [len(simulation['results']['time_series'])]
            print(f'No switching times found in simulation results. Computing speed Error over whole simulation (including dp).')
        # set speed error to 0 for DP controller
        speed_error = np.array(speed_error)
        speed_error[:t_sailing_start_idx[0]] = 0
        speed_error[t_sailing_end_idx[0]:] = 0

        return speed_error
    
    def heading_error(self, desired_waypoints, actual_ned_poses):

        desired_waypoints = np.array(desired_waypoints)
        actual_ned_poses = np.array(actual_ned_poses)

        ref_heading = desired_waypoints[:, 2]
        actual_heading = actual_ned_poses[:, 2]

        heading_error = ref_heading - actual_heading

        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

        return heading_error
    
    def total_energy_actuators(self, tau_control, vessel_body_velocities, dt):
        """
        Compute total mechanical energy delivered by the actuators over time.

        Parameters:
            tau_control (list): [tau_x, tau_y, tau_z] at each timestep (in body frame)
            vessel_body_velocities (list): [v_x, v_y, r] at each timestep (in body frame)
            dt (float): timestep duration (s)

        Returns:
            float: total energy in Joules
        """
        energy_total = 0.0

        power_list = []

        for tau, vel in zip(tau_control, vessel_body_velocities):
            tau_vec = np.array(tau)       # [tau_x, tau_y, tau_z]
            vel_vec = np.array(vel)       # [v_x, v_y, r]
            power = np.dot(tau_vec, vel_vec)

            # Assume no energy is recovered (ignore negative power)
            # power = max(power, 0.0)
            power = np.abs(power) # for exampel in dp, the thrusters resist the velocit motion to slowdown, this still counts as power
            power_list.append(power)
            energy_total += power * dt

        return np.abs(power_list), energy_total
    
    def total_energy_drag(self, drag_forces, vessel_body_velocities, dt):
        """
        Compute total mechanical energy dissipated due to drag.

        Parameters:
            drag_forces (list): [X_D, Y_D, N_D] drag components at each timestep
            vessel_body_velocities (list): [u, v, r] body-frame velocities at each timestep
            dt (float): timestep duration in seconds

        Returns:
            float: total energy lost to drag in Joules
        """
        energy_drag = 0.0

        power_list = []

        for D, vel in zip(drag_forces, vessel_body_velocities):
            D_vec = np.array(D)     # [X_D, Y_D, N_D]
            vel_vec = np.array(vel) # [u, v, r]

            # Power dissipated by drag is always >= 0
            power = np.dot(D_vec, vel_vec)
            # power = abs(power)
            power_list.append(power)

            energy_drag += power * dt

        return power_list, energy_drag


    
    def integral_absolute_error(self, error_list, dt):
        """
        Compute the integral of the absolute error over time.

        Parameters:
            error_list (array-like): List of absolute error values

        Returns:
            float: Integral of the absolute error
        """

        return np.trapz(np.abs(error_list), dx=dt)
    
    def root_mean_square_error(self, error_list):
        """
        Compute the root mean square error (RMSE) of the error list.

        Parameters:
            error_list (array-like): List of error values

        Returns:
            float: RMSE value
        """

        return np.sqrt(np.mean(np.square(error_list)))
    
    def bias(self, error_list):
        """
        Compute the bias of the error list.

        Parameters:
            error_list (array-like): List of error values

        Returns:
            float: Bias value
        """

        return np.mean(error_list)
    
    def variance(self, error_list):
        """
        Compute the variance of the error list.

        Parameters:
            error_list (array-like): List of error values
        Returns:
            float: Variance value
        """
        return np.var(error_list)
    
    def standard_deviation(self, error_list):
        """
        Compute the standard deviation of the error list.

        Parameters:
            error_list (array-like): List of error values
        Returns:
            float: Standard deviation value
        """
        return np.std(error_list)





        