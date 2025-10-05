### Script used to generate plots showign controller performance for setpoint regulation and dynamic setpoint regulation (tracking)
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import numpy.linalg as la


import sys
import os

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)

# import simulation params
from simulation.params import simpar

from simulation.metrics import ControllerMetrics

# import models
from models.ship_models.maneuvering_3dof_model import ManeuveringModel3DOF
from models.ship_models.thruster_model import Thruster
from models.disturbance_models.disturbance_force_transformer import DisturbanceForceTransformer
from models.disturbance_models.wind_model import WindModel, WindSensor, WindObserver
from models.disturbance_models.params import WindModelParams, WindSensorParams, WindObserverParams
from models.ship_models.params import dave_parameters, thruster_parameters

from controllers.params import SailingControllerParams

import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.transparent'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['figure.figsize'] = (10, 8)   # fixed figure size for all plots
plt.rcParams['figure.dpi'] = 100           # consistent resolution
plt.rcParams['axes.titlesize'] = 18       # uniform title size
plt.rcParams['axes.labelsize'] = 18      # uniform label size
plt.rcParams['legend.title_fontsize'] = 14  # uniform legend title size
plt.rcParams['legend.fontsize'] = 14        # uniform legend size
plt.rcParams['xtick.labelsize'] = 14   # x-axis tick label size
plt.rcParams['ytick.labelsize'] = 14   # y-axis tick label size

def velocity_controller(
    vessel, v_ref, error_sum, error_prev,
    feedforward=True, only_feedforward=False,
    Kp=SailingControllerParams.K_p[0],
    Ki=SailingControllerParams.K_i[0],
    Kd=SailingControllerParams.K_d[0],
    dt=simpar.dt,
    velocity_integral_kickin_factor=SailingControllerParams.velocity_integral_kickin_factor,
    velocity_integral_reduction_factor=SailingControllerParams.velocity_integral_reduction_factor,
    integral_anti_windup=True
):
    # Velocity error (use surge sign to avoid backward/forward ambiguity)
    surge_velocity_sign = np.sign(vessel.body_states.state_vector[0])
    v_meas = surge_velocity_sign * np.linalg.norm(vessel.body_states.state_vector[:2])
    v_error = v_ref - v_meas

    # PID terms (D on error)
    rpm_proportional = Kp * v_error
    # Integral term
    rpm_integral = Ki * error_sum
    # Derivative term: de/dt; guard small/zero dt
    if dt > 0.0:
        rpm_derivative = Kd * ((v_error - error_prev) / dt)
    else:
        rpm_derivative = 0.0

    rpm = rpm_proportional + rpm_integral + rpm_derivative

    # Feedforward on desired speed (drag/thrust balance)
    if feedforward:
        drag = vessel.get_drag_forces(v_ref, 0, 0)
        rpm_ff = np.sqrt(np.abs(drag[0]) / (thruster_parameters.Tnn * thruster_parameters.n_thrusters))
        rpm += rpm_ff
        # remove integral action
        # rpm -= rpm_integral * 0.8
    else:
        rpm_ff = 0.0

    if only_feedforward:
        rpm = rpm_ff

    # Integral anti-windup (simple clamping via actuator limit check)
    vel_error_threshold = velocity_integral_kickin_factor * dave_parameters.u_max  # kept for compatibility
    if integral_anti_windup:
        if np.abs(rpm) < thruster_parameters.n_max:
            error_sum += v_error * dt
    else:
        error_sum += v_error * dt

    return rpm, error_sum, v_error, rpm_proportional, rpm_integral, rpm_derivative, rpm_ff



def simulate_setpoint_regulation(dt, t_total, v_ref, disturbance_body=[0, 0, 0], feedforward=True, only_feedforward=False, integral_anti_windup=True):

    error_sum = 0

    # straight line path
    alpha_ps = 0    
    alpha_sb = 0

    t_list = np.arange(0, t_total, dt)
    u_list = []
    v_list = []
    r_list = []

    rpm_desired = []
    rpm_prop_desired = []
    rpm_integral_desired = []
    rpm_derivative_desired = []
    rpm_actual = []

    rpm_ff_list = []

    # initialise models
    # Initialise models
    init_body_velocities = [0.0, 0.0, 0.0]
    init_ned_position = [0.0, 0.0, 0]
    vessel = ManeuveringModel3DOF(dave_parameters, states_init=init_body_velocities, ned_position_init=init_ned_position)
    init_rpm_alpha = np.array([0.0, 0.0])
    thruster_ps = Thruster(thruster_parameters, 'portside', init_rpm_alpha)
    thruster_sb = Thruster(thruster_parameters, 'starboard', init_rpm_alpha)

    disturbance_model = DisturbanceForceTransformer()
    # Initialise Disturbance model forces
    init_tau_disturbance_body = disturbance_body # [F_north, F_east, M_z] where M_z is positive for clockwise rotation
    error_prev = 0
    for i, t in enumerate(t_list):

        # compute control action
        rpm, error_sum, error, rpm_proportional, rpm_integral, rpm_derivative, rpm_ff = velocity_controller(vessel, v_ref, error_sum, error_prev, feedforward=feedforward, only_feedforward=only_feedforward, dt=dt, integral_anti_windup=integral_anti_windup)
        rpm_ps, rpm_sb = rpm, rpm
        error_prev = error

        tau_port = thruster_ps.simulate_timestep(dt, rpm_ps, alpha_ps)
        tau_stbd = thruster_sb.simulate_timestep(dt, rpm_sb, alpha_sb)
        tau_control = tau_port + tau_stbd

        vessel.simulate_timestep(dt, tau_control, init_tau_disturbance_body)

        u_list.append(vessel.body_states.u)
        v_list.append(vessel.body_states.v)
        r_list.append(vessel.body_states.r)

        rpm_desired.append(rpm_ps)
        rpm_actual.append(thruster_ps.rpm)
        rpm_prop_desired.append(rpm_proportional)
        rpm_integral_desired.append(rpm_integral)
        rpm_derivative_desired.append(rpm_derivative)
        rpm_ff_list.append(rpm_ff)

    return t_list, u_list, v_list, r_list, rpm_desired, rpm_actual, rpm_prop_desired, rpm_integral_desired, rpm_derivative_desired, rpm_ff_list

def simulate_dynamic_setpoint_regulation(dt, t_total, v_ref_list, disturbance_body=[0, 0, 0], feedforward=True, only_feedforward=False, integral_anti_windup=True):

    error_sum = 0

    # straight line path
    alpha_ps = 0    
    alpha_sb = 0

    t_list = np.arange(0, t_total, dt)
    u_list = []
    v_list = []
    r_list = []

    rpm_desired = []
    rpm_prop_desired = []
    rpm_integral_desired = []
    rpm_derivative_desired = []
    rpm_actual = []

    rpm_ff_list = []

    # initialise models
    # Initialise models
    init_body_velocities = [0.0, 0.0, 0.0]
    init_ned_position = [0.0, 0.0, 0]
    vessel = ManeuveringModel3DOF(dave_parameters, states_init=init_body_velocities, ned_position_init=init_ned_position)
    init_rpm_alpha = np.array([0.0, 0.0])
    thruster_ps = Thruster(thruster_parameters, 'portside', init_rpm_alpha)
    thruster_sb = Thruster(thruster_parameters, 'starboard', init_rpm_alpha)

    disturbance_model = DisturbanceForceTransformer()
    # Initialise Disturbance model forces
    init_tau_disturbance_body = disturbance_body # [F_north, F_east, M_z] where M_z is positive for clockwise rotation

    for i, t in enumerate(t_list):

        v_ref = v_ref_list[i]

        # compute control action
        rpm, error_sum, rpm_proportional, rpm_integral, rpm_derivative, rpm_ff = velocity_controller(vessel, v_ref, error_sum, feedforward=feedforward, only_feedforward=only_feedforward, dt=dt, integral_anti_windup=integral_anti_windup)
        rpm_ps, rpm_sb = rpm, rpm

        tau_port = thruster_ps.simulate_timestep(dt, rpm_ps, alpha_ps)
        tau_stbd = thruster_sb.simulate_timestep(dt, rpm_sb, alpha_sb)
        tau_control = tau_port + tau_stbd

        vessel.simulate_timestep(dt, tau_control, init_tau_disturbance_body)

        u_list.append(vessel.body_states.u)
        v_list.append(vessel.body_states.v)
        r_list.append(vessel.body_states.r)

        rpm_desired.append(rpm_ps)
        rpm_actual.append(thruster_ps.rpm)
        rpm_prop_desired.append(rpm_proportional)
        rpm_integral_desired.append(rpm_integral)
        rpm_derivative_desired.append(rpm_derivative)
        rpm_ff_list.append(rpm_ff)

    return t_list, u_list, v_list, r_list, rpm_desired, rpm_actual, rpm_prop_desired, rpm_integral_desired, rpm_derivative_desired, rpm_ff_list

def plot_single_setpoint(dt, t_total, v_ref, disturbance_body=[0, 0, 0]):
    """
    Simulate and plot setpoint regulation for a single v_ref step,
    comparing:
    - Feedforward only (dotted)
    - PID only (dashed)
    - PID + Feedforward (solid)

    Each response is shown with a different linestyle.
    """
    t_list = np.arange(0, t_total, dt)

    # Simulate Feedforward only
    _, u_ff_only, *_ = simulate_setpoint_regulation(
        dt, t_total, v_ref,
        disturbance_body=disturbance_body,
        feedforward=True,
        only_feedforward=True
    )

    # Simulate PID only
    _, u_pid_only, *_ = simulate_setpoint_regulation(
        dt, t_total, v_ref,
        disturbance_body=disturbance_body,
        feedforward=False,
        only_feedforward=False
    )

    # Simulate PID + Feedforward
    _, u_combined, *_ = simulate_setpoint_regulation(
        dt, t_total, v_ref,
        disturbance_body=disturbance_body,
        feedforward=True,
        only_feedforward=False
    )

    # print metrics
    rise_time_ff = ControllerMetrics().rise_time(t_list, u_ff_only, v_ref)
    rise_time_pid = ControllerMetrics().rise_time(t_list, u_pid_only, v_ref)
    rise_time_combined = ControllerMetrics().rise_time(t_list, u_combined, v_ref)

    settling_time_ff = ControllerMetrics().settling_time(t_list, u_ff_only, v_ref)
    settling_time_pid = ControllerMetrics().settling_time(t_list, u_pid_only, v_ref)
    settling_time_combined = ControllerMetrics().settling_time(t_list, u_combined, v_ref)

    overshoot_ff = ControllerMetrics().overshoot(u_ff_only, v_ref)
    overshoot_pid = ControllerMetrics().overshoot(u_pid_only, v_ref)
    overshoot_combined = ControllerMetrics().overshoot(u_combined, v_ref)

    ss_error_ff = ControllerMetrics().steady_state_error(u_ff_only, v_ref)
    ss_error_pid = ControllerMetrics().steady_state_error(u_pid_only, v_ref)
    ss_error_combined = ControllerMetrics().steady_state_error(u_combined, v_ref)

    print(f'Rise times (FF, PID, Combined): {rise_time_ff:.2f}, {rise_time_pid:.2f}, {rise_time_combined:.2f}')
    print(f'Settling times (FF, PID, Combined): {settling_time_ff:.2f}, {settling_time_pid:.2f}, {settling_time_combined:.2f}')
    print(f'Overshoots (FF, PID, Combined): {overshoot_ff:.2f}, {overshoot_pid:.2f}, {overshoot_combined:.2f}')
    print(f'Steady-state errors (FF, PID, Combined): {ss_error_ff:.2f}, {ss_error_pid:.2f}, {ss_error_combined:.2f}')

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(t_list, u_ff_only, 'k:', label='Feedforward only', linewidth=2)
    plt.plot(t_list, u_pid_only, 'k--', label='PID only', linewidth=2)
    plt.plot(t_list, u_combined, 'k-', label='PID + Feedforward', linewidth=2)
    plt.axhline(y=v_ref, color='red', linestyle='--', label='Reference')

    plt.xlabel("Time [s]")
    plt.ylabel("Surge velocity $u$ [m/s]")
    # plt.title(f"Setpoint Regulation for $v_\\mathrm{{ref}} = {v_ref}$")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    # save plot with high resolution
    path = '/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures_final/ff_vs_pid_vs_combined.pdf'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show()
    
def plot_single_setpoint_disturbance(dt, t_total, v_ref, disturbance_list):
    """
    Simulate and plot step response for a single v_ref with:
    - Ideal case (no disturbance)
    - Multiple disturbance scenarios (provided as a list of disturbance vectors)

    Also plots desired vs actual RPM for the ideal case.
    """
    t_list = np.arange(0, t_total, dt)
    linestyles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]  # Extendable if needed

    # Simulate the ideal case
    _, u_ideal, *_ = simulate_setpoint_regulation(
        dt, t_total, v_ref,
        disturbance_body=[0, 0, 0],
        feedforward=True,
        only_feedforward=False
    )

    # === Velocity Plot ===
    plt.figure(figsize=(10, 6))
    plt.plot(t_list, u_ideal, 'k-', label='Ideal', linewidth=2)

    for i, disturbance in enumerate(disturbance_list):
        # Use cycling linestyles
        style = '-'
        label = f"Disturbance Fx= {disturbance[0]} N"

        _, u_disturbed, _, _, rpm_des, rpm_actual, *_ = simulate_setpoint_regulation(
            dt, t_total, v_ref,
            disturbance_body=disturbance,
            feedforward=True,
            only_feedforward=False,
            integral_anti_windup=True
        )

        plt.plot(t_list, u_disturbed, linestyle=style, linewidth=2, label=label)

    plt.axhline(y=v_ref, color='red', linestyle='--', label='Reference')
    plt.xlabel("Time [s]")
    plt.ylabel("Surge velocity $u$ [m/s]")
    plt.title(f"Setpoint Regulation for $v_\\mathrm{{ref}} = {v_ref}$ with Disturbances")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    path = '/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures/disturbance_speed_response.png'
    plt.savefig(path, dpi=300)
    plt.show()

def plot_sinusoidal_reference_response(dt, t_total, amplitude, frequency_hz, disturbance_list, plot=True):
    """
    Simulate and plot response to a sinusoidal surge velocity reference:
    - Ideal case (no disturbance)
    - Multiple disturbance scenarios (provided as a list of disturbance vectors)
    Also plots desired vs actual RPM for the ideal case.
    """
    t_list = np.arange(0, t_total, dt)
    omega = 2 * np.pi * frequency_hz
    v_ref_list = amplitude * np.sin(omega * t_list)

    linestyles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]

    # Simulate ideal response
    _, u_ideal, _, _, rpm_des, rpm_actual, *_ = simulate_dynamic_setpoint_regulation(
        dt, t_total, v_ref_list,
        disturbance_body=[0, 0, 0],
        feedforward=True,
        only_feedforward=False
    )

    # === Velocity Plot ===
    plt.figure(figsize=(10, 6))
    plt.plot(t_list, u_ideal, 'k-', label='Response', linewidth=2)

    for i, disturbance in enumerate(disturbance_list):
        style = linestyles[i % len(linestyles)]
        label = f"Disturbance Fx = {disturbance[0]}"

        _, u_disturbed, *_ = simulate_dynamic_setpoint_regulation(
            dt, t_total, v_ref_list,
            disturbance_body=disturbance,
            feedforward=True,
            only_feedforward=False,
            integral_anti_windup=True
        )

        plt.plot(t_list, u_disturbed, linestyle='-', linewidth=2, label=label)

    # print metrics
    rmse = ControllerMetrics().root_mean_squared_error(u_ideal, v_ref_list)
    max_error = ControllerMetrics().maximum_error(u_ideal, v_ref_list)
    phase_lag = ControllerMetrics().phase_lag(t_list, u_ideal, v_ref_list)
    amplitude_error = ControllerMetrics().amplitude_error(u_ideal, v_ref_list)
    correlation_coefficient = ControllerMetrics().correlation_coefficient(u_ideal, v_ref_list)

    if plot:

        print(f'RMSE: {rmse:.2f}')
        print(f'Max Error: {max_error:.2f}')
        print(f'Phase Lag: {phase_lag} rad ')
        print(f'Amplitude Error: {amplitude_error:.2f}')
        print(f'Correlation Coefficient: {correlation_coefficient:.2f}')

        plt.plot(t_list, v_ref_list, 'r--', label='Reference', linewidth=1.5)
        plt.xlabel("Time [s]")
        plt.ylabel("Surge velocity $u$ [m/s]")
        plt.title(f"Sinusoidal Reference Tracking ($A$={amplitude}, $f$={frequency_hz} Hz)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        path = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/sinusoidal_tracking_response.png'
        # plt.savefig(path, dpi=300)
        # plt.show()

        # === Actuator Plot (only for ideal case) ===
        plt.figure(figsize=(10, 6))
        plt.plot(t_list, rpm_des, 'b-', label='Desired RPM', linewidth=2)
        plt.plot(t_list, rpm_actual, 'r--', label='Actual RPM', linewidth=2)

        plt.xlabel("Time [s]")
        plt.ylabel("RPM")
        plt.title(f"Actuator Response: Sinusoidal Tracking ($A$={amplitude}, $f$={frequency_hz} Hz)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        path = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/sinusoidal_actuator_response.png'
        # plt.savefig(path, dpi=300)
        plt.show()


def generate_bode_data(dt, amplitude_list, freq_range_hz, steady_state_cycles=3, poly_deg=4, freq_fit_01=0.4, freq_fit_06=0.3):
    cmap = plt.get_cmap('tab10')
    f_plot = np.logspace(np.log10(freq_range_hz[0]), np.log10(freq_range_hz[-1]), 200)
    summary = []

    fig_mag = plt.figure(figsize=(10, 5))
    fig_phase = plt.figure(figsize=(10, 5))

    for i, amplitude in enumerate(amplitude_list):
        color = cmap(i % 10)
        results = []

        for freq in freq_range_hz:
            T = 1 / freq
            total_cycles = steady_state_cycles + 5
            t_total = total_cycles * T
            t_list = np.arange(0, t_total, dt)

            omega = 2 * np.pi * freq
            v_ref = amplitude * np.sin(omega * t_list)

            _, u, *_ = simulate_dynamic_setpoint_regulation(
                dt, t_total, v_ref,
                disturbance_body=[0, 0, 0],
                feedforward=True,
                only_feedforward=False
            )

            samples_per_cycle = int(T / dt)
            start_idx = max(0, len(t_list) - steady_state_cycles * samples_per_cycle)
            t_ss = t_list[start_idx:]
            v_ss = v_ref[start_idx:]
            u_ss = u[start_idx:]

            A_out = 0.5 * (np.max(u_ss) - np.min(u_ss))
            gain_db = 20 * np.log10(A_out / amplitude) if A_out > 0 else -np.inf

            ref_peaks, _ = find_peaks(v_ss)
            out_peaks, _ = find_peaks(u_ss)
            if len(ref_peaks) > 0 and len(out_peaks) > 0:
                ref_peak_time = t_ss[ref_peaks[-2]] # use second last peak
                valid_out_peaks = [p for p in out_peaks if t_ss[p] > ref_peak_time]
                if valid_out_peaks:
                    out_peak_time = t_ss[valid_out_peaks[0]]
                    time_lag = out_peak_time - ref_peak_time
                    phase_deg = -360.0 * time_lag / T
                else:
                    phase_deg = np.nan
            else:
                phase_deg = np.nan

            results.append((freq, gain_db, phase_deg))

        freqs, gains_db, phases = zip(*results)
        freqs = np.array(freqs)
        gains_db = np.array(gains_db)
        phases = np.array(phases)
        wrapped_deg = phases.copy()

        if np.isclose(amplitude, 0.1):
            freq_fit_limit = freq_fit_01
            wrapped_deg[0] = 0
        elif np.isclose(amplitude, dave_parameters.u_max):
            freq_fit_limit = freq_fit_06
        else:
            freq_fit_limit = freq_range_hz[-1]

        fit_mask = freqs <= freq_fit_limit
        f_plot_fit = f_plot[f_plot <= freq_fit_limit]

        # --- Magnitude Plot ---
        fig_mag.gca().semilogx(freqs, gains_db, 'o', color=color, label=f'A={amplitude:.2f}')
        valid_mag = ~np.isnan(gains_db)
        fit_mag = fit_mask & valid_mag

        if np.sum(fit_mag) > poly_deg:
            x = freqs[fit_mag]
            y = gains_db[fit_mag]
            x0, y0 = x[0], y[0]
            x1, y1 = x[1], y[1]

            x_shifted = x - x0
            y_shifted = y - y0

            A = np.vander(x_shifted, N=poly_deg + 1)[:, :-2]  # remove constant and linear term
            extra_cols = np.column_stack([np.ones_like(x_shifted), x_shifted])
            A = np.hstack((A, extra_cols))

            fixed_A = A[2:]
            fixed_b = y_shifted[2:]
            coeffs_free = la.lstsq(fixed_A[:, :-2], fixed_b - fixed_A[:, -2:] @ np.array([y0, (y1 - y0) / (x1 - x0)]), rcond=None)[0]
            coeffs = np.concatenate([coeffs_free, [y0, (y1 - y0) / (x1 - x0)]])

            x_plot_shifted = f_plot_fit - x0
            A_plot = np.vander(x_plot_shifted, N=poly_deg + 1)[:, :-2]
            A_plot = np.hstack((A_plot, np.column_stack([np.ones_like(x_plot_shifted), x_plot_shifted])))
            mag_fit = A_plot @ coeffs

            fig_mag.gca().semilogx(f_plot_fit, mag_fit, '--', color=color)

            try:
                idx_bw = np.where(mag_fit <= -3)[0][0]
                f_bw = f_plot_fit[idx_bw]
                phase_at_bw = np.interp(f_bw, freqs, phases)
            except IndexError:
                f_bw = np.nan
                phase_at_bw = np.nan

            low_freq_gain_db = np.polyval(coeffs[::-1], freq_range_hz[0] - x0)

            freq_01 = 0.3
            freq_06 = 0.15

            if amplitude == 0.1:
                freq_thresh = freq_01
            elif amplitude == dave_parameters.u_max:
                freq_thresh = freq_06

            high_freq_mask = (freqs > freq_thresh) & (freqs <= freq_fit_limit)
            if np.sum(high_freq_mask) >= 3:
                log_f = np.log10(freqs[high_freq_mask])
                slope, _ = np.polyfit(log_f, gains_db[high_freq_mask], deg=1)
                rolloff_db_per_dec = slope
            else:
                rolloff_db_per_dec = np.nan

            try:
                gm_idx = np.where(mag_fit <= 0)[0][0]
                gain_margin_freq = f_plot_fit[gm_idx]
                gain_margin_phase = np.interp(gain_margin_freq, freqs, phases)
                gain_margin_db = -gain_margin_phase
            except IndexError:
                gain_margin_db = np.nan

            try:
                phase_margin_target = -180
                phase_fit_vals = np.unwrap(np.deg2rad(phases)) * 180 / np.pi
                idx_pm = np.where(phase_fit_vals <= phase_margin_target)[0][0]
                phase_margin_freq = freqs[idx_pm]
                phase_margin_gain_db = np.interp(phase_margin_freq, freqs, gains_db)
                phase_margin = 180 + np.interp(phase_margin_freq, freqs, phases)
            except IndexError:
                phase_margin = np.nan

            summary.append({
                'A': amplitude,
                'BW_Hz': f_bw,
                'Phase_at_BW_deg': phase_at_bw,
                'LowFreqGain_dB': low_freq_gain_db,
                'RollOff_dB_per_dec': rolloff_db_per_dec,
                'GainMargin_dB': gain_margin_db,
                'PhaseMargin_deg': phase_margin
            })

        # --- Phase Plot ---
        fig_phase.gca().semilogx(freqs, wrapped_deg, 'o', color=color, label=f'A={amplitude:.2f}')
        valid_phase = ~np.isnan(wrapped_deg)
        fit_phase = fit_mask & valid_phase

        if np.sum(fit_phase) > poly_deg:
            x = freqs[fit_phase]
            y = wrapped_deg[fit_phase]
            x0, y0 = x[0], y[0]
            x1, y1 = x[1], y[1]

            x_shifted = x - x0
            y_shifted = y - y0

            A = np.vander(x_shifted, N=poly_deg + 1)[:, :-2]  # remove constant and linear term
            extra_cols = np.column_stack([np.ones_like(x_shifted), x_shifted])
            A = np.hstack((A, extra_cols))

            fixed_A = A[2:]
            fixed_b = y_shifted[2:]
            coeffs_free = la.lstsq(fixed_A[:, :-2], fixed_b - fixed_A[:, -2:] @ np.array([y0, (y1 - y0) / (x1 - x0)]), rcond=None)[0]
            coeffs = np.concatenate([coeffs_free, [y0, (y1 - y0) / (x1 - x0)]])

            x_plot_shifted = f_plot_fit - x0
            A_plot = np.vander(x_plot_shifted, N=poly_deg + 1)[:, :-2]
            A_plot = np.hstack((A_plot, np.column_stack([np.ones_like(x_plot_shifted), x_plot_shifted])))
            phase_fit = A_plot @ coeffs

            fig_phase.gca().semilogx(f_plot_fit, phase_fit, '--', color=color)

    fig_mag.gca().axhline(-3, color='k', linestyle='--', label='-3 dB')
    fig_mag.gca().grid(True, which='both')
    fig_mag.supxlabel("Frequency [Hz]")
    fig_mag.supylabel("Gain [dB]")
    fig_mag.suptitle("Bode Magnitude vs Frequency (Multiple Amplitudes)")
    fig_mag.legend()
    fig_mag.tight_layout()

    fig_phase.gca().grid(True, which='both')
    fig_phase.supxlabel("Frequency [Hz]")
    fig_phase.supylabel("Phase Lag [deg]")
    fig_phase.suptitle("Bode Phase vs Frequency (Multiple Amplitudes)")
    fig_phase.legend()
    fig_phase.tight_layout()

    path_mag = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/velocity_bode_magnitude.png'
    path_phase = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/velocity_bode_phase.png'
    # fig_mag.savefig(path_mag, dpi=300)
    # fig_phase.savefig(path_phase, dpi=300)

    plt.show()

    return summary







def plot_multiple_setpoints(dt, t_total, v_ref_list, disturbance_body=[0, 0, 0]):
    """
    Simulate and plot setpoint regulation for multiple v_ref steps,
    comparing:
    - Feedforward only (dotted)
    - PID only (dashed)
    - PID + FF (solid)

    Each v_ref gets a unique color.
    Legend only shows three representative lines.
    """
    t_list = np.arange(0, t_total, dt)
    cmap = plt.get_cmap('tab10')

    plt.figure(figsize=(10, 6))

    for i, v_ref in enumerate(v_ref_list):
        color = cmap(i % 10)

        _, u_combined_no_antiwindup, *_ = simulate_setpoint_regulation(
            dt, t_total, v_ref,
            disturbance_body=disturbance_body,
            feedforward=True,
            only_feedforward=False,
            integral_anti_windup=False
        )

        # PID + Feedforward
        _, u_combined, *_ = simulate_setpoint_regulation(
            dt, t_total, v_ref,
            disturbance_body=disturbance_body,
            feedforward=True,
            only_feedforward=False
        )
        plt.axhline(y=v_ref, color=color, linestyle='--')
        # Plot using the same color for all 3, different linestyle
        plt.plot(t_list, u_combined_no_antiwindup, color=color, linestyle='-.', linewidth=1.8)
        # plt.plot(t_list, u_pid_only, color=color, linestyle='--', linewidth=1.8)
        plt.plot(t_list, u_combined, color=color, linestyle='-', linewidth=1.8)

    # Dummy plots for clean legend
    plt.plot([], [], 'k--', label='Reference Setpoint')
    plt.plot([], [], 'k-', label='Closed Loop Response + AntiWindup')
    plt.plot([], [], 'k-.', label='Closed Loop Response')

    # Plot formatting
    plt.xlabel("Time [s]")
    plt.ylabel("Surge velocity $u$ [m/s]")
    # plt.title("Setpoint Regulation for Different $v_\\mathrm{ref}$ Inputs")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    path = '/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures_final/multiple_setpoints.pdf'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show()




if __name__ == '__main__':

    dt = simpar.dt
    t_total = 80
    v_ref = 0.1

    disturbance_body = [0, 0, 0]
    feedforward = True

    t_list, u_list, v_list, r_list, rpm_desired, rpm_actual, rpm_prop_desired, rpm_integral_desired, rpm_derivative_desired, rpm_ff_list = simulate_setpoint_regulation(dt, t_total, v_ref, disturbance_body=disturbance_body, feedforward=feedforward)

    # plot_single_setpoint(dt, t_total, v_ref, disturbance_body=disturbance_body)
    
    v_ref_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.664]
    plot_multiple_setpoints(dt, t_total, v_ref_list, disturbance_body=disturbance_body)

    disturbance_list = [[4, 0, 0], [-4, 0, 0]]
    # plot_single_setpoint_disturbance(dt, t_total, v_ref, disturbance_list=disturbance_list)
    # A = dave_parameters.u_max
    A = 0.1
    omega = 0.1482 # Hz # bandwidth of aplmitude 0.1
    disturbance_list = []
    # plot_sinusoidal_reference_response(dt, t_total, A, omega, disturbance_list)

    freqs = np.linspace(0.001, 1.0, 50)
    freqs = np.logspace(-3, 1.0, 50)
    amplitude_list = [0.1, dave_parameters.u_max]
    # amplitude_list = [dave_parameters.u_max]
    # amplitude = 0.6
    dt = simpar.dt
    t_total = 400

    # bandwidth = estimate_controller_bandwidth(dt, t_total, amplitude, freqs)
    # print(f"Estimated bandwidth: {bandwidth:.3f} Hz")

    # plot_sinusoidal_reference_response(dt, t_total, amplitude, bandwidth, disturbance_list, plot=True)

    # plot bode
    # summary = generate_bode_data(dt, amplitude_list, freqs, poly_deg=4, freq_fit_01=0.6, freq_fit_06=0.4)
    # summary = generate_bode_data(dt, amplitude_list, freqs, poly_deg=4, freq_fit_01=0.4, freq_fit_06=0.3)
    # print(summary)
