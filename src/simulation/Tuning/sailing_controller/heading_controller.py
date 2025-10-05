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

def heading_controller(vessel, psi_ref, error_sum, error_prev, Kp=SailingControllerParams.K_p[1], Ki=SailingControllerParams.K_i[1], Kd=SailingControllerParams.K_d[1], integral_anti_windup=True):

    error = psi_ref - vessel.ned_states.state_vector_positions[2]
    error = np.arctan2(np.sin(error), np.cos(error))  # Normalize angle

    error_dot = (error - error_prev) / simpar.dt

    proportional = Kp * error
    integral = Ki * error_sum
    derivative = Kd * error_dot
    # derivative = -Kd * vessel.body_states.r

    control = proportional + integral + derivative

    if integral_anti_windup:
        if np.abs(error) < SailingControllerParams.heading_threshold and np.abs(control) < thruster_parameters.alpha_max_sailing:
            error_sum += error
    else:
        error_sum += error

    error_prev = error

    # clip alpha
    control = np.clip(control, -thruster_parameters.alpha_max_sailing, thruster_parameters.alpha_max_sailing)

    return control, error_sum, error_prev, proportional, integral, derivative
    
def simulate_setpoint_regulation(dt, t_total, psi_ref, rpm_const, disturbance_body=[0, 0, 0], integral_anti_windup=True, Kp=SailingControllerParams.K_p[1], Ki=SailingControllerParams.K_i[1], Kd=SailingControllerParams.K_d[1]):

    error_sum = 0
    error_prev = 0

    # constant rpm
    rpm_ps = rpm_const
    rpm_sb = rpm_const

    t_list = np.arange(0, t_total, dt)
    u_list = []
    v_list = []
    r_list = []

    heading_list = []
    heading_desired = []

    alpha_desired = []
    alpha_prop_desired = []
    alpha_integral_desired = []
    alpha_derivative_desired = []
    alpha_actual = []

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

        # compute control action
        alpha, error_sum, error_prev, alpha_prop, alpha_integral, alpha_derivative = heading_controller(vessel, psi_ref, error_sum, error_prev, Kp=Kp, Ki=Ki, Kd=Kd, integral_anti_windup=integral_anti_windup)

        alpha_ps = alpha
        alpha_sb = alpha

        tau_port = thruster_ps.simulate_timestep(dt, rpm_ps, alpha_ps)
        tau_stbd = thruster_sb.simulate_timestep(dt, rpm_sb, alpha_sb)
        tau_control = tau_port + tau_stbd

        vessel.simulate_timestep(dt, tau_control, init_tau_disturbance_body)

        u_list.append(vessel.body_states.u)
        v_list.append(vessel.body_states.v)
        r_list.append(vessel.body_states.r)
        heading_list.append(vessel.ned_states.state_vector_positions[2])

        alpha_desired.append(alpha)
        alpha_prop_desired.append(alpha_prop)
        alpha_integral_desired.append(alpha_integral)
        alpha_derivative_desired.append(alpha_derivative)
        alpha_actual.append(thruster_ps.alpha)

    return t_list, heading_list, u_list, v_list, r_list, alpha_desired, alpha_prop_desired, alpha_integral_desired, alpha_derivative_desired, alpha_actual

def simulate_dynamic_setpoint_regulation(dt, t_total, psi_ref_list, rpm_const,
                                           disturbance_body=[0, 0, 0],
                                           integral_anti_windup=True,
                                           Kp=SailingControllerParams.K_p[1],
                                           Ki=SailingControllerParams.K_i[1],
                                           Kd=SailingControllerParams.K_d[1]):

    error_sum = 0
    error_prev = 0

    t_list = np.arange(0, t_total, dt)
    u_list, v_list, r_list = [], [], []
    heading_list = []
    alpha_desired, alpha_actual = [], []
    alpha_prop_desired, alpha_integral_desired, alpha_derivative_desired = [], [], []

    vessel = ManeuveringModel3DOF(dave_parameters, [0, 0, 0], [0, 0, 0])
    thruster_ps = Thruster(thruster_parameters, 'portside', [0.0, 0.0])
    thruster_sb = Thruster(thruster_parameters, 'starboard', [0.0, 0.0])

    for i, t in enumerate(t_list):
        psi_ref = psi_ref_list[i]
        alpha, error_sum, error_prev, alpha_prop, alpha_integral, alpha_derivative = heading_controller(
            vessel, psi_ref, error_sum, error_prev, Kp, Ki, Kd, integral_anti_windup)

        tau_ps = thruster_ps.simulate_timestep(dt, rpm_const, alpha)
        tau_sb = thruster_sb.simulate_timestep(dt, rpm_const, alpha)
        tau_total = tau_ps + tau_sb

        vessel.simulate_timestep(dt, tau_total, disturbance_body)

        u_list.append(vessel.body_states.u)
        v_list.append(vessel.body_states.v)
        r_list.append(vessel.body_states.r)
        heading_list.append(vessel.ned_states.state_vector_positions[2])

        alpha_desired.append(alpha)
        alpha_prop_desired.append(alpha_prop)
        alpha_integral_desired.append(alpha_integral)
        alpha_derivative_desired.append(alpha_derivative)
        alpha_actual.append(thruster_ps.alpha)

    return t_list, heading_list, u_list, v_list, r_list, alpha_desired, alpha_prop_desired, alpha_integral_desired, alpha_derivative_desired, alpha_actual


def plot_single_setpoint(dt, t_total, psi_ref, rpm_const, disturbance_list, 
                         integral_antiwindup=True, 
                         Kp=SailingControllerParams.K_p[1], 
                         Ki=SailingControllerParams.K_i[1], 
                         Kd=SailingControllerParams.K_d[1]):
    """
    Simulate and plot heading step response for a single psi_ref:
    - Figure 1: Heading ψ(t) under different disturbance scenarios
    - Figure 2: Desired vs actual actuator angles (alpha) for the ideal case
    """
    linestyles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]
    colors = ['k', 'b', 'g']
    t_list = np.arange(0, t_total, dt)

    fig_heading, ax_heading = plt.subplots(figsize=(10, 6))
    fig_actuator, ax_actuator = plt.subplots(figsize=(10, 6))

    for i, disturbance in enumerate(disturbance_list):
        style = linestyles[i % len(linestyles)]
        label = f"Disturbance Mz = {disturbance[2]}"


        if disturbance == [0, 0, 0]:
            _, heading_list, _, _, _, alpha_desired, _, _, _, alpha_actual = simulate_setpoint_regulation(
                dt, t_total, psi_ref,
                rpm_const=rpm_const,
                disturbance_body=disturbance,
                integral_anti_windup=integral_antiwindup,
                Kp=Kp, Ki=Ki, Kd=Kd
            )
        else:
            _, heading_list, *_ = simulate_setpoint_regulation(
                dt, t_total, psi_ref,
                rpm_const=rpm_const,
                disturbance_body=disturbance,
                integral_anti_windup=integral_antiwindup,
                Kp=Kp, Ki=Ki, Kd=Kd
            )

        ax_heading.plot(t_list, np.rad2deg(heading_list), color=colors[i],linestyle='-', linewidth=2, label=label)

        # metrics
        rise_time = ControllerMetrics().rise_time(t_list, heading_list, psi_ref)
        overshoot = ControllerMetrics().overshoot(heading_list, psi_ref)
        settling_time = ControllerMetrics().settling_time(t_list, heading_list, psi_ref)
        ss_error = ControllerMetrics().steady_state_error(heading_list, psi_ref)

        print(f'Metrics for disturbance Mz = {disturbance[2]}')
        print(f"Rise Time: {rise_time} s")
        print(f"Overshoot: {overshoot}")
        print(f"Settling Time: {settling_time} s")
        print(f"Steady State Error: {ss_error} deg")

    # Heading plot
    ax_heading.axhline(y=np.rad2deg(psi_ref), color='red', linestyle='--', label='Reference')
    ax_heading.set_ylabel("Heading $\\psi$ [deg]")
    # ax_heading.set_title(f"Heading Setpoint Regulation for $\\psi_\\mathrm{{ref}} = {np.rad2deg(psi_ref):.1f}^\\circ$")
    ax_heading.legend(fontsize=16)
    ax_heading.grid(True)
    fig_heading.tight_layout()
    path = '/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures_final/heading_single_setpoint.pdf'
    fig_heading.savefig(path, dpi=300, bbox_inches='tight')

    # Actuator response (ideal case only)
    ax_actuator.plot(t_list, np.rad2deg(alpha_desired), label='Total Desired', linewidth=2)
    ax_actuator.plot(t_list, np.rad2deg(alpha_actual), label='Actual', linewidth=1.5)
    ax_actuator.set_xlabel("Time [s]")
    ax_actuator.set_ylabel("Azimuth angle $\\alpha$ [deg]")
    # ax_actuator.set_title("Actuator Response (Ideal Case)")
    ax_actuator.legend()
    ax_actuator.grid(True)
    fig_actuator.tight_layout()

    plt.show()


def plot_multiple_heading_setpoints(dt, t_total, psi_ref_list, rpm_const, disturbance_body=[0, 0, 0],
                                                                Kp=SailingControllerParams.K_p[1],
                                                                Ki=SailingControllerParams.K_i[1],
                                                                Kd=SailingControllerParams.K_d[1]):
    """
    Simulate and plot heading setpoint regulation for multiple psi_ref values
    under a fixed disturbance, comparing responses with and without anti-windup.

    - Solid lines: with anti-windup
    - Dashed lines: without anti-windup
    - Same color for each psi_ref across both cases
    """
    t_list = np.arange(0, t_total, dt)
    cmap = plt.get_cmap('tab10')

    plt.figure(figsize=(10, 6))

    for i, psi_ref in enumerate(psi_ref_list):
        color = cmap(i % 10)

        # With anti-windup
        _, heading_aw, *_ = simulate_setpoint_regulation(
            dt, t_total, psi_ref,
            rpm_const=rpm_const,
            disturbance_body=disturbance_body,
            integral_anti_windup=True,
            Kp=Kp, Ki=Ki, Kd=Kd
        )

        # Without anti-windup
        _, heading_noaw, *_ = simulate_setpoint_regulation(
            dt, t_total, psi_ref,
            rpm_const=rpm_const,
            disturbance_body=disturbance_body,
            integral_anti_windup=False,
            Kp=Kp, Ki=Ki, Kd=Kd
        )

        # Plot both with shared color
        plt.plot(t_list, np.rad2deg(heading_aw), color=color, linestyle='-', linewidth=2,
                 label=f"$\\psi_{{ref}} = {np.rad2deg(psi_ref):.0f}^\\circ$ (anti-windup)")
        plt.plot(t_list, np.rad2deg(heading_noaw), color=color, linestyle='--', linewidth=1.8,
                 label=f"$\\psi_{{ref}} = {np.rad2deg(psi_ref):.0f}^\\circ$ (no anti-windup)")

        # Reference line (optional)
        plt.axhline(y=np.rad2deg(psi_ref), color=color, linestyle=':', linewidth=1)

    plt.xlabel("Time [s]")
    plt.ylabel("Heading $\\psi$ [deg]")
    plt.title(f"Heading Regulation: Anti-windup vs No Anti-windup (Disturbance Mz = {disturbance_body[2]})")
    plt.legend(fontsize=16)
    plt.grid(True)
    plt.tight_layout()
    path = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/multiple_heading_setpoints.png'
    # plt.savefig(path, dpi=300)
    plt.show()

def plot_rpm_setpoint_response(dt, t_total, psi_ref, rpm_list, disturbance_body=[0, 0, 0], 
                               integral_antiwindup=True, Kp=SailingControllerParams.K_p[1], 
                               Ki=SailingControllerParams.K_i[1], Kd=SailingControllerParams.K_d[1]):
    """
    Simulate and plot heading setpoint response for a single psi_ref at different constant RPM values:
    - First figure: Heading ψ(t) under different RPMs
    - Second figure: Desired vs actual actuator angles (alpha) for each RPM
    """
    linestyles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]
    t_list = np.arange(0, t_total, dt)

    fig_heading, ax_heading = plt.subplots(figsize=(10, 6))
    fig_actuator, ax_actuator = plt.subplots(figsize=(10, 6))

    for i, rpm_const in enumerate(rpm_list):
        style = linestyles[i % len(linestyles)]
        label = f"RPM = {rpm_const:.0f}"

        t, heading_list, *_ , alpha_desired, _, _, _, alpha_actual = simulate_setpoint_regulation(
            dt, t_total, psi_ref,
            rpm_const=rpm_const,
            disturbance_body=disturbance_body,
            integral_anti_windup=integral_antiwindup,
            Kp=Kp, Ki=Ki, Kd=Kd
        )

        ax_heading.plot(t, np.rad2deg(heading_list), linestyle='-', linewidth=2, label=label)

        # Metrics
        rise_time = ControllerMetrics().rise_time(t, heading_list, psi_ref)
        overshoot = ControllerMetrics().overshoot(heading_list, psi_ref)
        settling_time = ControllerMetrics().settling_time(t, heading_list, psi_ref)
        ss_error = ControllerMetrics().steady_state_error(heading_list, psi_ref)

        # print(f'Metrics for RPM = {rpm_const:.0f}')
        # print(f"Rise Time: {rise_time:.2f} s")
        # print(f"Overshoot: {overshoot:.2f} [-]")
        # print(f"Settling Time: {settling_time:.2f} s")
        # print(f"Steady State Error: {ss_error:.2f} deg\n")

        ax_actuator.plot(t, np.rad2deg(alpha_desired), linestyle=style, linewidth=2, label=f'Desired (RPM={rpm_const:.0f})')
        ax_actuator.plot(t, np.rad2deg(alpha_actual), linestyle=style, linewidth=1.2, label=f'Actual (RPM={rpm_const:.0f})')

    ax_heading.axhline(y=np.rad2deg(psi_ref), color='red', linestyle='--', label='Reference')
    ax_heading.set_ylabel("Heading $\\psi$ [deg]")
    # ax_heading.set_title(f"Heading Setpoint Regulation for $\\psi_\\mathrm{{ref}} = {np.rad2deg(psi_ref):.1f}^\\circ$")
    ax_heading.legend(fontsize=16) # increase legend size
    ax_heading.grid(True)

    ax_actuator.set_xlabel("Time [s]")
    ax_actuator.set_ylabel("Azimuth angle $\\alpha$ [deg]")
    # ax_actuator.set_title("Actuator Response for Different RPMs")
    ax_actuator.legend()
    ax_actuator.grid(True)

    fig_heading.tight_layout()
    fig_actuator.tight_layout()

    # Optional save paths
    path_heading = '/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures_final/heading_multiple_rpm.pdf'
    fig_heading.savefig(path_heading, dpi=300, bbox_inches='tight')
    # fig_heading.savefig("heading_response_vs_rpm.png", dpi=300)
    # fig_actuator.savefig("actuator_response_vs_rpm.png", dpi=300)

    plt.show()




def plot_sinusoidal_reference_response(dt, t_total, amplitude, frequency_hz,
                                       disturbance_list, rpm_const,
                                       plot=True,
                                       Kp=SailingControllerParams.K_p[1],
                                       Ki=SailingControllerParams.K_i[1],
                                       Kd=SailingControllerParams.K_d[1]):

    t_list = np.arange(0, t_total, dt)
    omega = 2 * np.pi * frequency_hz
    psi_ref_list = amplitude * np.sin(omega * t_list)

    linestyles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 2))]

    # Ideal response
    _, heading_list, _, _, _, alpha_desired, _, _, _, alpha_actual = simulate_dynamic_setpoint_regulation(
        dt, t_total, psi_ref_list, rpm_const,
        disturbance_body=[0, 0, 0],
        integral_anti_windup=True,
        Kp=Kp, Ki=Ki, Kd=Kd
    )

    if plot:
        plt.figure(figsize=(10, 6))
        plt.plot(t_list, np.rad2deg(heading_list), 'k-', label='Response', linewidth=2)
        plt.plot(t_list, np.rad2deg(psi_ref_list), 'r--', label='Reference', linewidth=1.5)

    for i, disturbance in enumerate(disturbance_list):
        style = linestyles[i % len(linestyles)]
        label = f"Disturbance Mz = {disturbance[2]}"

        _, disturbed_heading_list, *_ = simulate_dynamic_setpoint_regulation(
            dt, t_total, psi_ref_list, rpm_const,
            disturbance_body=disturbance,
            integral_anti_windup=True,
            Kp=Kp, Ki=Ki, Kd=Kd
        )

        if plot:
            plt.plot(t_list, np.rad2deg(disturbed_heading_list), linestyle=style, linewidth=2, label=label)

    if plot:
        plt.xlabel("Time [s]")
        plt.ylabel("Heading $\\psi$ [deg]")
        plt.title(f"Sinusoidal Tracking ($A$={np.rad2deg(amplitude):.1f}$^\circ$, $f$={frequency_hz:.3f} Hz)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(10, 6))
        plt.plot(t_list, np.rad2deg(alpha_desired), label='Desired Alpha', linewidth=2)
        plt.plot(t_list, np.rad2deg(alpha_actual), label='Actual Alpha', linewidth=1.5)
        plt.xlabel("Time [s]")
        plt.ylabel("Azimuth angle $\\alpha$ [deg]")
        plt.title("Actuator Response: Sinusoidal Tracking")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

def generate_bode_data(dt, amplitude_list, freq_range_hz, steady_state_cycles=3, poly_deg=4,
                                 freq_fit_01=0.4, freq_fit_06=0.3,
                                 Kp=SailingControllerParams.K_p[1],
                                 Ki=SailingControllerParams.K_i[1],
                                 Kd=SailingControllerParams.K_d[1],
                                 rpm_const=thruster_parameters.n_max):

    f_plot = np.logspace(np.log10(freq_range_hz[0]), np.log10(freq_range_hz[-1]), 200)
    cmap = plt.get_cmap('tab10')
    summary = []

    fig_mag = plt.figure(figsize=(10, 6))
    fig_phase = plt.figure(figsize=(10, 6))

    for i, amplitude in enumerate(amplitude_list):
        color = cmap(i % 10)
        results = []

        for freq in freq_range_hz:
            T = 1 / freq
            total_cycles = steady_state_cycles + 5
            t_total = total_cycles * T
            t_list = np.arange(0, t_total, dt)

            omega = 2 * np.pi * freq
            psi_ref_list = amplitude * np.sin(omega * t_list)

            _, heading_list, *_ = simulate_dynamic_setpoint_regulation(
                dt, t_total, psi_ref_list, rpm_const,
                disturbance_body=[0, 0, 0],
                Kp=Kp, Ki=Ki, Kd=Kd
            )

            samples_per_cycle = int(T / dt)
            start_idx = max(0, len(t_list) - steady_state_cycles * samples_per_cycle)
            t_ss = t_list[start_idx:]
            ref_ss = psi_ref_list[start_idx:]
            out_ss = heading_list[start_idx:]

            A_out = 0.5 * (np.max(out_ss) - np.min(out_ss))
            gain_db = 20 * np.log10(A_out / amplitude) if A_out > 0 else -np.inf

            ref_peaks, _ = find_peaks(ref_ss)
            out_peaks, _ = find_peaks(out_ss)

            if len(ref_peaks) > 0 and len(out_peaks) > 0:
                ref_peak_time = t_ss[ref_peaks[-2]]
                
                # Find output peak closest to the reference peak in time
                closest_out_peak = min(out_peaks, key=lambda p: abs(t_ss[p] - ref_peak_time))
                out_peak_time = t_ss[closest_out_peak]
                
                time_lag = out_peak_time - ref_peak_time
                phase_deg = -360.0 * time_lag / T
            else:
                phase_deg = np.nan


            results.append((freq, gain_db, phase_deg))

        freqs, gains_db, phases = zip(*results)
        freqs = np.array(freqs)
        gains_db = np.array(gains_db)
        phases = np.array(phases)
        wrapped_deg = phases.copy()

        if np.isclose(amplitude, np.deg2rad(10)):
            freq_fit_limit = freq_fit_01
            wrapped_deg[0] = 0
        elif np.isclose(amplitude, np.deg2rad(90)):
            freq_fit_limit = freq_fit_06
        else:
            freq_fit_limit = freq_range_hz[-1]

        fit_mask = freqs <= freq_fit_limit
        f_plot_fit = f_plot[f_plot <= freq_fit_limit]

        # --- Magnitude Fitting ---
        fig_mag.gca().semilogx(freqs, gains_db, 'o', color=color, label=f'A={np.rad2deg(amplitude):.1f} deg')
        valid_mag = ~np.isnan(gains_db)
        fit_mag = fit_mask & valid_mag

        if np.sum(fit_mag) > poly_deg:
            x = freqs[fit_mag]
            y = gains_db[fit_mag]
            x0, y0 = x[0], y[0]
            x1, y1 = x[1], y[1]
            x_shifted = x - x0
            y_shifted = y - y0
            A = np.vander(x_shifted, N=poly_deg + 1)[:, :-2]
            A = np.hstack((A, np.column_stack([np.ones_like(x_shifted), x_shifted])))
            fixed_A = A[2:]
            fixed_b = y_shifted[2:]
            coeffs_free = la.lstsq(fixed_A[:, :-2], fixed_b - fixed_A[:, -2:] @ np.array([y0, (y1 - y0)/(x1 - x0)]), rcond=None)[0]
            coeffs = np.concatenate([coeffs_free, [y0, (y1 - y0)/(x1 - x0)]])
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

            try:
                log_f = np.log10(freqs[fit_mag])
                slope, _ = np.polyfit(log_f, gains_db[fit_mag], deg=1)
                rolloff_db_per_dec = slope
            except:
                rolloff_db_per_dec = np.nan

            summary.append({
                'A_deg': np.rad2deg(amplitude),
                'BW_Hz': f_bw,
                'Phase_at_BW_deg': phase_at_bw,
                'RollOff_dB_per_dec': rolloff_db_per_dec
            })

        # --- Phase Fitting ---
        fig_phase.gca().semilogx(freqs, wrapped_deg, 'o', color=color, label=f'A={np.rad2deg(amplitude):.1f} deg')
        valid_phase = ~np.isnan(wrapped_deg)
        fit_phase = fit_mask & valid_phase

        if np.sum(fit_phase) > poly_deg:
            x = freqs[fit_phase]
            y = wrapped_deg[fit_phase]
            x0, y0 = x[0], y[0]
            x1, y1 = x[1], y[1]
            x_shifted = x - x0
            y_shifted = y - y0
            A = np.vander(x_shifted, N=poly_deg + 1)[:, :-2]
            A = np.hstack((A, np.column_stack([np.ones_like(x_shifted), x_shifted])))
            fixed_A = A[2:]
            fixed_b = y_shifted[2:]
            coeffs_free = la.lstsq(fixed_A[:, :-2], fixed_b - fixed_A[:, -2:] @ np.array([y0, (y1 - y0)/(x1 - x0)]), rcond=None)[0]
            coeffs = np.concatenate([coeffs_free, [y0, (y1 - y0)/(x1 - x0)]])
            x_plot_shifted = f_plot_fit - x0
            A_plot = np.vander(x_plot_shifted, N=poly_deg + 1)[:, :-2]
            A_plot = np.hstack((A_plot, np.column_stack([np.ones_like(x_plot_shifted), x_plot_shifted])))
            phase_fit = A_plot @ coeffs
            fig_phase.gca().semilogx(f_plot_fit, phase_fit, '--', color=color)

    fig_mag.gca().axhline(-3, color='k', linestyle='--')
    fig_mag.gca().grid(True, which='both')
    fig_mag.supxlabel("Frequency [Hz]")
    fig_mag.supylabel("Gain [dB]")
    fig_mag.suptitle("Heading Controller Bode Magnitude")
    fig_mag.legend()
    fig_mag.tight_layout()

    fig_phase.gca().grid(True, which='both')
    fig_phase.supxlabel("Frequency [Hz]")
    fig_phase.supylabel("Phase Lag [deg]")
    fig_phase.suptitle("Heading Controller Bode Phase")
    fig_phase.legend()
    fig_phase.tight_layout()

    path_mag = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/heading_bode_magnitude.png'
    path_phase = '/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller.py/figures/heading_bode_phase.png'
    fig_mag.savefig(path_mag, dpi=300)
    fig_phase.savefig(path_phase, dpi=300)

    plt.show()
    return summary


if __name__ == "__main__":
    dt = simpar.dt
    t_total = 150
    psi_ref = np.deg2rad(10)
    rpm_const = thruster_parameters.n_max
    # rpm_const = 500
    disturbance_list = [
        [0, 0, 0],
        [0, 0, -0.4],
        [0, 0 , 0.4]
    ]
    disturbance_list = [[0,0,0]]

    Kp = SailingControllerParams.K_p[1]
    Ki = SailingControllerParams.K_i[1]
    Kd = SailingControllerParams.K_d[1]
    Ki = 0

    # Kp = -2
    # Ki = -0.02
    # Ki = 0
    # Kd = -6

    # print(Kp, Ki, Kd)

    plot_single_setpoint(dt, t_total, psi_ref, rpm_const, disturbance_list, integral_antiwindup=True, Kp=Kp, Ki=Ki, Kd=Kd)
    rpm_list = [50, 100, 200, 300, thruster_parameters.n_max]
    plot_rpm_setpoint_response(dt, t_total, psi_ref, rpm_list, [0, 0 ,0], Kp=Kp, Ki=Ki, Kd=Kd)

    # psi_ref_list = [np.deg2rad(10), np.deg2rad(45), np.deg2rad(90), np.deg2rad(135)]
    # plot_multiple_heading_setpoints(dt, t_total, psi_ref_list, rpm_const, disturbance_body=[0, 0, 0], Kp=Kp, Ki=Ki, Kd=Kd)

    # # # sinusoidal reference response
    amplitude = np.deg2rad(90)
    frequency_hz = 0.164 # bandwidth for amp=10 deg
    frequency_hz = 10**-3
    disturbance_list = [[0,0,0]]
    # plot_sinusoidal_reference_response(dt, t_total, amplitude, frequency_hz, disturbance_list, rpm_const, plot=True, Kp=Kp, Ki=Ki, Kd=Kd)

    # Bode plot
    amplitude_list = [np.deg2rad(10), np.deg2rad(90)]
    freq_range_hz = np.logspace(-3, 0, 50)
    # generate_bode_data(dt, amplitude_list, freq_range_hz, steady_state_cycles=3, poly_deg=6, freq_fit_01=0.3, freq_fit_06=0.3, Kp=Kp, Ki=Ki, Kd=Kd, rpm_const=rpm_const)

    # list = [0.45, 0.16, 0.048, 0.029] # crossovers for different amplitudes
    # ampl = [1, 10, 90, 180]

    # plt.plot(ampl, list)
    # plt.show()