import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point, Polygon

import sys
import os

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)

## IMPORTS
# import simulation params
from simulation.metrics import ControllerMetrics
from simulation.params import simpar
# import plotting
from simulation.plotting import plot_interactive_simulation, plot_simulation_results
# import path planning module
from planning.generate_trajectory import TrajectoryGeneration
# import guidance modules
from guidance.controller_selection import ControllerSelection
from guidance.line_of_sight import LineOfSightGuidance
from guidance.params import ControllerSelectionParams, LineOfSightParams, LPFilterParams
from guidance.low_pass_filter import LPFilter

# import models
from models.ship_models.maneuvering_3dof_model import ManeuveringModel3DOF
from models.ship_models.thruster_model import Thruster
from models.disturbance_models.disturbance_force_transformer import DisturbanceForceTransformer
from models.disturbance_models.wind_model import WindModel, WindSensor, WindObserver
from models.disturbance_models.params import WindModelParams, WindSensorParams, WindObserverParams
from models.ship_models.params import dave_parameters, thruster_parameters

# import controllers
from controllers.sailing_controller import SailingController
from controllers.dynamic_positioning_controller import DPController
from controllers.thrust_allocation import ThrustAllocationController
from controllers.params import SailingControllerParams, DPControllerParams

import numpy as np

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

def _ensure_ned_current(v_current):
    """
    Accepts scalar, list/tuple/array.
    Returns a float64 np.array of shape (3,) interpreted as [u, v, r] in NED.
    - scalar x  -> [x, 0, 0]
    - length-2  -> [u, v, 0]
    - length-3  -> [u, v, r]
    """
    if np.isscalar(v_current):
        return np.array([float(v_current), 0.0, 0.0], dtype=float)
    arr = np.asarray(v_current, dtype=float).ravel()
    if arr.size == 2:
        return np.array([arr[0], arr[1], 0.0], dtype=float)
    if arr.size == 3:
        return arr.astype(float)
    raise ValueError("v_current must be scalar or a sequence of length 2 or 3 (interpreted as [u, v, r]).")


def run_position_keeping_simulation(
    disturbance_ned,
    v_current,
    current_direction,          # kept for API compatibility; not used in this variant
    v_wind_avg,
    beta_wind_avg,
    constant_wind=True,
    desired_pose=(0.0, 0.0, 0.0),
    settle_time=500.0,
    t_total=500.0,
    dt=None,
    use_lp_filter=False
):
    # ----- Parameters / defaults -----
    if dt is None:
        dt = simpar.dt
    if t_total is None:
        t_total = simpar.t_total

    pos_tol = 0.50
    psi_tol = np.deg2rad(10.0)
    settle_steps = int(np.round(settle_time / dt))

    simulation = {
        'metadata': {'dt': dt, 'duration': t_total},
        'results': {
            'mission_success': None,
            'time_to_within_tolerance': None,
            'time_series': [],
            'states': {'body_velocities': [], 'ned_velocities': [], 'ned_positions': []},
            'tau': {'control': [], 'control_desired': [], 'disturbance': [], 'disturbance_ned': [], 'drag': []},
            'disturbances': {'wind': {'v_wind': [], 'beta_wind': [], 'v_wind_meas': [], 'beta_wind_meas': [],
                                      'v_wind_obs': [], 'beta_wind_obs': []}},
            'reference_waypoints': [],
            'controller_type': [],
            'max_errors': {'pos': 0.0, 'psi': 0.0}
        }
    }

    # ----- Instantiate models -----
    init_body_velocities = [0.0, 0.0, 0.0]
    init_ned_position = [desired_pose[0], desired_pose[1], desired_pose[2]]

    vessel = ManeuveringModel3DOF(dave_parameters, states_init=init_body_velocities, ned_position_init=init_ned_position)
    thruster_ps = Thruster(thruster_parameters, 'portside', np.array([0.0, 0.0]))
    thruster_sb = Thruster(thruster_parameters, 'starboard', np.array([0.0, 0.0]))

    disturbance_model = DisturbanceForceTransformer()
    wind_model = WindModel(dt, dave_parameters, WindModelParams())
    wind_sensor = WindSensor(WindSensorParams())
    wind_observer = WindObserver(dt, WindObserverParams())

    dp_controller = DPController(dt, DPControllerParams())
    thrust_allocator = ThrustAllocationController(thruster_parameters)

    lp_filter = None
    if use_lp_filter:
        from guidance.low_pass_filter import LPFilter
        lp_filter = LPFilter(dt, np.array([desired_pose[0], desired_pose[1], desired_pose[2]]), LPFilterParams())

    desired_waypoint_full = np.array([desired_pose[0], desired_pose[1], desired_pose[2], 0.0], dtype=float)

    # Ensure NED current is a proper 3-vector
    v_current_ned = _ensure_ned_current(v_current)

    tau_external_ned_const = np.array(disturbance_ned, dtype=float)

    mission_success = True
    t_steps = int(np.floor(t_total / dt))

    for k in range(t_steps + 1):
        t = k * dt
        pose_ned = vessel.ned_states.state_vector_positions  # [N, E, psi]

        # Disturbance: external + wind
        tau_disturbance_ned = tau_external_ned_const.copy()
        tau_disturbance_body = disturbance_model.transform_to_body_frame(tau_disturbance_ned, pose_ned[2])

        v_wind = v_wind_avg
        beta_wind = beta_wind_avg  # radians

        wind_force_body, wind_force_ned, v_wind_true, beta_wind_true = wind_model.wind_force(
            v_wind, beta_wind, vessel.body_states.state_vector, pose_ned
        )
        tau_disturbance_body += wind_force_body

        v_wind_meas, beta_wind_meas = wind_sensor.measure_wind(v_wind_true, beta_wind_true)
        v_wind_obs, beta_wind_obs = wind_observer.get_wind_states(v_wind_meas, beta_wind_meas)
        tau_wind_obs_body, _, _, _ = wind_model.wind_force(
            v_wind_obs, beta_wind_obs, vessel.body_states.state_vector, pose_ned, simulate_gust=False
        )

        v_current_body = disturbance_model.transform_to_body_frame(v_current_ned, pose_ned[2])

        if lp_filter is not None:
            ref_pose = lp_filter.simulate_timestep(desired_waypoint_full[:-1])
            desired_waypoint = np.array([ref_pose[0], ref_pose[1], ref_pose[2], 0.0])
        else:
            desired_waypoint = desired_waypoint_full

        tau_control_des = dp_controller.compute_control(vessel, desired_waypoint)
        tau_control_des -= tau_wind_obs_body

        alpha_ps, rpm_ps, alpha_sb, rpm_sb = thrust_allocator.allocate_thrust(
            tau_control_des[0], tau_control_des[1], tau_control_des[2]
        )
        tau_ps = thruster_ps.simulate_timestep(dt, rpm_ps, alpha_ps)
        tau_sb = thruster_sb.simulate_timestep(dt, rpm_sb, alpha_sb)
        tau_control = tau_ps + tau_sb

        vessel.simulate_timestep(dt, tau_control, tau_disturbance_body, v_curr_body=v_current_body)

        # Errors and success condition
        pos_err = np.linalg.norm(np.array(pose_ned[:2]) - np.array(desired_pose[:2]))
        psi_err = np.arctan2(np.sin(desired_pose[2] - pose_ned[2]), np.cos(desired_pose[2] - pose_ned[2]))

        simulation['results']['max_errors']['pos'] = max(simulation['results']['max_errors']['pos'], float(pos_err))
        simulation['results']['max_errors']['psi'] = max(simulation['results']['max_errors']['psi'], float(abs(psi_err)))

        if (pos_err > pos_tol) or (abs(psi_err) > psi_tol):
            mission_success = False
            break
        # if (pos_err <= pos_tol) and (abs(psi_err) <= psi_tol):
        #     mission_success = True
        #     simulation['results']['time_to_within_tolerance'] = t
        #     break

        # Store
        simulation['results']['time_series'].append(t)
        simulation['results']['states']['body_velocities'].append(vessel.body_states.state_vector.copy())
        simulation['results']['states']['ned_velocities'].append(vessel.ned_states.state_vector_velocities.copy())
        simulation['results']['states']['ned_positions'].append(pose_ned.copy())

        simulation['results']['tau']['control'].append(tau_control.copy())
        simulation['results']['tau']['control_desired'].append(tau_control_des.copy())
        simulation['results']['tau']['disturbance'].append(tau_disturbance_body.copy())
        simulation['results']['tau']['disturbance_ned'].append(tau_disturbance_ned.copy())
        simulation['results']['tau']['drag'].append(
            vessel.get_drag_forces(vessel.body_states.u, vessel.body_states.v, vessel.body_states.r)
        )

        simulation['results']['disturbances']['wind']['v_wind'].append(float(v_wind_true))
        simulation['results']['disturbances']['wind']['beta_wind'].append(float(beta_wind_true))
        simulation['results']['disturbances']['wind']['v_wind_meas'].append(float(v_wind_meas))
        simulation['results']['disturbances']['wind']['beta_wind_meas'].append(float(beta_wind_meas))
        simulation['results']['disturbances']['wind']['v_wind_obs'].append(float(v_wind_obs))
        simulation['results']['disturbances']['wind']['beta_wind_obs'].append(float(beta_wind_obs))

        simulation['results']['reference_waypoints'].append(desired_waypoint.copy())
        simulation['results']['controller_type'].append('dynamic_positioning')

    simulation['results']['mission_success'] = bool(mission_success)
    return simulation



def generate_capability_plot(
    wind_speeds,
    wind_directions_deg,
    disturbance_ned,
    v_current,
    current_direction,
    constant_wind=False,
    settle_time=500.0,
    save_dir="/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/dynamic_positioning/figures_final",
    filename="dp_capability_plot_wind.pdf"
):
    """
    DP capability plot (wind disturbance) with the same visual layout as
    `generate_sailing_capability_plot`.

    - Uses run_position_keeping_simulation() for position-keeping success.
    - Success if the vessel returns within tolerance inside `settle_time`
      (as defined in run_position_keeping_simulation).
    """
    wind_directions_rad = np.deg2rad(wind_directions_deg)
    successful, failed = [], []

    for speed in wind_speeds:
        for direction_rad in wind_directions_rad:
            try:
                sim = run_position_keeping_simulation(
                    disturbance_ned=disturbance_ned,
                    v_current=v_current,
                    current_direction=current_direction,
                    v_wind_avg=speed,
                    beta_wind_avg=direction_rad,
                    constant_wind=constant_wind,
                    desired_pose=(0.0, 0.0, 0.0),
                    settle_time=settle_time
                )
                if sim['results']['mission_success']:
                    successful.append((speed, direction_rad))
                else:
                    print(f"❌ Failed at wind = {speed} m/s, direction = {np.rad2deg(direction_rad)}°")
                    failed.append((speed, direction_rad))
            except Exception as e:
                print(f"Simulation failed for wind speed {speed} m/s and direction {np.rad2deg(direction_rad)} deg: {e}")
                failed.append((speed, direction_rad))

    # --- Plot (layout cloned from generate_sailing_capability_plot) ---
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, polar=True)

    success_by_direction = {}
    for mag, direction in successful:
        if direction not in success_by_direction or mag > success_by_direction[direction]:
            success_by_direction[direction] = mag

    if success_by_direction:
        # Sort and close curve
        sorted_dirs = sorted(success_by_direction.keys())
        sorted_mags = [success_by_direction[d] for d in sorted_dirs]
        sorted_dirs.append(sorted_dirs[0])
        sorted_mags.append(sorted_mags[0])

        # Capability boundary and filled area
        ax.plot(sorted_dirs, sorted_mags, color='tab:blue', lw=2, label='Capability Boundary')
        ax.fill(sorted_dirs, sorted_mags, color='tab:blue', alpha=0.6, label='Successful Area')

        # Inward annotation (same as sailing plot: offset = 2.5 and fontsize=16)
        for direction, mag in zip(sorted_dirs[:-1], sorted_mags[:-1]):
            offset = 1.0
            ax.text(direction, max(mag + offset, 0.0), f"{mag:.1f} m/s",
                    fontsize=16, ha='center', va='bottom')
    else:
        # No successes: keep the same visual style; show failed points for diagnostics
        if failed:
            dirs_f = [d for _, d in failed]
            mags_f = [m for m, _ in failed]
            ax.scatter(dirs_f, mags_f, s=16, alpha=0.7, label="Failed")

    # Polar layout to match sailing plot
    # (Title intentionally omitted to match the commented-out title in the sailing function)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(135)
    ax.tick_params(axis='x', labelsize=14)   # increase angle label font size

    ax.set_rlim(0, max(wind_speeds))         # radial limits
    ax.set_yticklabels([])                   # hide numeric radial labels
    ax.yaxis.grid(False)                     # disable radial grid lines

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = "/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/dynamic_positioning/figures_final/DP_capability.pdf"
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_metrics(simulation):

    cross_track = ControllerMetrics().cross_track_error(simulation['results']['desired_trajectory'], simulation['results']['states']['ned_positions'])
    ref_waypoints = np.array(simulation['results']['reference_waypoints'])
    speed_error = ControllerMetrics().speed_error(ref_waypoints[:, -1], simulation['results']['states']['body_velocities'], simulation)
    heading_error = ControllerMetrics().heading_error(simulation['results']['reference_waypoints'], simulation['results']['states']['ned_positions'])
    power_actuators, total_actuator_energy = ControllerMetrics().total_energy_actuators(simulation['results']['tau']['control'], simulation['results']['states']['body_velocities'], simpar.dt)
    power_drag, total_drag_energy = ControllerMetrics().total_energy_drag(simulation['results']['tau']['drag'], simulation['results']['states']['body_velocities'], simpar.dt)

    rmse_cross_track = ControllerMetrics().root_mean_square_error(cross_track)
    rmse_speed_error = ControllerMetrics().root_mean_square_error(speed_error)
    rmse_heading_error = ControllerMetrics().root_mean_square_error(heading_error)

    print('\n')
    print('Simulation Metrics:')
    print('----------------------------------')

    print(f'Total time to dock: {simulation["results"]["total_time"]} s')
    print(f'controller switching times: {simulation["results"]["switching_times"]}')
    print(f"RMSE Cross Track Error: {rmse_cross_track} m")
    print(f"RMSE Speed Error (sailing phase): {rmse_speed_error} m/s")
    print(f"RMSE Heading Error: {np.rad2deg(rmse_heading_error)} deg")

    print(f"Total Actuator Energy: {total_actuator_energy} J")
    print(f"Total Drag Energy: {total_drag_energy} J")

    vel_final = simulation['results']['states']['body_velocities'][-1]
    vel_final = np.linalg.norm(vel_final[:2])
    print(f"Final velocity at dock: {vel_final} m/s")
    heading_error_final = simulation['results']['desired_trajectory'][-1][2] - simulation['results']['states']['ned_positions'][-1][2]
    heading_error_final = np.arctan2(np.sin(heading_error_final), np.cos(heading_error_final)) # normalise heading error to [-pi, pi] and to shortest rotation direction
    print(f"Final heading error at dock: {np.rad2deg(heading_error_final)} deg")



# Define disturbance forces
# below are max disturbance forces for current dock-to-dock scenario (bottlencked by DP controller as has poor disturbance rejection)
# disturbance_ned = [0.0, -0.55, 0.0]  # [Fx, Fy, Mz] # somethign weird happens here (similar to x=-0.6), investiagte what happens...
# disturbance_ned = [0.0, 0.8, 0.0]  # [Fx, Fy, Mz]
# disturbance_ned = [0.8, 0.0, 0.0]  # [Fx, Fy, Mz]
# disturbance_ned = [-0.6, 0.0, 0.0]  # this one fails at beginning, maybe because initial backwards push causes more drag (hull shape)???
disturbance_ned = [0.0, 0.0, 0.0]  # [Fx, Fy, Mz]
v_current_ned = [0.0, 0.0, 0.0]  # [u, v, r]
# type = 'max_turn'
type = 'dock_to_dock'
# type = 'straight_line'

# v_wind = 3.3 # m/s # max for beta = 90
# v_wind = 3.9 # m/s # max for beta = -90
# v_wind = 3.2 # m/s # max for beta = 0
# v_wind = 3.0 # m/s # max for beta = 180
# beta_wind = 0 # outgoing wind direction (i.e. beta = 90 deg means wind going from negative y to positive y (west to east))
v_wind = 0
beta_wind = np.deg2rad(-90)
v_current = 0.0
# current_direction = np.pi # 0=current goes along trajectory, 180=current goes opposite to trajectory
current_direction = 0

undocking_wp_Factor = 6
approach_wp_factor = 3
velocity_slowdown_factor = 6

constant_wind = True # only used for dock-to-dock, if False, then wind only applied to segment startign after avoidance manuver and ending before the 2nd last turn to right
# simulation = run_simulation(disturbance_ned, v_current, current_direction, v_wind, beta_wind, constant_wind=constant_wind, type=type, undocking_wp_factor=undocking_wp_Factor, velocity_slowdown_factor=velocity_slowdown_factor, approach_wp_factor=approach_wp_factor)
# print(simulation["results"]["switching_times"])
# # plot_simulation_results(simulation)
# plot_metrics(simulation)
# plot_interactive_simulation(simulation)

wind_speeds = np.linspace(0, 16, 33)
# wind_speeds = np.linspace(0, 3, 4)
wind_directions_deg = np.array([-180, -135, -90, -45, 0, 45, 90, 135])
# wind_directions_deg = np.array([-180, -90, 0, 90, 180])
generate_capability_plot(wind_speeds, wind_directions_deg, disturbance_ned, v_current, current_direction, constant_wind=constant_wind)
