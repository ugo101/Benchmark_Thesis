## Script to analyse sailing controller performance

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
from simulation.params import simpar
from simulation.metrics import ControllerMetrics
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
import matplotlib as mpl

# ---- Clean style (scoped to this function) ----
mpl.rcParams.update(mpl.rcParamsDefault)
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.transparent'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['legend.title_fontsize'] = 14
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
def run_simulation(disturbance_ned, v_current, current_direction, v_wind_avg, beta_wind_avg, lookahead_distance = 2.0, constant_wind=False, type='dock_to_dock', undocking_wp_factor=3, approach_wp_factor=10, final_approach_wp_factor=3, init_ned_position=np.array([0.0, 0.0, 0.0])):
    if type == 'dock_to_dock':
        dock_to_dock = True
        max_turn = False
        straight_line = False
    elif type == 'max_turn':
        dock_to_dock = False
        max_turn = True
        straight_line = False
    elif type == 'straight_line':
        dock_to_dock = False
        max_turn = False
        straight_line = True
 
    mission_success = False # flag gets activated when arriving at dock without crashing
 
    
    ## Initialise simulation dictionary
    simulation = {
        'metadata': {
            'dt': simpar.dt,
            'duration': simpar.t_total
        },
 
        'results': {
            'mission_success': None,
            'switching_times': [], # time each time controller is switched (initial switch to dp, then to sailing, then back to dp) so 4 in total
            'total_time': None, # total time to reach dock/complete mission
            'time_series': [],
            'states': {
                'body_velocities': [],
                'ned_velocities': [],
                'ned_positions': []
            },
            'tau': {
                'control': [],
                'control_desired': [],
                'disturbance': [],
                'disturbance_ned': [],
                'drag': []
            },
            'disturbances': {
                'wind': {
                    'v_wind': [],
                    'beta_wind': [],
                    'v_wind_meas': [],
                    'beta_wind_meas': [],
                    'v_wind_obs': [],
                    'beta_wind_obs': []
                }
            },
            'actuator_states': {
                'desired': {
                    'portside': {
                        'angle': [],
                        'rpm': []
                    },
                    'starboard': {
                        'angle': [],
                        'rpm': []
                    }
                },
                'actual': {
                    'portside': {
                        'angle': [],
                        'rpm': []
                    },
                    'starboard': {
                        'angle': [],
                        'rpm': []
                    }
                }
            },
            'desired_trajectory': [], # the desired trajectory outputted from the trajecotry generation [[north, east, heading, velocity], ...]
            'safety_area': None, # the safety area polygon
            'undocking_wp_idx': None, # the waypoint index at which the vessel should undock
            'approach_wp_idx': None, # the waypoint index at which the vessel should switch to DP controller
            'final_approach_wp_idx': None, # the waypoint index at which the vessel should slow down
            'safety_area': None, # the safety area polygon
            'static_obstacle_position': None, # the position of the static obstacle [x, y, radius]
            'current_profile': [], # the current profile outputted from the trajectory generation [[u, v, r], ...]
            'wind_profile': [], # the wind profile outputted from the trajectory generation [[v_wind, beta_wind], ...]
            'reference_waypoints': [], # the reference waypoints outputted from the guidance model [[north, east, heading, velocity], ...]
            'controller_type': []
        }
    }
 
    ## Initialisation
    # generate dock to dock trajectory
    trajectory_generator = TrajectoryGeneration()
 
    if dock_to_dock:
 
        start_dock = [0, 0, 0]
        end_dock = [50, 20, np.pi/2]
        safety_factor_area = 3
        static_obstacle_pose = [25, -5, 2 * dave_parameters.L] # [x, y, radius]
        v_min = 0.05
        v_max = dave_parameters.u_max
        desired_trajectory, undocking_wp_idx, final_approach_wp_idx, approach_wp_idx, wind_profile, current_profile = trajectory_generator.generate_dock_to_dock_trajectory(start_dock, end_dock, v_min, v_max, static_obstacle_pose, undocking_wp_factor, approach_wp_factor, final_approach_wp_factor, v_wind=v_wind_avg, beta_wind=beta_wind_avg, v_current=v_current, beta_current=current_direction, constant_wind=constant_wind)
        static_obstacle_position = trajectory_generator.static_obstacle # [x, y, radius]
        # trajectory_generator.plot_trajectory()
        saftey_area = trajectory_generator.generate_safety_boundaries(desired_trajectory, safety_factor=safety_factor_area, safety_factor_dock=1)
        simulation['results']['desired_trajectory'] = desired_trajectory
        simulation['results']['safety_area'] = saftey_area
        simulation['results']['safety_area'] = saftey_area
        simulation['results']['undocking_wp_idx'] = undocking_wp_idx
        simulation['results']['approach_wp_idx'] = approach_wp_idx
        simulation['results']['final_approach_wp_idx'] = final_approach_wp_idx
        # trajectory_generator.plot_trajectory(desired_trajectory, plot_safety_polygon=True)
        # trajectory_generator.plot_velocity_profile(desired_trajectory)
        # trajectory_generator.plot_heading_profile(desired_trajectory)
        # trajectory_generator.plot_current_profile(desired_trajectory, current_profile)
        # trajectory_generator.plot_wind_profile(desired_trajectory, wind_profile)
 
        
 
    if max_turn:
        # find min turning radius (based on max surge speed)
        R_min = dave_parameters.u_max / (dave_parameters.r_max * 0.8) # make radius slsightly larger than theoretical min to ensure feasible trajectory
        velocity_const = dave_parameters.u_max
        desired_trajectory, wind_profile, current_profile = trajectory_generator.generate_max_turn_trajectory(velocity_const, R_min, v_wind = v_wind_avg, beta_wind = beta_wind_avg, v_current=v_current, current_direction=current_direction)
        static_obstacle_position = None
        simulation['results']['desired_trajectory'] = desired_trajectory
 
    if straight_line:
        start_dock = [0, 0, 0]
        end_dock = [100, 0, 0]
        desired_trajectory, wind_profile, current_profile = trajectory_generator.generate_straight_line_trajectory(start_dock, end_dock, v_wind = v_wind_avg, beta_wind = beta_wind_avg, v_current=v_current, current_direction=current_direction, velocity=dave_parameters.u_max)
        static_obstacle_position = None
        simulation['results']['desired_trajectory'] = desired_trajectory
 
    if straight_line or max_turn:
        undocking_wp_idx = None
        final_approach_wp_idx = None
        approach_wp_idx = None
 
    
 
    # Initialise models
    init_body_velocities = [0.0, 0.0, 0.0]
    # init_ned_position = [0, 0, 0] # [north, east, heading]
    vessel = ManeuveringModel3DOF(dave_parameters, states_init=init_body_velocities, ned_position_init=init_ned_position)
    # init_rpm_alpha = np.array([thruster_parameters.n_max, 0.0])
    init_rpm_alpha = np.array([600.0, 0.0])
    thruster_ps = Thruster(thruster_parameters, 'portside', init_rpm_alpha)
    thruster_sb = Thruster(thruster_parameters, 'starboard', init_rpm_alpha)
 
    disturbance_model = DisturbanceForceTransformer()
    # Initialise Disturbance model forces
    init_tau_disturbance_ned = disturbance_ned # [F_north, F_east, M_z] where M_z is positive for clockwise rotation
 
    wind_model = WindModel(simpar.dt, dave_parameters, WindModelParams())
    wind_sensor = WindSensor(WindSensorParams())
    wind_observer = WindObserver(simpar.dt, WindObserverParams())
 
    # Initialise guidance modules
    controller_selection = ControllerSelection(desired_trajectory, undocking_wp_idx, final_approach_wp_idx, type) # for the moment this is also used for DP waypoint selection, will be moved to seperate module later on
    los_params = LineOfSightParams()
    los_params.lookahead_distance = lookahead_distance
    line_of_sight = LineOfSightGuidance(desired_trajectory, final_approach_wp_idx, los_params)
    lp_filter = None
 
    # Initialise controllers
    sailing_controller = SailingController(simpar.dt, SailingControllerParams(), dave_parameters, thruster_parameters)
    dp_controller = DPController(simpar.dt, DPControllerParams())
    thrust_allocator = ThrustAllocationController(thruster_parameters)
 
    time_to_dock = None
 
    controller_type_prev = None # used to find when switch to sailign or back to DP
 
    for t in np.arange(0.0, simpar.t_total + simpar.dt, simpar.dt):
        # get current pose
        current_pose = vessel.ned_states.state_vector_positions
        # use controller slection logic only for dock to dock maneuver
        if dock_to_dock:
            controller_type, waypoint_idx, phase = controller_selection.get_controller_type(current_pose) # for moment, use waypoint idx to get ref waypoitn for dp controller
        if max_turn or straight_line:
            controller_type, waypoint_idx, phase = controller_selection.get_controller_type(current_pose)
            controller_type = 'sailing'
 
        # check if controller type has changed
        if controller_type != controller_type_prev and t > 0:
            simulation['results']['switching_times'].append(t)
            # print(f'Controller changed from {controller_type_prev} to {controller_type} at time: {t}')
        
        # Constant forces
        tau_disturbance_ned = init_tau_disturbance_ned # constant disturbance
        tau_disturbance_body = disturbance_model.transform_to_body_frame(tau_disturbance_ned, current_pose[2])
 
        # get wind vel and beta at closest wp to projected vessel position
        v_wind_avg, beta_wind_avg = wind_profile[waypoint_idx]
    
        v_current_ned = current_profile[waypoint_idx]
        # Wind forces
        wind_force_body, wind_force_ned, v_wind, beta_wind = wind_model.wind_force(v_wind_avg, beta_wind_avg, vessel.body_states.state_vector, vessel.ned_states.state_vector_positions)
        # add wind force to disturbance forces
        tau_disturbance_ned += wind_force_ned
        tau_disturbance_body += wind_force_body
        
        # simulate wind sensor and observer
        v_wind_meas, beta_wind_meas = wind_sensor.measure_wind(v_wind, beta_wind)
        v_wind_obs, beta_wind_obs = wind_observer.get_wind_states(v_wind_meas, beta_wind_meas)
 
        tau_wind_obs_body, _, _, _ = wind_model.wind_force(v_wind_obs, beta_wind_obs, vessel.body_states.state_vector, vessel.ned_states.state_vector_positions, simulate_gust=False)
 
        # Current velocity in body frame (not modelled as force, just use relative velocity)
        v_current_body = disturbance_model.transform_to_body_frame(v_current_ned, current_pose[2])
 
        if controller_type == 'dynamic_positioning':
            if lp_filter is None:
                # initialise lp filter
                init_lp = desired_trajectory[approach_wp_idx]
                if phase == 'undocking':
                    # initial undocking, set equal to initial dock
                    init_lp = desired_trajectory[0]
                if phase == 'approach':
                    # use approach wp position BUT vessel heading (if use vessel position will have an initial 'pull back' effect)
                    init_lp = desired_trajectory[final_approach_wp_idx]
                    init_lp[2] = current_pose[2] # set heading to current vessel heading
 
                lp_filter = LPFilter(simpar.dt, init_lp, LPFilterParams())
            desired_waypoint = desired_trajectory[waypoint_idx]
            # for initial undocking, make lp filter heading go from init dock to undocking wp
            if phase == 'undocking':
                desired_waypoint[2] = desired_trajectory[undocking_wp_idx][2]
            # for final approach phase, always align heading with final dock heading.
            if phase == 'approach':
                desired_waypoint[2] = desired_trajectory[-1][2]
 
            desired_waypoint = lp_filter.simulate_timestep(desired_waypoint[:-1]) # exclude velocity from desired waypoint
            # re-append velocity to desired waypoint
            desired_waypoint = np.append(desired_waypoint, desired_trajectory[waypoint_idx][3])
 
            tau_control_des = dp_controller.compute_control(vessel, desired_waypoint)
            # add wind in FF (want to counteract force due to wind so subtract)
            # simulate sensor noise
 
            tau_control_des -= tau_wind_obs_body
            alpha_ps, rpm_ps, alpha_sb, rpm_sb = thrust_allocator.allocate_thrust(tau_control_des[0], tau_control_des[1], tau_control_des[2])
 
 
        elif controller_type == 'sailing':
            # reset dp controller integral terms when switching to sailing (this leads to much longer docking time as has to build up again at final dockign phase)
            dp_controller.error_sum = np.array([0.0, 0.0, 0.0])
            desired_waypoint = line_of_sight.get_reference_waypoint(current_pose)
            rpm, alpha, tau_control_des = sailing_controller.compute_control(vessel, desired_waypoint)
            alpha_ps, rpm_ps, alpha_sb, rpm_sb = [alpha, rpm, alpha, rpm]
 
            # set lp filter to None, to reset for next docking phase
            lp_filter = None
 
        controller_type_prev = controller_type
 
        # Simulate Thrusters
        tau_ps = thruster_ps.simulate_timestep(simpar.dt, rpm_ps, alpha_ps)
        tau_sb = thruster_sb.simulate_timestep(simpar.dt, rpm_sb, alpha_sb)
        tau_control = tau_ps + tau_sb
        vessel.simulate_timestep(simpar.dt, tau_control, tau_disturbance_body, v_curr_body=v_current_body)
 
        # Check if vessel has docked
        if dock_to_dock:
            # compute distance and heading error to final dock wp aswell as approach velocity
            dist_error = np.linalg.norm(np.array(vessel.ned_states.state_vector_positions[:2]) - np.array(end_dock[:2]))
            heading_error = np.arctan2(np.sin(end_dock[2] - vessel.ned_states.state_vector_positions[2]), np.cos(end_dock[2] - vessel.ned_states.state_vector_positions[2]))# normalise heading error to [-pi, pi] and to shortest rotation direction
            velocity = np.linalg.norm(vessel.body_states.state_vector[:2])
 
            # check if vessel exits safety area
            vessel_pose_point = Point(vessel.ned_states.state_vector_positions[:2])
            if not saftey_area.contains(vessel_pose_point):
                print('Exited Safety Area')
                mission_success = False
                break
 
            # check if vessel enters static obstacle avoidance circle
            if np.linalg.norm(np.array(vessel.ned_states.state_vector_positions[:2]) - np.array(static_obstacle_position[:2])) < static_obstacle_position[2]:
                print('Entered Static Obstacle Avoidance Circle')
                mission_success = False
                break
 
 
            if np.abs(dist_error) < 0.3 and np.abs(heading_error) < np.deg2rad(10) and np.abs(velocity) > 0.1:
                print('Overshoot at final dock!!')
                mission_success = False
                break
 
            if np.abs(dist_error) < 0.3 and np.abs(heading_error) < np.deg2rad(10) and np.abs(velocity) < 0.1 and time_to_dock is None:
                time_to_dock = t
                mission_success = True
                simulation['results']['total_time'] = time_to_dock
                print(f"Dock reached at time: {time_to_dock}")
                break
 
            if np.abs(dist_error) < 0.3: # arrived at dock, check velocity and heading
                if np.abs(heading_error) < np.deg2rad(10) and np.abs(velocity) < 0.1:
                    time_to_dock = t
                    mission_success = True
                    simulation['results']['total_time'] = time_to_dock
                    print('Dock reached at time: ', t)
                    break

                elif np.abs(heading_error) < np.deg2rad(10) and np.abs(velocity) > 0.1:
                    print('Overshoot at final dock, velocity too high!!')
                    mission_success = False
                    break

                elif np.abs(heading_error) > np.deg2rad(10) and np.abs(velocity) < 0.1:
                    print('Overshoot at final dock, heading error too high!!')
                    mission_success = False
                    break
            
 
        elif max_turn or straight_line:
            # end when reached last waypoint
            dist_error = np.linalg.norm(np.array(vessel.ned_states.state_vector_positions[:2]) - np.array(desired_trajectory[-1, :2]))
            if np.abs(dist_error) < 4: # larger threshold as LOS guidance is not perfect
                mission_success = True
                break
 
        # Store results
        simulation['results']['time_series'].append(t)
        simulation['results']['states']['body_velocities'].append(vessel.body_states.state_vector)
        simulation['results']['states']['ned_velocities'].append(vessel.ned_states.state_vector_velocities)
        simulation['results']['states']['ned_positions'].append(vessel.ned_states.state_vector_positions)
        simulation['results']['tau']['control'].append(tau_control)
        simulation['results']['tau']['control_desired'].append(tau_control_des)
        simulation['results']['tau']['disturbance'].append(tau_disturbance_body)
        simulation['results']['tau']['disturbance_ned'].append(tau_disturbance_ned)
        simulation['results']['tau']['drag'].append(vessel.get_drag_forces(vessel.body_states.u, vessel.body_states.v, vessel.body_states.r))
        simulation['results']['disturbances']['wind']['v_wind'].append(v_wind)
        simulation['results']['disturbances']['wind']['beta_wind'].append(beta_wind)
        simulation['results']['disturbances']['wind']['v_wind_meas'].append(v_wind_meas)
        simulation['results']['disturbances']['wind']['beta_wind_meas'].append(beta_wind_meas)
        simulation['results']['disturbances']['wind']['v_wind_obs'].append(v_wind_obs)
        simulation['results']['disturbances']['wind']['beta_wind_obs'].append(beta_wind_obs)
        simulation['results']['reference_waypoints'].append(desired_waypoint)
        simulation['results']['controller_type'].append(controller_type)
        # desired and actual actuator states
        simulation['results']['actuator_states']['desired']['portside']['angle'].append(alpha_ps)
        simulation['results']['actuator_states']['desired']['portside']['rpm'].append(rpm_ps)
        simulation['results']['actuator_states']['desired']['starboard']['angle'].append(alpha_sb)
        simulation['results']['actuator_states']['desired']['starboard']['rpm'].append(rpm_sb)
        simulation['results']['actuator_states']['actual']['portside']['angle'].append(thruster_ps.alpha)
        simulation['results']['actuator_states']['actual']['portside']['rpm'].append(thruster_ps.rpm)
        simulation['results']['actuator_states']['actual']['starboard']['angle'].append(thruster_sb.alpha)
        simulation['results']['actuator_states']['actual']['starboard']['rpm'].append(thruster_sb.rpm)
 
    simulation['results']['mission_success'] = mission_success
    simulation['results']['static_obstacle_position'] = static_obstacle_position
    simulation['results']['current_profile'] = current_profile
    simulation['results']['wind_profile'] = wind_profile
    return simulation

def plot_multiple_los_distances(disturbance_ned, v_current, current_direction, v_wind, beta_wind, los_distance_list, type='dock_to_dock', constant_wind=False):
    plt.figure(figsize=(8, 6))
    ax = plt.gca()

     # Run once for the desired trajectory and static obstacle
    ref_sim = run_simulation(
        disturbance_ned, v_current, current_direction,
        v_wind, beta_wind, constant_wind=constant_wind,
        type=type, lookahead_distance=los_distance_list[0]
    )
    desired_trajectory = np.array(ref_sim['results']['desired_trajectory'])
    plt.plot(desired_trajectory[:, 1], desired_trajectory[:, 0], color='k', label='Desired Trajectory', linewidth=2)

    static_obstacle_position = ref_sim['results']['static_obstacle_position']

    for los_distance in los_distance_list:
        print(f'Running simulation for LOS distance: {los_distance} m')
        simulation = run_simulation(
            disturbance_ned, 
            v_current, 
            current_direction, 
            v_wind, 
            beta_wind, 
            constant_wind=constant_wind, 
            type=type, 
            lookahead_distance=los_distance
        )

        ned_positions = np.array(simulation['results']['states']['ned_positions'])  # [x, y, psi]
        north_positions = ned_positions[:, 0]
        east_positions = ned_positions[:, 1]

        ax.plot(east_positions, north_positions, label=f'LOS {los_distance} m', linewidth=3)

    # Static obstacle (only shown once, if present)
    if static_obstacle_position is not None:
        circle = plt.Circle([static_obstacle_position[1], static_obstacle_position[0]], static_obstacle_position[2], color='red', fill=True, label='Static Obstacle')
        ax.add_artist(circle)

    plt.xlabel('East Position (m)')
    plt.ylabel('North Position (m)')
    # plt.title('Trajectories for Different LOS Distances')
    plt.grid(True)
    plt.axis('equal')
    plt.legend(fontsize=16)
    plt.tight_layout()
    path = os.path.abspath("/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures_final/multiple_los_distances.pdf")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show()

def generate_sailing_capability_plot(disturbance_type, current_speeds, current_directions, wind_speeds, wind_directions, undocking_wp_factor, slowdown_wp_factor, approach_wp_factor, constant_wind=True):
    """
    Generate a capability polar plot showing successful vs. failed missions
    for different wind or current directions and magnitudes.
    """

    successful = []
    failed = []

    if disturbance_type == 'wind':
        magnitude_list = wind_speeds
        direction_list = wind_directions
    elif disturbance_type == 'current':
        magnitude_list = current_speeds
        direction_list = current_directions
    else:
        raise ValueError("disturbance_type must be either 'wind' or 'current'")

    for mag in magnitude_list:
        for direction in direction_list:

            if disturbance_type == 'wind':
                disturbance_ned = [0.0, 0.0, 0.0]
                v_current = 0.0
                current_direction = 0.0
                v_wind_avg = mag
                beta_wind_avg = direction

            elif disturbance_type == 'current':
                disturbance_ned = [0.0, 0.0, 0.0]
                v_current = mag
                current_direction = direction
                v_wind_avg = 0.0
                beta_wind_avg = 0.0

            simulation = run_simulation(
                disturbance_ned=disturbance_ned,
                v_current=v_current,
                current_direction=current_direction,
                v_wind_avg=v_wind_avg,
                beta_wind_avg=beta_wind_avg,
                constant_wind=constant_wind,
                type='straight_line',
                undocking_wp_factor=undocking_wp_factor, approach_wp_factor=approach_wp_factor)
            

            if simulation['results']['mission_success']:
                successful.append((mag, direction))
            else:
                print(f"❌ Failed at {disturbance_type} = {mag} m/s, direction = {np.rad2deg(direction)}°")
                failed.append((mag, direction))

        # Plot the capability polar plot
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, polar=True)

    # Group successful points by direction and keep the max magnitude
    success_by_direction = dict()
    for mag, direction in successful:
        if direction not in success_by_direction or mag > success_by_direction[direction]:
            success_by_direction[direction] = mag

    # Sort by direction
    sorted_dirs = sorted(success_by_direction.keys())
    sorted_mags = [success_by_direction[dir] for dir in sorted_dirs]

    # Close the polar plot by repeating the first point at the end
    sorted_dirs.append(sorted_dirs[0])
    sorted_mags.append(sorted_mags[0])

    # Plot the filled capability area
    ax.plot(sorted_dirs, sorted_mags, color='tab:blue', lw=2, label='Capability Boundary')
    ax.fill(sorted_dirs, sorted_mags, color='tab:blue', alpha=0.6, label='Successful Area')

    # Annotate max speed at each direction (excluding the duplicate last point)
    for direction, mag in zip(sorted_dirs[:-1], sorted_mags[:-1]):
        offset = 2.5  # distance offset for annotation
        ax.text(direction, mag - offset, f"{mag:.1f} m/s",
                fontsize=16, ha='center', va='bottom')

    title = f"Sailing Controller Capability Plot\n({disturbance_type.title()} Disturbance)"
    # ax.set_title(title, va='bottom')
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(135)

    ax.tick_params(axis='x', labelsize=14)   # increase angle label font size


    ax.set_rlim(0, max(magnitude_list))      # Set radial axis limits
    # ax.set_rticks(magnitude_list)            # Show circles for each speed
    ax.set_yticklabels([])                   # Hide numeric labels
    ax.yaxis.grid(False)   # disables radial grid lines



    plt.tight_layout()
    filename = f"sailing_capability_plot_{disturbance_type}.pdf"
    path = os.path.abspath(f"/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures_final/{filename}")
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

    # vel_final = simulation['results']['states']['body_velocities'][-1]
    # vel_final = np.linalg.norm(vel_final[:2])
    # print(f"Final velocity at dock: {vel_final} m/s")
    # heading_error_final = simulation['results']['desired_trajectory'][-1][2] - simulation['results']['states']['ned_positions'][-1][2]
    # heading_error_final = np.arctan2(np.sin(heading_error_final), np.cos(heading_error_final)) # normalise heading error to [-pi, pi] and to shortest rotation direction
    # print(f"Final heading error at dock: {np.rad2deg(heading_error_final)} deg")




# constant disturbance
disturbance_ned = [0.0, 0.0, 0.0]  # [Fx, Fy, Mz]

type = 'max_turn'
# type = 'dock_to_dock'
type = 'straight_line'

v_wind = 0
beta_wind = np.deg2rad(90)
v_current = 0.0
# current_direction = np.pi # 0=current goes along trajectory, 180=current goes opposite to trajectory
current_direction = 0

undocking_wp_Factor = 6
approach_wp_factor = 6
velocity_slowdown_factor = 6

constant_wind = True # only used for dock-to-dock, if False, then wind only applied to segment startign after avoidance manuver and ending before the 2nd last turn to right
# simulation = run_simulation(disturbance_ned, v_current, current_direction, v_wind, beta_wind, constant_wind=constant_wind, type=type, undocking_wp_factor=undocking_wp_Factor, velocity_slowdown_factor=velocity_slowdown_factor, approach_wp_factor=approach_wp_factor)

# plot_simulation_results(simulation)
# # plot_interactive_simulation(simulation)

# plot_metrics(simulation)

los_distance_list = [0.1, 1, 2, 3, 5, 10]

# plot_multiple_los_distances(
#     disturbance_ned=disturbance_ned,
#     v_current=v_current,
#     current_direction=current_direction,
#     v_wind=v_wind,
#     beta_wind=beta_wind,
#     los_distance_list=los_distance_list,
#     type='max_turn',
#     constant_wind=constant_wind
# )

# capability plot
disturbance_type = 'wind'
# disturbance_type = 'current'
current_speeds = np.linspace(0, 0.5, 21)
current_directions = np.array([0, np.pi])

wind_speeds = np.linspace(0, 17, 18)
# wind_speeds = np.linspace(0, 2, 3)
wind_directions = np.array([np.deg2rad(-180), np.deg2rad(-135), np.deg2rad(-90), np.deg2rad(-45), 0, np.deg2rad(45), np.deg2rad(90), np.deg2rad(135)])
# wind_directions = np.array([0, np.pi/2, np.pi, 3*np.pi/2])
generate_sailing_capability_plot(
    disturbance_type=disturbance_type,
    current_speeds=current_speeds,
    current_directions=current_directions,
    wind_speeds=wind_speeds,
    wind_directions=wind_directions,
    undocking_wp_factor=undocking_wp_Factor,
    slowdown_wp_factor=velocity_slowdown_factor,
    approach_wp_factor=approach_wp_factor,
    constant_wind=constant_wind
)