import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point, Polygon
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable, get_cmap
import pandas as pd
import numpy as np
import random
import plotly.express as px

import sys
import os

import matplotlib as mpl

mpl.rcParams.update(mpl.rcParamsDefault)  # full reset to defaults
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor']   = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.transparent'] = False

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)


## IMPORTS
# import simulation params
from simulation.metrics import ControllerMetrics
from simulation.params import simpar
# import plotting
from simulation.plotting import plot_interactive_simulation, plot_simulation_results, plot_and_save_interactive_simulation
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
from controllers.dynamic_positioning_controller import DPController, compute_dp_integrator_state
from controllers.thrust_allocation import ThrustAllocationController
from controllers.params import SailingControllerParams, DPControllerParams

def run_simulation(disturbance_ned, v_current, current_direction, v_wind_avg, beta_wind_avg, constant_wind=False, type='dock_to_dock', undocking_wp_factor=3, approach_wp_factor=10, final_approach_wp_factor=3, init_ned_position=np.array([0.0, 0.0, 0.0])):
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
    init_rpm_alpha = np.array([0.0, 0.0])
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
    line_of_sight = LineOfSightGuidance(desired_trajectory, final_approach_wp_idx, LineOfSightParams())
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
                print('End of trajectory reached')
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
 

def compute_metrics(simulation):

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

    return rmse_cross_track, rmse_speed_error, rmse_heading_error, total_actuator_energy, total_drag_energy, heading_error_final, vel_final

def structured_parallel_plot(approach_list, final_approach_list, undocking_const,
                             line_thicken_copies=5,    # number of jittered duplicates per line (>=1); set to 1 to disable
                             jitter_frac=0.002,        # fraction of each dimension's range used as jitter amplitude
                             font_family="Arial Black" # bold-looking font; use a locally available bold family
                             ):
    results = []
    disturbance_ned = [0.0, 0.0, 0.0]
    v_current = 0.0
    current_direction = 0
    constant_wind = True

    # Fixed wind conditions (disabled)
    v_wind = 0.0
    beta_rad = 0.0

    for approach in approach_list:
        for final_approach in final_approach_list:
            if final_approach > approach:
                continue  # ensure docking phase is last

            print("Sim: approach=", approach, ", final=", final_approach)
            try:
                sim = run_simulation(
                    disturbance_ned=disturbance_ned,
                    v_current=v_current,
                    current_direction=current_direction,
                    v_wind_avg=v_wind,
                    beta_wind_avg=beta_rad,
                    constant_wind=constant_wind,
                    type='dock_to_dock',
                    undocking_wp_factor=undocking_const,
                    approach_wp_factor=approach,
                    final_approach_wp_factor=final_approach
                )
                success = sim['results']['mission_success']
                docking_time = sim['results']['total_time'] if success else None
                metrics = compute_metrics(sim)
                results.append((approach, final_approach, docking_time) + metrics)
            except Exception as e:
                print("Simulation failed:", e)
                results.append((approach, final_approach, None, None, None, None, None, None, None, None))

    # Handle failures
    max_dock_time = max([r[2] for r in results if r[2] is not None], default=0)
    t_failure = int(np.ceil(max_dock_time) + 20)
    for i, r in enumerate(results):
        if r[2] is None:
            results[i] = r[:2] + (t_failure,) + r[3:]

    df = pd.DataFrame(results, columns=[
        'approach', 'final_approach', 'docking_time',
        'rmse_cross_track', 'rmse_speed_error', 'rmse_heading_error',
        'total_actuator_energy', 'total_drag_energy', 'heading_error_final', 'vel_final'
    ])

    df = df.sort_values(by='docking_time', ascending=True)

    colorscale = [
        [0.0, "rgb(68,1,84)"],
        [0.25, "rgb(59,82,139)"],
        [0.5, "rgb(33,145,140)"],
        [0.75, "rgb(94,201,98)"],
        [0.99, "rgb(253,231,37)"],
        [1.0, "red"]
    ]

    # ---- JITTER DUPLICATION to thicken lines (presentation-only) ----
    dims = ['approach', 'final_approach', 'docking_time']
    if line_thicken_copies > 1:
        rngs = {d: (float(df[d].min()), float(df[d].max())) for d in dims}
        amps = {d: max(1e-12, (rngs[d][1] - rngs[d][0]) * jitter_frac) for d in dims}

        copies = [df]
        for _ in range(line_thicken_copies - 1):
            dup = df.copy()
            for d in dims:
                # small symmetric jitter; clip to original min/max to avoid visible axis range changes
                jitter = np.random.uniform(-amps[d], amps[d], size=len(dup))
                dup[d] = np.clip(dup[d] + jitter, rngs[d][0], rngs[d][1])
            copies.append(dup)
        df_plot = pd.concat(copies, ignore_index=True)
    else:
        df_plot = df

    fig = px.parallel_coordinates(
        df_plot,
        dimensions=dims,
        color='docking_time',
        color_continuous_scale=colorscale,
        range_color=[df['docking_time'].min(), t_failure],
        labels={
            'approach': 'Approach WP Factor',
            'final_approach': 'Final Approach WP Factor',
            'docking_time': 'Docking Time (s)'
        }
    )

    # ---- Typography & visibility ----
    # Global font (use a bold-looking family available on your system)
    # ==== Visibility & typography for parcoords ====
    bold_family = "Arial Black, Arial, sans-serif"   # use any bold family available on your system
    family = "Arial, sans-serif"

    fig.update_layout(
        font=dict(family=family, size=14, color="black"),  # global font
        margin=dict(l=60, r=60, t=40, b=40),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=1100,   # larger canvas helps visibility
        height=650
    )

    # parcoords-specific fonts (trace-level, not per-dimension)
    fig.update_traces(
        labelfont=dict(size=14, family=family, color="black"),
        tickfont=dict(size=14, family=family, color="black"),
        rangefont=dict(size=14, family=family, color="black"),
        selector=dict(type="parcoords")
    )

    # Reassert color mapping explicitly (valid for parcoords)
    cmin = float(df['docking_time'].min())
    cmax = float(t_failure)
    fig.update_traces(
        line=dict(color=df['docking_time'], colorscale=colorscale, cmin=cmin, cmax=cmax),
        selector=dict(type="parcoords")
    )

    # Export sharper images (true line width not available)
    base = "/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/figures_final/docking_parallel_plot_approach_factors"
    fig.write_image(base + ".pdf")           # vector for print
    fig.write_image(base + ".png", scale=1)  # high-DPI raster
    fig.show()

def capability_plot(
    wind_speeds,
    wind_directions_deg,
    undocking_const,
    approach_const,
    final_approach_const,
    constant_wind=True,
    center_to_edge_fill=True,
    cmap_name='viridis',
    edge_linewidth=2.0,
    edge_color='k',
    t_failure_margin=20,
):
    """
    Compute and plot a capability diagram (polar):
      - For each wind direction, find the maximum wind speed with successful docking.
      - Use that edge case's docking time to color the filled sector.
    
    Parameters
    ----------
    wind_speeds : array-like
        Monotonic increasing list/array of speeds [m/s] to test (e.g., np.linspace(0, 10, 11)).
    wind_directions_deg : array-like
        List/array of directions [deg] to test (e.g., np.arange(-180, 181, 15)).
    undocking_const, approach_const, final_approach_const : float
        Your fixed mission parameters for these runs.
    constant_wind : bool
        Pass-through to `run_simulation`.
    center_to_edge_fill : bool
        If True, fills triangular wedges from r=0 to successive edge points.
    cmap_name : str
        Matplotlib colormap name for mapping docking time at the edge.
    edge_linewidth : float
        Line width for the capability boundary polyline.
    edge_color : str
        Color for the capability boundary polyline.
    t_failure_margin : float
        Margin (s) added to max successful docking time to define a failure-time cap if needed.
    """

    # Containers per (direction, speed)
    results = []  # tuples: (dir_deg, speed, success(bool), docking_time or None)

    # Run grid of simulations
    for beta_deg in wind_directions_deg:
        beta_rad = np.deg2rad(beta_deg)
        for v_wind in wind_speeds:
            try:
                sim = run_simulation(
                    disturbance_ned=[0.0, 0.0, 0.0],
                    v_current=0.0,
                    current_direction=0.0,
                    v_wind_avg=v_wind,
                    beta_wind_avg=beta_rad,
                    constant_wind=constant_wind,
                    type='dock_to_dock',
                    undocking_wp_factor=undocking_const,
                    approach_wp_factor=approach_const,
                    final_approach_wp_factor=final_approach_const
                )
                success = bool(sim['results']['mission_success'])
                t_dock = sim['results']['total_time'] if success else None
                results.append((beta_deg, v_wind, success, t_dock))
            except Exception as e:
                # Treat exceptions as failure at this operating point
                results.append((beta_deg, v_wind, False, None))

    # Convert to structured arrays for convenience
    dirs_deg = np.array([r[0] for r in results])
    spds     = np.array([r[1] for r in results])
    succ     = np.array([r[2] for r in results], dtype=bool)
    tdock    = np.array([r[3] if r[3] is not None else np.nan for r in results], dtype=float)

    # Collect edge per direction
    unique_dirs = np.array(sorted(np.unique(dirs_deg)))
    edge_radius = np.zeros_like(unique_dirs, dtype=float)      # max successful speed (m/s) per direction
    edge_tdock  = np.full_like(unique_dirs, np.nan, dtype=float)  # docking time at edge

    # Also track the global min/max time among edge points for colormap scaling
    edge_times = []

    for i, ddeg in enumerate(unique_dirs):
        mask_dir = dirs_deg == ddeg
        speeds_dir = spds[mask_dir]
        succ_dir   = succ[mask_dir]
        t_dir      = tdock[mask_dir]

        # Sort by speed to ensure monotonic search
        order = np.argsort(speeds_dir)
        speeds_dir = speeds_dir[order]
        succ_dir   = succ_dir[order]
        t_dir      = t_dir[order]

        # Find largest speed with success
        if np.any(succ_dir):
            idx_edge = np.where(succ_dir)[0][-1]
            edge_radius[i] = speeds_dir[idx_edge]
            edge_tdock[i]  = t_dir[idx_edge]
            if not np.isnan(edge_tdock[i]):
                edge_times.append(edge_tdock[i])
        else:
            # No success at any speed for this direction
            edge_radius[i] = 0.0
            edge_tdock[i]  = np.nan

    # If there are no successful edges at all, abort gracefully
    if len(edge_times) == 0:
        print("No successful missions found for any direction; capability plot not generated.")
        return

    # Colormap normalization using edge times only
    vmin = np.nanmin(edge_tdock)
    vmax = np.nanmax(edge_tdock)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = get_cmap(cmap_name)

    # Build polar plot
    thetas = np.deg2rad(unique_dirs)  # radians
    # Ensure wrap-around by appending first point to close boundary
    thetas_closed = np.concatenate([thetas, thetas[:1]])
    radius_closed = np.concatenate([edge_radius, edge_radius[:1]])
    tdock_closed  = np.concatenate([edge_tdock, edge_tdock[:1]])

    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(7, 7))

    # Optional sector filling: triangular wedge from r=0 between adjacent edges
    if center_to_edge_fill:
        for i in range(len(thetas)):
            t0, r0, c0 = thetas_closed[i],   radius_closed[i],   tdock_closed[i]
            t1, r1, c1 = thetas_closed[i+1], radius_closed[i+1], tdock_closed[i+1]

            # If both edges exist (not NaN), fill the wedge
            if np.isfinite(c0) and np.isfinite(c1):
                # Color by mean edge time of the two rays (other choices possible)
                c_val = np.nanmean([c0, c1])
                color = cmap(norm(c_val))
                ax.fill([t0, t0, t1], [0.0, r0, r1], facecolor=color, edgecolor='none', alpha=0.9)

    # Plot the edge polyline on top
    ax.plot(thetas_closed, radius_closed, color=edge_color, linewidth=edge_linewidth)

    # Add a colorbar describing "Docking time at edge"
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])  # required for colorbar
    cbar = fig.colorbar(sm, ax=ax, pad=0.1, shrink=0.9)
    cbar.set_label("Docking time at edge [s]")

    # Cosmetics
    ax.set_theta_zero_location('E')   # 0° at East (optional; adapt to your convention)
    ax.set_theta_direction(-1)        # clockwise angles (optional)
    ax.set_title("Dock-to-Dock Capability Diagram\n(edge radius = max wind speed with success)", va='bottom')
    ax.grid(True)

    plt.tight_layout()
    plt.show()

    return {
        "directions_deg": unique_dirs,
        "edge_speed_mps": edge_radius,
        "edge_time_s": edge_tdock,
        "vmin_time": vmin,
        "vmax_time": vmax
    }

if __name__ == "__main__":

    # Define disturbance forces
    disturbance_ned = [0.0, 0.0, 0.0]  # [Fx, Fy, Mz]
    v_current_ned = [0.0, 0.0, 0.0]  # [u, v, r]
    type = 'max_turn'
    type = 'dock_to_dock'
    # type = 'straight_line'

    v_wind = 0
    beta_wind = np.deg2rad(0)
    v_current = 0.0
    current_direction = 0 # 0=current goes along trajectory, 180=current goes opposite to trajectory

    constant_wind = True # only used for dock-to-dock, if False, then wind only applied to segment startign after avoidance manuver and ending before the 2nd last turn to right
    undocking_wp_factor = 2
    approach_wp_factor = 4
    final_approach_wp_factor = 2


    # 1. RUN SIMULATION
    constant_wind = True # only used for dock-to-dock, if False, then wind only applied to segment startign after avoidance manuver and ending before the 2nd last turn to right
    simulation = run_simulation(disturbance_ned, v_current, current_direction, v_wind, beta_wind, constant_wind=constant_wind, type=type, undocking_wp_factor=undocking_wp_factor, approach_wp_factor=approach_wp_factor, final_approach_wp_factor=final_approach_wp_factor)

    mission_success = simulation['results']['mission_success']

    print(f"Mission success: {mission_success}")

    ## 2. COMPUTE METRICS

    # compute_metrics(simulation)

    ## 3. PLOT RESULTS

    plot_simulation_results(simulation)
    plot_interactive_simulation(simulation)
    # plot_and_save_interactive_simulation(simulation, save_path = "interactive_simulation.mp4", fps=20)

    ## 4. SWITCH FACTORS AND WIND SENSTIVITY PLOTS

    # approach_list = np.linspace(0, 8, 9)
    # final_approach_list = np.linspace(0, 6, 7)

    # structured_parallel_plot(
    #     approach_list=approach_list,
    #     final_approach_list=final_approach_list,
    #     undocking_const=2
    # )

    # # # CAPABILITY PLOT WITH TIME COLOUR MAP
    # wind_speeds = np.linspace(0, 10, 11)                 # 0..10 m/s
    # wind_dirs_deg = np.arange(-180, 181, 15)             # every 15°
    # cap = capability_plot(
    #     wind_speeds=wind_speeds,
    #     wind_directions_deg=wind_dirs_deg,
    #     undocking_const=2.0,
    #     approach_const=4.0,
    #     final_approach_const=2.0,
    #     constant_wind=True
    # )
