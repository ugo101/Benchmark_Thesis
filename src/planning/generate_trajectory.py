import numpy as np
import matplotlib.pyplot as plt
from roboticstoolbox.mobile import DubinsPlanner
from shapely.geometry import Polygon, Point


import sys
import os

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)
from models.ship_models.params import dave_parameters

import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.transparent'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

class TrajectoryGeneration:

    def __init__(self):
        self.trajectory = []
        self.static_obstacle = None # will take form [x, y, radius]
        self.approach_wp_idx = None
        self.undocking_wp_idx = None
        self.slowdown_start_idx = None

    def generate_dock_to_dock_trajectory(self, start_dock, end_dock, v_min, v_max, static_obstacle_pose, undocking_factor, slowdown_factor, approach_factor, v_wind=0, beta_wind=0, v_current=0, beta_current=0, constant_wind=True, reverse=False):

        r_max = dave_parameters.r_max
        margin = 1 # m, ensures feasibiltiy of dubins curve # used when offsetting wp's by max turn radius + margin

        # 1. Compute min turning radius for turns

        min_turn_radius = v_max / r_max 

        # 2. Generate high level waypoints
        # 2.1 Undocking phase (assume always undock to the left)
        undocking_wp = [start_dock[0], start_dock[1] - min_turn_radius - margin]
        # always assign 0 heading (up) so that when switch to transit phase are pointing in the right direction
        psi_undocking = 0
        undocking_wp = undocking_wp + [psi_undocking] 
        # generates dubins curve for undocking
        undocking_start_dubins = start_dock.copy()
        # change heading to point along trajectory for dubins curve, modify later
        undocking_start_dubins[2] = np.arctan2(undocking_wp[1] - undocking_start_dubins[1], undocking_wp[0] - undocking_start_dubins[0])
        # add additional radius to north offset
        undocking_end_dubins = [undocking_wp[0] + min_turn_radius + margin, undocking_wp[1], 0]

        dubins_undocking = self.dubins_curve(undocking_start_dubins, undocking_end_dubins, min_turn_radius)
        # set init dock heading back to orgininal
        dubins_undocking[0, 2] = start_dock[2] # set heading of last waypoint to undocking wp heading

        
        
        # 2.2 Approach phase
        # place waypoint on top of final dock (add offset to north)
        docking_wp = [end_dock[0] + min_turn_radius + margin, end_dock[1]]
        psi_docking = np.arctan2(end_dock[1] - docking_wp[1], end_dock[0] - docking_wp[0])
        psi_docking = np.pi/2
        docking_wp = docking_wp + [psi_docking]

        # generates dubins curve for docking
        docking_start_dubins = [docking_wp[0], docking_wp[1] - min_turn_radius - margin, psi_docking]
        docking_end_dubins = end_dock.copy()
        # modify end point to have heading equal to heading from docking_wp to end dock, needed for dubins curve generation
        docking_end_dubins[2] = np.arctan2(end_dock[1] - docking_wp[1], end_dock[0] - docking_wp[0])

        dubins_docking = self.dubins_curve(docking_start_dubins, docking_end_dubins, min_turn_radius)
        # set heading of last waypoint to end dock heading
        dubins_docking[-1, 2] = end_dock[2] 
        

        # 3 Initial straight line transit phase

        # end of phase 1 transit before river turn
        margin = 1 # m, ensures feasibiltiy of dubins curve
        north_end = docking_wp[0] - min_turn_radius - margin # 
        psi = 0
        phase_1_transit_wp = np.array([north_end, undocking_wp[1], psi])

        # 4 Final straight line transit phase (after river bend to right)
        # starting wp
        phase_2_transit_wp = np.array([docking_wp[0], phase_1_transit_wp[1] + min_turn_radius + margin])
        # heading is heading to dockign wp
        psi = np.arctan2(docking_wp[1] - phase_2_transit_wp[1], docking_wp[0] - phase_2_transit_wp[0])
        phase_2_transit_wp = np.array([phase_2_transit_wp[0], phase_2_transit_wp[1], psi])

        # 5 Generate curve using dubins
        curve = self.dubins_curve(phase_1_transit_wp, phase_2_transit_wp, min_turn_radius)
        
        # vstakc all waypoints
        self.trajectory = np.vstack((dubins_undocking, phase_1_transit_wp, curve, phase_2_transit_wp, dubins_docking))

        # self.trajectory = self.interpolate_trajectory(self.trajectory, step_size_factor=2)
        start_avoidance_closest_wp = np.where(np.all(self.trajectory == dubins_undocking[-1], axis=1))[0][0]
        end_avoidance_closest_wp = np.where(np.all(self.trajectory == curve[0], axis=1))[0][0]
        self.trajectory, dubins_avoidance = self.insert_static_obstacle(self.trajectory, static_obstacle_pose, min_turn_radius, start_avoidance_closest_wp, end_avoidance_closest_wp)
        self.trajectory = self.interpolate_trajectory(self.trajectory, step_size_factor=2)

        if reverse:
            # start dock becomes old end dock, flip direction of trajectory, flip all heading except for initial and final wp
            self.trajectory = np.flip(self.trajectory, axis=0)
            # reverse heading
            self.trajectory[1:-1, 2] = np.arctan2(-np.sin(self.trajectory[1:-1, 2]), -np.cos(self.trajectory[1:-1, 2]))
            # heading of second last should now have heading to start_dock (new end_dock)
        
        # assign approach waypoint
        self.trajectory, self.approach_wp_idx = self.assign_approach_wp(self.trajectory, approach_factor)
        approach_wp = self.trajectory[self.approach_wp_idx]
        self.trajectory, self.slowdown_start_idx = self.assign_velocity(self.trajectory, v_min, v_max, slowdown_factor, approach_factor, self.approach_wp_idx)
        slowdown_wp = self.trajectory[self.slowdown_start_idx, :3] # exclude velocity
        # assign undocking waypoint
        self.trajectory, self.undocking_wp_idx = self.assign_undocking_wp(self.trajectory, undocking_factor, self.slowdown_start_idx)
        undocking_wp = self.trajectory[self.undocking_wp_idx, :3] # exclude velocity

        # reassign all indices, might have changed due to adding waypoints on traj
        self.approach_wp_idx = np.where(np.all(self.trajectory[:, :3] == approach_wp, axis=1))[0][0]
        self.slowdown_start_idx = np.where(np.all(self.trajectory[:, :3] == slowdown_wp, axis=1))[0][0]
        self.undocking_wp_idx = np.where(np.all(self.trajectory[:, :3] == undocking_wp, axis=1))[0][0]

        # All waypoints from apporach to end dock must have heading = end dock heading to ensure alignment with dock
        self.trajectory[self.approach_wp_idx:, 2] = end_dock[2]

        if constant_wind:
            # generate constant wind profile
            wind_profile = self.generate_wind_profile(0, len(self.trajectory), self.trajectory, v_wind, beta_wind)
        else:
            # apply to straight line segment after avoidance, before right turn
            # find closest waypoint to end_avoidance_wp
            start_idx = np.where(np.all(self.trajectory[:, :2] == dubins_avoidance[-1, :2], axis=1))[0][0]
            end_idx = np.where(np.all(self.trajectory[:, :2] == curve[0, :2], axis=1))[0][0]
            wind_profile = self.generate_wind_profile(start_idx, end_idx, self.trajectory, v_wind, beta_wind)
                                                        
        start_turn_idx = np.where(np.all(self.trajectory[:, :2] == curve[0, :2], axis=1))[0][0]
        end_turn_idx = np.where(np.all(self.trajectory[:, :2] == curve[-1, :2], axis=1))[0][0]

        if reverse:
            beta_current = np.arctan2(np.sin(beta_current + np.pi), np.cos(beta_current + np.pi))

        current_profile = self.generate_current_profile(self.trajectory, v_current, beta_current, start_turn_idx, end_turn_idx)
        
        self.static_obstacle = static_obstacle_pose
        return self.trajectory, self.undocking_wp_idx, self.approach_wp_idx, self.slowdown_start_idx, wind_profile, current_profile
    
    def generate_max_turn_trajectory(self, velocity, turn_radius, v_current=0, current_direction=0, v_wind=0, beta_wind=0, start_wp=np.array([0, 0, 0]), init_straight_length=10, num_straight_wps=5, num_turn_wps=20, post_turn_straight_length=10, num_post_turn_wps=5):
        """
        Generates a trajectory in the North-East-Down (NED) frame with:
        1. A straight path
        2. A max-rate left turn (90 degrees)
        3. Another straight path after the turn

        Parameters:
        - start_x, start_y: Initial position (North, East)
        - start_heading: Initial heading in radians (positive = clockwise)
        - velocity: Constant velocity
        - turn_radius: Turning radius for max turn rate
        - straight_length: Length of the initial straight segment
        - num_straight_wps: Number of waypoints for the initial straight segment
        - num_turn_wps: Number of waypoints for the turn
        - post_turn_straight_length: Length of the straight segment after turning
        - num_post_turn_wps: Number of waypoints for the final straight segment

        Returns:
        - trajectory: List of waypoints in the form (x, y, heading, velocity)
        """
        # Generate initial straight-line waypoints
        trajectory = []
        for i in range(num_straight_wps):
            x = start_wp[0] + i * (init_straight_length / num_straight_wps) * np.cos(start_wp[2])
            y = start_wp[1] + i * (init_straight_length / num_straight_wps) * np.sin(start_wp[2])
            trajectory.append((x, y, start_wp[2], velocity))

        # Starting point for the turn
        turn_start_x = trajectory[-1][0]
        turn_start_y = trajectory[-1][1]

        # Center of the turn circle (assuming a LEFT turn in NED with positive heading clockwise)
        center_x = turn_start_x + turn_radius * np.sin(start_wp[2])
        center_y = turn_start_y - turn_radius * np.cos(start_wp[2])

        turn_angle = np.pi/2
        # turn_angle = np.pi
        # turn_angle = np.pi / 6
        # Generate turn waypoints (left turn = decreasing heading)
        for i in range(num_turn_wps + 1):
            angle = start_wp[2] - (i / num_turn_wps) * (turn_angle)  # 90-degree left turn
            x = center_x - turn_radius * np.sin(angle)
            y = center_y + turn_radius * np.cos(angle)
            trajectory.append((x, y, angle, velocity))

        # Final heading after the turn (90-degree left turn)
        final_heading = start_wp[2] - turn_angle  # 90-degree left turn

        # Starting point for the post-turn straight segment
        post_turn_start_x = trajectory[-1][0]
        post_turn_start_y = trajectory[-1][1]

        # Generate additional straight waypoints after the turn
        for i in range(1, num_post_turn_wps + 1):
            x = post_turn_start_x + i * (post_turn_straight_length / num_post_turn_wps) * np.cos(final_heading)
            y = post_turn_start_y + i * (post_turn_straight_length / num_post_turn_wps) * np.sin(final_heading)
            trajectory.append((x, y, final_heading, velocity))

        # generate constant wind and current profiles
        
        wind_profile = self.generate_wind_profile(0, len(trajectory), trajectory, v_wind, beta_wind)

        # no avoidance maneuver here
        start_avoidance_idx = None
        end_avoidance_idx = None
        current_profile = self.generate_current_profile(trajectory, v_current, start_avoidance_idx, end_avoidance_idx, end_curve_idx=None)

        return np.array(trajectory), wind_profile, current_profile
    
    def generate_straight_line_trajectory(self, start_wp, end_wp, v_wind=0, beta_wind=0, v_current=0, current_direction=0, num_points=50, velocity=dave_parameters.u_max):

        # Generate straight line waypoints
        trajectory = []
        for i in range(num_points):
            x = start_wp[0] + i * (end_wp[0] - start_wp[0]) / num_points
            y = start_wp[1] + i * (end_wp[1] - start_wp[1]) / num_points
            trajectory.append((x, y, end_wp[2], velocity))

        # generate constant wind and current profiles
        wind_profile = self.generate_wind_profile(0, len(trajectory), trajectory, v_wind, beta_wind)

        # no avoidance maneuver here
        start_avoidance_idx = None
        end_avoidance_idx = None
        current_profile = self.generate_current_profile(trajectory, v_current, current_direction, start_avoidance_idx, end_avoidance_idx)
        # (self, trajectory, v_current, current_direction, start_curve_idx, end_curve_idx):

        return np.array(trajectory), wind_profile, current_profile
    
    ## HELPERS

    def generate_wind_profile(self, start_idx, end_idx, desired_trajectory, v_wind, beta_wind):
        wind_profile = np.zeros((len(desired_trajectory), 2)) # v_wind, beta_wind

        # assign a nonzero wind onlzy to steaight line segment after avoidance maneuver
        # high:level waypoint: start dock, undocking_wp, start avoidance wp, end avoidance wp, straight line end wp, docking wp, end dock

        for idx in range(start_idx, end_idx):
            wind_profile[idx] = [v_wind, beta_wind]

        return wind_profile
    
    def generate_current_profile(self, trajectory, v_current, current_direction, start_curve_idx, end_curve_idx):
        current_profile = np.zeros((len(trajectory), 3))  # [vx, vy, 0] in NED frame
        trajectory = np.array(trajectory)

        # If either index is None, assume straight line current aligned with trajectory
        if start_curve_idx is None or end_curve_idx is None:
            for i in range(len(trajectory)):
                heading = np.arctan2(trajectory[i, 1] - trajectory[i - 1, 1], trajectory[i, 0] - trajectory[i - 1, 0]) if i > 0 else 0
                heading = (heading + np.pi) % (2 * np.pi) - np.pi
                vx = v_current * np.cos(heading)
                vy = v_current * np.sin(heading)
                current_profile[i] = [vx, vy, 0]
        else:
            for i in range(len(trajectory)):
                if i < start_curve_idx:
                    heading = 0
                elif start_curve_idx <= i <= end_curve_idx:
                    heading = np.arctan2(trajectory[i, 1] - trajectory[i - 1, 1], trajectory[i, 0] - trajectory[i - 1, 0])
                else:
                    heading = np.pi / 2
                heading = (heading + np.pi) % (2 * np.pi) - np.pi
                vx = v_current * np.cos(heading)
                vy = v_current * np.sin(heading)
                current_profile[i] = [vx, vy, 0]

        if current_direction == np.pi:
            current_profile[:, 0] = -current_profile[:, 0]
            current_profile[:, 1] = -current_profile[:, 1]

        return current_profile

    
    def assign_undocking_wp(self, trajectory, undocking_length_factor, slowdown_wp_idx):
        """
        Inserts an undocking waypoint at a specified cumulative distance from the start dock,
        ensuring it is always placed before the slowdown waypoint.
        The inserted waypoint includes a fourth velocity component, equal to the velocity at the slowdown waypoint.
        Returns updated trajectory and the index of the new undocking waypoint.
        """
        if undocking_length_factor == 0:
            undocking_length_factor = 0.0001

        def euclidean(p1, p2):
            return np.linalg.norm(p2 - p1)

        undocking_dist = undocking_length_factor * dave_parameters.L
        cumulative_distance = 0.0

        velocities = trajectory[:, 3] if trajectory.shape[1] == 4 else None
        v_slowdown_prev = velocities[slowdown_wp_idx - 1] if velocities is not None else None

        for i in range(slowdown_wp_idx):
            p0 = trajectory[i, :2]
            p1 = trajectory[i + 1, :2]
            segment_length = euclidean(p0, p1)

            if cumulative_distance + segment_length >= undocking_dist:
                remaining = undocking_dist - cumulative_distance
                ratio = remaining / segment_length
                new_wp_pos = p0 + ratio * (p1 - p0)
                heading = np.arctan2(p1[1] - new_wp_pos[1], p1[0] - new_wp_pos[0])
                # heading = np.deg2rad(-40)
                new_wp = np.array([new_wp_pos[0], new_wp_pos[1], heading])

                if velocities is not None:
                    new_wp = np.append(new_wp, v_slowdown_prev)
                    trajectory = np.insert(trajectory, i + 1, new_wp, axis=0)
                else:
                    trajectory = np.insert(trajectory, i + 1, new_wp, axis=0)

                undocking_wp_idx = i + 1

                if undocking_wp_idx <= slowdown_wp_idx:
                    slowdown_wp_idx += 1
                    self.slowdown_start_idx += 1

                return trajectory, undocking_wp_idx

            cumulative_distance += segment_length

        # fallback
        insert_idx = slowdown_wp_idx
        p0 = trajectory[insert_idx - 1, :2]
        p1 = trajectory[insert_idx, :2]
        heading = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
        new_wp = np.array([p0[0], p0[1], heading])

        if velocities is not None:
            new_wp = np.append(new_wp, v_slowdown_prev)
            trajectory = np.insert(trajectory, insert_idx, new_wp, axis=0)
        else:
            trajectory = np.insert(trajectory, insert_idx, new_wp, axis=0)

        undocking_wp_idx = insert_idx
        self.slowdown_start_idx += 1

        return trajectory, undocking_wp_idx

    
    def assign_approach_wp(self, trajectory, approach_length_factor):
        
        # never allow 0 length factor, causes issues with heading computation from approach to dock wp (as the waypoint overlap)
        if approach_length_factor == 0:
            approach_length_factor = 0.0001

        def euclidean(p1, p2):
            return np.linalg.norm(p2 - p1)

        approach_dist = approach_length_factor * dave_parameters.L
        dock_wp_idx = len(trajectory) - 1
        cumulative_distance = 0.0

        # Traverse backward from dock waypoint
        for i in range(dock_wp_idx - 1, 0, -1):
            p1 = trajectory[i + 1, :2]
            p0 = trajectory[i, :2]
            segment_length = euclidean(p1, p0)
            if cumulative_distance + segment_length >= approach_dist:
                remaining = approach_dist - cumulative_distance
                ratio = remaining / segment_length
                new_wp_pos = p1 + ratio * (p0 - p1)
                prev_wp = trajectory[i, :2]
                heading = np.arctan2(new_wp_pos[1] - prev_wp[1], new_wp_pos[0] - prev_wp[0])
                new_wp = np.array([new_wp_pos[0], new_wp_pos[1], heading])
                trajectory = np.insert(trajectory, i + 1, new_wp, axis=0)
                approach_wp_idx = i + 1
                return trajectory, approach_wp_idx
            cumulative_distance += segment_length

        # If not enough distance, set approach to 2nd waypoint (first waypoi t from start dock)
        approach_wp_idx = 1

        return trajectory, approach_wp_idx
    
    def assign_velocity(self, trajectory, v_min, v_max, slowdown_distance_factor, approach_length_factor, approach_wp_idx=None):
        if slowdown_distance_factor == 0:
            slowdown_distance_factor = 1e-3
        if approach_length_factor == 0:
            approach_length_factor = 1e-3

        def euclidean(p1, p2):
            return np.linalg.norm(p2 - p1)


        if slowdown_distance_factor <= approach_length_factor:
            effective_slowdown_distance = approach_length_factor * dave_parameters.L + 0.1 # offset to ensure always comes just before approach
        else:
            effective_slowdown_distance = slowdown_distance_factor * dave_parameters.L

        num_waypoints = len(trajectory)
        velocities = np.full(num_waypoints, v_max)
        velocities[0] = v_min
        velocities[-1] = v_min

        if approach_wp_idx is None:
            raise ValueError("approach_wp_idx must be provided")
        velocities[approach_wp_idx] = v_min

        cumulative_distance = 0.0
        for i in range(num_waypoints - 2, -1, -1):
            p1 = trajectory[i + 1, :2]
            p0 = trajectory[i, :2]
            segment_length = euclidean(p1, p0)
            if cumulative_distance + segment_length >= effective_slowdown_distance:
                remaining = effective_slowdown_distance - cumulative_distance
                ratio = remaining / segment_length
                new_wp = p1 + ratio * (p0 - p1)
                new_heading = np.arctan2(p1[1] - new_wp[1], p1[0] - new_wp[0])
                new_wp_full = np.array([new_wp[0], new_wp[1], new_heading])
                trajectory = np.insert(trajectory, i + 1, new_wp_full, axis=0)
                velocities = np.insert(velocities, i + 1, v_max)
                slowdown_start_idx = i + 1
                if approach_wp_idx >= slowdown_start_idx:
                    approach_wp_idx += 1
                    self.approach_wp_idx += 1
                break
            cumulative_distance += segment_length
        else:
            slowdown_start_idx = 1
        
        distances = np.zeros(approach_wp_idx - slowdown_start_idx + 1)
        for j in range(slowdown_start_idx, approach_wp_idx):
            dist = 0.0
            for k in range(j, approach_wp_idx):
                dist += euclidean(trajectory[k, :2], trajectory[k + 1, :2])
            distances[j - slowdown_start_idx] = dist

        max_distance = distances[0] if distances[0] > 0 else 1e-3
        for j in range(slowdown_start_idx - 1, approach_wp_idx):
            alpha = distances[j + 1 - slowdown_start_idx] / max_distance
            velocities[j] = v_min + alpha * (v_max - v_min)

        for j in range(approach_wp_idx, len(velocities)):
            velocities[j] = v_min


        self.slowdown_start_idx = slowdown_start_idx
        trajectory_with_velocity = np.hstack((trajectory, velocities.reshape(-1, 1)))
        return trajectory_with_velocity, slowdown_start_idx


    def generate_safety_boundaries(self, trajectory, safety_factor=3, safety_factor_dock=0):
        """
        Generates an area around the trajectory that represents the safety boundaries."""
        """
        Generate a polygonal safety corridor around a trajectory.

        Parameters:
        - trajectory: list of [x, y, psi] in radians
        - saftey factor: lateral safety margin (e.g., ship lengths)

        Returns:
        - safety_polygon: a Shapely Polygon object representing the corridor
        """
        # for now use same factors
        safety_factor_dock = safety_factor

        left_offsets = []
        right_offsets = []

        waypoints = trajectory[:, :3]  # Extract x, y, psi from trajectory

        # for x, y, psi in waypoints:
        for i in range(len(waypoints)):
            margin = safety_factor * dave_parameters.L  # Lateral safety margin
            x, y, psi = waypoints[i]
            if i == 0:
                # First point, use the next point to determine the heading
                x_next, y_next, _ = waypoints[i + 1]
                psi = np.arctan2(y_next - y, x_next - x)
                margin = safety_factor_dock * dave_parameters.L  # Use a smaller margin for the first point

            elif i == len(waypoints) - 1:
                margin = safety_factor_dock * dave_parameters.L  # Use a smaller margin for the last point
                psi = np.arctan2(waypoints[i][1] - waypoints[i-1][1], waypoints[i][0] - waypoints[i-1][0])

            else:
                psi = np.arctan2(waypoints[i + 1][1] - waypoints[i - 1][1], waypoints[i + 1][0] - waypoints[i - 1][0])

            # Extend beginning of polygon
            if i == 0:
                x -= np.cos(psi) * 1.0
                y -= np.sin(psi) * 1.0

            # Extend end of polygon
            if i == len(waypoints) - 1:
                psi = np.pi
                x += np.cos(psi) * 1.0
                y += np.sin(psi) * 1.0


            dx = margin * np.sin(psi)
            dy = margin * np.cos(psi)

            left_point = (x - dx, y + dy)

            right_point = (x + dx, y - dy)
        
            left_offsets.append(left_point)
            
            right_offsets.append(right_point)


        # Combine left side and reversed right side to form closed polygon
        boundary_points = left_offsets + right_offsets[::-1]
        safety_polygon = Polygon(boundary_points)

        return safety_polygon
    
    def dubins_curve(self, start, end, turning_radius):
        """
        Generate a Dubins curve between two points with a given turning radius
        """
        dubins = DubinsPlanner(curvature=1/turning_radius, stepsize=0.3)

        path, _ = dubins.query(start, end)

        return path
    
    def interpolate_trajectory(self, trajectory, step_size_factor=2):
        """
        Given a sparse trajectory [[north, east, heading], ...], interpolate points every step_length,
        preserving start and end points. Heading is assumed to wrap in [-pi, pi].

        Parameters:
        - trajectory: list of [north, east, heading]
        - step_size_factor: multiplier to base step length (self.dave_parameters.L)
        
        Returns:
        - interpolated_trajectory: list of [north, east, heading] with equidistant spacing
        """
        step_length = step_size_factor * dave_parameters.L
        interpolated_trajectory = []

        for i in range(len(trajectory) - 1):
            p0 = np.array(trajectory[i])
            p1 = np.array(trajectory[i + 1])
            
            pos0 = p0[:2]
            pos1 = p1[:2]
            heading0 = p0[2]
            heading1 = p1[2]

            # Distance between points
            dist = np.linalg.norm(pos1 - pos0)
            n_steps = max(int(dist // step_length), 1)
            
            for j in range(n_steps):
                t = j / n_steps
                # Linear interpolation of position
                interp_pos = (1 - t) * pos0 + t * pos1
                # Interpolate heading correctly around wrapping
                delta_heading = np.arctan2(np.sin(heading1 - heading0), np.cos(heading1 - heading0))
                interp_heading = heading0 + t * delta_heading
                # Normalize to [-pi, pi]
                interp_heading = (interp_heading + np.pi) % (2 * np.pi) - np.pi
                interpolated_trajectory.append([interp_pos[0], interp_pos[1], interp_heading])

        # Ensure last waypoint is included
        interpolated_trajectory.append(trajectory[-1])
        return np.array(interpolated_trajectory)

    def insert_static_obstacle(self, trajectory, obstacle, min_turn_radius, start_traj_idx, end_traj_idx):
        # insert in traj between start and end traj idx
        # margin = 2
        # obstacle_avoidance_radius = min_turn_radius + margin

        # obstacle avoidance radius is largest between obstacle[3] and min_turn_radius
        margin = 0
        obstacle_avoidance_radius = max(obstacle[2], min_turn_radius) + margin

        start_end_offset_north = 1.75361 * obstacle_avoidance_radius # use a fraction to allow for setting different min turn radii

        closest_start_point_traj = trajectory[start_traj_idx]
        closest_end_point_traj = trajectory[end_traj_idx]
        # place init avoidance at same east location, offset north by saftey distance
        # init_heading = np.deg2rad(45)
        init_heading = closest_start_point_traj[2]
        init_avoidance = [obstacle[0] - start_end_offset_north, closest_start_point_traj[1], init_heading]

        mid_heading = np.deg2rad(45)
        mid_heading = closest_start_point_traj[2]
        mid_avoidance = [obstacle[0], init_avoidance[1] + obstacle_avoidance_radius, mid_heading]

        end_avoidance = [obstacle[0] + start_end_offset_north, init_avoidance[1], closest_end_point_traj[2]]

        dubins_1 = self.dubins_curve(init_avoidance, mid_avoidance, min_turn_radius)
        dubins_2 = self.dubins_curve(mid_avoidance, end_avoidance, min_turn_radius)

        dubins_avoidance = np.vstack((dubins_1, dubins_2))
        # insert points into trajectory just after start_traj_idx
        trajectory = np.insert(trajectory, start_traj_idx + 1, dubins_avoidance, axis=0)
        return trajectory, dubins_avoidance
    
    def get_cumulative_distance(self, trajectory):
        """
        Compute the cumulative distance from the start dock for each waypoint in the trajectory.
        """
        cumulative_distance = np.zeros(len(trajectory))
        for i in range(1, len(trajectory)):
            cumulative_distance[i] = np.linalg.norm(trajectory[i, :2] - trajectory[i - 1, :2]) + cumulative_distance[i - 1]
        return cumulative_distance
    
    ## PLOTTING

    def plot_trajectory(self, trajectory, plot_safety_polygon=False, safety_factor=3):
        """
        Plot the trajectory
        """
        plt.figure(figsize=(10, 8))
        plt.plot(trajectory[:, 1], trajectory[:, 0], 'k-', linewidth=1.2, label='Trajectory')
        # plot headings as arrows
        for i in range(0, len(trajectory)):
            if i == 0:
                plt.arrow(trajectory[i, 1], trajectory[i, 0],
                        2 * np.sin(trajectory[i, 2]),
                         2 * np.cos(trajectory[i, 2]),
                        head_width=1.0, head_length=1.0, fc='k', ec='k')
                # annotate with Start Dock
                plt.text(trajectory[i, 1] + 5, trajectory[i, 0], 'Start Dock', fontsize=16)
            elif i == len(trajectory) - 1:
                plt.arrow(trajectory[i, 1], trajectory[i, 0],
                        2 * np.sin(trajectory[i, 2]),
                        2 * np.cos(trajectory[i, 2]),
                        head_width=1.0, head_length=1.0, fc='k', ec='k')
                # annotate with End Dock
                plt.text(trajectory[i, 1], trajectory[i, 0] - 5, 'End Dock', fontsize=16)

        # plot static obstacle
        if self.static_obstacle is not None:
            # plot circle [x, y, radius]
            circle = plt.Circle((self.static_obstacle[1], self.static_obstacle[0]), self.static_obstacle[2], color='r', fill=True, label='Static Obstacle')
            plt.gca().add_patch(circle)
            
        # blue dot for undocking waypoint
        plt.plot(trajectory[self.undocking_wp_idx, 1], trajectory[self.undocking_wp_idx, 0], 'bo', markersize=6)
        plt.annotate('Undocking WP', (trajectory[self.undocking_wp_idx, 1] -9, trajectory[self.undocking_wp_idx, 0] - 4), textcoords="offset points", xytext=(0,10), ha='center', fontsize=16, color='blue')
            
        # red dot for approach waypoint
        plt.plot(trajectory[self.approach_wp_idx, 1], trajectory[self.approach_wp_idx, 0], 'bo', markersize=6)
        plt.annotate('Final Approach WP', (trajectory[self.approach_wp_idx, 1] + 14, trajectory[self.approach_wp_idx, 0]-3), textcoords="offset points", xytext=(0,10), ha='center', fontsize=16, color='blue')
        # green dot for slowdown waypoint
        plt.plot(trajectory[self.slowdown_start_idx, 1], trajectory[self.slowdown_start_idx, 0], 'bo', markersize=6)
        plt.annotate('Approach WP', (trajectory[self.slowdown_start_idx, 1] - 5, trajectory[self.slowdown_start_idx, 0] + 0.8), textcoords="offset points", xytext=(0,10), ha='center', fontsize=16, color='blue')

        if plot_safety_polygon:
            # Plot safety polygon
            safety_polygon = self.generate_safety_boundaries(self.trajectory, safety_factor=safety_factor)
            x, y = safety_polygon.exterior.xy
            plt.plot(y, x, 'k--', linewidth=1.1, label='Safety Area')

        plt.xlabel('East [m]')
        plt.ylabel('North [m]')
        # plt.title('Trajectory')
        plt.grid()
        plt.axis('equal')
        plt.legend(fontsize=12, loc='lower right')
        path = os.path.join(os.path.dirname(__file__), 'dock_to_dock_trajectory.png')
        plt.savefig(path, dpi=300)
        plt.show()

    def plot_velocity_profile(self, trajectory):
        # plot velocity (y axis) vs cumulative distance from start dock
        plt.figure()
        cumulative_distance = np.zeros(len(trajectory))
        for i in range(1, len(trajectory)):
            cumulative_distance[i] = np.linalg.norm(trajectory[i, :2] - trajectory[i - 1, :2]) + cumulative_distance[i - 1]
        plt.plot(cumulative_distance, trajectory[:, 3], 'r-')
        # vertical lines for approach and slowdown waypoints
        plt.axvline(x=cumulative_distance[self.approach_wp_idx], color='g', linestyle='--', label='Approach WP')
        plt.axvline(x=cumulative_distance[self.slowdown_start_idx], color='b', linestyle='--', label='Slowdown WP')
        plt.legend()
        plt.xlabel('Cumulative distance [m]')
        plt.ylabel('Velocity [m/s]')
        plt.title('Velocity Profile')
        plt.grid()
        plt.show()

    def plot_heading_profile(self, trajectory):
        # plot heading (y axis) vs cumulative distance from start dock
        plt.figure()
        cumulative_distance = np.zeros(len(trajectory))
        for i in range(1, len(trajectory)):
            cumulative_distance[i] = np.linalg.norm(trajectory[i, :2] - trajectory[i - 1, :2]) + cumulative_distance[i - 1]
        plt.plot(cumulative_distance, trajectory[:, 2], 'r-')
        plt.xlabel('Cumulative distance [m]')
        plt.ylabel('Heading [rad]')
        plt.title('Heading Profile')
        plt.grid()
        plt.show()

    def plot_wind_profile(self, trajectory, wind_profile):
        # plot ned frame, assign arrow with annotated wind speed at each wp
        plt.figure()
        for i in range(len(trajectory)):
            plt.arrow(trajectory[i, 1], trajectory[i, 0],
                      0.5 * np.sin(wind_profile[i][1]),
                      0.5 * np.cos(wind_profile[i][1]),
                      head_width=0.2, head_length=0.4, fc='blue', ec='blue')
            # plt.text(trajectory[i, 1], trajectory[i, 0], f"{wind_profile[i][0]:.2f} m/s", fontsize=8)
        plt.xlabel('East [m]')
        plt.ylabel('North [m]')
        plt.title('Wind Profile')
        plt.grid()
        plt.axis('equal')
        plt.show()
    
    def plot_current_profile(self, trajectory, current_profile):
        # plot current profile
        x = trajectory[:, 0]
        y = trajectory[:, 1]
        Vx = current_profile[:, 0]
        Vy = current_profile[:, 1]

        plt.figure(figsize=(8, 6))
        for x_i, y_i, Vx_i, Vy_i in zip(x, y, Vx, Vy):
            plt.arrow(y_i, x_i, Vy_i, Vx_i, head_width=1.0, head_length=1.0, fc='b', ec='b')
        plt.xlabel("East [m]")
        plt.ylabel("North [m]")
        plt.title("Current Profile")
        plt.grid()
        plt.axis('equal')
        plt.show()

if __name__ == "__main__":
    tg = TrajectoryGeneration()
    start_dock = [0, 0, np.deg2rad(0)]
    end_dock = [10, 10, np.deg2rad(90)]
    start_dock = [0, 0, 0]
    end_dock = [50, 20, np.pi/2]
    # undocking
    # note: undockign from start wp, other two distance from end dock
    undocking = 3
    slowdown = 9
    approach = 3
    v_min = 0.05
    v_max = dave_parameters.u_max
    safety_factor = 1
    static_obstacle_pose = [25, -5, 2 * dave_parameters.L] # [x, y, radius]

    v_wind = 2
    beta_wind = np.deg2rad(90)
    v_current = 2
    beta_current = 0
    constant_wind = False
    reverse=False # not workign yet
    t, undocking_wp, approach_idx, slowdown_idx, wind_profile, current_profile = tg.generate_dock_to_dock_trajectory(start_dock, end_dock, v_min, v_max, static_obstacle_pose, undocking, slowdown, approach, v_wind=v_wind, beta_wind=beta_wind, v_current=v_current, beta_current=beta_current, constant_wind=constant_wind, reverse=reverse)
    safety_polygon = tg.generate_safety_boundaries(t, safety_factor=safety_factor, safety_factor_dock=3)
    
    tg.plot_trajectory(t, plot_safety_polygon=True, safety_factor=safety_factor)
    # tg.plot_velocity_profile(t)
    # tg.plot_heading_profile(t)
    # tg.plot_wind_profile(t, wind_profile)
    # tg.plot_current_profile(t, current_profile)

