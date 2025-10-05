import numpy as np
 
# THIS MODULE SELECTS WETHER TO USE DP OR SAILING CONTROLLER BASED ON DISTANCE AND HEADING ERRORS
# THIS WORKS FINE UNDER THE ASSUMPTION THAT THE VESSEL ALWAYS STARTS AT THE STARTING WAYPOINT IN TRAJECTORY, MIGHT HAVE TO BE REVISITED FOR ENHANCED GENERALISABLIITY TO DIFFERENT SCENARIOS
# I.E. MAYBE USE PROJECTIONS OF VESSELS ONTO TRAJECTORY AND BASED ON THE PATH SEGEMNTS THEY ARE ON, SELECT THE CONTROLLER
 
class ControllerSelection:
 
    def __init__(self, trajectory, undocking_wp_idx, approach_wp_idx, mission_type='dock_to_dock'):
        """
        Inputs:
            trajectory: List of waypoints [x, y, heading, velocity]
            params: Controller selection parameters containing dist_threshold and heading_threshold
        """
 
        if mission_type == 'straight_line' or mission_type == 'max_turn':
            self.always_sailing=True
        else:
            self.always_sailing=False
 
        self.undocking_wp_idx = undocking_wp_idx
        self.approach_wp_idx = approach_wp_idx
        self.trajectory = trajectory
        self.radius_of_acceptance = 1 # meters
        self.waypoint_idx = None
        
 
    def get_controller_type(self, current_pose):
        if self.waypoint_idx is None:
            _, self.waypoint_idx, _ = self.project_point(current_pose)
            # self.waypoint_idx +=5 # NOTE: REMOVE AFTER DONE COMPARING BENCHMARK TO RL, THIS IS A DIRTY FIX!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    
        
        dist_error, _ = self.get_errors(current_pose, self.trajectory[self.waypoint_idx])
        if dist_error < self.radius_of_acceptance and self.waypoint_idx < len(self.trajectory) - 1:
            self.waypoint_idx += 1
        if self.always_sailing:
            return 'sailing', self.waypoint_idx, 'sailing'
        
        # Normal 3-phase logic
        if self.waypoint_idx <= self.undocking_wp_idx:
            return 'dynamic_positioning', self.waypoint_idx, 'undocking'
        elif self.undocking_wp_idx < self.waypoint_idx <= self.approach_wp_idx:
            return 'sailing', self.waypoint_idx, 'sailing'
        else:
            return 'dynamic_positioning', self.waypoint_idx, 'approach'
 
        
    def get_errors(self, current_pose, curr_wp):
        """
        Calculate the error between the current position and the desired position and heading
        """
        
        # dist_error = np.linalg.norm(np.array(curr_wp[:2]) - np.array(current_pose[:2]))
        dist_error = np.sqrt((curr_wp[0] - current_pose[0])**2 + (curr_wp[1] - current_pose[1])**2)
        heading_error = np.arctan2(np.sin(curr_wp[2] - current_pose[2]), np.cos(curr_wp[2] - current_pose[2]))# normalise heading error to [-pi, pi] and to shortest rotation direction
 
        return dist_error, heading_error
 
    
    def project_point(self, vessel_position):
        """
        Projects the vessel's position onto the infinite lines defined by trajectory segments.
 
        Inputs:
            vessel_position: [x, y] - Current position of the vessel.
 
        Outputs:
            projected_point: [x, y] - The orthogonal projection of the vessel onto the closest trajectory line.
            i, i+1: Indices defining the segment on which the projection lies.
        """
        vessel_position = np.array(vessel_position[:2])
        min_distance = float('inf')
        projected_point = None
        best_idx = 0
 
        for i in range(len(self.trajectory) - 1):
            segment_start = self.trajectory[i, :2]
            segment_end = self.trajectory[i + 1, :2]
            segment_vector = segment_end - segment_start
            segment_length = np.linalg.norm(segment_vector)
 
            if segment_length < 1e-6:
                continue  # Skip degenerate segments
 
            segment_direction = segment_vector / segment_length
            relative_position = vessel_position - segment_start
            projection_length = np.dot(relative_position, segment_direction)
            projected = segment_start + projection_length * segment_direction
 
            distance = np.linalg.norm(projected - vessel_position)
 
            if distance < min_distance:
                min_distance = distance
                projected_point = projected
                best_idx = i
 
        return projected_point, best_idx, best_idx + 1
 
 
 