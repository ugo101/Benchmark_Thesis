import numpy as np

class LineOfSightGuidance:
    def __init__(self, trajectory, approach_wp_idx, params, mission_type='dock_to_dock'):
        self.trajectory = trajectory
        self.lookahead_distance = params.lookahead_distance
        self.approach_wp_idx = approach_wp_idx
        self.unbounded_los = mission_type in ['straight_line', 'max_turn']
        self.current_idx = 0
        self.projected_point_list = []


    def get_reference_waypoint(self, current_pose):
        vessel_position = np.array(current_pose[:2])
        projected_point, idx = self.project_point(vessel_position)
        
        if not self.unbounded_los and self.approach_wp_idx is not None:
            if idx >= self.approach_wp_idx:
                idx = self.approach_wp_idx - 1
                projected_point = self.trajectory[idx, :2]


        closest_wp_idx = idx
        projected_point = np.array(projected_point)

        lookahead_remaining = self.lookahead_distance
        last_idx = len(self.trajectory) - 1 if self.unbounded_los or self.approach_wp_idx is None else self.approach_wp_idx


        while lookahead_remaining > 0 and idx < last_idx:
            segment_start = projected_point
            segment_end = self.trajectory[idx + 1, :2]
            segment_vector = segment_end - segment_start
            segment_length = np.linalg.norm(segment_vector)

            if segment_length < 1e-6:
                idx += 1
                continue

            if lookahead_remaining <= segment_length:
                ref_waypoint = segment_start + (lookahead_remaining / segment_length) * segment_vector
                break

            lookahead_remaining -= segment_length
            projected_point = segment_end
            idx += 1
        else:
            ref_waypoint = self.trajectory[last_idx, :2]

        dx, dy = ref_waypoint[0] - vessel_position[0], ref_waypoint[1] - vessel_position[1]
        heading = np.arctan2(dy, dx)

        try:
            if closest_wp_idx == 0:
                closest_wp_idx = 1
            if closest_wp_idx == len(self.trajectory) - 1:
                closest_wp_idx = len(self.trajectory) - 2
            velocity = self.trajectory[closest_wp_idx, -1]
        except IndexError:
            velocity = self.trajectory[-1, -1]


        return np.array([ref_waypoint[0], ref_waypoint[1], heading, velocity])




    def project_point(self, vessel_position):
        """
        Projects the vessel's position onto the closest point on the trajectory.
        
        Inputs:
            vessel_position: [x, y] - Current position of the vessel.

        Outputs:
            projected_point: [x, y] - The closest projected point on the trajectory.
            idx: Index of the closest trajectory segment.
        """
        vessel_position = np.array(vessel_position)
        min_distance = float('inf')
        projected_point = None
        best_idx = 0

        for i in range(len(self.trajectory) - 1):
            segment_start = self.trajectory[i, :2]
            segment_end = self.trajectory[i + 1, :2]
            segment_vector = segment_end - segment_start
            segment_length = np.linalg.norm(segment_vector)

            if segment_length < 1e-6:
                continue  # Avoid division by zero for overlapping waypoints

            segment_direction = segment_vector / segment_length  # Unit direction vector
            relative_position = vessel_position - segment_start
            projection_length = np.dot(relative_position, segment_direction)

            # Clamp the projection within the segment (0 <= t <= 1)
            t = np.clip(projection_length / segment_length, 0, 1)
            projected = segment_start + t * segment_vector

            # Compute distance to the vessel
            distance = np.linalg.norm(projected - vessel_position)

            if distance < min_distance:
                min_distance = distance
                projected_point = projected
                best_idx = i

        # temp debugging
        self.projected_point_list.append(projected_point)
        return projected_point, best_idx

