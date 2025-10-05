import numpy as np

class LPFilter():
    def __init__(self, dt, ned_init, params):
        self. dt = dt
        self.states = np.zeros((9,1)) # position, velocity, acceleration
        # initialise x, y, yaw
        ned_init_copy = ned_init.copy()

        self.states[0], self.states[1], self.states[2] = ned_init_copy[0], ned_init_copy[1], ned_init_copy[2]

        omega_x = params.omega_x
        omega_y = params.omega_y
        omega_yaw = params.omega_yaw

        delta_x = 1.0
        delta_y = 1.0
        delta_yaw = 1.0

        omega = np.diag([omega_x, omega_y, omega_yaw])
        delta = np.diag([delta_x, delta_y, delta_yaw])

        self.A = np.block([
            [np.zeros((3, 3)), np.eye(3), np.zeros((3, 3))],
            [np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3)],
            [-omega ** 3, -(2 * delta + np.eye(3)) @ omega ** 2, -(2 * delta + np.eye(3)) @ omega]
        ])

        self.B = np.vstack([np.zeros((6, 3)), omega ** 3]) 

        self.C = np.hstack([np.eye(3), np.zeros((3, 6))])

    def simulate_timestep(self, desired_waypoint):

        # Correct desired waypoint for yaw error to ensure shortest path rotation 
        # (otherwise if wp1_yaw = e.g -90 and wp2_yaw = 180, ship will rotate 270 deg cw instead of 90 deg ccw)
        yaw_error = np.arctan2(np.sin(desired_waypoint[2] - self.states[2]), np.cos(desired_waypoint[2] - self.states[2]))

        # Replace the yaw in the desired waypoint with the corrected yaw difference
        corrected_waypoint = np.copy(desired_waypoint)
        corrected_waypoint[2] = self.states[2] + yaw_error  # Adjust current yaw using the shortest path
        
        # Simulate one timestep with the low-pass filter using the corrected waypoint
        self.states = self.states + self.dt * (self.A @ self.states + self.B @ corrected_waypoint.reshape(-1, 1))
        self.states[2] = np.arctan2(np.sin(self.states[2]), np.cos(self.states[2]))
        output = self.C @ self.states
        output = output.flatten()
        return output