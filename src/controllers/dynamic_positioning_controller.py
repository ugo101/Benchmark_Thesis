import numpy as np

import sys
import os

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)

from models.ship_models.params import thruster_parameters

class DPController:
    def __init__(self, dt, control_params):
        """
        Initialize the Dynamic Positioning (DP) Controller.

        Args:
            dt (float): Timestep for the simulation.
            control_params: Python parameter class (DPControllerParams)
        """
        self.dt = dt
        self.Kp = control_params.Kp
        self.Ki = control_params.Ki
        self.Kd = control_params.Kd

        self.distance_threshold = control_params.distance_threshold
        self.heading_threshold = control_params.heading_threshold

        # Initialize PID terms
        self.error_sum = np.zeros(3)  # Integral term
        self.error_prev = np.zeros(3)  # Previous error for derivative term

    def compute_control(self, vessel, desired_waypoint):
        """
        Compute the control input (tau) for the vessel to move toward the desired waypoint.

        Args:
            vessel (ManeuveringModel3DOF): The vessel object containing current states.
            desired_waypoint (np.array): Desired waypoint in NED frame [x, y, yaw].

        Returns:
            tau (np.array): Control input [tau_x, tau_y, tau_r].
        """
        # remove velocity from desired waypoint
        desired_waypoint = desired_waypoint[:3]
        # Compute error in NED frame
        current_position = np.array(vessel.ned_states.state_vector_positions)  # [x, y, psi]
        error_ned = desired_waypoint - current_position

        # Transform error to body frame
        R = vessel.rotation_body_to_ned().T  # Transpose to convert NED to body frame
        error_body = R @ error_ned

        error_body[2] = np.arctan2(np.sin(error_body[2]), np.cos(error_body[2])) # normalise angle to shortest rotation

        # PID control
        proportional = np.dot(self.Kp, error_body)
        integral = np.dot(self.Ki, self.error_sum)
        # derivative = np.dot(self.Kd, -np.array(vessel.body_states.state_vector))  # Use velocity states directly
        derivative = np.dot(self.Kd, (error_body - self.error_prev) / self.dt)  # Use velocity states directly

        tau = proportional + integral + derivative

        # only apply integral action if within 1 meter of waypoint or withing 20 deg of heading
        # dp controller tuned such that steady state never goes beyond these thresholds (w/o integral gain) for distuerbances [4, 0.7, 0.4] applied individually in each direction
        # Added form of saturation check to prevent excessive integral windup
        # Basically, only if the dp currently can output more force in the direction of the error, then add to the integral term
        # if dp force already maxed out in the direction of the error, then cant add additinal force to fight disturbance so dont add to integral term)
        if np.abs(error_ned[0]) < self.distance_threshold and np.abs(tau[0]) < thruster_parameters.Xmax:
            self.error_sum[0] += error_body[0] * self.dt
        
        if np.abs(error_ned[1]) < self.distance_threshold and np.abs(tau[1]) < thruster_parameters.Ymax:
            self.error_sum[1] += error_body[1] * self.dt

        if np.abs(error_ned[2]) < self.heading_threshold and np.abs(tau[2]) < thruster_parameters.Mmax:
            self.error_sum[2] += error_body[2] * self.dt

        # error_sum += error_body * dt

        self.error_prev = error_body

        # NOTE: no need to clip deisred forces as this is done in thrust allocation


        return tau
    
def compute_dp_integrator_state(desired_pose, actual_pose, desired_velocity,
                                 actual_velocity, vessel, tau_transit, Kp, Ki, Kd, dt):
    """
    Compute DP controller integral state (Z) to achieve bumpless transfer from transit controller.
    This implementation follows Equation (39) in the cited paper.
    
    Parameters:
    - desired_pose: 3x1 desired position and heading in NED [x, y, psi]
    - actual_pose: 3x1 actual position and heading in NED
    - desired_velocity: 3x1 desired velocity in NED
    - desired_acceleration: 3x1 desired acceleration in NED
    - actual_velocity: 3x1 actual velocity in NED
    - vessel: vessel object with rotation, model and wind estimation methods
    - tau_transit: 3x1 numpy array containing surge, sway, yaw forces from transit controller
    - Kp, Ki, Kd: 3x3 diagonal gain matrices
    - dt: timestep
    
    Returns:
    - Z_init: 3x1 initial integrator value for DP controller to ensure smooth transition
    """
    import numpy as np

    # Compute error and derivative of error in NED
    error_ned = desired_pose - actual_pose
    error_ned[2] = np.arctan2(np.sin(error_ned[2]), np.cos(error_ned[2]))  # Normalize yaw error
    derror_ned = desired_velocity - actual_velocity

    # Rotation matrix: body to NED, R.T is NED to body
    R = vessel.rotation_body_to_ned()
    
    # Compute control feedforward term: tau_FF = - wind estimate in body frame
    tau_ff_body = 0.0  # Assuming no wind disturbance for simplicity, replace with actual wind estimate if available

    # Compute rotated tau_transit and tau_ff to body frame (since DP controller uses body frame)
    tau_transit_body = R.T @ tau_transit
    derror_body = R.T @ derror_ned
    error_body = R.T @ error_ned

    # Solve for Z using equation (39): 
    # Z = Ki^{-1} * [ -Kp * e - Kd * de - R^T (tau_transit - tau_ff) ]
    Z_init = np.linalg.inv(Ki) @ (-Kp @ error_body - Kd @ derror_body - (tau_transit_body - tau_ff_body))

    return Z_init
