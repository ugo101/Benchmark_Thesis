import numpy as np

class SailingController:
    def __init__(self, dt, control_params, ship_params, thruster_params):
        """
        Initialize the Sailing Controller.

        Args:
            dt (float): Timestep for the simulation.
            control_params (object): Contains PID gains for proportional, integral, and derivative control.
            ship_params (object): Contains ship parameters such as Tnn, alpha_max, lx.
        """
        self.dt = dt
        self.Kp = control_params.K_p
        self.Ki = control_params.K_i
        self.Kd = control_params.K_d
        self.velocity_integral_kickin_factor = control_params.velocity_integral_kickin_factor
        self.velocity_integral_reduction_factor = control_params.velocity_integral_reduction_factor
        self.heading_threshold = control_params.heading_threshold
        self.ship_params = ship_params
        self.thruster_params = thruster_params

        # Initialize PID terms
        self.error_sum = np.zeros(2)  # Integral term (velocity, heading)
        self.error_prev = np.zeros(2)  # Previous error for derivative term

        self.v_ref_prev = None

    def compute_control(self, vessel, desired_waypoint):  
        heading_des = np.arctan2(desired_waypoint[1] - vessel.ned_states.state_vector_positions[1], desired_waypoint[0] - vessel.ned_states.state_vector_positions[0])
        # heading_error = desired_waypoint[2] - vessel.ned_states.state_vector_positions[2]
        heading_error = heading_des - vessel.ned_states.state_vector_positions[2]
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))  # Normalize angle

        Kp_alpha = self.Kp[1]
        Ki_alpha = self.Ki[1]
        Kd_alpha = self.Kd[1]
        error_sum_heading = self.error_sum[1]

        error_dot_heading = (heading_error - self.error_prev[1]) / self.dt

        alpha = Kp_alpha * heading_error + Ki_alpha * error_sum_heading + Kd_alpha * error_dot_heading
        
        # velocity controller
        v_ref = desired_waypoint[3]
        # velocity_error = v_ref - np.linalg.norm(vessel.body_states.state_vector[:2])
        # do below instead of above to account for direction of velocity
        surge_velocity_sign = np.sign(vessel.body_states.state_vector[0])
        velocity_error = v_ref - surge_velocity_sign * np.linalg.norm(vessel.body_states.state_vector[:2])
        # can also replace above with just v_ref - vessel.body_states.state_vector[0] to account for direction of velocity but then dont accoutn for marginal sway velocity
        
        Kp_velocity = self.Kp[0]
        Ki_velocity = self.Ki[0]
        Kd_velocity = self.Kd[0]

        rpm = Kp_velocity * velocity_error + Ki_velocity * self.error_sum[0] - Kd_velocity * vessel.body_states.state_vector[0] # derivative acts on curr surge velocity
        # compute FF term based on steady state drag
        drag = vessel.get_drag_forces(v_ref, 0, 0)
        rpm_FF = np.sqrt(np.abs(drag[0]) / (self.thruster_params.Tnn * self.thruster_params.n_thrusters))
        rpm += rpm_FF
        
        ## Update integral sums and prev errors
        vel_error_threshold = self.velocity_integral_kickin_factor * self.ship_params.u_max
        # add additional check to prevent integral windup when rpm is already at max, cant fight additional disturbances anyway
        # if np.abs(velocity_error) < vel_error_threshold and np.abs(rpm) < self.thruster_params.n_max:
        #     self.error_sum[0] += velocity_error * self.dt
        if np.abs(rpm) < self.thruster_params.n_max:
            self.error_sum[0] += velocity_error * self.dt

        if self.v_ref_prev != v_ref:
            self.error_sum[0] /= self.velocity_integral_reduction_factor # reduce integral term when changing reference velocity
        
        self.v_ref_prev = v_ref

        self.error_prev[0] = velocity_error

        # add additional check to prevent integral windup when alpha is already at max, cant fight additional disturbances anyway
        if np.abs(heading_error) < self.heading_threshold and np.abs(alpha) < self.thruster_params.alpha_max_sailing:
            self.error_sum[1] += heading_error * self.dt

        self.error_prev[1] = heading_error

        alpha = np.clip(alpha, -self.thruster_params.alpha_max_sailing, self.thruster_params.alpha_max_sailing)
        rpm = np.clip(rpm, 0, self.thruster_params.n_max)  # Allow thrust reversal

        T = self.thruster_params.Tnn * rpm**2  # Thrust per thruster
        X = 2 * T * np.cos(alpha)              # Both thrusters contribute to surge
        Y = 2 * T * np.sin(alpha)              # Both contribute to sway
        N = 2 * self.thruster_params.ly_ps * T * np.sin(alpha)  # Yaw from lateral offset
        tau = np.array([X, Y, N])


        return rpm, alpha, tau
    
    def compute_control_v2(self, vessel, heading_des, v_ref):  

        # same as above ust directly takes in des heading as argument instead of copmting des psi from a desired waypoint (needed for SAC training)
        
        # heading_error = desired_waypoint[2] - vessel.ned_states.state_vector_positions[2]
        heading_error = heading_des - vessel.ned_states.state_vector_positions[2]
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))  # Normalize angle

        Kp_alpha = self.Kp[1]
        Ki_alpha = self.Ki[1]
        Kd_alpha = self.Kd[1]
        error_sum_heading = self.error_sum[1]

        error_dot_heading = (heading_error - self.error_prev[1]) / self.dt

        alpha = Kp_alpha * heading_error + Ki_alpha * error_sum_heading + Kd_alpha * error_dot_heading
        
        # velocity controller
        # velocity_error = v_ref - np.linalg.norm(vessel.body_states.state_vector[:2])
        # do below instead of above to account for direction of velocity
        surge_velocity_sign = np.sign(vessel.body_states.state_vector[0])
        velocity_error = v_ref - surge_velocity_sign * np.linalg.norm(vessel.body_states.state_vector[:2])
        # can also replace above with just v_ref - vessel.body_states.state_vector[0] to account for direction of velocity but then dont accoutn for marginal sway velocity
        
        Kp_velocity = self.Kp[0]
        Ki_velocity = self.Ki[0]
        Kd_velocity = self.Kd[0]

        rpm = Kp_velocity * velocity_error + Ki_velocity * self.error_sum[0] - Kd_velocity * vessel.body_states.state_vector[0] # derivative acts on curr surge velocity
        # compute FF term based on steady state drag
        drag = vessel.get_drag_forces(v_ref, 0, 0)
        rpm_FF = np.sqrt(np.abs(drag[0]) / (self.thruster_params.Tnn * self.thruster_params.n_thrusters))
        rpm += rpm_FF
        
        ## Update integral sums and prev errors
        vel_error_threshold = self.velocity_integral_kickin_factor * self.ship_params.u_max
        # add additional check to prevent integral windup when rpm is already at max, cant fight additional disturbances anyway
        # if np.abs(velocity_error) < vel_error_threshold and np.abs(rpm) < self.thruster_params.n_max:
        #     self.error_sum[0] += velocity_error * self.dt
        if np.abs(rpm) < self.thruster_params.n_max:
            self.error_sum[0] += velocity_error * self.dt

        if self.v_ref_prev != v_ref:
            self.error_sum[0] /= self.velocity_integral_reduction_factor # reduce integral term when changing reference velocity
        
        self.v_ref_prev = v_ref

        self.error_prev[0] = velocity_error

        # add additional check to prevent integral windup when alpha is already at max, cant fight additional disturbances anyway
        if np.abs(heading_error) < self.heading_threshold and np.abs(alpha) < self.thruster_params.alpha_max_sailing:
            self.error_sum[1] += heading_error * self.dt

        self.error_prev[1] = heading_error

        alpha = np.clip(alpha, -self.thruster_params.alpha_max_sailing, self.thruster_params.alpha_max_sailing)

        return rpm, alpha
    
    # BELOW FOR UNIFIED CONTROLLER FROM BREIVIK, NOT USED FOR NOW

    # def compute_control_unified(self, vessel, desired_azimuth, desired_speed, heading_threshold=np.deg2rad(10)):
    #     """
    #     Compute the control input (tau) for the vessel to align with the desired azimuth and maintain the desired speed.

    #     Args:
    #         vessel (ManeuveringModel3DOF): The vessel object containing current states.
    #         desired_azimuth (float): Desired azimuth angle in radians (direction of desired velocity vector).
    #         desired_speed (float): Desired speed magnitude in m/s.
    #         heading_threshold (float): Threshold for heading error to update integral term.

    #     Returns:
    #         tau (np.array): Control input [tau_x, tau_y, tau_r].
    #         rpm (float): Thruster RPM.
    #         alpha (float): Thruster angle in radians.
    #     """
    #     # Parse current vessel states
    #     current_heading = vessel.ned_states.state_vector_positions[2]  # Current heading (psi)
    #     current_velocity = np.linalg.norm(vessel.body_states.state_vector[:2])  # Velocity magnitude
    #     current_yaw_rate = vessel.body_states.state_vector[2]  # Yaw rate (r)

    #     # Compute errors
    #     azimuth_error = desired_azimuth - current_heading
    #     azimuth_error = np.arctan2(np.sin(azimuth_error), np.cos(azimuth_error))  # Normalize angle
    #     speed_error = desired_speed - current_velocity

    #     # Update errors for PID control
    #     error = np.array([speed_error, azimuth_error])
    #     if np.abs(azimuth_error) < heading_threshold:
    #         self.error_sum[1] += error[1] * self.dt  # Integral term for azimuth error
    #     self.error_sum[0] += error[0] * self.dt  # Integral term for speed error

    #     # Compute control outputs
    #     alpha = (
    #         self.Kp[1] * azimuth_error +  # Proportional term for azimuth
    #         self.Ki[1] * self.error_sum[1] +  # Integral term for azimuth
    #         self.Kd[1] * -current_yaw_rate  # Derivative term for azimuth
    #     )
    #     rpm = (
    #         self.Kp[0] * error[0] +  # Proportional term for speed
    #         self.Ki[0] * self.error_sum[0] +  # Integral term for speed
    #         self.Kd[0] * (error[0] - self.error_prev[0]) / self.dt  # Derivative term for speed
    #     )

    #     alpha = np.arctan2(np.sin(alpha), np.cos(alpha))  # Normalize thruster angle

    #     # Clip RPM and alpha to physical limits
    #     rpm = np.clip(rpm, -self.ship_params.n_max, self.ship_params.n_max)  # Allow thrust reversal
    #     T = self.ship_params.Tnn * (rpm ** 2)  # Compute thrust based on RPM
    #     alpha = np.clip(alpha, -self.ship_params.alpha_max, self.ship_params.alpha_max)  # Limit thruster angle

    #     # Decompose thrust into forces and moments
    #     Fx = T * np.cos(alpha)  # Surge force
    #     Fy = T * np.sin(alpha)  # Sway force
    #     Mz = -Fy * self.ship_params.lx  # Yaw moment

    #     tau = np.array([Fx, Fy, Mz])  # Control input vector

    #     # Save errors for the next timestep
    #     self.error_prev = error

    #     return tau, rpm, alpha

