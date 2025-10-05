import numpy as np

class DPControllerParams:

    Kp = np.diag([4.5, 2,  1.5]) # x, y, psi
    Ki = np.diag([0.05, 0.01, 0.055]) # Ki gain for y much lower than for x as y motion is much slower meaning it takes longer for vessel to reach desired wp meaning integral has more time to build up causing overshoot
    # Ki = np.diag([0.3, 0.04, 0.04])
    Kd = np.diag([20, 13.5, 4.5])

    # # below foudn using pole placement with linearised model
    # Kp = np.diag([12.62073373, 45.94681345,  3.30667635])
    # Kd = np.diag([ 42.71159633, 153.01133362,   9.69188516]) # no derivative term for DP controller
    # Ki = np.diag([0.05, 0.01, 0.055]) # Ki gain for y much lower than for x as y motion is much slower meaning it takes longer for vessel to reach desired wp meaning integral has more time to build up causing overshoot
    
    # below used to activate integral term only when withing the threshold
    distance_threshold = 1.0 # gains were tuned with this cutoff point, however, this doesnt allow for disturbance rejection
    heading_threshold = np.deg2rad(20)

class SailingControllerParams:

    K_p = np.array([10000, -4.0]) # velocity error, heading error
    K_i = np.array([2500.0, -0.04]) 
    K_d = np.array([300,  -12])

    # below used to activate integral term only when withing the threshold
    velocity_integral_kickin_factor = 0.0753 # percentage of max speed (this is equal to 0.05 m/s for v_max = 0.664 m/s)
    velocity_integral_reduction_factor = 2 # reduces the integral term by this factor when a new reference velocity is recieved
    heading_threshold = np.deg2rad(20)
