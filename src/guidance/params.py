import numpy as np

class ControllerSelectionParams:
    dist_threshold_dp = 1.0 # increase for edge cases (when disturbance max, sailing controller might struggle to guide vessel to within 0.,5m radius around final dockign wp)
    heading_threshold = np.deg2rad(5) # only switch to sailing when within this heading threshold from 2nd wp

    # below not used anymore
    dist_threshold_sailing = 1.0 # used to profgress through trajectory during sailing phase, less stringent than dp threshold as accuracy less important during sailing

class LineOfSightParams:
    lookahead_distance = 2  # meters

class LPFilterParams:
    omega_x = 0.1
    omega_y = 0.1 # slower as sway motion is slow anyways
    omega_yaw = 0.2 