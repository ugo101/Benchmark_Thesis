import numpy as np

class WindModelParams:

    # sigma_gust = 0.1 # Standard deviation of the gust speed (m/s), used both for Vx and Vy gusts
    sigma_gust = 0
    T_gust = 30 # Time constant for gusts (seconds) (decay factor)

class WindSensorParams:
    sigma_v = 0.1 # Standard deviation of the wind speed measurement noise (m/s)
    bias_v = 0.0 # Bias of the wind speed measurement (m/s)
    sigma_beta = np.deg2rad(1) # Standard deviation of the wind direction measurement noise (rad)
    bias_beta = np.deg2rad(0) # Bias of the wind direction measurement (rad)

class WindObserverParams:
    # the lower the tau, the more reponsive the observer, i.e. less weight on previous measurements
    tau_v = 1.0 # Time constant for wind speed observer (seconds)
    tau_beta = 1.0 # Time constant for wind direction observer (seconds)