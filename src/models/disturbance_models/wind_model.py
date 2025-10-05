import numpy as np
import matplotlib.pyplot as plt

class WindModel:
    def __init__(self, dt, shpars, wind_model_params):
        self.params = shpars
        self.sigma_gust = wind_model_params.sigma_gust
        self.T_gust = wind_model_params.T_gust # time constant for gusts (decay time)
        self.gust_speeds = np.array([0, 0]) # gust for u and v (in ned frame)
        self.dt = dt

    def simulate_gust(self, dt):
        # simulate a slow varying gust at each timestep 
        # v_wind is the average wind speed, beta_wind is the average wind direction
        
        # using Ornstein-Uhlenbeck process to simulate gusts (see paper for derivation)
        Vx_k = self.gust_speeds[0]
        Vy_k = self.gust_speeds[1]

        beta = 1 / self.T_gust
        # below solutions are not stable for large betas
        # Vx_k1 = Vx_k * (1 - beta * dt) + np.sqrt(2 * beta * self.sigma_gust ** 2 * dt) * np.random.normal(0, 1)
        # Vy_k1 = Vy_k * (1 - beta * dt) + np.sqrt(2 * beta * self.sigma_gust ** 2 * dt) * np.random.normal(0, 1)

        # below more stable solution
        e_decay = np.exp(-dt / self.T_gust)
        std_dev = self.sigma_gust * np.sqrt(1 - e_decay**2)
        Vx_k1 = Vx_k * e_decay + std_dev * np.random.normal()
        Vy_k1 = Vy_k * e_decay + std_dev * np.random.normal()


        self.gust_speeds = np.array([Vx_k1, Vy_k1]) # this is is ned frame

        # compute new V_wind and beta_wind
        v_gust = np.sqrt(Vx_k1 ** 2 + Vy_k1 ** 2)
        beta_gust = np.arctan2(Vy_k1, Vx_k1) # atan2 ensures correct quadrant for the wind angle

        return v_gust, beta_gust


    def wind_force(self, v_wind, beta_wind, body_velocities, ned_positions, simulate_gust=True):
        # takes in an average wind speed and an outgoing wind direction angle (in ned frame) and outputs the force and torque on the vessel in body frame

        # Simulate wind gust
        # Below check used to compute FF wind force in simulation without re running the gust simulation for 2nd time in main loop
        if simulate_gust:
            v_gust, beta_gust = self.simulate_gust(self.dt)
        else:
            v_gust = 0
            beta_gust = 0

        # 1. Convert mean wind and gust to NED components
        u_mean = v_wind * np.cos(beta_wind)
        v_mean = v_wind * np.sin(beta_wind)
        
        u_gust = v_gust * np.cos(beta_gust)
        v_gust_ned = v_gust * np.sin(beta_gust)

        # 2. Combine wind vectors
        u_total = u_mean + u_gust
        v_total = v_mean + v_gust_ned

        # 3. Convert back to polar (v, beta)
        v_total_mag = np.sqrt(u_total**2 + v_total**2)
        beta_total = np.arctan2(v_total, u_total)

        # round to 2 decimal places, to avoid floating point errors
        # v_total_mag = np.round(v_total_mag, 2)
        # beta_total = np.round(beta_total, 2)

        # note: gamma wind is wrt body frame, beta_wind wrt NED frame
        v_relative, gamma_wind = self.get_rel_wind_velocity(v_total_mag, beta_total, body_velocities, ned_positions)

        # round to 2 decimal places, to avoid floating point errors
        # v_relative = np.round(v_relative, 2)
        # gamma_wind = np.round(gamma_wind, 2)

        # params taken from table 8.3 of Fossen book (p.192)
        cd_trans = 0.85
        cd_l_af_0 = 0.55
        cd_l_af_pi = 0.65
        delta = 0.6
        k = 1.4
        s_l = 0.0 # lateral offset between centroid of A_lateral and c.o.g 

        if np.abs(gamma_wind) <= np.pi/2:
            cd_l_af = cd_l_af_0
        else:
            cd_l_af = cd_l_af_pi

        cd_lat = cd_l_af * self.params.A_frontal / self.params.A_lateral

        C_X = -cd_lat * self.params.A_lateral / self.params.A_frontal * np.cos(gamma_wind) / (1- delta / 2 * (1 - cd_lat / cd_trans) * np.sin(2*gamma_wind) ** 2)
        C_Y = -cd_trans * np.sin(gamma_wind) / (1- delta / 2 * (1 - cd_lat / cd_trans) * np.sin(2*gamma_wind) ** 2)
        # below logic is only way to get abs(C_N(-90)) = abs(C_N(90)) = 0 
        # if you just always subtract pi/2, when gamma_wind = -180, you get difference of -3pi/2 whereas with gamma = +180, you get pi/2, 
        # should be the same as boat profile symmetrical about x axis!!!!!!
        if gamma_wind <= 0:

            angle = -gamma_wind - np.pi/2
        else:
            angle = gamma_wind - np.pi/2

        C_N = C_Y * (s_l / self.params.L - 0.18 * (angle)) 

        tau = 0.5 * self.params.density * v_relative ** 2 * np.array([C_X * self.params.A_frontal, C_Y * self.params.A_lateral, C_N * self.params.A_lateral * self.params.L])

        r = self.rotation_body_to_ned(ned_positions[2])
        tau_ned =np.dot(r, tau)

        return tau, tau_ned, v_total_mag, beta_total
  
    def get_rel_wind_velocity(self, v_wind, beta_wind, body_velocities, ned_positions):
        # as taken from fossen page 189
        # 1. unwrap the heading and beta_wind angle to be between 0 and 2pi instead of -pi and pi
        # to follow fossen convention
        heading = ned_positions[2]
        if heading < 0:
            heading = 2*np.pi + heading
        if beta_wind < 0:
            beta_wind = 2*np.pi + beta_wind


        u_w = v_wind * np.cos(beta_wind - heading)
        v_w = v_wind * np.sin(beta_wind - heading)

        u_rw = body_velocities[0] - u_w
        v_rw = body_velocities[1] - v_w

        velocity_rw = np.sqrt(u_rw ** 2 + v_rw ** 2)
        gamma_wind = np.arctan2(v_rw, u_rw)  # atan2 ensures correct quadrant for the wind angle

        return velocity_rw, gamma_wind
    
    def rotation_body_to_ned(self, heading):

        R = np.array([[np.cos(heading), -np.sin(heading), 0],
                      [np.sin(heading), np.cos(heading), 0],
                      [0, 0, 1]])
        return R
    
    def plot_wind_force(self, v_wind):
        # plots wind force as a function of beta (on x axis) and forces (on y axis) on 3 subplots
        # beta is the angle of the wind wrt the NED frame
        beta_wind = np.linspace(-np.pi, np.pi, 100)
        forces = np.zeros((3, beta_wind.shape[0]))

        gamma_wind_list = []

        v_wind_actual_list = []
        v_wind_avg_list = []

        for i in range(beta_wind.shape[0]):
            forces[:, i], forces_ned, v_wind_actual, beta_wind_actual = self.wind_force(v_wind, beta_wind[i], np.array([0, 0, 0]), np.array([0, 0, 0]))
            v_relative, gamma_wind = self.get_rel_wind_velocity(v_wind, beta_wind[i], np.array([0, 0, 0]), np.array([0, 0, 0]))
            gamma_wind_list.append(gamma_wind)

            v_wind_actual_list.append(v_wind_actual)
            v_wind_avg_list.append(v_wind)

        fig, axs = plt.subplots(4, 1, figsize=(10, 15))
        axs[0].plot(beta_wind, forces[0, :])
        axs[0].set_title('X force')
        axs[1].plot(beta_wind, forces[1, :])
        axs[1].set_title('Y force')
        axs[2].plot(beta_wind, forces[2, :])
        axs[2].set_title('N force')
        axs[3].plot(beta_wind, gamma_wind_list)
        axs[3].set_title('gamma_wind, incoming wind angle')

        # plot the actual wind speed and the average wind speed
        plt.figure()
        plt.plot(beta_wind, v_wind_actual_list, label='actual wind speed')
        plt.plot(beta_wind, v_wind_avg_list, label='average wind speed')
        plt.legend()

        plt.show()

class WindSensor:

    def __init__(self, params):
        self.sigma_v = params.sigma_v
        self.bias_v = params.bias_v
        self.sigma_beta = params.sigma_beta
        self.bias_beta = params.bias_beta
    
    def measure_wind(self, v_wind, beta_wind):
        # measure wind in ned frame
        v_wind_meas = v_wind + np.random.normal(0, self.sigma_v) + self.bias_v
        beta_wind_meas = beta_wind + np.random.normal(0, self.sigma_beta) + self.bias_beta

        beta_wind_meas = np.arctan2(np.sin(beta_wind_meas), np.cos(beta_wind_meas))  # Normalize angle

        return v_wind_meas, beta_wind_meas
    
class WindObserver:
    def __init__(self, dt, params):
        self.dt = dt
        self.alpha_v = np.exp(-dt / params.tau_v)
        self.alpha_beta = np.exp(-dt / params.tau_beta)
        self.v_est = 0.0
        self.beta_est = 0.0
        self.initialized = False

    def get_wind_states(self, v_meas, beta_meas):
        if not self.initialized:
            self.v_est = v_meas
            self.beta_est = beta_meas
            self.initialized = True
        else:
            self.v_est = self.alpha_v * self.v_est + (1 - self.alpha_v) * v_meas

            # Use angle-aware filtering for beta:
            sin_beta = np.sin(self.beta_est)
            cos_beta = np.cos(self.beta_est)
            sin_meas = np.sin(beta_meas)
            cos_meas = np.cos(beta_meas)

            sin_filtered = self.alpha_beta * sin_beta + (1 - self.alpha_beta) * sin_meas
            cos_filtered = self.alpha_beta * cos_beta + (1 - self.alpha_beta) * cos_meas
            self.beta_est = np.arctan2(sin_filtered, cos_filtered)

        return self.v_est, self.beta_est

    


if __name__ == "__main__":
    import sys
    sys.path.append("/Users/ugomunzi/Documents/Projects/Thesis_v2")
    from src.models.ship_models.params import dave_parameters
    from src.models.disturbance_models.params import WindModelParams, WindSensorParams, WindObserverParams
    shpars = dave_parameters()
    dt = 0.1
    sigma_gust = 0.2
    T_gust = 20
    wm = WindModel(dt, shpars, WindModelParams())
    sensor = WindSensor(WindSensorParams())
    observer = WindObserver(dt, WindObserverParams())
    v_wind_avg = 5
    beta_avg = np.deg2rad(0)
    # note to relate this to fulls scale model vessel windspeed do U_fullscale = U_model * sqrt(L_fullscale / L_model) = 5 * U_model, by equating froude numbers
    wm.plot_wind_force(v_wind_avg)
    v_wind_list = []
    beta_wind_list = []
    v_wind_meas_list = []
    beta_wind_meas_list = []

    v_wind_observer_list = []
    beta_wind_observer_list = []

    for t in np.arange(0, 100, dt):
        tau, tau_ned, v_wind, beta_wind = wm.wind_force(v_wind_avg, beta_avg, np.array([0.6, 0, 0]), np.array([0, 0, 0]))
        v_wind_meas, beta_wind_meas = sensor.measure_wind(v_wind, beta_wind)
        v_wind_obs, beta_wind_obs = observer.get_wind_states(v_wind_meas, beta_wind_meas)
        v_wind_list.append(v_wind)
        beta_wind_list.append(beta_wind)
        v_wind_meas_list.append(v_wind_meas)
        beta_wind_meas_list.append(beta_wind_meas)
        v_wind_observer_list.append(v_wind_obs)
        beta_wind_observer_list.append(beta_wind_obs)
    
    v_wind = np.array(v_wind_list)
    beta_wind = np.array(beta_wind_list)
    v_wind_meas = np.array(v_wind_meas_list)
    beta_wind_meas = np.array(beta_wind_meas_list)
    v_wind_obs = np.array(v_wind_observer_list)
    beta_wind_obs = np.array(beta_wind_observer_list)
    
        
    plt.plot(np.arange(0, 100, dt), v_wind, label='actual wind speed')
    plt.plot(np.arange(0, 100, dt), v_wind_meas, label='measured wind speed')
    plt.plot(np.arange(0, 100, dt), v_wind_obs, label='observed wind speed')
    plt.axhline(y=v_wind_avg, color='r', linestyle='--', label='average wind speed')
    plt.plot
    plt.xlabel('time')
    plt.ylabel('wind speed')
    plt.legend()
    plt.grid()

    plt.figure()
    plt.plot(np.arange(0, 100, dt), np.rad2deg(beta_wind), label='actual wind angle')
    plt.plot(np.arange(0, 100, dt), np.rad2deg(beta_wind_meas), label='measured wind angle')
    plt.plot(np.arange(0, 100, dt), np.rad2deg(beta_wind_obs), label='observed wind angle')
    plt.axhline(y=np.rad2deg(beta_avg), color='r', linestyle='--', label='average wind angle')
    plt.xlabel('time')
    plt.ylabel('wind angle')
    plt.legend()
    plt.grid()
    plt.show()

