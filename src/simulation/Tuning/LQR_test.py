import numpy as np

import matplotlib.pyplot as plt

import sys
import os

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)

from models.ship_models.params import dave_parameters, thruster_parameters
from models.ship_models.maneuvering_3dof_model import ManeuveringModel3DOF

from controllers.dynamic_positioning_controller import DPController
from controllers.thrust_allocation import ThrustAllocationController
from controllers.params import SailingControllerParams, DPControllerParams

class LinearModel:
    def __init__(self, dt, vessel_params=dave_parameters, thruster_params=thruster_parameters):
        """
        Initialize the Linear Model for simulation.

        Args:
            dt (float): Timestep for the simulation.
            vessel_params (object): Parameters for the vessel model.
            thruster_params (object): Parameters for the thruster model.
        """
        self.dt = dt
        self.vessel_params = vessel_params
        self.thruster_params = thruster_params

        # Linearised model (negelct all higher order polynial terms, ignore C_RB for now)
        M = self.get_mass_matrix()
        D = self.get_linear_damping()

        self.A = -np.linalg.inv(M) @ D
        self.B = np.linalg.inv(M)
        self.C = np.eye(3)
        self.D = np.zeros((3, 3))

    def get_linear_damping(self):
        # taken from polynamil, negelct all higher order terms
        D = np.array([
            [self.vessel_params.px[0], self.vessel_params.px[1], 0],
            [0, self.vessel_params.py[0], 0],
            [0, 0, self.vessel_params.L ** 2 / 9 * self.vessel_params.py[0]]
        ])

        return D

    def get_mass_matrix(self):
        # page 135 of Fossen
        mass_rigid_body = np.array([
            [self.vessel_params.m, 0.0, 0.0],
            [0.0, self.vessel_params.m, self.vessel_params.m * self.vessel_params.x_g],
            [0.0, self.vessel_params.m * self.vessel_params.x_g, self.vessel_params.I_z]
        ])

        added_mass = np.array([
            [-self.vessel_params.X_du, 0.0, 0.0],
            [0.0, -self.vessel_params.Y_dv, -self.vessel_params.Y_dr],
            [0.0, -self.vessel_params.Y_dr, -self.vessel_params.N_dr]
        ])

        return mass_rigid_body + added_mass    

    def simulate_timestep(self, dt, tau_control, tau_disturbance, v_curr_body=[0.0, 0.0, 0.0]):
        """
        Simulate one timestep using the linearized model.

        Args:
            dt (float): timestep size
            tau_control (np.array): control input [tau_x, tau_y, tau_r]
            tau_disturbance (np.array): external disturbance forces/moments
            v_curr_body (np.array): current body-frame velocities [u, v, r]
        
        Returns:
            v_next (np.array): updated body-frame velocities [u, v, r]
        """
        # Current state
        v = np.array(v_curr_body)

        # Total input
        tau_total = np.array(tau_control) + np.array(tau_disturbance)

        # Linear dynamics: dv/dt = A v + B tau
        dv = self.A @ v + self.B @ tau_total

        # Euler integration
        v_next = v + dv * dt

        return v_next
    
from scipy.linalg import solve_continuous_are
import numpy as np

class LQRController:
    def __init__(self, linear_model, Q=None, R=None):
        """
        Initialize the LQR controller.

        Args:
            linear_model (LinearModel): an instance of the LinearModel containing A and B
            Q (np.ndarray): state cost matrix (3x3)
            R (np.ndarray): input cost matrix (3x3)
        """
        self.A = linear_model.A
        self.B = linear_model.B

        # Default weights if not specified
        if Q is None:
            Q = np.diag([10.0, 100.0, 10.0])  # Penalize v more (sway)
        if R is None:
            R = np.diag([1.0, 1.0, 1.0])  # Penalize all control inputs equally

        # Solve Riccati equation
        P = solve_continuous_are(self.A, self.B, Q, R)
        self.K = np.linalg.inv(R) @ self.B.T @ P

    def compute_control(self, desired_pose, actual_pose):
        psi = actual_pose[2]
        # wrap angle to [-pi, pi]
        desired_pose[2] = np.arctan2(np.sin(desired_pose[2]), np.cos(desired_pose[2]))
        mat = np.array([
            [np.cos(psi), -np.sin(psi), 0.0],
            [np.sin(psi), np.cos(psi), 0.0],
            [0.0, 0.0, 1.0]
        ])

        error_ned = desired_pose - actual_pose
        error_body = mat.T @ error_ned  # Transform error to
        error_body[2] = np.arctan2(np.sin(error_body[2]), np.cos(error_body[2]))  # Normalize angle

        # Compute control input
        tau = self.K @ error_body 
        return tau
    
from scipy.signal import place_poles
import numpy as np

from scipy.signal import place_poles
import numpy as np

def tune_dp_controller_with_pole_placement(linear_model, dynamics=None):
    """
    Tune a PD controller for DP using pole placement based on the linearized vessel model.
    Desired dynamics are specified using natural frequency and damping ratio per DOF.

    Args:
        linear_model (LinearModel): instance of your linearized model
        dynamics (dict): dictionary with keys 'surge', 'sway', 'yaw' and each value being a tuple:
                         (omega_n, zeta), where:
                            - omega_n: desired natural frequency
                            - zeta: desired damping ratio

    Returns:
        Kp (np.ndarray): proportional gain matrix (3,)
        Kd (np.ndarray): derivative gain matrix (3,)
    """
    if dynamics is None:
        dynamics = {
            'surge': (0.8, 1.0),  # (omega_n, zeta)
            'sway':  (0.7, 1.0),
            'yaw':   (0.5, 1.0)
        }

    A = linear_model.A
    B = linear_model.B

    Kp = np.zeros(3)
    Kd = np.zeros(3)

    for i, dof in enumerate(['surge', 'sway', 'yaw']):
        omega_n, zeta = dynamics[dof]

        # Compute pole pair
        real_part = -zeta * omega_n
        imag_part = omega_n * np.sqrt(max(0, 1 - zeta**2))  # robust for zeta > 1

        if imag_part > 0:
            poles = [real_part + 1j * imag_part, real_part - 1j * imag_part]
        else:
            poles = [real_part, real_part - 0.1]  # slight separation for double real roots

        # 2D system for the DOF
        A_dof = np.array([[0, 1],
                          [0, A[i, i]]])
        B_dof = np.array([[0],
                          [B[i, i]]])

        placed = place_poles(A_dof, B_dof, poles)
        gains = placed.gain_matrix  # shape (1, 2) = [Kp, Kd]

        Kp[i] = gains[0, 0]
        Kd[i] = gains[0, 1]

    return Kp, Kd
   
def compare_models_topdown(control_force, dt=0.1, total_time=100.0):
    """
    Simulates both the linear and nonlinear models under constant control input
    and plots:
    - The top-down NED position trajectories
    - The body-frame velocities [u, v, r] over time

    Args:
        control_force (np.array): constant control input [tau_x, tau_y, tau_r]
        dt (float): simulation timestep (s)
        total_time (float): total simulation duration (s)
    """
    # Instantiate models
    linear_model = LinearModel(dt)
    nonlinear_model = ManeuveringModel3DOF(dave_parameters, thruster_params=thruster_parameters)

    # Simulation setup
    steps = int(total_time / dt)
    disturbance = np.zeros(3)
    time_array = np.linspace(0, total_time, steps)

    # Storage
    lin_positions = []
    nonlin_positions = []
    lin_velocities = []
    nonlin_velocities = []

    # Initial state
    lin_state = np.zeros(3)  # [u, v, r]
    lin_position = np.zeros(3)  # [x, y, psi]

    for _ in range(steps):
        # --- Linear model ---
        lin_state = linear_model.simulate_timestep(dt, control_force, disturbance, v_curr_body=lin_state)

        # integrate linear pose in NED
        R = nonlinear_model.rotation_body_to_ned(psi=lin_position[2])
        ned_dot = R @ lin_state
        lin_position += ned_dot * dt
        lin_position[2] = np.arctan2(np.sin(lin_position[2]), np.cos(lin_position[2]))

        lin_positions.append(lin_position[:2].copy())
        lin_velocities.append(lin_state.copy())

        # --- Nonlinear model ---
        nonlinear_model.simulate_timestep(dt, control_force, disturbance)
        nonlin_positions.append([
            nonlinear_model.ned_states.x,
            nonlinear_model.ned_states.y
        ])
        nonlin_velocities.append(nonlinear_model.body_states.state_vector)

    # Convert to arrays
    lin_positions = np.array(lin_positions)
    nonlin_positions = np.array(nonlin_positions)
    lin_velocities = np.array(lin_velocities)
    nonlin_velocities = np.array(nonlin_velocities)

    # --- Top-down NED plot ---
    plt.figure(figsize=(8, 6))
    plt.plot(lin_positions[:, 1], lin_positions[:, 0], label="Linear Model", linestyle="--")
    plt.plot(nonlin_positions[:, 1], nonlin_positions[:, 0], label="Nonlinear Model", linestyle="-")
    plt.xlabel("East [m]")
    plt.ylabel("North [m]")
    plt.title("Top-down NED Trajectory Comparison")
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # --- Body-frame velocities plot ---
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    labels = ['Surge velocity u [m/s]', 'Sway velocity v [m/s]', 'Yaw rate r [rad/s]']
    for i in range(3):
        axs[i].plot(time_array, lin_velocities[:, i], label='Linear Model', linestyle='--')
        axs[i].plot(time_array, nonlin_velocities[:, i], label='Nonlinear Model', linestyle='-')
        axs[i].set_ylabel(labels[i])
        axs[i].grid(True)
        if i == 0:
            axs[i].legend()
    axs[2].set_xlabel("Time [s]")
    plt.suptitle("Body-Frame Velocities Comparison")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
def simulate_position_keeping_lqr_vs_pid(desired_pose, dt=0.1, total_time=100.0, Q=None, R=None, linear=True, Kp=None, Kd=None, Ki= None):
    """
    Simulate position keeping using both LQR and PID (DP) controllers.

    Args:
        desired_pose (np.ndarray): Target pose in NED frame [x, y, psi]
        dt (float): Simulation timestep (s)
        total_time (float): Total simulation time (s)
        Q (np.ndarray): LQR state cost matrix
        R (np.ndarray): LQR input cost matrix
        linear (bool): If True, use linear model; otherwise use full nonlinear ManeuveringModel3DOF
    """
    steps = int(total_time / dt)
    time_array = np.linspace(0, total_time, steps)

    # Models and controller setup
    if linear:
        vessel_lqr = vessel_pid = LinearModel(dt)
    else:
        vessel_lqr = ManeuveringModel3DOF(dave_parameters, thruster_params=thruster_parameters)
        vessel_pid = ManeuveringModel3DOF(dave_parameters, thruster_params=thruster_parameters)
    if Ki is not None and Kp is not None and Kd is not None:
        dp_controller_params = DPControllerParams()
        dp_controller_params.Kp = np.diag(Kp)
        dp_controller_params.Kd = np.diag(Kd)
        dp_controller_params.Ki = np.diag(Ki)
    else:
        dp_controller_params = DPControllerParams()
    dp_controller = DPController(dt, dp_controller_params)

    # LQR gain
    A = LinearModel(dt).A
    B = LinearModel(dt).B
    if Q is None:
        Q = np.diag([1, 25, 1])
    if R is None:
        R = np.diag([1, 1, 1])
    P = solve_continuous_are(A, B, Q, R)
    K_lqr = np.linalg.inv(R) @ B.T @ P

    results = {'lqr': {'positions': [], 'headings': [], 'velocities': [], 'taus': []},
               'pid': {'positions': [], 'headings': [], 'velocities': [], 'taus': []}}

    for controller_type, vessel in zip(['lqr', 'pid'], [vessel_lqr, vessel_pid]):
        v = np.zeros(3)
        pose = np.zeros(3)
        dp_controller.error_sum[:] = 0.0
        dp_controller.error_prev[:] = 0.0

        for _ in range(steps):
            if controller_type == 'lqr':
                psi = pose[2]
                Rb2n = np.array([[np.cos(psi), -np.sin(psi), 0.0],
                                 [np.sin(psi), np.cos(psi), 0.0],
                                 [0.0, 0.0, 1.0]])
                desired = desired_pose.copy()
                desired[2] = np.arctan2(np.sin(desired[2]), np.cos(desired[2]))
                error_ned = desired - pose
                error_body = Rb2n.T @ error_ned
                error_body[2] = np.arctan2(np.sin(error_body[2]), np.cos(error_body[2]))
                tau = K_lqr @ error_body
            else:
                class DummyVessel:
                    def __init__(self, pose, v):
                        self.ned_states = type('', (), {})()
                        self.ned_states.state_vector_positions = pose.copy()
                        self.body_states = type('', (), {})()
                        self.body_states.state_vector = v.copy()
                        self.rotation_body_to_ned = lambda: np.array([
                            [np.cos(pose[2]), -np.sin(pose[2]), 0.0],
                            [np.sin(pose[2]), np.cos(pose[2]), 0.0],
                            [0.0, 0.0, 1.0]
                        ])
                tau = dp_controller.compute_control(DummyVessel(pose, v), desired_pose)

            tau[0] = np.clip(tau[0], -thruster_parameters.Xmax, thruster_parameters.Xmax)
            tau[1] = np.clip(tau[1], -thruster_parameters.Ymax, thruster_parameters.Ymax)
            tau[2] = np.clip(tau[2], -thruster_parameters.Mmax, thruster_parameters.Mmax)

            if linear:
                v = vessel.simulate_timestep(dt, tau, np.zeros(3), v)
                Rn = np.array([[np.cos(pose[2]), -np.sin(pose[2]), 0],
                               [np.sin(pose[2]), np.cos(pose[2]), 0],
                               [0, 0, 1]])
                ned_dot = Rn @ v
                pose += ned_dot * dt
                pose[2] = np.arctan2(np.sin(pose[2]), np.cos(pose[2]))
            else:
                vessel.simulate_timestep(dt, tau, np.zeros(3))
                v = vessel.body_states.state_vector.copy()
                pose = vessel.ned_states.state_vector_positions.copy()

            results[controller_type]['positions'].append(pose[:2].copy())
            results[controller_type]['headings'].append(pose[2])
            results[controller_type]['velocities'].append(v.copy())
            results[controller_type]['taus'].append(tau.copy())

    # Convert to arrays
    for k in results:
        for sub in results[k]:
            results[k][sub] = np.array(results[k][sub])

    # --- Plots ---
    plt.figure(figsize=(8, 6))
    plt.plot(results['lqr']['positions'][:, 1], results['lqr']['positions'][:, 0], label="LQR")
    plt.plot(results['pid']['positions'][:, 1], results['pid']['positions'][:, 0], label="PID", linestyle="--")
    plt.plot(desired_pose[1], desired_pose[0], 'rx', label='Target Pose', markersize=10)
    plt.xlabel("East [m]")
    plt.ylabel("North [m]")
    plt.title("Top-down NED Position Keeping")
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for i, label in enumerate(['u [m/s]', 'v [m/s]', 'r [rad/s]']):
        axs[i].plot(time_array, results['lqr']['velocities'][:, i], label='LQR')
        axs[i].plot(time_array, results['pid']['velocities'][:, i], label='PID', linestyle='--')
        axs[i].set_ylabel(label)
        axs[i].grid(True)
    axs[0].legend()
    axs[2].set_xlabel("Time [s]")
    plt.suptitle("Body Velocities")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    # --- Control effort plot ---
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    tau_labels = ['Tau_x [N]', 'Tau_y [N]', 'Tau_r [Nm]']
    for i in range(3):
        axs[i].plot(time_array, results['lqr']['taus'][:, i], label='LQR')
        axs[i].plot(time_array, results['pid']['taus'][:, i], label='PID', linestyle='--')
        axs[i].set_ylabel(tau_labels[i])
        axs[i].grid(True)
    axs[0].legend()
    axs[2].set_xlabel("Time [s]")
    plt.suptitle("Control Input Comparison")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    # --- NED state evolution ---
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ned_labels = ['North x [m]', 'East y [m]', 'Yaw ψ [rad]']
    for i in range(3):
        lqr_data = results['lqr']['positions'][:, i] if i < 2 else results['lqr']['headings']
        pid_data = results['pid']['positions'][:, i] if i < 2 else results['pid']['headings']
        axs[i].plot(time_array, lqr_data, label='LQR')
        axs[i].plot(time_array, pid_data, label='PID', linestyle='--')
        axs[i].set_ylabel(ned_labels[i])
        axs[i].grid(True)
    axs[0].legend()
    axs[2].set_xlabel("Time [s]")
    plt.suptitle("NED State Evolution")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    plt.show()

if __name__ == "__main__":
    # control_force = np.array([1.0, 0.0, 0.0])  # No control input
    # compare_models_topdown(control_force)
    Q = np.diag([4, 10, 2])  # Penalize v more (sway)
    R = np.diag([1.0, 0.7, 1.0])  # Penalize all control inputs equally
    desired_pose = np.array([5.0, 5.0, np.deg2rad(180)])
    
    dynamics = {
        'surge': (0.5, 1.0),   # omega_n = 0.9, zeta = 1.0 (critically damped)
        'sway':  (0.5, 1.0),
        'yaw':   (0.5, 1.0)
    }

    # Below PID gains based on pole placement
    Kp, Kd = tune_dp_controller_with_pole_placement(LinearModel(dt=0.1), dynamics)
    Ki = [0.05, 0.01, 0.055]  # Use the same Ki as in DPControllerParams

    # Below PID gains based on manual tuning
    Kp = [4.5, 2,  1.5] # x, y, psi
    Ki = [0.05, 0.01, 0.055] # Ki gain for y much lower than for x as y motion is much slower meaning it takes longer for vessel to reach desired wp meaning integral has more time to build up causing overshoot
    Kd = [20, 13.5, 4.5]
    simulate_position_keeping_lqr_vs_pid(desired_pose, dt=0.1, total_time=100.0, Q=Q, R=R, linear=False, Kp=Kp, Kd=Kd, Ki=Ki)
