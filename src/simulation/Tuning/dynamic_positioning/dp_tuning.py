import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import sys
import os

# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)

from simulation.metrics import ControllerMetrics

# import models
from models.ship_models.maneuvering_3dof_model import ManeuveringModel3DOF
from models.ship_models.thruster_model import Thruster
from models.ship_models.params import thruster_parameters, dave_parameters
from models.disturbance_models.wind_model import WindModel
from models.disturbance_models.params import WindModelParams

# import lp filter guidance
from guidance.params import LPFilterParams
from guidance.low_pass_filter import LPFilter

# import controllers
from controllers.thrust_allocation import ThrustAllocationController
from controllers.params import DPControllerParams

import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.transparent'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['figure.figsize'] = (10, 8)   # fixed figure size for all plots
plt.rcParams['figure.dpi'] = 100           # consistent resolution
plt.rcParams['axes.titlesize'] = 18       # uniform title size
plt.rcParams['axes.labelsize'] = 18      # uniform label size
plt.rcParams['legend.title_fontsize'] = 14  # uniform legend title size
plt.rcParams['legend.fontsize'] = 14        # uniform legend size
plt.rcParams['xtick.labelsize'] = 14   # x-axis tick label size
plt.rcParams['ytick.labelsize'] = 14   # y-axis tick label size


def DPcontroller(dt, vessel, desired_pose, error_sum, error_prev, disturbance_body, Kp=DPControllerParams().Kp, Ki=DPControllerParams().Ki, Kd=DPControllerParams().Kd, integral_antiwindup=True, feedforward=True):
    current_position = np.array(vessel.ned_states.state_vector_positions)  # [x, y, psi]
    error_ned = desired_pose - current_position

    # Transform error to body frame
    R = vessel.rotation_body_to_ned().T  # Transpose to convert NED to body frame
    error_body = R @ error_ned

    error_body[2] = np.arctan2(np.sin(error_body[2]), np.cos(error_body[2])) # normalise angle to shortest rotation

    proportional = np.dot(Kp, error_body)
    integral = np.dot(Ki, error_sum)
    derivative = np.dot(Kd, (error_body - error_prev) / dt)  # Use velocity states directly 

    tau = proportional + integral + derivative

    if feedforward:
        # convert disturbance to new body frame (accoutn for heading change)
        disturbance_body = R.T @ disturbance_body
        tau -= np.array(disturbance_body)

    # integral antiwindu
    if integral_antiwindup:

        if np.abs(tau[0]) < thruster_parameters().Xmax:
            error_sum[0] += error_body[0] * dt
        if np.abs(tau[1]) < thruster_parameters().Ymax:
            error_sum[1] += error_body[1] * dt
        if np.abs(error_body[2]) < DPControllerParams.heading_threshold and np.abs(tau[2]) < thruster_parameters().Mmax:
            error_sum[2] += error_body[2] * dt
    
    else:
        error_sum += error_body * dt
    
    error_prev = error_body

    

    return tau, error_sum, error_prev

def simulate_setpoint_regulation(dt, t_total, pose_ref, disturbance_body=[0, 0 ,0], lp_filter=True, integral_antiwindup=True, feedforward=True, Kp=DPControllerParams().Kp, Ki=DPControllerParams().Ki, Kd=DPControllerParams().Kd):

    error_sum = np.zeros(3)
    error_prev = np.zeros(3)

    t_list = np.arange(0, t_total, dt)
    u_list = []
    v_list = []
    r_list = []
    x_list = []
    y_list = []
    psi_list = []
    x_des_list = []
    y_des_list = []
    psi_des_list = []

    alpha_desired = [] # ps, sb
    n_desired = [] # ps, sb
    alpha_actual = [] # ps, sb
    n_actual = [] # ps, sb

    tau_des_list = []
    tau_actual_list = []

    # initialise models
    init_body_velocities = [0.0, 0.0, 0.0]
    init_ned_position = [0.0, 0.0, 0]
    vessel = ManeuveringModel3DOF(dave_parameters, states_init=init_body_velocities, ned_position_init=init_ned_position)
    init_rpm_alpha = np.array([0.0, 0.0])
    thruster_ps = Thruster(thruster_parameters, 'portside', init_rpm_alpha)
    thruster_sb = Thruster(thruster_parameters, 'starboard', init_rpm_alpha)
    # initialise thrust allocation controller
    thrust_allocation = ThrustAllocationController(thruster_parameters)

    # initialise lp_filter
    lp_filter_guidance = LPFilter(dt, init_ned_position, LPFilterParams())
    
    for i, t in enumerate(t_list):
        if lp_filter:
            desired_wp = lp_filter_guidance.simulate_timestep(pose_ref)
        else:
            desired_wp = pose_ref
        # compute control action
        tau, error_sum, error_prev = DPcontroller(dt, vessel, desired_wp, error_sum, error_prev, disturbance_body, Kp=Kp, Ki=Ki, Kd=Kd, 
                                                  integral_antiwindup=integral_antiwindup, feedforward=feedforward)

        alpha_ps, rpm_ps, alpha_sb, rpm_sb = thrust_allocation.allocate_thrust(tau[0], tau[1], tau[2])

        tau_ps = thruster_ps.simulate_timestep(dt, rpm_ps, alpha_ps)
        tau_sb = thruster_sb.simulate_timestep(dt, rpm_sb, alpha_sb)
        tau_control = tau_ps + tau_sb

        vessel.simulate_timestep(dt, tau_control, disturbance_body)

        # save states
        u_list.append(vessel.body_states.state_vector[0])
        v_list.append(vessel.body_states.state_vector[1])
        r_list.append(vessel.body_states.state_vector[2])
        x_list.append(vessel.ned_states.state_vector_positions[0])
        y_list.append(vessel.ned_states.state_vector_positions[1])
        psi_list.append(vessel.ned_states.state_vector_positions[2])
        x_des_list.append(desired_wp[0])
        y_des_list.append(desired_wp[1])
        psi_des_list.append(desired_wp[2])
        tau_des_list.append(tau)
        tau_actual_list.append(tau_control)
        alpha_desired.append([alpha_ps, alpha_sb])
        n_desired.append([rpm_ps, rpm_sb])
        alpha_actual.append([thruster_ps.alpha, thruster_sb.alpha])
        n_actual.append([thruster_ps.rpm, thruster_sb.rpm])

    return t_list, u_list, v_list, r_list, x_list, y_list, psi_list, x_des_list, y_des_list, psi_des_list, tau_des_list, tau_actual_list, alpha_desired, n_desired, alpha_actual, n_actual

def plot_setpoint(
    dt, t_total, pose_ref,
    disturbance_list,                 # [disturbance_x, disturbance_y, disturbance_mz]
    integral_antiwindup=True, lp_filter=True,
    Kp=DPControllerParams().Kp, Ki=DPControllerParams().Ki, Kd=DPControllerParams().Kd,
    plot_feedforward=True,
    save_path="/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/dynamic_positioning/figures_final/position_keeping_6subplots.pdf"
):
    """
    Generate a single figure with 6 subplots:
      Row 1: x-position vs time | Fx (tau_x) vs time
      Row 2: y-position vs time | Fy (tau_y) vs time
      Row 3: psi [deg] vs time  | Mz (tau_z) vs time

    disturbance_list must contain three disturbance vectors (or callables/arrays acceptable
    by simulate_setpoint_regulation), applied separately for the x, y, and psi tests.
    """

    import matplotlib.pyplot as plt
    import numpy as np

    # --- Prepare figure and axes: 3 rows (x,y,psi) × 2 cols (pose, force)
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(10, 8), constrained_layout=True)
    ax_x, ax_fx = axes[0]
    ax_y, ax_fy = axes[1]
    ax_psi, ax_mz = axes[2]

    # Titles for columns
    ax_x.set_title("Position Response")
    # ax_y.set_title("Position Keeping (y)")
    # ax_psi.set_title("Position Keeping (ψ)")

    ax_fx.set_title("Force Response")
    # ax_fy.set_title("Control Effort (Fy)")
    # ax_mz.set_title("Control Effort (Mz)")

    # Helper to run one DOF case and plot on the appropriate row
    def run_and_plot(disturbance, dof_index, ax_pose, ax_force, color, label_suffix):
        """
        dof_index: 0 -> x/Fx, 1 -> y/Fy, 2 -> psi/Mz
        """
        # --- No feedforward
        results = simulate_setpoint_regulation(
            dt, t_total, pose_ref,
            disturbance_body=disturbance,
            integral_antiwindup=integral_antiwindup,
            feedforward=False, lp_filter=lp_filter,
            Kp=Kp, Ki=Ki, Kd=Kd
        )
        (t, u, v, r, x, y, psi,
         x_des, y_des, psi_des,
         tau_des, tau_actual,
         alpha_desired, n_desired, alpha_actual, n_actual) = results

        tau_actual = np.asarray(tau_actual)

        # --- With feedforward (optional)
        if plot_feedforward:
            results_ff = simulate_setpoint_regulation(
                dt, t_total, pose_ref,
                disturbance_body=disturbance,
                integral_antiwindup=integral_antiwindup,
                feedforward=True, lp_filter=lp_filter,
                Kp=Kp, Ki=Ki, Kd=Kd
            )
            t_ff = results_ff[0]
            x_ff, y_ff, psi_ff = results_ff[4], results_ff[5], results_ff[6]
            tau_actual_ff = np.asarray(results_ff[11])

        # --- Plot pose and reference
        if dof_index == 0:
            ax_pose.plot(t, x, color=color, label=f"Pure PID")
            ax_pose.plot(t, x_des, "r--", linewidth=1.2, label="Ref Pose")
            if plot_feedforward:
                ax_pose.plot(t_ff, x_ff, "--", color=color, label=f"PID + Wind FF")
            ax_pose.set_ylabel("x [m]")

            ax_force.plot(t, tau_actual[:, 0], color=color, label=f"Fx (no FF)")
            if plot_feedforward:
                ax_force.plot(t_ff, tau_actual_ff[:, 0], "--", color=color, label=f"Fx (FF)")
            ax_force.set_ylabel("Fx [N]")

        elif dof_index == 1:
            ax_pose.plot(t, y, color=color, label=f"y (no FF)")
            ax_pose.plot(t, y_des, "r--", linewidth=1.2, label="y ref")
            if plot_feedforward:
                ax_pose.plot(t_ff, y_ff, "--", color=color, label=f"y (FF)")
            ax_pose.set_ylabel("y [m]")

            ax_force.plot(t, tau_actual[:, 1], color=color, label=f"Fy (no FF)")
            if plot_feedforward:
                ax_force.plot(t_ff, tau_actual_ff[:, 1], "--", color=color, label=f"Fy (FF)")
            ax_force.set_ylabel("Fy [N]")

        else:  # dof_index == 2
            ax_pose.plot(t, np.rad2deg(psi), color=color, label=f"ψ (no FF)")
            ax_pose.plot(t, np.rad2deg(psi_des), "r--", linewidth=1.2, label="ψ ref")
            if plot_feedforward:
                ax_pose.plot(t_ff, np.rad2deg(psi_ff), "--", color=color, label=f"ψ (FF)")
            ax_pose.set_ylabel("ψ [deg]")

            ax_force.plot(t, tau_actual[:, 2], color=color, label=f"Mz (no FF)")
            if plot_feedforward:
                ax_force.plot(t_ff, tau_actual_ff[:, 2], "--", color=color, label=f"Mz (FF)")
            ax_force.set_ylabel("Mz [Nm]")

            ax_pose.set_xlabel("Time [s]")
            ax_force.set_xlabel("Time [s]")
        ax_pose.grid(True, alpha=0.4)
        ax_force.grid(True, alpha=0.4)

    # Expect exactly three disturbances: [Fx_case, Fy_case, Mz_case]
    if disturbance_list is None or len(disturbance_list) != 3:
        raise ValueError("disturbance_list must be a list of three disturbance vectors: [Fx_case, Fy_case, Mz_case].")

    colors = [plt.cm.tab10(i) for i in range(3)]
    labels = [" (Fx case)", " (Fy case)", " (Mz case)"]
    color = 'black'

    # Row 1: x/Fx
    run_and_plot(disturbance_list[0], 0, ax_x,  ax_fx, color, labels[0])
    # Row 2: y/Fy
    run_and_plot(disturbance_list[1], 1, ax_y,  ax_fy, color, labels[1])
    # Row 3: psi/Mz
    run_and_plot(disturbance_list[2], 2, ax_psi, ax_mz, color, labels[2])

    # Legends (compact)
    for ax in [ax_x]:#, ax_y, ax_psi, ax_fx, ax_fy, ax_mz]:
        handles, leglabels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", fontsize=16, frameon=True)

    # Final labels for x-axes
    # ax_x.set_xlabel("Time [s]")
    # ax_y.set_xlabel("Time [s]")
    # ax_psi.set_xlabel("Time [s]")
    # ax_fx.set_xlabel("Time [s]")
    # ax_fy.set_xlabel("Time [s]")
    # ax_mz.set_xlabel("Time [s]")

    # Save and show
    # fig.suptitle("Position Keeping: Pose and Control Effort per DOF", y=1.02, fontsize=14)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_lp_filter_comparison(
    dt, t_total, pose_ref, disturbance_list,
    integral_antiwindup=True,
    Kp=DPControllerParams().Kp, Ki=DPControllerParams().Ki, Kd=DPControllerParams().Kd,
    save_path="/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/Tuning/dynamic_positioning/figures_final/lp_filter_pose_force_6subplots.pdf",
    xlim=None  # e.g. (0, 100)
):
    """
    Single figure with 6 subplots (3 DOFs × {pose, force}) comparing:
        - No LP filter (feedforward=True)
        - With LP filter (feedforward=True)

    disturbance_list must contain three disturbances, one per DOF case:
        [disturbance_for_x_case, disturbance_for_y_case, disturbance_for_psi_case]
    Only the corresponding DOF is interpreted per row; others are shown but not emphasized.
    """

    import matplotlib.pyplot as plt
    import numpy as np
    # Prepare figure and axes: 3 rows (x,y,psi) × 2 cols (pose, force)
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(10, 8), constrained_layout=True)
    (ax_x, ax_fx), (ax_y, ax_fy), (ax_psi, ax_mz) = axes

    # Column titles
    ax_x.set_title("Position Response")
    ax_fx.set_title("Force Response")

    # Helper: run one DOF case and plot
    def run_and_plot(disturbance, dof_index, ax_pose, ax_force):
        # --- No LP filter
        res_no = simulate_setpoint_regulation(
            dt, t_total, pose_ref,
            disturbance_body=disturbance,
            integral_antiwindup=integral_antiwindup,
            feedforward=True, lp_filter=False,
            Kp=Kp, Ki=Ki, Kd=Kd
        )
        (t, u, v, r, x, y, psi,
         x_des, y_des, psi_des,
         tau_des, tau_actual,
         alpha_desired, n_desired, alpha_actual, n_actual) = res_no
        tau_no = np.asarray(tau_actual)

        # --- With LP filter
        res_lp = simulate_setpoint_regulation(
            dt, t_total, pose_ref,
            disturbance_body=disturbance,
            integral_antiwindup=integral_antiwindup,
            feedforward=True, lp_filter=True,
            Kp=Kp, Ki=Ki, Kd=Kd
        )
        x_lp, y_lp, psi_lp = res_lp[4], res_lp[5], res_lp[6]
        tau_lp = np.asarray(res_lp[11])

        # Select signals by DOF row
        if dof_index == 0:
            # Pose
            ax_pose.plot(t, x, color="black", label="No LowPass Filter")
            ax_pose.plot(t, x_lp, "--", color="black", label="With LowPass Filter")
            ax_pose.plot(t, x_des, "r--", linewidth=1.2, label="Ref Pose")
            ax_pose.set_ylabel("x [m]")

            # Force
            ax_force.plot(t, tau_no[:, 0], color="black")
            ax_force.plot(t, tau_lp[:, 0], "--", color="black")
            ax_force.set_ylabel("Fx [N]")

        elif dof_index == 1:
            ax_pose.plot(t, y, color="black")
            ax_pose.plot(t, y_lp, "--", color="black")
            ax_pose.plot(t, y_des, "r--", linewidth=1.2)
            ax_pose.set_ylabel("y [m]")

            ax_force.plot(t, tau_no[:, 1], color="black")
            ax_force.plot(t, tau_lp[:, 1], "--", color="black")
            ax_force.set_ylabel("Fy [N]")

        else:  # dof_index == 2
            ax_pose.plot(t, np.rad2deg(psi), color="black")
            ax_pose.plot(t, np.rad2deg(psi_lp), "--", color="black")
            ax_pose.plot(t, np.rad2deg(psi_des), "r--", linewidth=1.2)
            ax_pose.set_ylabel("ψ [deg]")

            ax_force.plot(t, tau_no[:, 2], color="black")
            ax_force.plot(t, tau_lp[:, 2], "--", color="black")
            ax_force.set_ylabel("Mz [Nm]")

        # Axis cosmetics
        ax_pose.grid(True, alpha=0.4)
        ax_force.grid(True, alpha=0.4)
        ax_pose.set_xlabel("Time [s]")
        ax_force.set_xlabel("Time [s]")

        if xlim is not None:
            ax_pose.set_xlim(*xlim)
            ax_force.set_xlim(*xlim)

    # Run three cases (x, y, psi rows)
    run_and_plot(disturbance_list[0], 0, ax_x,   ax_fx)
    run_and_plot(disturbance_list[0], 1, ax_y,   ax_fy)
    run_and_plot(disturbance_list[0], 2, ax_psi, ax_mz)

    # Legends: keep them compact (only one per column)
    for ax in (ax_x, ax_fx):
        h, l = ax.get_legend_handles_labels()
        if h:
            ax.legend(loc="best", fontsize=16, frameon=True)

    # Save and show
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == '__main__':
    dt = 0.01
    t_total = 300
    pose_ref = np.array([0, 0, np.deg2rad(0)])
    disturbance_list = [[0, 0, -0.4]]
    disturbance_list = [[-4.0, 0.0, 0.0], [0.0, -0.8, 0.0], [0.0, 0.0, -0.4]]
    disturbance_list = [[0, 0, 0]]

    integral_antiwindup = True
    use_lp_filter = False
    plot_feedforward = True


    Kp = np.diag([4.5, 2,  1.5]) # x, y, psi
    Ki = np.diag([0.05, 0.01, 0.055]) # Ki gain for y much lower than for x as y motion is much slower meaning it takes longer for vessel to reach desired wp meaning integral has more time to build up causing overshoot
    # Ki = np.diag([0.3, 0.04, 0.04])
    Kd = np.diag([20, 13.5, 4.5])
    # above gains lead to better y response, however performance is worse in dock to dock scenario

    # plot_setpoint(dt, t_total, pose_ref, disturbance_list, integral_antiwindup=integral_antiwindup, lp_filter=use_lp_filter, plot_feedforward=plot_feedforward, Kp=Kp, Ki=Ki, Kd=Kd)

    pose_ref = np.array([1, 1, np.deg2rad(90)])
    plot_lp_filter_comparison(dt, t_total, pose_ref, disturbance_list, integral_antiwindup=integral_antiwindup, Kp=Kp, Ki=Ki, Kd=Kd)