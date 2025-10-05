import sys
import os
import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError

# Add project path
# Directly go 2 levels up and into src
SRC_PATH = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.append(SRC_PATH)

from controllers.thrust_allocation import ThrustAllocationController
from models.ship_models.params import thruster_parameters
from models.ship_models.thruster_model import Thruster


def sweep_thruster_wrench_space_vectorized(res_rpm=10, res_angle=20):

    # Define ranges
    n_vals = np.linspace(thruster_parameters.n_min, thruster_parameters.n_max, res_rpm)
    alpha_vals = np.linspace(thruster_parameters.alpha_min, thruster_parameters.alpha_max, res_angle)

    # Meshgrid all actuator combinations
    n_ps, a_ps, n_sb, a_sb = np.meshgrid(n_vals, alpha_vals, n_vals, alpha_vals, indexing='ij')

    # Flatten to 1D arrays
    n_ps_flat = n_ps.ravel()
    a_ps_flat = a_ps.ravel()
    n_sb_flat = n_sb.ravel()
    a_sb_flat = a_sb.ravel()

    # Vectorized force computation
    tau_ps = thrust_force(n_ps_flat, a_ps_flat, side='portside')  # shape: [N, 3]
    tau_sb = thrust_force(n_sb_flat, a_sb_flat, side='starboard')  # shape: [N, 3]

    feasible_tau = tau_ps + tau_sb  # shape: [N, 3]

    return feasible_tau

def thrust_force(n, alpha, side="portside"):
    """
    Compute thrust force and yaw moment for vectorized inputs.

    Parameters:
    - n (np.ndarray): Array of RPMs [N]
    - alpha (np.ndarray): Array of thruster angles [N]

    Returns:
    - F (np.ndarray): Array of shape [N, 3] with [Fx, Fy, F_yaw]
    """
    if side == "portside":
        ly = thruster_parameters.ly_ps
    elif side == "starboard":
        ly = thruster_parameters.ly_sb

    n = np.asarray(n)
    alpha = np.asarray(alpha)

    # Compute thrust magnitude
    T = thruster_parameters.pt[0] * n +thruster_parameters.pt[1] * n ** 2
    T = np.where(n < 0, -T, T)  # Flip thrust for reverse RPM

    # Force components in body frame
    F_x = T * np.cos(alpha)
    F_y = T * np.sin(alpha)

    # Yaw moment from force offsets
    F_yaw = thruster_parameters.lx * F_y - ly * F_x

    # Stack into [Fx, Fy, F_yaw] per row
    F = np.stack((F_x, F_y, F_yaw), axis=-1)  # shape: [N, 3]

    return F

def compute_max_force_bounds(res_angle=180):
    """
    Compute the min/max achievable [Fx, Fy, Mz] for both thrusters
    running at max RPM, while sweeping angle.

    Returns:
        min_force: array of shape (3,) [min_Fx, min_Fy, min_Mz]
        max_force: array of shape (3,) [max_Fx, max_Fy, max_Mz]
    """

    alpha_vals = np.linspace(thruster_parameters.alpha_min,
                             thruster_parameters.alpha_max, res_angle)
    n_max = thruster_parameters.n_max

    # Create all pairwise combinations of angles
    alpha_ps, alpha_sb = np.meshgrid(alpha_vals, alpha_vals, indexing='ij')
    alpha_ps_flat = alpha_ps.ravel()
    alpha_sb_flat = alpha_sb.ravel()
    n_ps_flat = np.full_like(alpha_ps_flat, n_max)
    n_sb_flat = np.full_like(alpha_sb_flat, n_max)

    # Compute forces
    tau_ps = thrust_force(n_ps_flat, alpha_ps_flat, side='portside')  # shape: [N, 3]
    tau_sb = thrust_force(n_sb_flat, alpha_sb_flat, side='starboard')  # shape: [N, 3]
    tau_total = tau_ps + tau_sb  # shape: [N, 3]

    # Min/max
    min_force = np.min(tau_total, axis=0)
    max_force = np.max(tau_total, axis=0)

    print(f"\nMax-RPM Force Bounds (Both Thrusters):")
    print(f"  Fx range: {min_force[0]:.2f} N to {max_force[0]:.2f} N")
    print(f"  Fy range: {min_force[1]:.2f} N to {max_force[1]:.2f} N")
    print(f"  Mz range: {min_force[2]:.2f} Nm to {max_force[2]:.2f} Nm")

    return min_force, max_force




def plot_tau_space_interactive(feasible_tau, max_points=500_000):
    N = feasible_tau.shape[0]

    if N > max_points:
        print(f"Too many points ({N:,}), downsampling to {max_points:,} for plotting...")
        indices = np.random.choice(N, size=max_points, replace=False)
        feasible_tau = feasible_tau[indices]
    else:
        print(f"Plotting all {N:,} points...")

    fig = go.Figure(data=go.Scatter3d(
        x=feasible_tau[:, 0],
        y=feasible_tau[:, 1],
        z=feasible_tau[:, 2],
        mode='markers',
        marker=dict(size=1.5, opacity=0.5)
    ))

    fig.update_layout(
        scene=dict(
            xaxis_title='Fx [N]',
            yaxis_title='Fy [N]',
            zaxis_title='Mz [Nm]'
        ),
        title='Feasible Wrench Space τ = [Fx, Fy, Mz]',
        margin=dict(l=0, r=0, b=0, t=30),
    )

    fig.show()


def plot_tau_convex_hull(feasible_tau, max_hull_points=2_000_000, max_points=500_000, save_path="feasible_wrench_space"):
    

    N = feasible_tau.shape[0]

    if N > max_hull_points:
        print(f"Too many points ({N:,}) for convex hull. Downsampling to {max_hull_points:,}...")
        indices = np.random.choice(N, size=max_hull_points, replace=False)
        tau_subset = feasible_tau[indices]
    else:
        tau_subset = feasible_tau
        print(f"Using all {N:,} points for convex hull.")

    print('Sampled subset shape:', tau_subset.shape)
    
    try:
        hull = ConvexHull(tau_subset)
    except QhullError as e:
        print("Convex hull computation failed:", str(e))
        return

    fig = go.Figure()

    # --- Plot convex hull ---
    fig.add_trace(go.Mesh3d(
        x=tau_subset[:, 0],
        y=tau_subset[:, 1],
        z=tau_subset[:, 2],
        i=hull.simplices[:, 0],
        j=hull.simplices[:, 1],
        k=hull.simplices[:, 2],
        opacity=0.5,
        color='lightblue',
        name='Convex Hull'
    ))

    # randomly sample another subset for points, good for validation
    if N > max_points:
        print(f"Too many points ({N:,}) for full point cloud. Downsampling to {max_points:,}...")
        indices = np.random.choice(N, size=max_points, replace=False)
        tau_subset = feasible_tau[indices]
    else:
        tau_subset = feasible_tau
        print(f"Using all {N:,} points for full point cloud.")

    # --- Plot full feasible point cloud ---
    fig.add_trace(go.Scatter3d(
        x=tau_subset[:, 0],
        y=tau_subset[:, 1],
        z=tau_subset[:, 2],
        mode='markers',
        marker=dict(size=1.5, color='black', opacity=0.7),
        name='Feasible τ'
    ))

    # --- Plot 3D bounding box ---
    min_fx, min_fy, min_mz = -4.53, -4.53, -2.27
    max_fx, max_fy, max_mz = 4.53, 4.53, 2.27
    box_x = [min_fx, max_fx, max_fx, min_fx, min_fx, max_fx, max_fx, min_fx]
    box_y = [min_fy, min_fy, max_fy, max_fy, min_fy, min_fy, max_fy, max_fy]
    box_z = [min_mz, min_mz, min_mz, min_mz, max_mz, max_mz, max_mz, max_mz]
    box_lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
    ]
    
    for line in box_lines:
        fig.add_trace(go.Scatter3d(
            x=[box_x[line[0]], box_x[line[1]]],
            y=[box_y[line[0]], box_y[line[1]]],
            z=[box_z[line[0]], box_z[line[1]]],
            mode='lines',
            line=dict(color='red', width=4),
            showlegend=False
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title='Fx [N]',
            yaxis_title='Fy [N]',
            zaxis_title='Mz [Nm]',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.1),  # view angle
                # center=dict(x=0.05, y=0.05, z=0.05)  # small offset inward
            )
        ),
        title='Feasible Wrench Space: Convex Hull + Bounding Box',
        margin=dict(l=50, r=50, b=120, t=80)  # bottom margin increased to 120
    )



    # Save plots
    fig.write_html(f"{save_path}.html")
    try:
        fig.write_image(f"{save_path}.png", scale=2)  # Needs kaleido
    except ValueError as e:
        print("Static image saving failed. Install kaleido with: pip install -U kaleido")

    print(f"Plot saved to {save_path}.html and {save_path}.png")





if __name__ == "__main__":
    # below max res before points too many to show up
    res_rpm = 60
    res_angle = 180

    # res_rpm = 20
    # res_angle = 40

    # print rpm interval based on res_rpm
    rpm_interval = (thruster_parameters.n_max - thruster_parameters.n_min) / res_rpm
    print(f"RPM interval: {rpm_interval:.2f} RPM")
    # print angle interval based on res_angle
    angle_interval = (thruster_parameters.alpha_max - thruster_parameters.alpha_min) / res_angle
    print(f"Angle interval: {np.rad2deg(angle_interval)} deg")


    feasible_tau = sweep_thruster_wrench_space_vectorized(res_rpm=res_rpm, res_angle=res_angle)
    print(f"Number of datapoints: {feasible_tau.shape[0]:,}")

    # plot_tau_space_interactive(feasible_tau)
    plot_tau_convex_hull(feasible_tau)
    # compute_max_force_bounds(res_angle=360) # finds max force in each direction
