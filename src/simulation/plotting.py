import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
import matplotlib as mpl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.patches import Rectangle, Polygon
from matplotlib import cm
from matplotlib.animation import FFMpegWriter

def plot_interactive_simulation(simulation):
    """
    Interactive NED plot with static-style aesthetics, constant-red traced trajectory,
    waypoint annotations, dynamic zoom inset, and grey dock boxes aligned with start/end arrows.
    """

    # ----------------- User-adjustable dock box settings -----------------
    BOX_LENGTH = 3.0  # meters (longitudinal, along arrow)
    BOX_WIDTH  = 1.0  # meters (lateral)
    START_BOX_LATERAL_OFFSET = -1.0  # +left/port of arrow (meters), -right/starboard
    END_BOX_LATERAL_OFFSET   = -0.7

    # ----------------- Style to match static plot -----------------
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.style.use('default')
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['savefig.facecolor'] = 'white'
    plt.rcParams['savefig.transparent'] = False
    plt.rcParams['axes.grid'] = True
    plt.rcParams['figure.figsize'] = (10, 8)
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['axes.labelsize'] = 18
    plt.rcParams['legend.fontsize'] = 14
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14

    # ----------------- Extract data -----------------
    time_series         = simulation['results']['time_series']
    ned_positions       = np.array(simulation['results']['states']['ned_positions'])      # [north, east, psi]
    body_velocities     = np.array(simulation['results']['states']['body_velocities'])    # [u, v, r]
    desired_trajectory  = np.array(simulation['results']['desired_trajectory'])           # [north, east, psi, vel]
    reference_waypoints = np.array(simulation['results']['reference_waypoints'])          # [north, east, psi, vel]
    controller_types    = simulation['results']['controller_type']
    tau_disturbance_ned = np.array(simulation['results']['tau']['disturbance_ned'])
    static_obstacle     = simulation['results']['static_obstacle_position']

    undocking_wp_idx       = simulation['results']['undocking_wp_idx']
    approach_wp_idx        = simulation['results']['approach_wp_idx']
    final_approach_wp_idx  = simulation['results']['final_approach_wp_idx']

    # Convenience aliases
    north = ned_positions[:, 0]
    east  = ned_positions[:, 1]
    psi   = ned_positions[:, 2]
    vel_mag = np.sqrt(body_velocities[:, 0]**2 + body_velocities[:, 1]**2)

    # Axis limits
    x_data = np.concatenate([east, desired_trajectory[:, 1]])
    y_data = np.concatenate([north, desired_trajectory[:, 0]])
    if static_obstacle is not None:
        x_data = np.concatenate([x_data,
                                 [static_obstacle[1] - static_obstacle[2],
                                  static_obstacle[1] + static_obstacle[2]]])
        y_data = np.concatenate([y_data,
                                 [static_obstacle[0] - static_obstacle[2],
                                  static_obstacle[0] + static_obstacle[2]]])
    xmin, xmax = float(np.min(x_data)), float(np.max(x_data))
    ymin, ymax = float(np.min(y_data)), float(np.max(y_data))
    span = max(xmax - xmin, ymax - ymin)
    pad = 0.08 * span if span > 0 else 1.0

    # ----------------- Figure & axes -----------------
    plt.ion()
    fig = plt.figure(figsize=(8, 8), constrained_layout=True)
    ax = plt.gca()
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.axis('equal')

    ax.set_xlabel('East Position (m)')
    ax.set_ylabel('North Position (m)')

    # Reference trajectory (green dashed)
    ax.plot(desired_trajectory[:, 1], desired_trajectory[:, 0],
            linestyle='--', linewidth=1.2, color='green', label='Reference Trajectory')

    # Static obstacle (red circle)
    if static_obstacle is not None:
        circ_main = plt.Circle((static_obstacle[1], static_obstacle[0]),
                               static_obstacle[2], color='red', alpha=0.8, label='Static Obstacle')
        ax.add_patch(circ_main)

    # --- Helper to add a rotated rectangle aligned with heading psi ---
    def add_aligned_box(ax_, x, y, psi_rad, lateral_offset, length=3.0, width=1.0,
                        face='0.75', edge='0.25', alpha=0.6):
        # Heading unit vector (east, north)
        hx, hy = np.sin(psi_rad), np.cos(psi_rad)
        # Left-normal (port)
        nx, ny = -hy, hx

        # Center with lateral offset
        cx = x + lateral_offset * nx
        cy = y + lateral_offset * ny

        # Axis-aligned rect centered at (cx, cy) before rotation
        llx = cx - length / 2.0
        lly = cy - width  / 2.0
        rect = Rectangle((llx, lly), length, width,
                        facecolor=face, edgecolor=edge, alpha=alpha)

        # Rotate from +x to heading: phi = π/2 − psi
        phi = np.pi/2.0 - psi_rad
        tr = mpl.transforms.Affine2D().rotate_around(cx, cy, phi) + ax_.transData
        rect.set_transform(tr)
        ax_.add_patch(rect)
        return rect
    
    

    def draw_ship(ax, x, y, psi, L=1.5, W=0.5, x_offset=0.0,
                fc='blue', ec='blue', alpha=1.0, zorder=5):
        """
        Draw a simple hull: rectangular body + triangular bow.
        (x,y) = ship reference point (usually center).
        psi   = heading [rad], 0 = north, positive CCW.
        L     = total length (rect + bow) [m].
        W     = width [m].
        x_offset = longitudinal shift of shape relative to (x,y):
                + moves stern closer to center, so more bow ahead.
                - moves bow closer to center.
        """
        # geometry
        L_rect = 1.4
        L_nose = L - L_rect
        w = W / 2.0

        # local-body outline before offset
        P_body = np.array([
            [-L/2.0,   -w],                # stern-left
            [-L/2.0,    w],                # stern-right
            [-L/2.0+L_rect,  w],           # shoulder-right
            [ L/2.0,    0.0],              # bow-tip
            [-L/2.0+L_rect, -w],           # shoulder-left
        ])

        # apply longitudinal offset (shifts along x_body axis)
        P_body[:,0] += x_offset

        # rotate + translate into world frame (EN)
        hx, hy = np.sin(psi), np.cos(psi)   # heading
        nx, ny = -hy, hx                    # left-normal

        P_world = np.column_stack([
            x + P_body[:,0]*hx + P_body[:,1]*nx,
            y + P_body[:,0]*hy + P_body[:,1]*ny
        ])

        patch = Polygon(P_world, closed=True, facecolor=fc, edgecolor=ec,
                        alpha=alpha, zorder=zorder)
        ax.add_patch(patch)
        return patch




    # Dock arrows (start & end)
    ax.arrow(desired_trajectory[0, 1],  desired_trajectory[0, 0],
             2*np.sin(desired_trajectory[0, 2]), 2*np.cos(desired_trajectory[0, 2]),
             width=0.3, head_width=0.8, head_length=1.0, fc='green', ec='green', label='Docks')
    ax.arrow(desired_trajectory[-1, 1], desired_trajectory[-1, 0],
             2*np.sin(desired_trajectory[-1, 2]), 2*np.cos(desired_trajectory[-1, 2]),
             width=0.3, head_width=0.8, head_length=1.0, fc='green', ec='green')

    # --- Grey dock boxes aligned with the arrows (start & end) ---
    # Start arrow base and heading
    start_n, start_e, start_psi = desired_trajectory[0, 0], desired_trajectory[0, 1], desired_trajectory[0, 2]
    add_aligned_box(ax, start_e, start_n, start_psi,
                    lateral_offset=START_BOX_LATERAL_OFFSET,
                    length=BOX_LENGTH, width=BOX_WIDTH)

    # End arrow base and heading
    end_n, end_e, end_psi = desired_trajectory[-1, 0], desired_trajectory[-1, 1], desired_trajectory[-1, 2]
    add_aligned_box(ax, end_e, end_n, end_psi,
                    lateral_offset=END_BOX_LATERAL_OFFSET,
                    length=BOX_LENGTH, width=BOX_WIDTH)

    # --- Waypoint annotations ---
    bbox_kw  = dict(boxstyle='round,pad=0.25', fc='white', ec='black', lw=0.8)
    arrow_kw = dict(arrowstyle='->', color='black', lw=1.0)

    def mark_and_annotate(idx, label, off_x=6.0, off_y=6.0):
        if idx is None:
            return None
        x = desired_trajectory[idx, 1]  # east
        y = desired_trajectory[idx, 0]  # north
        ax.plot(x, y, 'o', color='black', markersize=8, zorder=5)

        dx = off_x
        dy = off_y

        ann = ax.annotate(label,
                          xy=(x, y),
                          xytext=(x + dx, y + dy),
                          textcoords='data',
                          bbox=bbox_kw,
                          arrowprops=arrow_kw,
                          fontsize=13, ha='center', va='center',
                          clip_on=True, annotation_clip=False)
        return (x, y, x + dx, y + dy)

    _ = mark_and_annotate(undocking_wp_idx,      'Undocking WP',      off_x=-6.0, off_y=-3.0)
    _ = mark_and_annotate(approach_wp_idx,       'Approach WP',       off_x=-6.0, off_y=-6.0)
    _ = mark_and_annotate(final_approach_wp_idx, 'Final Approach WP', off_x=0.0, off_y=-9.0)

    # Actual trajectory (red)
    traj_line_main, = ax.plot([], [], '-', linewidth=2.0, color='blue', label='Actual Track')
    ax.legend(fontsize=14, loc='upper left')

    ship_patch = None
    ship_patch_in = None

    reference_arrow = None
    disturbance_arrow = None

    time_text = ax.text(
            0.92, 0.65, "t = 0.00 s",
            transform=ax.transAxes, ha='right', va='top',
            fontsize=16, color='black', fontweight='bold', zorder=10,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.8", alpha=0.8)
        )
    # --- Control mode HUD (middle-right), created once ---
    # Anchor near middle-right of the axes (in Axes fraction coordinates)
    CTRL_X = 0.83
    CTRL_Y = 0.57

    ctrl_label   = ax.text(CTRL_X, CTRL_Y, "Control Mode:",
                        transform=ax.transAxes, ha='right', va='center',
                        fontsize=16, color='black', fontweight='bold')

    ctrl_sailing = ax.text(CTRL_X + 0.12, CTRL_Y, "Sailing",
                        transform=ax.transAxes, ha='right', va='center',
                        fontsize=16, color='black', fontweight='bold')

    ctrl_docking = ax.text(CTRL_X + 0.14, CTRL_Y - 0.04, "Docking",
                        transform=ax.transAxes, ha='right', va='center',
                        fontsize=16, color='black', fontweight='bold')

    def _is_docking(mode_str):
        """Return True if controller_types entry denotes docking (case-insensitive)."""
        if mode_str is None:
            return False
        s = str(mode_str).lower()
        # Accept common variants, e.g., "Docking", "docking", "DP", "dp", etc.
        return ("dock" in s) or (s == "dp") or ("dynamic_positioning" in s)

    vel_text  = ax.text(0.98, 0.6, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='green')
    refv_text = ax.text(0.98, 0.55, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='orange')
    dist_text = ax.text(0.98, 0.5, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='red')

    # ----------------- Dynamic inset zoom -----------------
    inax = inset_axes(ax, width="45%", height="45%", loc="lower right", borderpad=1.0)
    inax.grid(True); inax.set_xticks([]); inax.set_yticks([])
    # inax.set_title("Dynamic zoom", fontsize=12)

    inax.plot(desired_trajectory[:, 1], desired_trajectory[:, 0],
              linestyle='--', linewidth=1.0, color='green')

    if static_obstacle is not None:
        circ_in = plt.Circle((static_obstacle[1], static_obstacle[0]),
                             static_obstacle[2], color='red', alpha=0.8)
        inax.add_patch(circ_in)

    # --- Dock boxes in the dynamic inset (static, world-aligned) ---
    # Start dock box (in inset)
    start_n, start_e, start_psi = desired_trajectory[0, 0], desired_trajectory[0, 1], desired_trajectory[0, 2]
    add_aligned_box(
        inax, start_e, start_n, start_psi,
        lateral_offset=START_BOX_LATERAL_OFFSET,
        length=BOX_LENGTH, width=BOX_WIDTH
    )

    # End dock box (in inset)
    end_n, end_e, end_psi = desired_trajectory[-1, 0], desired_trajectory[-1, 1], desired_trajectory[-1, 2]
    add_aligned_box(
        inax, end_e, end_n, end_psi,
        lateral_offset=END_BOX_LATERAL_OFFSET,
        length=BOX_LENGTH, width=BOX_WIDTH
    )


    for idx in [undocking_wp_idx, approach_wp_idx, final_approach_wp_idx]:
        if idx is not None:
            inax.plot(desired_trajectory[idx, 1], desired_trajectory[idx, 0],
                      'o', color='black', markersize=8, zorder=5)

    traj_line_in, = inax.plot([], [], '-', linewidth=2.0, color='blue')

    ship_patch = None
    ship_patch_in = None


    # Final goal arrow in inset
    end_n, end_e, end_psi = desired_trajectory[-1, 0], desired_trajectory[-1, 1], desired_trajectory[-1, 2]
    inax.arrow(end_e, end_n, 0.7*np.sin(end_psi), 0.7*np.cos(end_psi),
               head_width=0.35, head_length=0.5, fc='green', ec='green')

    zoom_rect = Rectangle((0, 0), 1, 1, fill=False, ec='black', lw=1.0, ls='--')
    ax.add_patch(zoom_rect)
    mark_inset(ax, inax, loc1=2, loc2=4, fc="none", ec="0.3", lw=1.0)

    zoom_width  = 8.0
    zoom_height = 8.0

    # ----------------- Animation loop -----------------
    for i in range(1, len(time_series)):
        traj_line_main.set_data(east[:i], north[:i])
        traj_line_in.set_data(east[:i], north[:i])

        # --- main axes ship ---
        if ship_patch is not None:
            ship_patch.remove()
        ship_patch = draw_ship(ax, east[i], north[i], psi[i], L=2.0, W=0.5,
                            fc='blue', ec='blue', alpha=1.0, zorder=6, x_offset=0.5)

        # --- inset ship ---
        if ship_patch_in is not None:
            ship_patch_in.remove()
        ship_patch_in = draw_ship(inax, east[i], north[i], psi[i], L=2.0, W=0.5,
                                fc='blue', ec='blue', alpha=1.0, zorder=6, x_offset=0.5)


        if reference_arrow is not None:
            reference_arrow.remove()
        ref_n, ref_e, ref_psi, ref_vel = reference_waypoints[i]


        # HUD texts (axes fraction)
        # --- HUD: time text (top-right), created once ---
        t = float(time_series[i])
        time_text.set_text(f"t = {t:.2f} s")



        # Control mode block
        # Determine active mode for this timestep
        mode_i = controller_types[i] if i < len(controller_types) else controller_types[-1]
        active_docking = _is_docking(mode_i)

        # Color the active mode green, the inactive black
        ctrl_sailing.set_color('green' if not active_docking else 'black')
        ctrl_docking.set_color('green' if active_docking else 'black')


        vel_text  = ax.text(0.98, 0.6, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='green')
        refv_text = ax.text(0.98, 0.55, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='orange')
        dist_text = ax.text(0.98, 0.5,  '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='red')

        # vel_text.set_text("Velocity: {:.2f} m/s".format(np.hypot(u_i, v_i)))
        # refv_text.set_text("Ref Velocity: {:.2f} m/s".format(ref_vel))

        # Dynamic zoom bounds
        cx, cy = east[i], north[i]
        x0, x1 = cx - zoom_width/2.0,  cx + zoom_width/2.0
        y0, y1 = cy - zoom_height/2.0, cy + zoom_height/2.0
        inax.set_xlim(x0, x1)
        inax.set_ylim(y0, y1)

        zoom_rect.set_xy((x0, y0))
        zoom_rect.set_width(zoom_width)
        zoom_rect.set_height(zoom_height)

        plt.pause(0.01)
    plt.ioff()
    # plt.show()

def plot_and_save_interactive_simulation(simulation, save_path, fps=None):
    """
    Save the same visualization as plot_interactive_simulation() to a video file.
    Only difference from plot_interactive_simulation is that it records to disk
    instead of showing interactively.
    """
    

    if save_path is None:
        raise ValueError("save_path must be provided for saving the animation.")

    # ----------------- User-adjustable dock box settings -----------------
    BOX_LENGTH = 3.0  # meters (longitudinal, along arrow)
    BOX_WIDTH  = 1.0  # meters (lateral)
    START_BOX_LATERAL_OFFSET = -1.0  # +left/port of arrow (meters), -right/starboard
    END_BOX_LATERAL_OFFSET   = -0.7

    # ----------------- Style to match static plot -----------------
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.style.use('default')
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['savefig.facecolor'] = 'white'
    plt.rcParams['savefig.transparent'] = False
    plt.rcParams['axes.grid'] = True
    plt.rcParams['figure.figsize'] = (10, 8)
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['axes.labelsize'] = 18
    plt.rcParams['legend.fontsize'] = 14
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14

    # ----------------- Extract data -----------------
    time_series         = simulation['results']['time_series']
    ned_positions       = np.array(simulation['results']['states']['ned_positions'])      # [north, east, psi]
    body_velocities     = np.array(simulation['results']['states']['body_velocities'])    # [u, v, r]
    desired_trajectory  = np.array(simulation['results']['desired_trajectory'])           # [north, east, psi, vel]
    reference_waypoints = np.array(simulation['results']['reference_waypoints'])          # [north, east, psi, vel]
    controller_types    = simulation['results']['controller_type']
    tau_disturbance_ned = np.array(simulation['results']['tau']['disturbance_ned'])
    static_obstacle     = simulation['results']['static_obstacle_position']

    undocking_wp_idx       = simulation['results']['undocking_wp_idx']
    approach_wp_idx        = simulation['results']['approach_wp_idx']
    final_approach_wp_idx  = simulation['results']['final_approach_wp_idx']

    # Convenience aliases
    north = ned_positions[:, 0]
    east  = ned_positions[:, 1]
    psi   = ned_positions[:, 2]
    vel_mag = np.sqrt(body_velocities[:, 0]**2 + body_velocities[:, 1]**2)

    # Axis limits
    x_data = np.concatenate([east, desired_trajectory[:, 1]])
    y_data = np.concatenate([north, desired_trajectory[:, 0]])
    if static_obstacle is not None:
        x_data = np.concatenate([x_data,
                                 [static_obstacle[1] - static_obstacle[2],
                                  static_obstacle[1] + static_obstacle[2]]])
        y_data = np.concatenate([y_data,
                                 [static_obstacle[0] - static_obstacle[2],
                                  static_obstacle[0] + static_obstacle[2]]])
    xmin, xmax = float(np.min(x_data)), float(np.max(x_data))
    ymin, ymax = float(np.min(y_data)), float(np.max(y_data))
    span = max(xmax - xmin, ymax - ymin)
    pad = 0.08 * span if span > 0 else 1.0

    # ----------------- Figure & axes -----------------
    plt.ioff()  # recording, not interactive
    fig = plt.figure(figsize=(8, 8), constrained_layout=True)
    ax = plt.gca()
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.axis('equal')

    ax.set_xlabel('East Position (m)')
    ax.set_ylabel('North Position (m)')

    # Reference trajectory (green dashed)
    ax.plot(desired_trajectory[:, 1], desired_trajectory[:, 0],
            linestyle='--', linewidth=1.2, color='green', label='Reference Trajectory')

    # Static obstacle (red circle)
    if static_obstacle is not None:
        circ_main = plt.Circle((static_obstacle[1], static_obstacle[0]),
                               static_obstacle[2], color='red', alpha=0.8, label='Static Obstacle')
        ax.add_patch(circ_main)

    # --- Helper to add a rotated rectangle aligned with heading psi ---
    def add_aligned_box(ax_, x, y, psi_rad, lateral_offset, length=3.0, width=1.0,
                        face='0.75', edge='0.25', alpha=0.6):
        # Heading unit vector (east, north)
        hx, hy = np.sin(psi_rad), np.cos(psi_rad)
        # Left-normal (port)
        nx, ny = -hy, hx

        # Center with lateral offset
        cx = x + lateral_offset * nx
        cy = y + lateral_offset * ny

        # Axis-aligned rect centered at (cx, cy) before rotation
        llx = cx - length / 2.0
        lly = cy - width  / 2.0
        rect = Rectangle((llx, lly), length, width,
                         facecolor=face, edgecolor=edge, alpha=alpha)

        # Rotate from +x to heading: phi = π/2 − psi
        phi = np.pi/2.0 - psi_rad
        tr = mpl.transforms.Affine2D().rotate_around(cx, cy, phi) + ax_.transData
        rect.set_transform(tr)
        ax_.add_patch(rect)
        return rect

    def draw_ship(ax, x, y, psi, L=1.5, W=0.5, x_offset=0.0,
                  fc='blue', ec='blue', alpha=1.0, zorder=5):
        """
        Draw a simple hull: rectangular body + triangular bow.
        (x,y) = ship reference point (usually center).
        psi   = heading [rad], 0 = north, positive CCW.
        L     = total length (rect + bow) [m].
        W     = width [m].
        x_offset = longitudinal shift of shape relative to (x,y):
                + moves stern closer to center, so more bow ahead.
                - moves bow closer to center.
        """
        # geometry
        L_rect = 1.4
        L_nose = L - L_rect
        w = W / 2.0

        # local-body outline before offset
        P_body = np.array([
            [-L/2.0,   -w],                # stern-left
            [-L/2.0,    w],                # stern-right
            [-L/2.0+L_rect,  w],           # shoulder-right
            [ L/2.0,    0.0],              # bow-tip
            [-L/2.0+L_rect, -w],           # shoulder-left
        ])

        # apply longitudinal offset (shifts along x_body axis)
        P_body[:,0] += x_offset

        # rotate + translate into world frame (EN)
        hx, hy = np.sin(psi), np.cos(psi)   # heading
        nx, ny = -hy, hx                    # left-normal

        P_world = np.column_stack([
            x + P_body[:,0]*hx + P_body[:,1]*nx,
            y + P_body[:,0]*hy + P_body[:,1]*ny
        ])

        patch = Polygon(P_world, closed=True, facecolor=fc, edgecolor=ec,
                        alpha=alpha, zorder=zorder)
        ax.add_patch(patch)
        return patch

    # Dock arrows (start & end)
    ax.arrow(desired_trajectory[0, 1],  desired_trajectory[0, 0],
             2*np.sin(desired_trajectory[0, 2]), 2*np.cos(desired_trajectory[0, 2]),
             width=0.3, head_width=0.8, head_length=1.0, fc='green', ec='green', label='Docks')
    ax.arrow(desired_trajectory[-1, 1], desired_trajectory[-1, 0],
             2*np.sin(desired_trajectory[-1, 2]), 2*np.cos(desired_trajectory[-1, 2]),
             width=0.3, head_width=0.8, head_length=1.0, fc='green', ec='green')

    # --- Grey dock boxes aligned with the arrows (start & end) ---
    # Start arrow base and heading
    start_n, start_e, start_psi = desired_trajectory[0, 0], desired_trajectory[0, 1], desired_trajectory[0, 2]
    add_aligned_box(ax, start_e, start_n, start_psi,
                    lateral_offset=START_BOX_LATERAL_OFFSET,
                    length=BOX_LENGTH, width=BOX_WIDTH)

    # End arrow base and heading
    end_n, end_e, end_psi = desired_trajectory[-1, 0], desired_trajectory[-1, 1], desired_trajectory[-1, 2]
    add_aligned_box(ax, end_e, end_n, end_psi,
                    lateral_offset=END_BOX_LATERAL_OFFSET,
                    length=BOX_LENGTH, width=BOX_WIDTH)

    # --- Waypoint annotations ---
    bbox_kw  = dict(boxstyle='round,pad=0.25', fc='white', ec='black', lw=0.8)
    arrow_kw = dict(arrowstyle='->', color='black', lw=1.0)

    def mark_and_annotate(idx, label, off_x=6.0, off_y=6.0):
        if idx is None:
            return None
        x = desired_trajectory[idx, 1]  # east
        y = desired_trajectory[idx, 0]  # north
        ax.plot(x, y, 'o', color='black', markersize=8, zorder=5)

        dx = off_x
        dy = off_y

        ann = ax.annotate(label,
                          xy=(x, y),
                          xytext=(x + dx, y + dy),
                          textcoords='data',
                          bbox=bbox_kw,
                          arrowprops=arrow_kw,
                          fontsize=13, ha='center', va='center',
                          clip_on=True, annotation_clip=False)
        return (x, y, x + dx, y + dy)

    _ = mark_and_annotate(undocking_wp_idx,      'Undocking WP',      off_x=-6.0, off_y=-3.0)
    _ = mark_and_annotate(approach_wp_idx,       'Approach WP',       off_x=-6.0, off_y=-6.0)
    _ = mark_and_annotate(final_approach_wp_idx, 'Final Approach WP', off_x=0.0, off_y=-9.0)

    # Actual trajectory (blue, to match interactive function)
    traj_line_main, = ax.plot([], [], '-', linewidth=2.0, color='blue', label='Actual Track')
    ax.legend(fontsize=14, loc='upper left')

    ship_patch = None
    ship_patch_in = None

    reference_arrow = None
    disturbance_arrow = None

    time_text = ax.text(
        0.92, 0.65, "t = 0.00 s",
        transform=ax.transAxes, ha='right', va='top',
        fontsize=16, color='black', fontweight='bold', zorder=10,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.8", alpha=0.8)
    )
    # --- Control mode HUD (middle-right), created once ---
    # Anchor near middle-right of the axes (in Axes fraction coordinates)
    CTRL_X = 0.83
    CTRL_Y = 0.57

    ctrl_label   = ax.text(CTRL_X, CTRL_Y, "Control Mode:",
                    transform=ax.transAxes, ha='right', va='center',
                    fontsize=16, color='black', fontweight='bold')

    ctrl_sailing = ax.text(CTRL_X + 0.12, CTRL_Y, "Sailing",
                        transform=ax.transAxes, ha='right', va='center',
                        fontsize=16, color='black', fontweight='bold')

    ctrl_docking = ax.text(CTRL_X + 0.14, CTRL_Y - 0.04, "Docking",
                        transform=ax.transAxes, ha='right', va='center',
                        fontsize=16, color='black', fontweight='bold')

    def _is_docking(mode_str):
        """Return True if controller_types entry denotes docking (case-insensitive)."""
        if mode_str is None:
            return False
        s = str(mode_str).lower()
        # Accept common variants, e.g., "Docking", "docking", "DP", "dp", etc.
        return ("dock" in s) or (s == "dp") or ("dynamic_positioning" in s)

    vel_text  = ax.text(0.98, 0.6, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='green')
    refv_text = ax.text(0.98, 0.55, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='orange')
    dist_text = ax.text(0.98, 0.5, '', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='red')

    # ----------------- Dynamic inset zoom -----------------
    inax = inset_axes(ax, width="45%", height="45%", loc="lower right", borderpad=1.0)
    inax.grid(True); inax.set_xticks([]); inax.set_yticks([])
    # inax.set_title("Dynamic zoom", fontsize=12)

    inax.plot(desired_trajectory[:, 1], desired_trajectory[:, 0],
              linestyle='--', linewidth=1.0, color='green')

    if static_obstacle is not None:
        circ_in = plt.Circle((static_obstacle[1], static_obstacle[0]),
                             static_obstacle[2], color='red', alpha=0.8)
        inax.add_patch(circ_in)

    # --- Dock boxes in the dynamic inset (static, world-aligned) ---
    # Start dock box (in inset)
    start_n, start_e, start_psi = desired_trajectory[0, 0], desired_trajectory[0, 1], desired_trajectory[0, 2]
    add_aligned_box(
        inax, start_e, start_n, start_psi,
        lateral_offset=START_BOX_LATERAL_OFFSET,
        length=BOX_LENGTH, width=BOX_WIDTH
    )

    # End dock box (in inset)
    end_n, end_e, end_psi = desired_trajectory[-1, 0], desired_trajectory[-1, 1], desired_trajectory[-1, 2]
    add_aligned_box(
        inax, end_e, end_n, end_psi,
        lateral_offset=END_BOX_LATERAL_OFFSET,
        length=BOX_LENGTH, width=BOX_WIDTH
    )

    for idx in [undocking_wp_idx, approach_wp_idx, final_approach_wp_idx]:
        if idx is not None:
            inax.plot(desired_trajectory[idx, 1], desired_trajectory[idx, 0],
                      'o', color='black', markersize=8, zorder=5)

    traj_line_in, = inax.plot([], [], '-', linewidth=2.0, color='blue')

    ship_patch = None
    ship_patch_in = None

    # Final goal arrow in inset
    end_n, end_e, end_psi = desired_trajectory[-1, 0], desired_trajectory[-1, 1], desired_trajectory[-1, 2]
    inax.arrow(end_e, end_n, 0.7*np.sin(end_psi), 0.7*np.cos(end_psi),
               head_width=0.35, head_length=0.5, fc='green', ec='green')

    zoom_rect = Rectangle((0, 0), 1, 1, fill=False, ec='black', lw=1.0, ls='--')
    ax.add_patch(zoom_rect)
    mark_inset(ax, inax, loc1=2, loc2=4, fc="none", ec="0.3", lw=1.0)

    zoom_width  = 8.0
    zoom_height = 8.0

    # --------- Prepare writer (derive fps from time_series if not provided) ---------
    ts = np.asarray(time_series, dtype=float)
    if fps is None:
        if len(ts) >= 2:
            dt = np.median(np.diff(ts))
            fps = int(max(1, round(1.0 / dt)))
        else:
            fps = 30
    writer = FFMpegWriter(fps=fps, metadata=dict(artist="plot_interactive_simulation"))

    # ----------------- Recording loop -----------------
    with writer.saving(fig, save_path, dpi=plt.rcParams['figure.dpi']):
        for i in range(1, len(time_series)):
            # Trajectory lines
            traj_line_main.set_data(east[:i], north[:i])
            traj_line_in.set_data(east[:i], north[:i])

            # --- main axes ship ---
            if ship_patch is not None:
                ship_patch.remove()
            ship_patch = draw_ship(ax, east[i], north[i], psi[i], L=2.0, W=0.5,
                                   fc='blue', ec='blue', alpha=1.0, zorder=6, x_offset=0.5)

            # --- inset ship ---
            if ship_patch_in is not None:
                ship_patch_in.remove()
            ship_patch_in = draw_ship(inax, east[i], north[i], psi[i], L=2.0, W=0.5,
                                      fc='blue', ec='blue', alpha=1.0, zorder=6, x_offset=0.5)

            # HUD: time text
            t = float(time_series[i])
            time_text.set_text(f"t = {t:.2f} s")

            # Control mode block
            mode_i = controller_types[i] if i < len(controller_types) else controller_types[-1]
            active_docking = _is_docking(mode_i)
            ctrl_sailing.set_color('green' if not active_docking else 'black')
            ctrl_docking.set_color('green' if active_docking else 'black')

            # Dynamic zoom bounds
            cx, cy = east[i], north[i]
            x0, x1 = cx - zoom_width/2.0,  cx + zoom_width/2.0
            y0, y1 = cy - zoom_height/2.0, cy + zoom_height/2.0
            inax.set_xlim(x0, x1)
            inax.set_ylim(y0, y1)

            zoom_rect.set_xy((x0, y0))
            zoom_rect.set_width(zoom_width)
            zoom_rect.set_height(zoom_height)

            # Render frame to video
            fig.canvas.draw()
            writer.grab_frame()




def plot_simulation_results(simulation):
    

    # ---- Clean style (scoped to this function) ----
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



    # ---- Extract data ----
    desired_trajectory = np.array(simulation['results']['desired_trajectory'])   # [north, east, psi, vel]
    ned_positions      = np.array(simulation['results']['states']['ned_positions'])  # [north, east, psi]
    body_states        = np.array(simulation['results']['states']['body_velocities']) # [u, v, r]
    static_obstacle    = simulation['results']['static_obstacle_position']
    time_series        = simulation['results']['time_series']

    undocking_wp_idx       = simulation['results']['undocking_wp_idx']
    approach_wp_idx        = simulation['results']['approach_wp_idx']
    final_approach_wp_idx  = simulation['results']['final_approach_wp_idx']

    # convenience aliases
    north = ned_positions[:, 0]
    east  = ned_positions[:, 1]
    psi   = ned_positions[:, 2]

    # =========================================================
    # 1) Top-down NED plot with velocity colormap + black points + text-box annotations
    # =========================================================
    vel_mag = np.sqrt(body_states[:, 0]**2 + body_states[:, 1]**2)

    # segments of the ACTUAL vessel track (east, north)
    pts = np.stack([east, north], axis=1).reshape(-1, 1, 2)
    segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
    norm = Normalize(vmin=float(np.min(vel_mag)), vmax=float(np.max(vel_mag)))

    fig = plt.figure(figsize=(10, 8), constrained_layout=True)  # Add constrained_layout=True
    ax = plt.gca()

    lc = LineCollection(segments, cmap='coolwarm', norm=norm, linewidth=2)
    lc.set_array(vel_mag)
    hmap = ax.add_collection(lc)
    plt.colorbar(hmap, ax=ax, label='Velocity (m/s)')

    # Reference trajectory in green (dashed)
    ax.plot(desired_trajectory[:, 1], desired_trajectory[:, 0],
            linestyle='--', linewidth=1.2, color='green', label='Reference Trajectory')

    # Actual heading arrows along track, colored by velocity
    for i in range(0, len(east), 30):
        arrow_color = cm.coolwarm(norm(vel_mag[i]))
        ax.arrow(east[i], north[i],
                np.sin(psi[i]), np.cos(psi[i]),
                head_width=0.6, head_length=0.8,
                fc=arrow_color, ec=arrow_color,
                label='Actual Heading' if i == 0 else None)

    # Static obstacle (if any)
    if static_obstacle is not None:
        circ = plt.Circle((static_obstacle[1], static_obstacle[0]),
                          static_obstacle[2], color='red', alpha=0.8,
                          label='Static Obstacle')
        ax.add_patch(circ)

    # Start dock arrow
    ax.arrow(desired_trajectory[0, 1],  desired_trajectory[0, 0],
            2*np.sin(desired_trajectory[0, 2]),
            2*np.cos(desired_trajectory[0, 2]),
            width=0.3,  # thicker shaft
            head_width=0.8, head_length=1.0,
            fc='green', ec='green', label='Docks')

    # End dock arrow
    ax.arrow(desired_trajectory[-1, 1], desired_trajectory[-1, 0],
            2*np.sin(desired_trajectory[-1, 2]),
            2*np.cos(desired_trajectory[-1, 2]),
            width=0.3,
            head_width=0.8, head_length=1.0,
            fc='green', ec='green')


    # --- Helper to add black point + text-box annotation ---
    bbox_kw  = dict(boxstyle='round,pad=0.25', fc='white', ec='black', lw=0.8)
    arrow_kw = dict(arrowstyle='->', color='black', lw=1.0)

    def mark_and_annotate(idx, label, off_x=6.0, off_y=6.0):
        """
        Place a black point at the waypoint and annotate it with a textbox whose anchor
        is moved toward the origin (0,0) relative to the point. That is, the annotation
        east coordinate has smaller |x| than the point, and the north coordinate has
        smaller |y| than the point.
        """
        if idx is None:
            return None
        x = desired_trajectory[idx, 1]  # east
        y = desired_trajectory[idx, 0]  # north

        # black point, twice as big as before
        ax.plot(x, y, 'o', color='black', markersize=8, zorder=5)

        # compute offsets TOWARD the origin (0,0)
        dx = -np.sign(x) * abs(off_x) if x != 0 else -abs(off_x)  # reduce |x|
        dy = -np.sign(y) * abs(off_y) if y != 0 else -abs(off_y)  # reduce |y|

        ann = ax.annotate(label,
                          xy=(x, y),
                          xytext=(x + dx, y + dy),
                          textcoords='data',
                          bbox=bbox_kw,
                          arrowprops=arrow_kw,
                          fontsize=13, ha='center', va='center',
                          clip_on=True, annotation_clip=False)
        return (x, y, x + dx, y + dy)

    # Place labels (offset magnitudes can be tuned)
    extents = []
    e = mark_and_annotate(undocking_wp_idx,      'Undocking WP',      off_x=6.0, off_y=6.0);  extents += [e] if e else []
    e = mark_and_annotate(approach_wp_idx,       'Approach WP',       off_x=6.0, off_y=6.0);  extents += [e] if e else []
    e = mark_and_annotate(final_approach_wp_idx, 'Final Approach WP', off_x=0.0, off_y=9.0);  extents += [e] if e else []

    # Compute axis limits with padding so annotations remain inside
    x_data = np.concatenate([east, desired_trajectory[:, 1]])
    y_data = np.concatenate([north, desired_trajectory[:, 0]])

    if static_obstacle is not None:
        x_data = np.concatenate([x_data,
                                 [static_obstacle[1] - static_obstacle[2],
                                  static_obstacle[1] + static_obstacle[2]]])
        y_data = np.concatenate([y_data,
                                 [static_obstacle[0] - static_obstacle[2],
                                  static_obstacle[0] + static_obstacle[2]]])

    if extents:
        for (x0, y0, x1, y1) in extents:
            x_data = np.concatenate([x_data, [x0, x1]])
            y_data = np.concatenate([y_data, [y0, y1]])

    xmin, xmax = float(np.min(x_data)), float(np.max(x_data))
    ymin, ymax = float(np.min(y_data)), float(np.max(y_data))
    span = max(xmax - xmin, ymax - ymin)
    pad = 0.08 * span if span > 0 else 1.0
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)

    ax.set_xlabel('East Position (m)')
    ax.set_ylabel('North Position (m)')
    # ax.set_title('Vessel Trajectory with Velocity Colormap')
    ax.legend(fontsize=14, loc='upper left')
    # ax.set_aspect('equal', adjustable='box')

    # Window around end dock
    # Window around end dock - tighter bounds for more zoom
    end_north = float(desired_trajectory[-1, 0])
    end_east  = float(desired_trajectory[-1, 1])
    x0, x1 = end_east - 4.0, end_east + 2.0
    y0, y1 = end_north - 0.5, end_north + 5.5


    # 1) Add an inset axes anchored in the lower-right of the main axes
    inax = inset_axes(ax, width="35%", height="35%", loc="lower right", borderpad=1.0)

    # 2) Re-plot the trajectory with the SAME colormap/norm
    lc2 = LineCollection(segments, cmap='coolwarm', norm=norm, linewidth=2)
    lc2.set_array(vel_mag)
    inax.add_collection(lc2)

    # Optional: also plot the reference path in the inset
    inax.plot(desired_trajectory[:, 1], desired_trajectory[:, 0],
            linestyle='--', linewidth=1.0, color='green')

    # Optional: add a few heading arrows, colored by local speed
    for i in range(0, len(east), 20):
        c = cm.coolwarm(norm(vel_mag[i]))
        inax.arrow(east[i], north[i],
                0.7*np.sin(psi[i]), 0.7*np.cos(psi[i]),
                head_width=0.35, head_length=0.5, fc=c, ec=c)

    # Add black switch points in inset (no annotations)
    for idx in [undocking_wp_idx, approach_wp_idx, final_approach_wp_idx]:
        if idx is not None:
            inax.plot(desired_trajectory[idx, 1],
                    desired_trajectory[idx, 0],
                    'o', color='black', markersize=8, zorder=5)
    
    # add end goal as green arrow
    heading_final = desired_trajectory[-1, 2]
    inax.arrow(end_east, end_north,
            0.7*np.sin(heading_final), 0.7*np.cos(heading_final),
            head_width=0.35, head_length=0.5, fc='green', ec='green')

    # 3) Limit inset to the docking window
    inax.set_xlim(x0, x1)
    inax.set_ylim(y0, y1)
    inax.grid(True)
    inax.set_xticks([]); inax.set_yticks([])  # keep it clean
    inax.set_title("Final Approach zoom", fontsize=12)

    # 4) Draw a dashed rectangle on the main axes to indicate the zoomed area
    rect = Rectangle((x0, y0), x1 - x0, y1 - y0,
                    fill=False, ec='black', lw=1.0, ls='--')
    ax.add_patch(rect)

    # 5) Connect main and inset (optional; comment out if you prefer no connectors)
    mark_inset(ax, inax, loc1=2, loc2=4, fc="none", ec="0.3", lw=1.0)

    # save ned traj with overlayed inset
    # fig.savefig('/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/figures_final/benchmark_trajectory.pdf', dpi=300)

    # save figure as highest quality pdf
    
    # =========================================================
    # 2) Body velocities (u, v, r): actual (blue) vs reference speed (green)
    # =========================================================

    # Define switch times from waypoint indices
    switching_times = simulation["results"]["switching_times"]
    switch_to_sailing_time = switching_times[0]
    switch_to_docking_time = switching_times[1]

    # Function to add vertical line + annotation
    def add_switch_marker(ax, x_time, label, xy_offset=None):
        if xy_offset is None:
            xy_offset = (5, -15)
        ax.axvline(x=x_time, color='k', linestyle='--', linewidth=1.5)
        ax.annotate(label,
                    xy=(x_time, ax.get_ylim()[1]),
                    xycoords='data',
                    xytext=xy_offset, textcoords='offset points',
                    ha='left', va='top',
                    fontsize=14, color='k',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='k', lw=0.5))

    body_vel = body_states  # [u,v,r]
    u, v, r = body_vel[:, 0], body_vel[:, 1], body_vel[:, 2]
    ref_velocities = np.array(simulation['results']['reference_waypoints'])[:, 3]

    # set ref velocity before first switch and after last switch to None
    # find switch indices by finding closest matching time in time list
    switch_to_sailing_idx = np.argmin(np.abs(time_series - switching_times[0]))
    switch_to_docking_idx = np.argmin(np.abs(time_series - switching_times[1]))

    ref_velocities[:switch_to_sailing_idx] = None
    ref_velocities[switch_to_docking_idx:] = None

    fig, axs = plt.subplots(1, 1, sharex=True)
    # specify fig size
    fig.set_size_inches(10, 5)
    axs.plot(time_series, ref_velocities, label='Reference Speed', color='green', linewidth=1.5)
    axs.plot(time_series, u,            label='Actual u',        color='blue',  linewidth=1.5)

    axs.set_ylabel('u (m/s)')
    axs.set_xlabel('Time (s)')
    axs.legend(fontsize=14, loc='lower center')

    # axs[1].plot(time_series, v, label='Actual v', color='blue', linewidth=1.1)
    # axs[1].set_ylabel('v (m/s)')

    # axs[2].plot(time_series, r, label='Actual r', color='blue', linewidth=1.1)
    # axs[2].set_ylabel('r (rad/s)')
    # axs[2].set_xlabel('Time (s)')

    add_switch_marker(axs, switch_to_sailing_time, 'Switch to \nSailing', xy_offset=(-80,-15))
    add_switch_marker(axs, switch_to_docking_time, 'Switch to \nDocking', xy_offset=(5,-15))

    # add begin and end avoidance (from 60 to 100 seconds)
    add_switch_marker(axs, 63, 'Begin \nAvoidance', xy_offset=(5,-80))
    add_switch_marker(axs, 97, 'End \nAvoidance', xy_offset=(10,-100))

    # fig.suptitle('Vessel Velocities')
    # fig.savefig('/Users/ugomunzi/Documents/Projects/Thesis_v2/src/simulation/figures_final/benchmark_velocities.pdf', dpi=300, bbox_inches='tight')

    # =========================================================
    # 3) NED positions: actual (blue) vs reference (green)
    # =========================================================
    ref_wps = np.array(simulation['results']['reference_waypoints'])  # [north,east,psi,vel]

    fig, axs = plt.subplots(3, 1, sharex=True)
    axs[0].plot(time_series, ref_wps[:, 0], label='Reference North', color='green', linewidth=1.3)
    axs[0].plot(time_series, north,        label='Actual North',    color='blue',  linewidth=1.1)
    axs[0].set_ylabel('North (m)')
    axs[0].legend(fontsize=10, loc='best')

    axs[1].plot(time_series, ref_wps[:, 1], label='Reference East', color='green', linewidth=1.3)
    axs[1].plot(time_series, east,          label='Actual East',    color='blue',  linewidth=1.1)
    axs[1].set_ylabel('East (m)')

    axs[2].plot(time_series, np.rad2deg(ref_wps[:, 2]), label='Reference Heading', color='green', linewidth=1.3)
    axs[2].plot(time_series, np.rad2deg(psi),          label='Actual Heading',    color='blue',  linewidth=1.1)
    axs[2].set_ylabel('Heading (deg)')
    axs[2].set_xlabel('Time (s)')
    axs[2].legend(fontsize=10, loc='best')

    for a in axs:
        add_switch_marker(a, switch_to_sailing_time, 'Switch to Sailing')
        add_switch_marker(a, switch_to_docking_time, 'Switch to Docking')
    fig.suptitle('Vessel NED States')

    # =========================================================
    # 4) Control forces: desired/reference (green) vs actual (blue); disturbances (red)
    # =========================================================
    tau_control      = np.array(simulation['results']['tau']['control'])         # [Fx, Fy, Mz]
    tau_control_des  = np.array(simulation['results']['tau']['control_desired']) # [Fx, Fy, Mz]
    tau_disturbance  = np.array(simulation['results']['tau']['disturbance'])     # [Fx, Fy, Mz]

    fig, axs = plt.subplots(3, 1, sharex=True)
    labs = [('Fx (N)', 0), ('Fy (N)', 1), ('Mz (Nm)', 2)]
    for k, (ylab, i) in enumerate(labs):
        axs[k].plot(time_series, tau_control_des[:, i], label='Reference Control', color='green', linewidth=1.3)
        axs[k].plot(time_series, tau_control[:, i],     label='Actual Control',    color='blue',  linewidth=1.1)
        axs[k].plot(time_series, tau_disturbance[:, i], label='Disturbance',       color='red',   linewidth=1.0)
        axs[k].set_ylabel(ylab)
        if k == 0:
            axs[k].legend(fontsize=10, loc='best')
    axs[-1].set_xlabel('Time (s)')

    for a in axs:
        add_switch_marker(a, switch_to_sailing_time, 'Switch to Sailing')
        add_switch_marker(a, switch_to_docking_time, 'Switch to Docking')
    fig.suptitle('Control Forces')

    # =========================================================
    # 5) Actuator states: desired/reference (green) vs actual (blue)
    # =========================================================
    act = simulation['results']['actuator_states']
    fig, axs = plt.subplots(4, 1, sharex=True)

    axs[0].plot(time_series, np.rad2deg(act['desired']['portside']['angle']), label='Reference Port Angle', color='green', linewidth=1.3)
    axs[0].plot(time_series, np.rad2deg(act['actual']['portside']['angle']),  label='Actual Port Angle',    color='blue',  linewidth=1.1)
    axs[0].set_ylabel('Angle (deg)')
    axs[0].legend(fontsize=10, loc='best')

    axs[1].plot(time_series, act['desired']['portside']['rpm'], label='Reference Port RPM', color='green', linewidth=1.3)
    axs[1].plot(time_series, act['actual']['portside']['rpm'],  label='Actual Port RPM',    color='blue',  linewidth=1.1)
    axs[1].set_ylabel('RPM')

    axs[2].plot(time_series, np.rad2deg(act['desired']['starboard']['angle']), label='Reference Star Angle', color='green', linewidth=1.3)
    axs[2].plot(time_series, np.rad2deg(act['actual']['starboard']['angle']),  label='Actual Star Angle',    color='blue',  linewidth=1.1)
    axs[2].set_ylabel('Angle (deg)')

    axs[3].plot(time_series, act['desired']['starboard']['rpm'], label='Reference Star RPM', color='green', linewidth=1.3)
    axs[3].plot(time_series, act['actual']['starboard']['rpm'],  label='Actual Star RPM',    color='blue',  linewidth=1.1)
    axs[3].set_ylabel('RPM')
    axs[3].set_xlabel('Time (s)')

    for a in axs:
        add_switch_marker(a, switch_to_sailing_time, 'Switch to Sailing')
        add_switch_marker(a, switch_to_docking_time, 'Switch to Docking')
    fig.suptitle('Actuator States')

    # =========================================================
    # 6) Drag forces (diagnostic)
    # =========================================================
    tau_drag = np.array(simulation['results']['tau']['drag'])  # [Fx, Fy, Mz]
    fig, axs = plt.subplots(3, 1, sharex=True)
    axs[0].plot(time_series, tau_drag[:, 0], label='Fx Drag', linewidth=1.1)
    axs[0].set_ylabel('Fx (N)')
    axs[0].legend(fontsize=10, loc='best')
    axs[1].plot(time_series, tau_drag[:, 1], label='Fy Drag', linewidth=1.1)
    axs[1].set_ylabel('Fy (N)')
    axs[2].plot(time_series, tau_drag[:, 2], label='Mz Drag', linewidth=1.1)
    axs[2].set_ylabel('Mz (Nm)')
    axs[2].set_xlabel('Time (s)')

    for a in axs:
        add_switch_marker(a, switch_to_sailing_time, 'Switch to Sailing')
        add_switch_marker(a, switch_to_docking_time, 'Switch to Docking')
    fig.suptitle('Drag Forces')

    # =========================================================
    # 7) Wind states (true vs measured vs observed)
    # =========================================================
    v_wind       = np.array(simulation['results']['disturbances']['wind']['v_wind'])
    v_wind_meas  = np.array(simulation['results']['disturbances']['wind']['v_wind_meas'])
    v_wind_obs   = np.array(simulation['results']['disturbances']['wind']['v_wind_obs'])
    beta_wind    = np.array(simulation['results']['disturbances']['wind']['beta_wind'])
    beta_meas    = np.array(simulation['results']['disturbances']['wind']['beta_wind_meas'])
    beta_obs     = np.array(simulation['results']['disturbances']['wind']['beta_wind_obs'])

    fig, axs = plt.subplots(2, 1, sharex=True)
    axs[0].plot(time_series, v_wind,      label='True v_wind',      color='blue',  linewidth=1.1)
    axs[0].plot(time_series, v_wind_meas, label='Measured v_wind',  color='green', linewidth=1.1)
    axs[0].plot(time_series, v_wind_obs,  label='Observed v_wind',  color='red',   linewidth=1.1)
    axs[0].set_ylabel('v_wind (m/s)')
    axs[0].legend(fontsize=10, loc='best')

    axs[1].plot(time_series, np.rad2deg(beta_wind), label='True beta_wind',     color='blue',  linewidth=1.1)
    axs[1].plot(time_series, np.rad2deg(beta_meas), label='Measured beta_wind', color='green', linewidth=1.1)
    axs[1].plot(time_series, np.rad2deg(beta_obs),  label='Observed beta_wind', color='red',   linewidth=1.1)
    axs[1].set_ylabel('beta_wind (deg)')
    axs[1].set_xlabel('Time (s)')
    for a in axs:
        add_switch_marker(a, switch_to_sailing_time, 'Switch to Sailing')
        add_switch_marker(a, switch_to_docking_time, 'Switch to Docking')
    fig.suptitle('Wind Disturbances')

    plt.show()


    
def plot_metrics(simulation):

    cross_track = ControllerMetrics().cross_track_error(simulation['results']['desired_trajectory'], simulation['results']['states']['ned_positions'])
    speed_error = ControllerMetrics().speed_error(simulation['results']['reference_speed'], simulation['results']['states']['body_velocities'])
    heading_error = ControllerMetrics().heading_error(simulation['results']['reference_waypoints'], simulation['results']['states']['ned_positions'])
    power_actuators, total_actuator_energy = ControllerMetrics().total_energy_actuators(simulation['results']['tau']['control'], simulation['results']['states']['body_velocities'], simpar.dt)
    power_drag, total_drag_energy = ControllerMetrics().total_energy_drag(simulation['results']['tau']['drag'], simulation['results']['states']['body_velocities'], simpar.dt)

    rmse_cross_track = ControllerMetrics().root_mean_square_error(cross_track)
    rmse_speed_error = ControllerMetrics().root_mean_square_error(speed_error)
    rmse_heading_error = ControllerMetrics().root_mean_square_error(heading_error)
    print(f"RMSE Cross Track Error: {rmse_cross_track} m")
    print(f"RMSE Speed Error: {rmse_speed_error} m/s")
    print(f"RMSE Heading Error: {np.rad2deg(rmse_heading_error)} deg")

    print(f"Total Actuator Energy: {total_actuator_energy} J")
    print(f"Total Drag Energy: {total_drag_energy} J")

    vel_final = simulation['results']['states']['body_velocities'][-1]
    vel_final = np.linalg.norm(vel_final[:2])
    print(f"Final velocity at dock: {vel_final} m/s")
    heading_final = simulation['results']['states']['ned_positions'][-1][2]
    print(f"Final heading at dock: {np.rad2deg(heading_final)} deg")


    # plot cross track vs time
    plt.figure(figsize=(10, 6))
    plt.plot(simulation['results']['time_series'], cross_track, label='Cross Track Error')
    plt.xlabel('Time (s)')
    plt.ylabel('Cross Track Error (m)')
    plt.title('Cross Track Error vs Time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # path = os.path.abspath("/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures/cross_track_error.png")
    # plt.savefig(path, dpi=300)
    # plt.show()

    # plot speed error vs time
    plt.figure(figsize=(10, 6))
    plt.plot(simulation['results']['time_series'], speed_error, label='Speed Error')
    plt.xlabel('Time (s)')
    plt.ylabel('Speed Error (m/s)')
    plt.title('Speed Error vs Time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # path = os.path.abspath("/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures/speed_error.png")
    # plt.savefig(path, dpi=300)
    # plt.show()

    # plot heading error vs time
    plt.figure(figsize=(10, 6))
    plt.plot(simulation['results']['time_series'], np.rad2deg(heading_error), label='Heading Error')
    plt.xlabel('Time (s)')
    plt.ylabel('Heading Error (deg)')
    plt.title('Heading Error vs Time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # path = os.path.abspath("/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures/heading_error.png")
    # plt.savefig(path, dpi=300)
    # plt.show()

    # on same plot plot power consumption of actuators and drag
    plt.figure(figsize=(10, 6))
    plt.plot(simulation['results']['time_series'], power_actuators, label='Actuator Power')
    plt.plot(simulation['results']['time_series'], power_drag, label='Drag Power')
    plt.xlabel('Time (s)')
    plt.ylabel('Power (W)')
    plt.title('Power Consumption vs Time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # path = os.path.abspath("/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures/power_consumption.png")
    # plt.savefig(path, dpi=300)
    # plt.show()

    # plot cumulative energy consumption
    plt.figure(figsize=(10, 6))
    plt.plot(simulation['results']['time_series'], np.cumsum(np.array(power_actuators) *simpar.dt), label='Actuator Energy')
    plt.plot(simulation['results']['time_series'], np.cumsum(np.array(power_drag) *simpar.dt), label='Drag Energy')
    plt.xlabel('Time (s)')
    plt.ylabel('Energy (J)')
    plt.title('Cumulative Energy Consumption vs Time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # path = os.path.abspath("/home/damenadmin/Projects/Thesis_v2/src/simulation/Tuning/sailing_controller/figures/cumulative_energy.png")
    # plt.savefig(path, dpi=300)
    plt.show()
    
