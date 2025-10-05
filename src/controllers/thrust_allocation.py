import numpy as np

class ThrustAllocationController():
    """
    Translates high-level control force commands to low-level thruster commands.
    """

    def __init__(self, thruster_params):

        # Get parameters
        self.lx_ps = thruster_params.lx
        self.ly_ps = thruster_params.ly_ps
        self.lx_sb = thruster_params.lx
        self.ly_sb = thruster_params.ly_sb
        self.Tnn = thruster_params.Tnn
        self.n_max = thruster_params.n_max

        # Thrust allocation parameters
        self.Mmax = thruster_params.Mmax
        self.Xmax = thruster_params.Xmax
        self.Ymax = thruster_params.Ymax
        self.ratioYX = thruster_params.ratioYX
        self.Ybias = thruster_params.Ybias
        # self.Ybias = -1

    def allocate_thrust(self, F_x: float, F_y: float, T: float) -> None:

        def force_vector_to_thruster_state(F_x, F_y):
            T = np.sqrt(F_x ** 2 + F_y ** 2)
            alpha = np.arctan2(F_y, F_x)
            n_shaft = np.sqrt(T / self.Tnn)
            if n_shaft > self.n_max:
                pass
                # self.get_logger().warning('Allocated rpm/force is larger than what the thruster is capable of. Consider retuning the allocation parameters.')
            return alpha, n_shaft, T
                
        F_x = np.clip(F_x, -self.Xmax, self.Xmax)
        F_y = np.clip(F_y, -self.Ymax, self.Ymax)
        T = np.clip(T, -self.Mmax, self.Mmax)
        
        X_sp = F_x
        # Y_sp = -F_y
        # M_sp = -T
        Y_sp = F_y # dont flip signs (which is done in autonomy code due to different thruster reference frame)
        M_sp = T

    
        # if we realize a moment by a combination of X and Y forces (ratioYX =not 0), we introduce an error in Y, which is partly compensated beforehand as follows
        # Y = Y_sp/self.ratioYX
        # Y_sp += Y
    
        # allocate X forces as half the required force for each thruster
        Xps = X_sp / 2
        Xsb = X_sp / 2
    
        # allocate Y forces as half the required force for each thruster
        Yps = Y_sp / 2
        Ysb = Y_sp / 2
    
        # the Y forces lead to a moment force, which needs to be compensated, so add to the desired moment
        M_duetoY =-self.lx_ps * Yps - self.lx_sb * Ysb
        M = M_sp + M_duetoY
    
        # the desired moment could be realized by the following X or Y forces
        dX_forN = M / self.ly_ps
        dY_forN = M / self.lx_ps

        # Split yaw moment generation between surge and sway forces
        # dX_forN = (M / self.ly_ps) * (1 - self.ratioYX)  # X contribution
        # dY_forN = (M / self.lx_ps) * self.ratioYX        # Y contribution

    
        # realize the desired moment through a ratio of X and Y forces.
        # Note: using Y leads to a certain error in Y force, but makes turning much easier!
        dXps = -dX_forN/2
        dXsb = dX_forN/2
        dYps = 0 # dY_forN/2
        dYsb = 0 # dY_forN/2
    
        # add moment forces to the allocated forces
        Xps += dXps
        Xsb += dXsb
        Yps += dYps
        Ysb += dYsb
    
        # add a bias in the Y force to make the water flow outside (symmetric, so does not lead to a moment)
        # flipped signs below compared to autonomy code as thruster reference frame is different
        Yps -= self.Ybias
        Ysb += self.Ybias
        
        # self.Xa = Xps + Xsb
        # self.Ya = Yps + Ysb
        # self.Ma = -self.ly_ps*Xps + self.lx_ps*Yps -self.ly_sb*Xsb + self.lx_sb*Ysb
        # self.Xa_ps = Xps
        # self.Ya_ps = Yps
        # self.Xa_sb = Xsb
        # self.Ya_sb = Ysb
            
        # translate forces into rpm/angle setpoints
        alpha_ps_sp, n_ps_sp, T_ps = force_vector_to_thruster_state(Xps, Yps)
        alpha_sb_sp, n_sb_sp, T_sb = force_vector_to_thruster_state(Xsb, Ysb)
        

        # Limit angles to +- 179 degrees and convert from rad to deg (dont clip angles for DP!!!)
        alpha_ps_sp = np.arctan2(np.sin(alpha_ps_sp), np.cos(alpha_ps_sp)) #(simulation model uses same convention for both thrusters)
        alpha_sb_sp = np.arctan2(np.sin(alpha_sb_sp), np.cos(alpha_sb_sp))

        return alpha_ps_sp, n_ps_sp, alpha_sb_sp, n_sb_sp