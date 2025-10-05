import numpy as np

class DisturbanceForceTransformer:
    """
    Class to transform disturbance forces from the NED frame to the body frame.
    """

    def __init__(self):
        pass

    @staticmethod
    def transform_to_body_frame(tau_disturbance_ned, heading):
        """
        Transform the disturbance forces from the NED frame to the body frame.

        Parameters:
            tau_disturbance_ned (list or np.ndarray): Disturbance forces in the NED frame [Fx, Fy, Mz].
            heading (float): Current heading of the vessel (in radians).

        Returns:
            np.ndarray: Disturbance forces in the body frame [Fx_body, Fy_body, Mz_body].
        """
        if not isinstance(tau_disturbance_ned, (list, np.ndarray)):
            raise TypeError("tau_disturbance_ned must be a list or numpy array")

        if len(tau_disturbance_ned) != 3:
            raise ValueError("tau_disturbance_ned must have exactly 3 elements [Fx, Fy, Mz]")

        # Rotation matrix from NED to body frame
        rotation_matrix = np.array([
            [np.cos(heading), np.sin(heading), 0],
            [-np.sin(heading), np.cos(heading), 0],
            [0, 0, 1]
        ])

        # Transform the forces to the body frame
        tau_disturbance_body = np.dot(rotation_matrix, tau_disturbance_ned)

        return tau_disturbance_body
    
    @staticmethod
    def transform_to_ned_frame(tau_disturbance_body, heading):
        if not isinstance(tau_disturbance_body, (list, np.ndarray)):
            raise TypeError("tau_disturbance_body must be a list or numpy array")

        if len(tau_disturbance_body) != 3:
            raise ValueError("tau_disturbance_body must have exactly 3 elements [Fx, Fy, Mz]")

        # Rotation matrix from NED to body frame
        rotation_matrix = np.array([
            [np.cos(heading), np.sin(heading), 0],
            [-np.sin(heading), np.cos(heading), 0],
            [0, 0, 1]
        ])

        tau_disturbance_ned = np.dot(rotation_matrix.T, tau_disturbance_body)

        return tau_disturbance_ned


# Example usage
if __name__ == "__main__":
    # Example disturbance forces in NED frame
    tau_disturbance_ned = [10.0, 5.0, 1.0]  # [Fx, Fy, Mz]
    heading = np.pi / 4  # 45 degrees in radians

    transformer = DisturbanceForceTransformer()
    tau_disturbance_body = transformer.transform_to_body_frame(tau_disturbance_ned, heading)

    print("Disturbance forces in NED frame:", tau_disturbance_ned)
    print("Heading (radians):", heading)
    print("Disturbance forces in body frame:", tau_disturbance_body)
