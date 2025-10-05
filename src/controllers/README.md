# This module contains all the necessary controllers for the benchmark dock-to-dock implementation
1. params.py: contains the necessary parameters (PID gains, integral anti windup thresholds) for both sailing and DP controllers
2. dynamic_positioning_controller.py: contains the DP controller (used for low speed path following) class which outputs a desired force vector based on a desired waypoint
3. sailing_controller.py: contains the SailingController class (used for high speed transit) which directly outputs desired actuator commands based on a desired waypoint
4. thrust_allocaiton.py: contains the ThrustAllocation class to be used in conjunction with the DP controller, converts desired forces from DP controller to actuator commands