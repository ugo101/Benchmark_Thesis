# This module contains all the necessary guidance modules for the benchmark dock-to-dock implementation
1. controller_selection.py: determines wether to use DP or sailing controller based on where on trajectory vessel is (discrete switching)
2. line_of_sight.py: contains the LineOfSight guidance class used for high speed sailing
3. low_pass_filter.py: guidance module used by DP controller