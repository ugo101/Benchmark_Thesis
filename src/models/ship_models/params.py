import numpy as np
# original titoneri params used for scaling to DAVe dimensions
class titoneri_parameters:
    m = 16.9
    L = 0.97
    w = 0.3
    x_g = 0.0

    # taken from https://pure.tudelft.nl/ws/portalfiles/portal/130835911/PhD_thesis_checked_Zhe_Du.pdf p.40
    I_z = 0.5
    X_du = -1.2
    Y_dv = -49.2
    Y_dr = 0.0
    N_dv = 0.0
    N_dr = -1.8

    # drag modelling taken from kasper (includes added coriolis, and all dampign terms)
    px = [1.69860581, -0.33423787, -0.9835434, 39.64262874, 5.7952587, 5.97217394, -84.01724043, 114.8157936, 4.60997461]
    py = [7.36751785, -21.28183953, -15.89028993, 114.08307075, 21.76580654, 137.03281268]

class dave_parameters:

    # below areas assumed for now
    A_frontal = 0.055
    A_lateral = 0.118

    density = 1.225
    
    m = 39.28
    L = 1.19
    w = 0.42
    x_g = 0.0585
    rho = 1.225
    I_z = 4.76
    
    lx = -0.49
    ly_sb = 0.1
    ly_ps = -0.1

    u_max = 0.664
    # max turn rate for keeping u > 0.8*umax
    r_max = 0.164 # rad/s

    # method2, nondimensionalise and redimesnioalise using bis system p.149 fossen
    g = 9.81 # m/s^2
    # Acceleration Coefficients

    # force wrt linear acceleration
    X_du = (titoneri_parameters.X_du / titoneri_parameters.m) * m
    Y_dv = titoneri_parameters.Y_dv / titoneri_parameters.m * m
    # force wrt angular acceleration
    Y_dr = titoneri_parameters.Y_dr / (titoneri_parameters.m * titoneri_parameters.L) * (m * L)
    # moment wrt linear acceleration (same as force wrt angular acceleration)
    N_dv = titoneri_parameters.N_dv / (titoneri_parameters.m * titoneri_parameters.L) * (m * L)
    # moment wrt angular acceleration
    N_dr = titoneri_parameters.N_dr / (titoneri_parameters.m * titoneri_parameters.L ** 2) * (m * L ** 2)

    # drag polynomials

    # create normlisation vector (array containing normalisation values for each polynomial coefficient)
    linear_coeffs_norm_variable = titoneri_parameters.m / np.sqrt(titoneri_parameters.L / g)
    quad_coeffs_norm_variable = titoneri_parameters.m / (titoneri_parameters.L)
    cubic_coeffs_norm_variable = titoneri_parameters.m / (titoneri_parameters.L * np.sqrt(titoneri_parameters.L * g))
    px_normalisation_variables = np.array([linear_coeffs_norm_variable, linear_coeffs_norm_variable, quad_coeffs_norm_variable, quad_coeffs_norm_variable, quad_coeffs_norm_variable, cubic_coeffs_norm_variable, cubic_coeffs_norm_variable, cubic_coeffs_norm_variable, cubic_coeffs_norm_variable])
    py_normalisation_variables = np.array([linear_coeffs_norm_variable, quad_coeffs_norm_variable, quad_coeffs_norm_variable, cubic_coeffs_norm_variable, cubic_coeffs_norm_variable, cubic_coeffs_norm_variable])

    # dave redimesionlising variables
    linear_coeffs_norm_variable_dave = m / np.sqrt(L / g)
    quad_coeffs_norm_variable_dave = m / (L)
    cubic_coeffs_norm_variable_dave = m / (L * np.sqrt(L * g))
    px_normalisation_variables_dave = np.array([linear_coeffs_norm_variable_dave, linear_coeffs_norm_variable_dave, quad_coeffs_norm_variable_dave, quad_coeffs_norm_variable_dave, quad_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave])
    py_normalisation_variables_dave = np.array([linear_coeffs_norm_variable_dave, quad_coeffs_norm_variable_dave, quad_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave, cubic_coeffs_norm_variable_dave])
    px = np.array(titoneri_parameters.px) / px_normalisation_variables * px_normalisation_variables_dave
    py = np.array(titoneri_parameters.py) / py_normalisation_variables * py_normalisation_variables_dave

class thruster_parameters:
    # taken from DASh_modelpars from DASh repository
    n_thrusters = 2

    pt = [0.0, 6.2941e-6]

    lx = -0.49
    ly_sb = 0.1
    ly_ps = -0.1
    # in water, water resistance = propeller resistance  (out of water this will be much higher)
    n_max = 600
    # n_min = -600
    n_min = 0
    alpha_min = np.deg2rad(-180)
    alpha_max = np.deg2rad(180)
    alpha_max_sailing = np.deg2rad(60)
    # alpha_max_sailing = np.deg2rad(30)

    dn_max = 450
    dalpha_max = np.deg2rad(60)
    Tnn = 6.2941e-6  # per thruster

    # Thrust allocation parameters taken from static_capability_prediction

    # below for rpm = 1200
    # Mmax = 3.4 #25.   # Nm
    # Xmax = 17. #10.  # N
    # Ymax = 3.4 #7.    # N
    
    # below for rpm = 600
    Mmax = 0.91
    Xmax = 4.53
    Ymax = 1.81


    ratioYX = 0.
    Ybias = 1.
    

if __name__ == "__main__":
    import numpy as np

    def _is_parameter(name, value):
        return (
            not name.startswith("_")
            and not callable(value)
            and not isinstance(value, (staticmethod, classmethod))
        )

    def _format_value(val):
        if isinstance(val, np.ndarray):
            return np.array2string(
                val,
                separator=", ",
                precision=6,
                suppress_small=False,
                max_line_width=120,
            )
        return repr(val)

    cls = dave_parameters

    # Preserve definition order as written in the class body
    items = [(k, v) for k, v in cls.__dict__.items() if _is_parameter(k, v)]

    name_width = max(len(k) for k, _ in items) if items else 8
    header_name = "Parameter".ljust(name_width)
    print(f"{header_name}  Value")
    print("-" * (name_width + 2 + 60))

    for k, v in items:
        print(f"{k.ljust(name_width)}  {_format_value(v)}")
