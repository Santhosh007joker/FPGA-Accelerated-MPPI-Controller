import numpy as np

# Physical Parameters Definitions
'''
Cart-Pole System Parameters

Cart mass (M) = 0.5 kg  
Pendulum mass (m) = 0.2 kg  
Pendulum total length (L) = 0.6 m  
Pivot to centre of mass (l) = 0.3 m  
Pendulum (cartpole) inertia about COM (I) = 0.006 kgm²  
Gravitational acceleration (g) = 9.81 m/s²  
Cart viscous friction (bx) = 0.1 Ns/m  
Pendulum viscous friction (bθ) = 0.005 Nms/rad  
Maximum motor force (Fmax) = 10 N  
Rail limits = +/- 0.5 m
'''
DEFAULT_PARAMS = {
    "M": 0.5,
    "m": 0.2,
    "l": 0.3,
    "I": 0.006,
    "g": 9.81,
    "bx": 0.1,
    "btheta": 0.005,
    "F_max": 10.0,
    "x_max": 0.5,
    "pulley_r": 0.01,
    "enc_cpr": 4000,
    "enc_x_cpr": 4000,
}

# state = [x, x_dot, theta, theta_dot]
# force -> scalar

def perturb_params(params, rel, seed=0):

    if not 0 <= rel < 1:
        raise ValueError(
            "rel must satisfy 0 <= rel < 1"
        )

    rng = np.random.default_rng(seed)

    perturbed = params.copy()

    keys = ["M", "m", "l", "I", "bx", "btheta"]

    for key in keys:

        factor = rng.uniform(
            1 - rel,
            1 + rel
        )

        perturbed[key] = params[key] * factor

    return perturbed

def plant(state, force, params):
    state = np.asarray(state, dtype=float)
    force = np.asarray(force, dtype=float)
    
    x = state[..., 0]
    x_dot = state[..., 1]
    theta = state[..., 2]
    theta_dot = state[..., 3]
    
    # Physical Parameters
    M = params["M"]
    m = params["m"]
    l = params["l"]
    I = params["I"]
    g = params["g"]
    bx = params["bx"]
    btheta = params["btheta"]

    J = I + m*(l ** 2)
    R1 = force - bx * x_dot + m*l*(theta_dot**2)*(np.sin(theta))
    R2 = m*g*l*(np.sin(theta)) - btheta * theta_dot
    D = (M+m) * J - (m*l*(np.cos(theta)))**2
    
    x_ddot = (J*R1 - (m*l*np.cos(theta))*R2) / D
    theta_ddot = ((M+m)*R2 - (m*l*np.cos(theta))*R1) / D
    ans = np.stack([x_dot, x_ddot, theta_dot, theta_ddot], axis = -1)
    
    return ans