 import numpy as np


def rk4_step(f, x, u, params, dt):
    """
    Fourth-order Runge-Kutta integration.

    Parameters:
        f : Dynamics function f(x, u, params)
        x : Current state which supports batches
        u : Horizontal force applied to cart
        params : dict of Model Parameters
        dt : Integration time step

    Returns:
        Updated state after dt seconds
    """

    k1 = f(x, u, params)
    k2 = f(x + (dt / 2.0) * k1, u, params)
    k3 = f(x + (dt / 2.0) * k2, u, params)
    k4 = f(x + dt * k3, u, params)

    x_next = x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    return x_next