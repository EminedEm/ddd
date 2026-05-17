"""2D Pennes bioheat solver, Neumann (zero-flux) boundary conditions.

This module provides the minimum needed for the validation step:
  * five-point Laplacian with Neumann boundaries (via edge-padding),
  * explicit Euler integration of the Pennes equation,
  * the analytic homogeneous steady-state (for the Test 4 check).

The full ADI / Crank-Nicolson scheme for production will be added later;
the validation only exercises the spatially uniform regime, where
explicit Euler is stable with any dt < 2 * rho*c / (omega_b * c_b) ~ 180 s.
"""

import numpy as np

import parameters as P


def neumann_laplacian(T, dx):
    """Five-point Laplacian on a 2D grid with zero-flux (Neumann) BCs.

    Zero-flux is implemented by reflecting (replicating) the edge values
    when computing finite differences at the boundary.
    """
    Tp = np.pad(T, 1, mode='edge')
    lap = (Tp[2:, 1:-1] + Tp[:-2, 1:-1] +
           Tp[1:-1, 2:] + Tp[1:-1, :-2] -
           4.0 * Tp[1:-1, 1:-1]) / dx**2
    return lap


def pennes_rhs(T, Q, dx,
               k_t=None, rho_c=None,
               omega_b_c_b=None, T_a=None):
    """Right-hand side of Pennes:
       rho*c * dT/dt = k_t * laplacian(T) - omega_b*c_b * (T - T_a) + Q
    Returns dT/dt in K/s. Q has units W/m^3 (can be scalar or array).
    """
    if k_t is None: k_t = P.K_TISSUE
    if rho_c is None: rho_c = P.RHO_C_TISSUE
    if omega_b_c_b is None: omega_b_c_b = P.OMEGA_B_C_B
    if T_a is None: T_a = P.T_ARTERY
    lap = neumann_laplacian(T, dx)
    return (k_t * lap - omega_b_c_b * (T - T_a) + Q) / rho_c


def integrate_explicit(T0, Q, dx, t_total, dt, record_every=None):
    """Forward-Euler integration of Pennes.

    Parameters
    ----------
    T0 : (Ny, Nx) initial temperature field [K]
    Q  : scalar or (Ny, Nx) volumetric heat source [W/m^3]
    dx : grid spacing [m]
    t_total : total simulation time [s]
    dt : timestep [s]
    record_every : if not None, store T snapshot every N steps

    Returns
    -------
    T_final : (Ny, Nx)
    history : list of (t, T) tuples if record_every is set, else empty
    """
    T = T0.copy()
    n_steps = int(np.ceil(t_total / dt))
    history = []
    if record_every is not None:
        history.append((0.0, T.copy()))
    for i in range(n_steps):
        T = T + dt * pennes_rhs(T, Q, dx)
        if record_every is not None and (i + 1) % record_every == 0:
            history.append(((i + 1) * dt, T.copy()))
    return T, history


def steady_state_homogeneous(Q,
                             T_a=None, omega_b_c_b=None):
    """Analytic steady-state T for spatially uniform Q with zero-flux BCs.
       T_ss = T_a + Q / (omega_b * c_b)
    """
    if T_a is None: T_a = P.T_ARTERY
    if omega_b_c_b is None: omega_b_c_b = P.OMEGA_B_C_B
    return T_a + Q / omega_b_c_b
