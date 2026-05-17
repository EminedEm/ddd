"""Inner-loop stochastic integrators for MNP magnetization dynamics.

Two regimes (vectorized over the ensemble):

  Brown : rigid dipole rotating in a viscous fluid.
          Update n_hat by a rotation matrix (Rodrigues) built from the
          per-step angular-velocity vector. Overdamped Langevin with
          additive noise -> Euler-Maruyama is exact in distribution.

  Neel  : magnetization rotates inside a particle that is immobilized;
          easy axis fixed in the lab frame. Stochastic LLG integrated
          with a Heun (Stratonovich) predictor-corrector.

SAR estimators at the bottom take time series of H_z(t) and M_z(t) and
return SAR in W/kg.
"""

import numpy as np

import parameters as P


# ============================================================
# Brown rotation (rigid dipole)
# ============================================================

def brown_rotation_coeffs(d_hydro, eta, T):
    """Per-particle rotational friction and diffusion coefficients.

    zeta_r = pi * eta * d_h^3        [kg*m^2/s]
    D_R    = k_B * T / zeta_r        [rad^2/s]
    tau_B  = 1 / (2 * D_R)           [s]
    """
    zeta_r = np.pi * eta * d_hydro**3
    D_R = P.K_B * T / zeta_r
    return zeta_r, D_R


def _rodrigues_rotate(n, omega_dt):
    """Rotate unit vectors n (N,3) by axis-angle vectors omega_dt (N,3).

    Uses the Rodrigues formula
        v' = v cos(theta) + (k x v) sin(theta) + k (k . v) (1 - cos(theta))
    where theta = |omega_dt|, k = omega_dt / theta.
    Result is renormalized to absorb round-off.
    """
    theta = np.linalg.norm(omega_dt, axis=1)
    safe = theta > 1e-15
    k = np.zeros_like(omega_dt)
    k[safe] = omega_dt[safe] / theta[safe, None]
    cos_t = np.cos(theta)[:, None]
    sin_t = np.sin(theta)[:, None]
    k_cross_n = np.cross(k, n)
    k_dot_n = np.einsum('ij,ij->i', k, n)[:, None]
    n_new = n * cos_t + k_cross_n * sin_t + k * k_dot_n * (1.0 - cos_t)
    n_new /= np.linalg.norm(n_new, axis=1, keepdims=True)
    return n_new


def step_brown(n, H, m_mag, zeta_r, D_R, dt, rng):
    """Single Brown rotational step (overdamped Langevin, rigid dipole).

    Inputs
    ------
    n      : (N,3) moment direction (= particle body direction)
    H      : (3,)  applied field [A/m] (uniform across particles)
    m_mag  : (N,)  moment magnitude [A*m^2]
    zeta_r : (N,)  rotational friction [kg*m^2/s]
    D_R    : (N,)  rotational diffusion [rad^2/s]
    dt     : float, timestep [s]
    rng    : np.random.Generator

    Returns updated n (N,3).
    """
    n_cross_H = np.cross(n, H[None, :])
    omega_det = (P.MU_0 * m_mag[:, None] / zeta_r[:, None]) * n_cross_H
    noise = rng.standard_normal(n.shape)
    omega_dt = omega_det * dt + np.sqrt(2.0 * D_R[:, None] * dt) * noise
    return _rodrigues_rotate(n, omega_dt)


# ============================================================
# Neel relaxation (LLG, frozen Brown)
# ============================================================

def _llg_rate(n, H_total, alpha, gamma_p):
    """LLG rate: -gamma' n x H - alpha gamma' n x (n x H)."""
    n_cross_H = np.cross(n, H_total)
    return -gamma_p * (n_cross_H + alpha * np.cross(n, n_cross_H))


def step_neel(n, e_hat, H_app, V_core, alpha, T, dt, rng,
              M_s=None, K_u=None):
    """Single Heun-Stratonovich step of the stochastic LLG.

    Inputs
    ------
    n       : (N,3) moment direction
    e_hat   : (N,3) easy axis (fixed in lab)
    H_app   : (3,)  applied field [A/m]
    V_core  : (N,)  core volume [m^3]
    alpha   : float Gilbert damping
    T       : float [K]
    dt      : float [s]
    M_s     : saturation magnetization [A/m]; defaults to P.M_S
    K_u     : uniaxial anisotropy [J/m^3]; defaults to P.K_U.
              Pass 0.0 to disable anisotropy (used in the validation
              5b limit that recovers the Langevin function).
    """
    if M_s is None:
        M_s = P.M_S
    if K_u is None:
        K_u = P.K_U
    # SI LLG in H-form uses gamma_M = gamma_e * mu_0 (rad*m/(s*A)) so that
    # omega_Larmor = gamma_M * H = gamma_e * (mu_0 H) = gamma_e * B.
    # FDT in H-form: <H_th_i H_th_j> = (2 alpha k_B T)/(gamma_e mu_0^2 M_s V) dt^-1.
    gamma_M = P.GAMMA_E * P.MU_0
    gamma_p = gamma_M / (1.0 + alpha**2)
    H_K = 2.0 * K_u / (P.MU_0 * M_s)  # anisotropy field scale [A/m]
    sigma_th = np.sqrt(2.0 * alpha * P.K_B * T /
                       (P.GAMMA_E * P.MU_0**2 * M_s * V_core * dt))
    H_th = sigma_th[:, None] * rng.standard_normal(n.shape)

    # Predictor
    n_dot_e = np.einsum('ij,ij->i', n, e_hat)[:, None]
    H_anis = H_K * n_dot_e * e_hat
    H_eff = H_app[None, :] + H_anis + H_th
    f1 = _llg_rate(n, H_eff, alpha, gamma_p)
    n_pred = n + f1 * dt
    n_pred /= np.linalg.norm(n_pred, axis=1, keepdims=True)

    # Corrector (same thermal field)
    n_pred_dot_e = np.einsum('ij,ij->i', n_pred, e_hat)[:, None]
    H_anis_p = H_K * n_pred_dot_e * e_hat
    H_eff_p = H_app[None, :] + H_anis_p + H_th
    f2 = _llg_rate(n_pred, H_eff_p, alpha, gamma_p)

    n_new = n + 0.5 * (f1 + f2) * dt
    n_new /= np.linalg.norm(n_new, axis=1, keepdims=True)
    return n_new


# ============================================================
# SAR estimators (from H_z(t), M_z(t) time series along field axis)
# ============================================================

def sar_from_loop(H, M, f, rho=None, n_cycles=1):
    """Hysteresis-loop SAR.

    SAR = f * |loop area| / rho, where loop area = integral of mu_0 H dM
    around one closed cycle. If the time series spans n_cycles full cycles,
    the integral is divided by n_cycles before multiplying by frequency.

    Returns SAR in W/kg.
    """
    if rho is None:
        rho = P.RHO_MNP
    area = P.MU_0 * np.trapz(H, M)
    return f * abs(area) / (rho * n_cycles)


def sar_from_power(H, M, dt, rho=None):
    """Time-averaged power dissipation, SAR = <-mu_0 H dM/dt> / rho [W/kg]."""
    if rho is None:
        rho = P.RHO_MNP
    dMdt = np.gradient(M, dt)
    return float(np.mean(-P.MU_0 * H * dMdt)) / rho


# ============================================================
# Inner-loop SAR drivers (shared by lookup.py and check_neel.py)
# ============================================================
#
# Both drivers default to the production polydisperse lognormal ensemble
# and use a volume-weighted mean of n_z for M(t). The V-weighting is the
# only definition that gives moment per unit MNP volume for an arbitrary
# size distribution (so sar_from_loop / sar_from_power return SAR per kg
# of MNP regardless of polydispersity). For monodisperse runs the
# V-weighted mean reduces to the plain mean.
#
# Set d_core_fixed=<float> to force monodisperse at that diameter.

def inner_sar_brown(eta, T, rng,
                    n_eq_periods=5, n_meas_periods=30,
                    n_particles=None, d_core_fixed=None,
                    f=None, H0=None):
    """One Brown inner-loop SAR run. Returns (sar_loop, sar_power) [W/kg]."""
    import particles
    if n_particles is None: n_particles = P.N_PARTICLES_INNER
    if f is None: f = P.F_AC
    if H0 is None: H0 = P.H0_AC
    omega = 2.0 * np.pi * f
    T_period = 1.0 / f
    dt = P.DT_BROWN
    samples_per_period = int(round(T_period / dt))
    n_eq = int(n_eq_periods * T_period / dt)
    n_meas = samples_per_period * n_meas_periods  # exact integer periods

    ens = particles.build_ensemble(
        n_particles, rng,
        monodisperse=(d_core_fixed is not None),
        d_core_fixed=d_core_fixed)
    zeta_r, D_R = brown_rotation_coeffs(ens.d_hydro, eta, T)
    n = ens.n_hat.copy()
    V_tot = float(np.sum(ens.V_core))

    for k in range(n_eq):
        t = k * dt
        H = np.array([0., 0., H0 * np.cos(omega * t)])
        n = step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)

    H_traj = np.empty(n_meas)
    M_traj = np.empty(n_meas)
    for k in range(n_meas):
        t = (n_eq + k) * dt
        Hz = H0 * np.cos(omega * t)
        n = step_brown(n, np.array([0., 0., Hz]), ens.m_mag, zeta_r, D_R, dt, rng)
        H_traj[k] = Hz
        M_traj[k] = P.M_S * float(np.sum(ens.V_core * n[:, 2]) / V_tot)

    sar_loop = sar_from_loop(H_traj, M_traj, f, rho=P.RHO_MNP,
                             n_cycles=n_meas_periods)
    sar_power = abs(sar_from_power(H_traj, M_traj, dt, rho=P.RHO_MNP))
    return sar_loop, sar_power


def inner_sar_neel(T, rng,
                   n_eq_periods=3, n_meas_periods=5,
                   n_particles=None, d_core_fixed=None,
                   K_u=None, f=None, H0=None):
    """One Neel inner-loop SAR run. Returns (sar_loop, sar_power) [W/kg]."""
    import particles
    if n_particles is None: n_particles = P.N_PARTICLES_INNER
    if f is None: f = P.F_AC
    if H0 is None: H0 = P.H0_AC
    if K_u is None: K_u = P.K_U
    omega = 2.0 * np.pi * f
    T_period = 1.0 / f
    dt = P.DT_NEEL
    samples_per_period = int(round(T_period / dt))
    n_eq = int(n_eq_periods * T_period / dt)
    n_meas = samples_per_period * n_meas_periods

    ens = particles.build_ensemble(
        n_particles, rng,
        monodisperse=(d_core_fixed is not None),
        d_core_fixed=d_core_fixed)
    n = ens.n_hat.copy()
    V_tot = float(np.sum(ens.V_core))

    for k in range(n_eq):
        t = k * dt
        H = np.array([0., 0., H0 * np.cos(omega * t)])
        n = step_neel(n, ens.e_hat, H, ens.V_core,
                      P.ALPHA_LLG, T, dt, rng, K_u=K_u)

    H_traj = np.empty(n_meas)
    M_traj = np.empty(n_meas)
    for k in range(n_meas):
        t = (n_eq + k) * dt
        Hz = H0 * np.cos(omega * t)
        n = step_neel(n, ens.e_hat, np.array([0., 0., Hz]), ens.V_core,
                      P.ALPHA_LLG, T, dt, rng, K_u=K_u)
        H_traj[k] = Hz
        M_traj[k] = P.M_S * float(np.sum(ens.V_core * n[:, 2]) / V_tot)

    sar_loop = sar_from_loop(H_traj, M_traj, f, rho=P.RHO_MNP,
                             n_cycles=n_meas_periods)
    sar_power = abs(sar_from_power(H_traj, M_traj, dt, rho=P.RHO_MNP))
    return sar_loop, sar_power
