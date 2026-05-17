"""Validation suite for the inner physics modules.

Six analytic-limit tests are run in order:

  1.  Zero-field Brown autocorrelation -> exp(-t/tau_B)
  2.  Equilibrium static-field Brown   -> Langevin L(xi)
  3.  Linear-response AC susceptibility (11 freqs, ~25 periods of
      transient discarded) -> Debye chi_0 / (1 + i omega tau_B);
      also checks chi'' high-freq tail vs 1/(omega tau)
  4.  Homogeneous Pennes bioheat       -> T_ss = T_a + Q / (omega_b c_b)
  5.  Brown inner-loop SAR consistency -> loop integral vs <-mu_0 H dM/dt>
  5b. Stochastic LLG (Neel) at K_u=0 under static field -> L(xi)
      (exercises the Neel integrator in a regime with an analytic
       answer; the production Neel branch always has K_u > 0.)

Each test produces one figure in plots/validation.pdf. Raw arrays are
also saved to plots/validation_data.npz so plots can be regenerated.

Run from this directory:
    python validation.py
Total wall time on a laptop: ~2-3 minutes (Test 3 dominates).
"""

import argparse
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import parameters as P
import particles
import langevin_inner as lan
import bioheat

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(HERE, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


# Reduced-fidelity parameters for --quick mode. Target wall time ~30-60 s.
# Pass-margin targets are looser in --quick to absorb the ~3x increase in
# statistical noise from reduced N_particles * t_meas (1/sqrt scaling). The
# physics-bias targets (Test 2/3-chi'/4/5/5b-abs) are unchanged in both modes.
QUICK_PARAMS = dict(
    t1_n_particles=500,
    t2_n_particles=400, t2_xis=np.array([0.3, 1.0, 3.0, 8.0]),
    t3_n_particles=600,
    t3_omega_tau=np.array([0.1, 0.5, 1.0, 3.0, 10.0]),
    t3_extend_periods=20,  # no high-omega extension
    t5_n_particles=800,
    t5b_n_particles=600,
    t5b_xis=np.array([0.3, 1.0, 3.0, 8.0]),
    t5b_t_meas_factor=12.0,
    t1_tau_target_pct=12.0,
    t3_chi_dp_max_target=0.04,
    t5b_rel_err_target_pct=10.0,
)
FULL_PARAMS = dict(
    t1_n_particles=1500,
    t2_n_particles=1000, t2_xis=np.array([0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]),
    t3_n_particles=2000,
    t3_omega_tau=np.logspace(np.log10(0.03), np.log10(30.0), 11),
    t3_extend_periods=60,
    t5_n_particles=1500,
    t5b_n_particles=2000,
    t5b_xis=np.array([0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]),
    t5b_t_meas_factor=30.0,
    t1_tau_target_pct=5.0,
    t3_chi_dp_max_target=0.03,
    t5b_rel_err_target_pct=5.0,
)


# ============================================================
# Analytic helpers
# ============================================================

def analytic_tau_B(eta, d_hydro, T):
    """tau_B = pi * eta * d_h^3 / (2 k_B T) = 1 / (2 D_R)."""
    return np.pi * eta * d_hydro**3 / (2.0 * P.K_B * T)


def langevin_function(xi):
    """L(xi) = coth(xi) - 1/xi, with series fallback for tiny |xi|."""
    xi = np.asarray(xi, dtype=float)
    out = np.empty_like(xi)
    big = np.abs(xi) > 1e-3
    out[big] = 1.0 / np.tanh(xi[big]) - 1.0 / xi[big]
    out[~big] = xi[~big] / 3.0 - xi[~big]**3 / 45.0
    return out


# ============================================================
# Test 1: Brown autocorrelation
# ============================================================

def test_brown_autocorr(rng, cfg):
    """Free-rotation autocorrelation < n_hat(t) . n_hat(0) > decays as exp(-t/tau_B)."""
    print('  Test 1: Brown autocorrelation...', end=' ', flush=True)
    t0 = time.time()

    eta = P.ETA_ECM
    T = P.T_ARTERY
    d_core = P.D_CORE_MEDIAN
    n_particles = cfg['t1_n_particles']

    ens = particles.build_ensemble(
        n_particles, rng,
        monodisperse=True, d_core_fixed=d_core,
        initial_alignment=np.array([0., 0., 1.]))
    zeta_r, D_R = lan.brown_rotation_coeffs(ens.d_hydro, eta, T)
    tau_B = analytic_tau_B(eta, ens.d_hydro[0], T)

    dt = 100e-9
    t_max = 5.0 * tau_B
    n_steps = int(t_max / dt)
    sample_every = max(1, n_steps // 250)

    H = np.zeros(3)
    n = ens.n_hat.copy()
    n0 = n.copy()

    times = [0.0]
    autocorr = [1.0]
    for i in range(n_steps):
        n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)
        if (i + 1) % sample_every == 0:
            c = float(np.mean(np.einsum('ij,ij->i', n, n0)))
            times.append((i + 1) * dt)
            autocorr.append(c)
    times = np.array(times)
    autocorr = np.array(autocorr)

    # Fit log(C) = -t/tau on points where C > 0.05 (avoid noise floor)
    mask = autocorr > 0.05
    slope, intercept = np.polyfit(times[mask], np.log(autocorr[mask]), 1)
    tau_fit = -1.0 / slope

    print(f'done ({time.time()-t0:.1f}s)  '
          f'tau_B={tau_B*1e6:.2f} us  tau_fit={tau_fit*1e6:.2f} us  '
          f'(err {100*(tau_fit/tau_B-1):+.1f}%)')

    return dict(times=times, autocorr=autocorr,
                tau_B_analytic=tau_B, tau_fit=tau_fit,
                eta=eta, T=T, d_hydro=ens.d_hydro[0],
                n_particles=n_particles)


# ============================================================
# Test 2: Langevin function under static field
# ============================================================

def test_langevin_function(rng, cfg):
    """Static-field equilibrium <n_z> vs xi follows L(xi) = coth(xi) - 1/xi."""
    print('  Test 2: Langevin function...', end=' ', flush=True)
    t0 = time.time()

    eta = P.ETA_ECM
    T = P.T_ARTERY
    d_core = P.D_CORE_MEDIAN
    n_particles = cfg['t2_n_particles']

    V_core = (np.pi / 6.0) * d_core**3
    m_ref = P.M_S * V_core

    xis = cfg['t2_xis']
    mz_sim = np.empty_like(xis)

    d_hydro = d_core + 2 * P.T_SHELL
    tau_B = analytic_tau_B(eta, d_hydro, T)
    dt = 200e-9
    n_eq = int(5 * tau_B / dt)
    n_meas = int(5 * tau_B / dt)

    for j, xi in enumerate(xis):
        H_mag = xi * P.K_B * T / (P.MU_0 * m_ref)
        H = np.array([0., 0., H_mag])
        ens = particles.build_ensemble(
            n_particles, rng,
            monodisperse=True, d_core_fixed=d_core,
            initial_alignment=None)
        zeta_r, D_R = lan.brown_rotation_coeffs(ens.d_hydro, eta, T)
        n = ens.n_hat.copy()
        for _ in range(n_eq):
            n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)
        mz_samples = np.empty(n_meas)
        for k in range(n_meas):
            n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)
            mz_samples[k] = np.mean(n[:, 2])
        mz_sim[j] = float(np.mean(mz_samples))

    mz_analytic = langevin_function(xis)
    max_err = float(np.max(np.abs(mz_sim - mz_analytic)))
    print(f'done ({time.time()-t0:.1f}s)  max |sim - L(xi)| = {max_err:.3f}')

    return dict(xi=xis, mz_sim=mz_sim, mz_analytic=mz_analytic,
                max_err=max_err)


# ============================================================
# Test 3: Linear-response Debye AC susceptibility
# ============================================================

def test_debye_susceptibility(rng, cfg):
    """Fit chi'(omega), chi''(omega) at 11 frequencies in linear-response
    regime; compare to Debye formula and explicitly verify the chi'' high-
    frequency 1/(omega tau) tail."""
    omega_tau_values = cfg['t3_omega_tau']
    extend_periods = cfg['t3_extend_periods']
    print(f'  Test 3: Debye susceptibility ({len(omega_tau_values)} freqs, '
          f'{extend_periods}-period meas)...', flush=True)
    t0 = time.time()

    eta = P.ETA_ECM
    T = P.T_ARTERY
    d_core = P.D_CORE_MEDIAN
    n_particles = cfg['t3_n_particles']

    V_core = (np.pi / 6.0) * d_core**3
    m_ref = P.M_S * V_core
    d_hydro = d_core + 2 * P.T_SHELL
    tau_B = analytic_tau_B(eta, d_hydro, T)

    # xi_0 = 0.5: |L(0.5)/0.5 - 1/3| / (1/3) = 0.6% -> still linear, with
    # ~70% better SNR than xi_0 = 0.3.
    xi_0 = 0.5
    H0 = xi_0 * P.K_B * T / (P.MU_0 * m_ref)
    chi_static = P.MU_0 * m_ref / (3.0 * P.K_B * T)
    chi_p_sim = np.empty_like(omega_tau_values)
    chi_dp_sim = np.empty_like(omega_tau_values)

    print('    pt   omega*tau  n_eq    n_meas  dt[us]   t_eq[ms]  t_meas[ms]')
    for j, ot in enumerate(omega_tau_values):
        omega = ot / tau_B
        T_period = 2.0 * np.pi / omega
        # dt: 200 samples per AC period, but also <= tau_B/20 for accuracy
        dt = min(T_period / 200.0, tau_B / 20.0)
        # Discard >=25 AC periods, but also >=5 tau_B (whichever larger)
        t_eq = max(5.0 * tau_B, 25.0 * T_period)
        n_eq = int(t_eq / dt)
        # Measure >=`extend_periods` AC periods, or >=5 tau_B.
        # extend_periods=60 (full) gives clean tail fit; 20 (quick) accepts
        # noisier tail in exchange for ~3x speed.
        t_meas = max(float(extend_periods) * T_period, 5.0 * tau_B)
        n_meas = int(t_meas / dt)
        print(f'    {j+1:2d}   {ot:8.3f}  {n_eq:6d}  {n_meas:6d}  '
              f'{dt*1e6:7.3f}  {t_eq*1e3:8.2f}  {t_meas*1e3:8.2f}',
              flush=True)

        ens = particles.build_ensemble(
            n_particles, rng,
            monodisperse=True, d_core_fixed=d_core,
            initial_alignment=None)
        zeta_r, D_R = lan.brown_rotation_coeffs(ens.d_hydro, eta, T)
        n = ens.n_hat.copy()

        for k in range(n_eq):
            t = k * dt
            H = np.array([0., 0., H0 * np.cos(omega * t)])
            n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)

        ts_abs = (n_eq + np.arange(n_meas)) * dt
        mz_traj = np.empty(n_meas)
        for k in range(n_meas):
            t = ts_abs[k]
            H = np.array([0., 0., H0 * np.cos(omega * t)])
            n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)
            mz_traj[k] = np.mean(n[:, 2])

        # Fit <n_z>(t) = a cos(wt) + b sin(wt)
        c = np.cos(omega * ts_abs)
        s = np.sin(omega * ts_abs)
        A = np.column_stack([c, s])
        coefs, *_ = np.linalg.lstsq(A, mz_traj, rcond=None)
        a, b = coefs
        chi_p_sim[j] = (a / H0) / chi_static
        chi_dp_sim[j] = (b / H0) / chi_static

    ot_fine = np.logspace(-1.7, 1.7, 200)
    chi_p_ana = 1.0 / (1.0 + ot_fine**2)
    chi_dp_ana = ot_fine / (1.0 + ot_fine**2)

    chi_p_th = 1.0 / (1.0 + omega_tau_values**2)
    chi_dp_th = omega_tau_values / (1.0 + omega_tau_values**2)
    err_p = float(np.max(np.abs(chi_p_sim - chi_p_th)))
    err_dp = float(np.max(np.abs(chi_dp_sim - chi_dp_th)))

    # High-frequency tail: chi''/chi_0 -> 1/(omega tau) for omega tau >> 1.
    # The mask is set to omega*tau >= 5: at omega*tau = 3 the Debye form itself
    # already differs from 1/(omega tau) by ~11%, so comparing the simulation
    # to the asymptote at that point is dominated by the intrinsic Debye gap
    # rather than by the simulation's fidelity. omega*tau >= 5 gives <4% gap.
    tail_mask = omega_tau_values >= 5.0
    asymp = 1.0 / omega_tau_values[tail_mask]
    tail_rel = np.abs(chi_dp_sim[tail_mask] - asymp) / asymp
    tail_rel_err_max = float(np.max(tail_rel))

    print(f'  done ({time.time()-t0:.1f}s)  '
          f"max|chi' - Debye|={err_p:.3f}  max|chi'' - Debye|={err_dp:.3f}  "
          f"tail rel err (omega*tau>=5)={tail_rel_err_max*100:.1f}%")

    return dict(omega_tau=omega_tau_values,
                chi_p_sim=chi_p_sim, chi_dp_sim=chi_dp_sim,
                omega_tau_fine=ot_fine,
                chi_p_analytic=chi_p_ana, chi_dp_analytic=chi_dp_ana,
                tau_B=tau_B, H0=H0, xi_0=xi_0,
                tail_omega_tau=omega_tau_values[tail_mask],
                tail_sim=chi_dp_sim[tail_mask],
                tail_asymp=asymp,
                tail_rel_err_max=tail_rel_err_max)


# ============================================================
# Test 4: Homogeneous bioheat
# ============================================================

def test_bioheat_homogeneous():
    """T(t) for uniform Q approaches T_a + Q/(omega_b c_b) exponentially."""
    print('  Test 4: Bioheat homogeneous...', end=' ', flush=True)
    t0 = time.time()

    grid_n = 10
    dx = P.DOMAIN_SIZE / grid_n
    T0 = np.full((grid_n, grid_n), P.T_ARTERY)
    Q = 1.0e5            # W/m^3
    dt = 0.5             # s
    t_total = 600.0      # s -> ~6 perfusion time constants

    record_every = max(1, int(2.0 / dt))
    T_final, history = bioheat.integrate_explicit(
        T0, Q, dx, t_total, dt, record_every=record_every)

    times = np.array([h[0] for h in history])
    T_center = np.array([h[1][grid_n // 2, grid_n // 2] for h in history])

    T_ss = bioheat.steady_state_homogeneous(Q)
    tau_perf = P.RHO_C_TISSUE / P.OMEGA_B_C_B
    T_analytic = P.T_ARTERY + (T_ss - P.T_ARTERY) * (1.0 - np.exp(-times / tau_perf))

    err_steady = abs(T_center[-1] - T_ss)
    print(f'done ({time.time()-t0:.1f}s)  '
          f'T_ss(K)={T_ss:.4f}  T_sim_final(K)={T_center[-1]:.4f}  '
          f'err={err_steady:.2e} K')

    return dict(times=times, T_sim=T_center, T_analytic=T_analytic,
                T_ss_analytic=T_ss, T_final_sim=float(T_center[-1]),
                tau_perf=tau_perf, Q=Q,
                spatial_std_K=float(np.std(T_final)))


# ============================================================
# Test 5: Energy conservation (Brown inner loop)
# ============================================================

def test_energy_conservation(rng, cfg):
    """SAR from loop area vs SAR from time-averaged -mu_0 H dM/dt.

    Uses ETA_VESSEL (1 mPa*s) at f=30 kHz, d_c=20 nm, H0=15 kA/m to put
    the response in the open-loop regime (omega*tau_B ~ 1.9) so the loop
    has a clean measurable area.
    """
    print('  Test 5: Energy conservation...', end=' ', flush=True)
    t0 = time.time()

    eta = P.ETA_VESSEL
    T = P.T_ARTERY
    d_core = P.D_CORE_MEDIAN
    n_particles = cfg['t5_n_particles']
    f = 30.0e3            # Hz, chosen to be in open-loop regime
    H0 = P.H0_AC          # 15 kA/m

    omega = 2.0 * np.pi * f
    T_period = 1.0 / f
    dt = 50e-9
    n_eq_periods = 8
    n_meas_periods = 10
    n_eq = int(n_eq_periods * T_period / dt)
    n_meas = int(n_meas_periods * T_period / dt)

    ens = particles.build_ensemble(
        n_particles, rng,
        monodisperse=True, d_core_fixed=d_core,
        initial_alignment=None)
    zeta_r, D_R = lan.brown_rotation_coeffs(ens.d_hydro, eta, T)
    n = ens.n_hat.copy()

    # Equilibrate
    for k in range(n_eq):
        t = k * dt
        H = np.array([0., 0., H0 * np.cos(omega * t)])
        n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)

    # Measure
    H_traj = np.empty(n_meas)
    M_traj = np.empty(n_meas)
    for k in range(n_meas):
        t = (n_eq + k) * dt
        H_z = H0 * np.cos(omega * t)
        H = np.array([0., 0., H_z])
        n = lan.step_brown(n, H, ens.m_mag, zeta_r, D_R, dt, rng)
        H_traj[k] = H_z
        M_traj[k] = P.M_S * float(np.mean(n[:, 2]))

    sar_loop = lan.sar_from_loop(H_traj, M_traj, f,
                                 rho=P.RHO_MNP, n_cycles=n_meas_periods)
    sar_power = lan.sar_from_power(H_traj, M_traj, dt, rho=P.RHO_MNP)
    # Take abs of the power estimate too (sign depends on traversal direction)
    sar_power_abs = abs(sar_power)

    rel_err = abs(sar_loop - sar_power_abs) / max(sar_loop, sar_power_abs, 1e-30)
    print(f'done ({time.time()-t0:.1f}s)  '
          f'SAR_loop={sar_loop:.2f} W/kg  SAR_power={sar_power_abs:.2f} W/kg  '
          f'(rel err {100*rel_err:.1f}%)')

    times = np.arange(n_meas) * dt
    return dict(times=times, H=H_traj, M=M_traj, dt=dt, f=f,
                sar_loop=float(sar_loop), sar_power=float(sar_power_abs),
                rel_err=float(rel_err), omega_tau=float(omega * 1.0 / (2.0 * lan.brown_rotation_coeffs(np.array([d_core + 2 * P.T_SHELL]), eta, T)[1][0])))


# ============================================================
# Test 5b: Neel-LLG Langevin function (K_u = 0 limit)
# ============================================================

def test_neel_langevin(rng, cfg):
    """Stochastic LLG at K_u=0 under static field -> Langevin function L(xi).

    With anisotropy switched off the only restoring potential is Zeeman,
    so the equilibrium polar angle distribution must be Boltzmann
    P(theta) ~ exp(xi cos theta), giving <cos theta> = L(xi). This is a
    direct fluctuation-dissipation check on the Neel integrator (the
    Brown integrator is not used here).
    """
    print('  Test 5b: Neel-LLG Langevin function (K_u=0)...', flush=True)
    t0 = time.time()

    T = P.T_ARTERY
    d_core = P.D_CORE_MEDIAN
    n_particles = cfg['t5b_n_particles']

    V_core = (np.pi / 6.0) * d_core**3
    m_ref = P.M_S * V_core
    mu_s = P.M_S * V_core
    # Neel rotational diffusion coefficient (no anisotropy, FDT result):
    D_R_neel = (P.ALPHA_LLG * P.GAMMA_E * P.K_B * T /
                (mu_s * (1.0 + P.ALPHA_LLG**2)))
    tau_neel = 1.0 / (2.0 * D_R_neel)

    dt = 50e-12  # 50 ps; resolves Larmor period (1.95 ns at xi=8) ~40x
    xis = cfg['t5b_xis']
    mz_sim = np.empty_like(xis)
    t_meas_factor = cfg['t5b_t_meas_factor']

    print(f'    tau_Neel = {tau_neel*1e9:.2f} ns ;  dt = {dt*1e12:.0f} ps')
    print('    pt   xi      n_eq    n_meas')
    for j, xi in enumerate(xis):
        H_mag = xi * P.K_B * T / (P.MU_0 * m_ref)
        H = np.array([0., 0., H_mag])
        # Field-Fokker-Planck mean-tilt relaxation: tau_relax ~ tau_Neel/xi.
        # Floor at tau_Neel to handle xi -> 0 sensibly.
        tau_relax = tau_neel / max(xi, 0.3)
        # t_eq always 8 tau_relax. t_meas controlled by t5b_t_meas_factor
        # (30 full / 12 quick) — quick trades stat noise for speed.
        t_eq = 8.0 * tau_relax
        t_meas = t_meas_factor * tau_relax
        n_eq = int(t_eq / dt)
        n_meas = int(t_meas / dt)
        print(f'    {j+1:2d}   {xi:5.2f}  {n_eq:6d}  {n_meas:6d}', flush=True)

        ens = particles.build_ensemble(
            n_particles, rng,
            monodisperse=True, d_core_fixed=d_core,
            initial_alignment=None)
        n = ens.n_hat.copy()
        for _ in range(n_eq):
            n = lan.step_neel(n, ens.e_hat, H, ens.V_core,
                              P.ALPHA_LLG, T, dt, rng, K_u=0.0)
        mz_samples = np.empty(n_meas)
        for k in range(n_meas):
            n = lan.step_neel(n, ens.e_hat, H, ens.V_core,
                              P.ALPHA_LLG, T, dt, rng, K_u=0.0)
            mz_samples[k] = float(np.mean(n[:, 2]))
        mz_sim[j] = float(np.mean(mz_samples))

    mz_ana = langevin_function(xis)
    abs_err = float(np.max(np.abs(mz_sim - mz_ana)))
    rel_err = float(np.max(np.abs((mz_sim - mz_ana) / mz_ana)))
    print(f'  done ({time.time()-t0:.1f}s)  '
          f'tau_Neel={tau_neel*1e9:.2f} ns, '
          f'max|sim-L|={abs_err:.3f}, max rel err={100*rel_err:.1f}%')

    return dict(xi=xis, mz_sim=mz_sim, mz_ana=mz_ana,
                abs_err=abs_err, rel_err=rel_err,
                tau_neel=tau_neel, dt=dt)


# ============================================================
# Plots
# ============================================================

def plot_test1(res, ax):
    times_us = res['times'] * 1e6
    ax.semilogy(times_us, res['autocorr'], 'o', ms=3.5,
                color='#1f77b4', label='simulation')
    t_smooth = np.linspace(0, times_us.max(), 200)
    ax.semilogy(t_smooth,
                np.exp(-t_smooth * 1e-6 / res['tau_B_analytic']),
                'k-', lw=1.6, label=r'$\exp(-t/\tau_B)$')
    ax.set_xlabel(r'$t$  [$\mu$s]')
    ax.set_ylabel(r'$\langle \hat n(t)\cdot\hat n(0)\rangle$')
    ax.set_title('Test 1: Brown rotational autocorrelation\n'
                 r'($d_c=20\,$nm, $\eta=10\,$mPa$\cdot$s, $T=37\,^\circ$C)')
    ax.set_ylim(0.02, 1.5)
    txt = (rf'$\tau_B^{{\rm ana}}={res["tau_B_analytic"]*1e6:.2f}\,\mu$s'
           '\n'
           rf'$\tau_B^{{\rm fit}}={res["tau_fit"]*1e6:.2f}\,\mu$s'
           '\n'
           rf'rel.\ error $={100*(res["tau_fit"]/res["tau_B_analytic"]-1):+.1f}\%$')
    ax.text(0.55, 0.85, txt, transform=ax.transAxes,
            ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    ax.legend(loc='lower left')
    ax.grid(True, which='both', alpha=0.3)


def plot_test2(res, ax):
    xi_fine = np.logspace(-1, 1.2, 200)
    ax.plot(xi_fine, langevin_function(xi_fine), 'k-', lw=1.6,
            label=r'$L(\xi)=\coth\xi-1/\xi$')
    ax.plot(res['xi'], res['mz_sim'], 'o', ms=6,
            color='#d62728', label='simulation')
    ax.set_xscale('log')
    ax.set_xlabel(r'$\xi=\mu_0 m H/(k_B T)$')
    ax.set_ylabel(r'$\langle \hat n_z\rangle$')
    ax.set_title('Test 2: Static-field Langevin function')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='lower right')
    ax.grid(True, which='both', alpha=0.3)
    ax.text(0.05, 0.85,
            rf'max $|{{\rm sim}}-L(\xi)| = {res["max_err"]:.3f}$',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))


def plot_test3(res, axes):
    axp, axdp = axes
    ot = res['omega_tau_fine']
    axp.plot(ot, res['chi_p_analytic'], 'k-', lw=1.6,
             label='Debye analytic')
    axp.plot(res['omega_tau'], res['chi_p_sim'], 'o', ms=6,
             color='#2ca02c', label='simulation')
    axp.set_xscale('log')
    axp.set_xlabel(r'$\omega \tau_B$')
    axp.set_ylabel(r"$\chi'(\omega)/\chi_0$")
    axp.set_title("Test 3a: Debye real part")
    axp.grid(True, which='both', alpha=0.3)
    axp.legend()

    axdp.loglog(ot, res['chi_dp_analytic'], 'k-', lw=1.6,
                label='Debye analytic')
    # 1/(omega tau) asymptote for omega tau >> 1
    ot_tail = np.logspace(0, np.log10(ot.max()), 100)
    axdp.loglog(ot_tail, 1.0 / ot_tail, ':', color='gray', lw=1.2,
                label=r'$1/(\omega\tau)$ asymptote')
    axdp.loglog(res['omega_tau'], res['chi_dp_sim'], 'o', ms=6,
                color='#9467bd', label='simulation')
    axdp.set_xlabel(r'$\omega \tau_B$')
    axdp.set_ylabel(r"$\chi''(\omega)/\chi_0$")
    axdp.set_title("Test 3b: Debye imaginary part (log-log)")
    axdp.set_ylim(0.01, 1.0)
    axdp.grid(True, which='both', alpha=0.3)
    axdp.legend(loc='lower center')
    axdp.text(0.05, 0.05,
              rf'tail rel.\ err ($\omega\tau\!\geq\!5$) $= {100*res["tail_rel_err_max"]:.1f}\%$',
              transform=axdp.transAxes,
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))


def plot_test4(res, ax):
    T_C = res['T_sim'] - 273.15
    T_C_ana = res['T_analytic'] - 273.15
    ax.plot(res['times'], T_C, 'o', ms=3, color='#ff7f0e',
            label='simulation (center cell)')
    ax.plot(res['times'], T_C_ana, 'k-', lw=1.6,
            label=r'analytic $T_a+(T_{ss}-T_a)(1-e^{-t/\tau_p})$')
    T_ss_C = res['T_ss_analytic'] - 273.15
    ax.axhline(T_ss_C, color='gray', ls='--', lw=1,
               label=rf'$T_{{ss}}={T_ss_C:.3f}\,^\circ$C')
    ax.set_xlabel(r'$t$  [s]')
    ax.set_ylabel(r'$T$  [$^\circ$C]')
    ax.set_title('Test 4: Pennes bioheat, uniform Q\n'
                 rf'($Q={res["Q"]:.0e}\,$W/m$^3$, $\tau_{{\rm perf}}={res["tau_perf"]:.0f}\,$s)')
    txt = (rf'$T_{{\rm sim}}(t_{{\rm end}})-T_{{ss}}={(res["T_final_sim"]-res["T_ss_analytic"])*1e3:+.2f}\,$mK'
           '\n'
           rf'spatial std $={res["spatial_std_K"]*1e6:.2f}\,\mu$K')
    ax.text(0.05, 0.85, txt, transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)


def plot_test5(res, ax):
    # Plot last full cycle's hysteresis loop, in (H[kA/m], M[kA/m])
    period_samples = int(round(1.0 / res['f'] / res['dt']))
    H_last = res['H'][-period_samples:] / 1e3
    M_last = res['M'][-period_samples:] / 1e3
    ax.plot(H_last, M_last, '-', color='#17becf', lw=1.2,
            label=f'last cycle (f={res["f"]/1e3:.0f} kHz)')
    ax.set_xlabel(r'$H_z$  [kA/m]')
    ax.set_ylabel(r'$M_z$  [kA/m]')
    ax.set_title('Test 5: Brown hysteresis loop\n'
                 r'(consistency: loop area vs $\langle\!-\!\mu_0 H \dot M\rangle$)')
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)
    txt = (rf'SAR (loop area) $= {res["sar_loop"]:.2f}\,$W/kg'
           '\n'
           rf'SAR ($\langle P\rangle$)    $= {res["sar_power"]:.2f}\,$W/kg'
           '\n'
           rf'rel. error $= {100*res["rel_err"]:.2f}\%$')
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    ax.legend(loc='lower right')


def plot_test5b(res, ax):
    xi_fine = np.logspace(-1, 1.2, 200)
    ax.plot(xi_fine, langevin_function(xi_fine), 'k-', lw=1.6,
            label=r'$L(\xi)$ analytic')
    ax.plot(res['xi'], res['mz_sim'], 's', ms=6,
            color='#8c564b',
            label=r'Neel-LLG simulation ($K_u=0$)')
    ax.set_xscale('log')
    ax.set_xlabel(r'$\xi = \mu_0 m H / (k_B T)$')
    ax.set_ylabel(r'$\langle \hat n_z\rangle$')
    ax.set_title('Test 5b: Stochastic LLG at $K_u=0$ vs Langevin function')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='lower right')
    ax.grid(True, which='both', alpha=0.3)
    txt = (rf'$\tau_{{\rm N\acute e el}}^{{\rm LLG}} = {res["tau_neel"]*1e9:.2f}\,$ns'
           '\n'
           rf'$dt = {res["dt"]*1e12:.0f}\,$ps'
           '\n'
           rf'max $|{{\rm sim}}-L(\xi)| = {res["abs_err"]:.3f}$'
           '\n'
           rf'max rel.\ err $= {100*res["rel_err"]:.1f}\%$')
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))


# ============================================================
# Driver
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='MNP-hyperthermia inner-physics validation suite.')
    parser.add_argument('--quick', action='store_true',
                        help='Reduced fidelity, ~30-60 s. Use --full (default) '
                             'as the gate before any production claim.')
    args = parser.parse_args()
    cfg = QUICK_PARAMS if args.quick else FULL_PARAMS
    mode = 'QUICK (~30-60 s)' if args.quick else 'FULL (~8-10 min)'

    print()
    print('=' * 60)
    print('  MNP-hyperthermia validation suite')
    print('=' * 60)
    print(f'  Mode: {mode}')
    print(f'  Output: {PLOT_DIR}/validation.pdf')
    print()

    rng = np.random.default_rng(P.DEFAULT_SEED)

    t_start = time.time()
    r1 = test_brown_autocorr(rng, cfg)
    r2 = test_langevin_function(rng, cfg)
    r3 = test_debye_susceptibility(rng, cfg)
    r4 = test_bioheat_homogeneous()
    r5 = test_energy_conservation(rng, cfg)
    r5b = test_neel_langevin(rng, cfg)
    elapsed = time.time() - t_start
    print()
    print(f'  All tests completed in {elapsed:.1f} s.')
    print()

    # Save raw data
    npz_path = os.path.join(PLOT_DIR, 'validation_data.npz')
    np.savez(npz_path,
             # Test 1
             t1_times=r1['times'], t1_autocorr=r1['autocorr'],
             t1_tau_B=r1['tau_B_analytic'], t1_tau_fit=r1['tau_fit'],
             # Test 2
             t2_xi=r2['xi'], t2_mz_sim=r2['mz_sim'],
             t2_mz_analytic=r2['mz_analytic'],
             # Test 3
             t3_omega_tau=r3['omega_tau'],
             t3_chi_p_sim=r3['chi_p_sim'], t3_chi_dp_sim=r3['chi_dp_sim'],
             t3_omega_tau_fine=r3['omega_tau_fine'],
             t3_chi_p_ana=r3['chi_p_analytic'],
             t3_chi_dp_ana=r3['chi_dp_analytic'],
             t3_tail_omega_tau=r3['tail_omega_tau'],
             t3_tail_sim=r3['tail_sim'],
             t3_tail_asymp=r3['tail_asymp'],
             t3_tail_rel_err_max=r3['tail_rel_err_max'],
             # Test 4
             t4_times=r4['times'], t4_T_sim=r4['T_sim'],
             t4_T_analytic=r4['T_analytic'],
             t4_T_ss=r4['T_ss_analytic'], t4_Q=r4['Q'],
             # Test 5
             t5_times=r5['times'], t5_H=r5['H'], t5_M=r5['M'], t5_dt=r5['dt'],
             t5_f=r5['f'],
             t5_sar_loop=r5['sar_loop'], t5_sar_power=r5['sar_power'],
             # Test 5b
             t5b_xi=r5b['xi'], t5b_mz_sim=r5b['mz_sim'],
             t5b_mz_ana=r5b['mz_ana'],
             t5b_tau_neel=r5b['tau_neel'], t5b_dt=r5b['dt'])
    print(f'  Raw arrays saved to: {npz_path}')

    # Generate PDF
    pdf_path = os.path.join(PLOT_DIR, 'validation.pdf')
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_test1(r1, ax)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_test2(r2, ax)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        plot_test3(r3, axes)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_test4(r4, ax)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 5.6))
        plot_test5(r5, ax)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_test5b(r5b, ax)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)
    print(f'  PDF written to:       {pdf_path}')

    # Per-test pass/fail summary
    err_p3 = float(np.max(np.abs(r3['chi_p_sim'] - 1.0 / (1 + r3['omega_tau']**2))))
    err_dp3 = float(np.max(np.abs(r3['chi_dp_sim'] - r3['omega_tau'] / (1 + r3['omega_tau']**2))))
    print()
    print('  Summary:')
    t1_tgt = cfg['t1_tau_target_pct']
    t3dp_tgt = cfg['t3_chi_dp_max_target']
    t5b_tgt = cfg['t5b_rel_err_target_pct']
    print(f'    [Test 1 ] tau_B fit error:        {100*(r1["tau_fit"]/r1["tau_B_analytic"]-1):+6.1f}%       (target <{t1_tgt:.0f}%)')
    print(f'    [Test 2 ] max |sim - L(xi)|:      {r2["max_err"]:7.3f}        (target <0.03)')
    print(f"    [Test 3 ] max |chi'  err|:        {err_p3:7.3f}        (target <0.03)")
    print(f"    [Test 3 ] max |chi'' err|:        {err_dp3:7.3f}        (target <{t3dp_tgt:.2f})")
    print(f"    [Test 3 ] chi'' tail (wtau>=5):   {100*r3['tail_rel_err_max']:6.1f}%       (target <10%)")
    print(f'    [Test 4 ] |T_final - T_ss|:       {abs(r4["T_final_sim"]-r4["T_ss_analytic"])*1e3:7.3f} mK     (target <100 mK)')
    print(f'    [Test 5 ] SAR rel. error:         {100*r5["rel_err"]:7.2f}%       (target <10%)')
    print(f'    [Test 5b] max |sim - L(xi)|:      {r5b["abs_err"]:7.3f}        (target <0.03)')
    print(f'    [Test 5b] max rel error:          {100*r5b["rel_err"]:7.1f}%       (target <{t5b_tgt:.0f}%)')
    print()


if __name__ == '__main__':
    main()
