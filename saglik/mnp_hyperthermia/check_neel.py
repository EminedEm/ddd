"""Three-check validation of the Neel SAR estimate from lookup.py.

The lookup table flagged SAR_Neel = 264 kW/kg (monodisperse) and Check A
later measured 370 kW/kg (polydisperse) at H_0 = 15 kA/m, T = 37 C. These
checks pin down whether the Neel SAR is real physics or a hidden bug:

  A.  Energy-estimator self-consistency: SAR from loop area vs from
      time-averaged power. Same gate (<1%) used in Test 5 for Brown.

  B.  K_u qualitative sweep: SAR(K_u) over {0, 5, 10, 20} kJ/m^3 must
      show a single peak (no anisotropy = no hysteresis; very high
      anisotropy blocks switching). A flat or monotone result implies
      the K_u term is mis-applied in the LLG effective field.

  C.  Low-field LRT cross-check at H_0 = 1.5 kA/m. SAR_sim should match
      the polydisperse Debye-LRT prediction (Brown-Neel tau_N, lognormal
      average over d_core) within +/-30%.

All three use the polydisperse production ensemble (lookup.py also does).
The SAR driver lives in langevin_inner.inner_sar_neel so both files
cannot drift. Wall budget ~12 min.
"""

import time
import numpy as np

import parameters as P
import langevin_inner as lan


# ============================================================
# Check A
# ============================================================

def check_A():
    print('-' * 60)
    print('CHECK A  Neel energy-estimator self-consistency')
    print('         K_u=10 kJ/m^3, H_0=15 kA/m, T=37 C, polydisperse')
    print('-' * 60)
    rng = np.random.default_rng(P.DEFAULT_SEED + 101)
    t0 = time.time()
    sar_loop, sar_power = lan.inner_sar_neel(P.T_ARTERY, rng)
    wall = time.time() - t0
    rel = abs(sar_loop - sar_power) / max(sar_loop, sar_power)
    print(f'  SAR_loop  = {sar_loop:12.2f} W/kg')
    print(f'  SAR_power = {sar_power:12.2f} W/kg')
    print(f'  |delta|   = {100*rel:6.3f}%       (gate < 1.0%)')
    print(f'  wall      = {wall:.1f} s')
    return dict(sar_loop=sar_loop, sar_power=sar_power,
                rel_err=rel, passed=(rel < 0.01), wall=wall)


# ============================================================
# Check B
# ============================================================

def check_B():
    print('-' * 60)
    print('CHECK B  K_u sweep (qualitative single-peak shape)')
    print('         H_0=15 kA/m, T=37 C, polydisperse, N=300, 3 meas periods')
    print('-' * 60)
    K_u_list = [0, 5e3, 10e3, 20e3]
    sars_power = []
    sars_loop = []
    walls = []
    rng = np.random.default_rng(P.DEFAULT_SEED + 102)
    print(f'  {"K_u [kJ/m^3]":>12s}   {"SAR_power [W/kg]":>16s}   {"SAR_loop":>12s}   wall[s]')
    for K_u in K_u_list:
        t0 = time.time()
        sl, sp = lan.inner_sar_neel(P.T_ARTERY, rng,
                                     K_u=K_u, n_meas_periods=3, n_particles=300)
        w = time.time() - t0
        sars_power.append(sp); sars_loop.append(sl); walls.append(w)
        print(f'  {K_u/1e3:>12.0f}   {sp:>16.2f}   {sl:>12.2f}   {w:.1f}')
    sars_power = np.array(sars_power)
    peak_idx = int(np.argmax(sars_power))
    # Single peak means: max is interior (not at either endpoint) AND
    # values rise to the peak and fall after it.
    interior_peak = (0 < peak_idx < len(sars_power) - 1)
    rising = all(sars_power[i+1] >= sars_power[i] for i in range(peak_idx))
    falling = all(sars_power[i+1] <= sars_power[i]
                  for i in range(peak_idx, len(sars_power)-1))
    single_peak = interior_peak and rising and falling
    pattern = ('single peak' if single_peak else
               ('monotone' if (rising and peak_idx == len(sars_power)-1) or
                              (falling and peak_idx == 0) else 'other'))
    print(f'  peak at K_u = {K_u_list[peak_idx]/1e3:.0f} kJ/m^3 '
          f'({sars_power[peak_idx]:.0f} W/kg)')
    print(f'  pattern    = {pattern}   (gate: single peak)')
    return dict(K_u_kJ=[k/1e3 for k in K_u_list],
                sars_power=sars_power.tolist(),
                sars_loop=sars_loop,
                peak_idx=peak_idx,
                passed=single_peak, pattern=pattern, walls=walls)


# ============================================================
# Check C
# ============================================================

def _lrt_sar_polydisperse(H0, T):
    """Analytic polydisperse Debye-LRT SAR [W/kg].

    SAR_LRT_poly = pi*f*mu0^2*M_s^2*H_0^2 / (3 k_B T rho_MNP)
                   * <V^2 * w*tau_N(d)/(1+(w*tau_N(d))^2)>_d / <V>_d

    Lognormal p(d) ~ LN(median=D_CORE_MEDIAN, sigma=SIGMA_LOG); integrated
    by trapezoidal rule over +/- 3 sigma_log in log-space, 60 points. tau_N
    uses the Brown-Neel asymptotic form (accurate for sigma >= ~3; the
    sigma<3 tail of the d-distribution is far from the chi" peak and
    contributes negligibly).
    """
    d_m = P.D_CORE_MEDIAN
    sigma_log = P.SIGMA_LOG
    log_d = np.linspace(np.log(d_m) - 3*sigma_log,
                        np.log(d_m) + 3*sigma_log, 60)
    d_arr = np.exp(log_d)
    pdf = (1.0 / (d_arr * sigma_log * np.sqrt(2*np.pi))) \
          * np.exp(-(np.log(d_arr/d_m))**2 / (2 * sigma_log**2))
    V_arr = (np.pi/6.0) * d_arr**3
    H_K = 2.0 * P.K_U / (P.MU_0 * P.M_S)
    sigma_arr = P.K_U * V_arr / (P.K_B * T)
    tau_N_arr = ((1.0 + P.ALPHA_LLG**2)
                 / (2.0 * P.ALPHA_LLG * P.GAMMA_E * P.MU_0 * H_K)) \
                * np.sqrt(np.pi / sigma_arr) * np.exp(sigma_arr)
    omega = 2.0 * np.pi * P.F_AC
    wt_arr = omega * tau_N_arr
    chi_factor = wt_arr / (1.0 + wt_arr**2)

    V_mean = np.trapz(pdf * V_arr, d_arr)
    V2chi_mean = np.trapz(pdf * V_arr**2 * chi_factor, d_arr)
    sar_lrt = (np.pi * P.F_AC * P.MU_0**2 * P.M_S**2 * H0**2
               / (3.0 * P.K_B * T * P.RHO_MNP)
               * V2chi_mean / V_mean)
    return dict(sar_lrt=sar_lrt, d_arr=d_arr, sigma_arr=sigma_arr,
                wt_arr=wt_arr, V_mean=V_mean, H_K=H_K)


def check_C():
    print('-' * 60)
    print('CHECK C  Low-field LRT cross-check (polydisperse LRT)')
    print('         K_u=10 kJ/m^3, H_0=1.5 kA/m, T=37 C, polydisperse sim')
    print('-' * 60)
    H0_low = 1.5e3
    lrt = _lrt_sar_polydisperse(H0_low, P.T_ARTERY)
    sar_lrt = lrt['sar_lrt']

    print(f'  Polydisperse LRT integration (lognormal d, +/-3 sigma_log, 60 pts):')
    print(f'    d range        = [{lrt["d_arr"][0]*1e9:.1f}, '
          f'{lrt["d_arr"][-1]*1e9:.1f}] nm')
    print(f'    sigma=K_uV/kT  = [{lrt["sigma_arr"].min():.2f}, '
          f'{lrt["sigma_arr"].max():.2f}]')
    print(f'    omega*tau_N    = [{lrt["wt_arr"].min():.2e}, '
          f'{lrt["wt_arr"].max():.2e}]')
    print(f'    H_K            = {lrt["H_K"]/1e3:.2f} kA/m')
    print(f'    <V>            = {lrt["V_mean"]*1e27:.2f} x 1e-27 m^3 '
          f'(= {(lrt["V_mean"]*6/np.pi)**(1/3)*1e9:.1f} nm equiv d)')
    print(f'  SAR_LRT_poly    = {sar_lrt:10.2f} W/kg')
    print()

    rng = np.random.default_rng(P.DEFAULT_SEED + 103)
    t0 = time.time()
    sar_loop, sar_power = lan.inner_sar_neel(P.T_ARTERY, rng, H0=H0_low)
    wall = time.time() - t0
    rel = abs(sar_power - sar_lrt) / sar_lrt
    print(f'  SAR_sim_loop    = {sar_loop:10.2f} W/kg')
    print(f'  SAR_sim_power   = {sar_power:10.2f} W/kg')
    print(f'  |delta|/LRT_poly = {100*rel:6.1f}%   (gate < 30%)   wall {wall:.1f} s')
    return dict(sar_sim_power=sar_power, sar_sim_loop=sar_loop,
                sar_lrt=sar_lrt, rel_err=rel, passed=(rel < 0.30),
                wall=wall)


# ============================================================
# Driver
# ============================================================

def main():
    print()
    print('=' * 60)
    print('  Neel SAR validation  (A/B/C)')
    print('=' * 60)
    t0 = time.time()
    a = check_A(); print()
    b = check_B(); print()
    c = check_C(); print()
    total = time.time() - t0
    print('=' * 60)
    print(f'  Total wall time: {total:.1f} s')
    print()
    print('  Summary:')
    print(f'    Check  Measured                                       Pass?')
    print(f'    A      loop={a["sar_loop"]:>8.0f}  power={a["sar_power"]:>8.0f}  '
          f'd={100*a["rel_err"]:5.2f}%       {"PASS" if a["passed"] else "FAIL"}')
    bp = b['peak_idx']
    print(f'    B      peak at K_u={b["K_u_kJ"][bp]:.0f} kJ/m^3 '
          f'({b["pattern"]})              {"PASS" if b["passed"] else "FAIL"}')
    print(f'    C      sim={c["sar_sim_power"]:>8.0f}  LRT={c["sar_lrt"]:>8.0f}  '
          f'd={100*c["rel_err"]:5.1f}%          {"PASS" if c["passed"] else "FAIL"}')
    print()
    all_pass = a['passed'] and b['passed'] and c['passed']
    print(f'  ALL THREE PASS: {"YES" if all_pass else "NO"}')


if __name__ == '__main__':
    main()
