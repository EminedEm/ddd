"""SAR lookup table builder + cross-section plots.

Builds a 3 x 5 x 5 SAR table over (eta, f_int, T) from 20 underlying
Langevin inner-loop runs and a linear mixing rule:

  SAR(eta, f_int, T) = (1 - f_int) * SAR_Brown(eta, T) + f_int * SAR_Neel(T)

  - 15 Brown SAR runs:  3 eta x 5 T  (Brown only; f_int = 0 limit)
  -  5 Neel  SAR runs:  5 T          (Neel  only; f_int = 1 limit;
                                       internalized -> Brown frozen)

Asymmetric cycle counts:
  - Brown : dt = 10 ns,  5 eq + 30 meas periods at f = 200 kHz
  - Neel  : dt = 50 ps,  3 eq +  5 meas periods at f = 200 kHz

The dt asymmetry is set by the Larmor scale in the anisotropy field
(period ~800 ps at K_u = 10 kJ/m^3, M_s = 446 kA/m) which forces
dt_Neel << dt_Brown. With tau_N(Arrhenius) ~ AC period at our params,
the Neel limit cycle settles in ~3 periods, so 5 measurement periods
is sufficient.

Ensemble is the production polydisperse lognormal (d_core_median=20 nm,
sigma_log=0.2) with volume-weighted M. SAR estimator: sar_from_power
(validated to 0.04% rel. err. against sar_from_loop in Test 5).

Outputs:
  plots/lookup_data.npz           raw arrays + per-call wall times
  plots/lookup_crosssections.pdf  three cross-section plots
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import parameters as P
import langevin_inner as lan

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(HERE, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# Table assembly
# ============================================================

def build_table():
    eta_grid = P.ETA_VALUES                # (3,)
    fint_grid = P.FINT_GRID                # (5,)
    T_grid = P.T_GRID                      # (5,)
    rng = np.random.default_rng(P.DEFAULT_SEED)

    n_eta = eta_grid.size
    n_T = T_grid.size
    sar_brown_t = np.empty((n_eta, n_T))
    sar_neel_t = np.empty(n_T)
    wall_brown = np.empty((n_eta, n_T))
    wall_neel = np.empty(n_T)

    print(f'  Brown runs  ({n_eta * n_T} = 3 eta x 5 T):')
    print(f'    {"#":>2s} {"eta[mPa·s]":>11s} {"T[C]":>7s} '
          f'{"SAR[W/kg]":>11s} {"wall[s]":>8s}')
    k = 0
    for i, eta in enumerate(eta_grid):
        for j, T in enumerate(T_grid):
            k += 1
            t0 = time.time()
            _, sar_power = lan.inner_sar_brown(eta, T, rng)
            sar_brown_t[i, j] = sar_power
            wall_brown[i, j] = time.time() - t0
            print(f'    {k:>2d} {eta*1e3:>11.1f} {T-273.15:>7.2f} '
                  f'{sar_brown_t[i, j]:>11.3f} {wall_brown[i, j]:>8.2f}',
                  flush=True)

    print()
    print(f'  Neel  runs ({n_T} = 5 T):')
    print(f'    {"#":>2s} {"T[C]":>7s} {"SAR[W/kg]":>11s} {"wall[s]":>8s}')
    for j, T in enumerate(T_grid):
        t0 = time.time()
        _, sar_power = lan.inner_sar_neel(T, rng)
        sar_neel_t[j] = sar_power
        wall_neel[j] = time.time() - t0
        print(f'    {j+1:>2d} {T-273.15:>7.2f} '
              f'{sar_neel_t[j]:>11.3f} {wall_neel[j]:>8.2f}', flush=True)

    # Linear mixing: SAR[i, k, j] = (1-f_k) * B[i,j] + f_k * N[j]
    sar_table = ((1.0 - fint_grid)[None, :, None] * sar_brown_t[:, None, :]
                 + fint_grid[None, :, None] * sar_neel_t[None, None, :])
    return dict(
        eta_grid=eta_grid, fint_grid=fint_grid, T_grid=T_grid,
        sar_brown=sar_brown_t, sar_neel=sar_neel_t,
        sar_table=sar_table,
        wall_brown=wall_brown, wall_neel=wall_neel,
    )


# ============================================================
# Cross-section plots
# ============================================================

def plot_sar_vs_fint(res, ax):
    """(i) SAR vs f_int at eta in {1, 10, 100} mPa·s, T = 37 C."""
    j = 0  # T = T_GRID[0] = 310.15 K = 37 C
    T_C = res['T_grid'][j] - 273.15
    eta_grid = res['eta_grid']
    fint = res['fint_grid']
    colors = ['#1f77b4', '#2ca02c', '#d62728']
    for i, eta in enumerate(eta_grid):
        ax.plot(fint, res['sar_table'][i, :, j],
                'o-', ms=6, lw=1.5, color=colors[i],
                label=rf'$\eta = {eta*1e3:.0f}$ mPa$\cdot$s')
    ax.set_xlabel(r'$f_{\rm int}$  (internalized fraction)')
    ax.set_ylabel(r'SAR  [W/kg]')
    ax.set_title(rf'(i) SAR vs $f_{{\rm int}}$ at $T={T_C:.0f}\,^\circ$C'
                 '\n'
                 r'(linear mixing $(1\!-\!f_{\rm int})$ Brown + $f_{\rm int}$ N$\acute{\rm e}$el)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')


def plot_sar_vs_eta(res, ax):
    """(ii) SAR vs eta at f_int = 0, T = 37 C."""
    j = 0
    T_C = res['T_grid'][j] - 273.15
    eta_grid = res['eta_grid']
    ax.semilogx(eta_grid * 1e3, res['sar_brown'][:, j],
                'o-', ms=7, lw=1.6, color='#9467bd',
                label='Brown SAR (simulation)')
    ax.set_xlabel(r'$\eta$  [mPa$\cdot$s]')
    ax.set_ylabel(r'SAR  [W/kg]')
    ax.set_title(rf'(ii) SAR vs $\eta$ at $f_{{\rm int}}=0$, $T={T_C:.0f}\,^\circ$C')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='best')
    # Annotation: where the Debye peak actually sits for our params
    f = P.F_AC
    d_h = P.D_CORE_MEDIAN + 2 * P.T_SHELL
    eta_peak = 2 * P.K_B * P.T_ARTERY / (np.pi * d_h**3 * 2 * np.pi * f)
    note = (rf'$d_h={d_h*1e9:.0f}$ nm, $f={f/1e3:.0f}$ kHz' '\n'
            rf'$\omega\tau_B=1$ at $\eta\!\approx\!{eta_peak*1e3:.3f}$ mPa$\cdot$s' '\n'
            r'all three grid points are on the high-$\eta$ tail' '\n'
            r'($\omega\tau_B \gg 1$), so SAR is monotone decreasing.')
    ax.text(0.04, 0.05, note, transform=ax.transAxes, va='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))


def plot_sar_vs_T(res, ax):
    """(iii) SAR vs T at eta = 10 mPa·s, f_int = 0.5."""
    i = 1   # eta = 10 mPa·s
    k = 2   # f_int = 0.5
    T_C = res['T_grid'] - 273.15
    sar_curve = res['sar_table'][i, k, :]
    ax.plot(T_C, sar_curve, 'o-', ms=6, lw=1.6, color='#ff7f0e',
            label=rf'$\eta=10$ mPa$\cdot$s, $f_{{\rm int}}=0.5$')
    # Show the two underlying contributions for context
    ax.plot(T_C, res['sar_brown'][i, :], 's--', ms=4, lw=1,
            color='#9467bd', alpha=0.7,
            label=r'Brown only ($f_{\rm int}=0$, $\eta=10$ mPa$\cdot$s)')
    ax.plot(T_C, res['sar_neel'], '^--', ms=4, lw=1,
            color='#8c564b', alpha=0.7,
            label=r'N$\acute{\rm e}$el only ($f_{\rm int}=1$)')
    ax.set_xlabel(r'$T$  [$^\circ$C]')
    ax.set_ylabel(r'SAR  [W/kg]')
    ax.set_title(r'(iii) SAR vs $T$ at $\eta=10$ mPa$\cdot$s, $f_{\rm int}=0.5$')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9)


def make_plots(res, pdf_path):
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_sar_vs_fint(res, ax)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_sar_vs_eta(res, ax)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        plot_sar_vs_T(res, ax)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ============================================================
# Driver
# ============================================================

def main():
    print()
    print('=' * 60)
    print('  SAR lookup-table builder (3 x 5 x 5 over eta, f_int, T)')
    print('=' * 60)
    print(f'  Particles per run: {P.N_PARTICLES_INNER} (polydisperse: '
          f'lognormal d_c, median={P.D_CORE_MEDIAN*1e9:.0f} nm, '
          f'sigma_log={P.SIGMA_LOG})')
    print(f'  Brown: dt={P.DT_BROWN*1e9:.0f} ns,  5 eq + 30 meas periods')
    print(f'  Neel : dt={P.DT_NEEL*1e12:.0f} ps,  3 eq +  5 meas periods')
    print(f'  AC field: f={P.F_AC/1e3:.0f} kHz, H0={P.H0_AC/1e3:.0f} kA/m')
    print()

    t_start = time.time()
    res = build_table()
    total = time.time() - t_start

    print()
    print(f'  Total build time           : {total:.1f} s')
    print(f'  Brown wall/call (s) mean   : {res["wall_brown"].mean():.2f} '
          f'(min {res["wall_brown"].min():.2f}, max {res["wall_brown"].max():.2f})')
    print(f'  Neel  wall/call (s) mean   : {res["wall_neel"].mean():.2f} '
          f'(min {res["wall_neel"].min():.2f}, max {res["wall_neel"].max():.2f})')
    print()
    print('  SAR_Brown table [W/kg] (rows = eta, cols = T):')
    print('  eta\\T[C]   ' + '  '.join(f'{T-273.15:7.2f}' for T in res['T_grid']))
    for i, eta in enumerate(res['eta_grid']):
        row = '  '.join(f'{v:7.2f}' for v in res['sar_brown'][i])
        print(f'  {eta*1e3:6.1f}      {row}')
    print()
    print('  SAR_Neel table [W/kg] vs T[C]:')
    print('  ' + '  '.join(f'{T-273.15:7.2f}' for T in res['T_grid']))
    print('  ' + '  '.join(f'{v:7.2f}' for v in res['sar_neel']))
    print()

    npz_path = os.path.join(PLOT_DIR, 'lookup_data.npz')
    np.savez(npz_path, **res)
    print(f'  Data saved to: {npz_path}')

    pdf_path = os.path.join(PLOT_DIR, 'lookup_crosssections.pdf')
    make_plots(res, pdf_path)
    print(f'  Plots saved to: {pdf_path}')
    print()


if __name__ == '__main__':
    main()
