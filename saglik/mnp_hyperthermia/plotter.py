"""Final-figure generator. Reads plots/treatment_data.npz and writes
plots/treatment.pdf with four pages of summary plots.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

import parameters as P

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(HERE, 'plots')


def _extent_um(x, y):
    """Imshow extent [xmin, xmax, ymin, ymax] in microns."""
    return [x.min()*1e6, x.max()*1e6, y.min()*1e6, y.max()*1e6]


def _overlay_geometry(ax, vessel_mask, cell_mask, extent):
    """Draw vessel band edges and cell circle outlines."""
    # Vessel band edges
    ax.axhline(P.VESSEL_Y_MIN*1e6, color='white', lw=0.6, ls='--', alpha=0.7)
    ax.axhline(P.VESSEL_Y_MAX*1e6, color='white', lw=0.6, ls='--', alpha=0.7)


def page1_geometry(d, pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ext = _extent_um(d['x'], d['y'])

    ax = axes[0, 0]
    im = ax.imshow(d['eta_field']*1e3, extent=ext, origin='lower',
                   cmap='viridis')
    plt.colorbar(im, ax=ax, label='eta [mPa·s]')
    ax.set_title('Compartment viscosity eta(x,y)')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')
    for cx, cy in d['cell_centers']:
        ax.add_artist(plt.Circle((cx*1e6, cy*1e6), P.CELL_RADIUS*1e6,
                                  fill=False, color='white', lw=0.8))
    _overlay_geometry(ax, d['vessel_mask'], d['cell_mask'], ext)

    ax = axes[0, 1]
    im = ax.imshow(d['kint_field']*1e3, extent=ext, origin='lower',
                   cmap='inferno')
    plt.colorbar(im, ax=ax, label='kint [1e-3 / s]')
    ax.set_title('Uptake rate kint(x,y)')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')

    # Final SAR map (last snapshot)
    SAR_final = d['snaps_SAR'][-1] / 1e3
    ax = axes[1, 0]
    im = ax.imshow(SAR_final, extent=ext, origin='lower', cmap='magma')
    plt.colorbar(im, ax=ax, label='SAR [kW/kg]')
    ax.set_title(f'SAR(x,y) at t={d["snaps_t"][-1]/60:.0f} min')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')

    Q_final = SAR_final * 1e3 * float(d['C_MNP']) / 1e6
    ax = axes[1, 1]
    im = ax.imshow(Q_final, extent=ext, origin='lower', cmap='magma')
    plt.colorbar(im, ax=ax, label='Q [MW/m^3]')
    ax.set_title(f'Volumetric heat source Q = SAR * C_MNP at t={d["snaps_t"][-1]/60:.0f} min')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')

    fig.suptitle('Page 1: Tissue geometry and final SAR/Q', fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig); plt.close(fig)


def page2_final_state(d, pdf):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    ext = _extent_um(d['x'], d['y'])
    t_end_min = float(d['snaps_t'][-1])/60.0

    ax = axes[0]
    dT_C = d['T_final'] - P.T_ARTERY
    im = ax.imshow(dT_C, extent=ext, origin='lower', cmap='RdYlBu_r')
    plt.colorbar(im, ax=ax, label='dT = T - 37 C  [K]')
    ax.set_title(f'Final T - 37 C  (t={t_end_min:.0f} min)')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')

    ax = axes[1]
    im = ax.imshow(d['f_int_final'], extent=ext, origin='lower',
                   cmap='viridis', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='f_int')
    ax.set_title(f'Final f_int(x,y)  (t={t_end_min:.0f} min)')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')

    ax = axes[2]
    cem = np.maximum(d['CEM43_final'], 1e-6)
    im = ax.imshow(cem, extent=ext, origin='lower', cmap='plasma',
                   norm=LogNorm(vmin=max(1e-3, cem.min()),
                                vmax=max(cem.max(), 1e-2)))
    plt.colorbar(im, ax=ax, label='CEM43 [equiv. min @ 43 C]')
    ax.set_title(f'CEM43(x,y) at t={t_end_min:.0f} min')
    ax.set_xlabel('x [um]'); ax.set_ylabel('y [um]')

    fig.suptitle('Page 2: Final fields after 30 min treatment', fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig); plt.close(fig)


def page3_time_series(d, pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    t_min = d['times']/60.0

    ax = axes[0, 0]
    ax.plot(t_min, d['avg_T'] - 273.15, label='<T> (domain avg)',
            color='#1f77b4')
    ax.plot(t_min, d['max_T'] - 273.15, label='max T',
            color='#d62728', ls='--')
    ax.axhline(43, color='gray', ls=':', lw=0.8, label='43 C (CEM43 ref)')
    ax.set_xlabel('t [min]'); ax.set_ylabel('T [C]')
    ax.set_title('Tissue temperature vs time')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_min, d['avg_fint_cell'], color='#2ca02c')
    ax.set_xlabel('t [min]'); ax.set_ylabel('<f_int>_cell')
    ax.set_title('Mean internalized fraction inside cells')
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.semilogy(t_min, np.maximum(d['max_CEM'], 1e-6),
                color='#9467bd')
    ax.axhline(240, color='gray', ls=':', lw=0.8,
               label='240 (necrosis threshold)')
    ax.set_xlabel('t [min]'); ax.set_ylabel('max CEM43 [equiv. min @ 43 C]')
    ax.set_title('Peak CEM43 vs time (log scale)')
    ax.legend(); ax.grid(True, which='both', alpha=0.3)

    # Component time series: SAR averaged per compartment
    ax = axes[1, 1]
    SAR_per_t = d['snaps_SAR']  # (n_snaps, N, N)
    sn_t = d['snaps_t']/60.0
    mv = d['vessel_mask']; me = d['ecm_mask']; mc = d['cell_mask']
    for mask, label, color in [(mv, 'vessel', '#1f77b4'),
                                (me, 'ECM',    '#2ca02c'),
                                (mc, 'cells',  '#d62728')]:
        vals = np.array([s[mask].mean() for s in SAR_per_t]) / 1e3
        ax.plot(sn_t, vals, 'o-', ms=4, lw=1.4, color=color, label=label)
    ax.set_xlabel('t [min]'); ax.set_ylabel('mean SAR [kW/kg]')
    ax.set_title('Compartment-mean SAR vs time')
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle('Page 3: Time series', fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig); plt.close(fig)


def page4_snapshots(d, pdf):
    """T and f_int snapshots at four representative times."""
    sn_t = d['snaps_t']
    target_min = [0.0, 5.0, 15.0, 30.0]
    idx_list = [int(np.argmin(np.abs(sn_t/60.0 - tm))) for tm in target_min]
    ext = _extent_um(d['x'], d['y'])

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    vmaxT = max(1e-3, (d['snaps_T'][-1] - P.T_ARTERY).max())
    for col, idx in enumerate(idx_list):
        t_min = sn_t[idx]/60.0
        ax = axes[0, col]
        im = ax.imshow(d['snaps_T'][idx] - P.T_ARTERY, extent=ext,
                       origin='lower', cmap='RdYlBu_r',
                       vmin=0, vmax=vmaxT)
        ax.set_title(f't = {t_min:.1f} min')
        ax.set_xlabel('x [um]')
        if col == 0:
            ax.set_ylabel('dT = T - 37 C  [K]')
        plt.colorbar(im, ax=ax, shrink=0.85)
        ax = axes[1, col]
        im = ax.imshow(d['snaps_fint'][idx], extent=ext, origin='lower',
                       cmap='viridis', vmin=0, vmax=1)
        ax.set_xlabel('x [um]')
        if col == 0:
            ax.set_ylabel('f_int')
        plt.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle('Page 4: T and f_int snapshots at four times', fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig); plt.close(fig)


def main():
    npz_path = os.path.join(PLOT_DIR, 'treatment_data.npz')
    pdf_path = os.path.join(PLOT_DIR, 'treatment.pdf')
    d = np.load(npz_path, allow_pickle=False)
    # np.load returns a NpzFile; access by key. Build a plain dict for ease.
    d = {k: d[k] for k in d.files}

    with PdfPages(pdf_path) as pdf:
        page1_geometry(d, pdf)
        page2_final_state(d, pdf)
        page3_time_series(d, pdf)
        page4_snapshots(d, pdf)
    print(f'  PDF written to: {pdf_path}')


if __name__ == '__main__':
    main()
