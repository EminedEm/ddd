"""End-to-end driver: build tissue geometry, load SAR lookup table, run
the 30-min Pennes/CEM43 outer loop, and save the full history to
plots/treatment_data.npz for downstream plotting.
"""

import os
import time
import numpy as np

import parameters as P
import tissue
import outer_loop

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(HERE, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


def main():
    print()
    print('=' * 60)
    print('  MNP hyperthermia full simulation')
    print('=' * 60)
    print(f'  Domain: {P.DOMAIN_SIZE*1e6:.0f} um square, {P.N_GRID}x{P.N_GRID} grid')
    print(f'  Treatment: T_total={P.T_TREATMENT:.0f} s, '
          f'dt_outer={P.DT_OUTER_DEFAULT:.0f} s '
          f'({int(P.T_TREATMENT/P.DT_OUTER_DEFAULT)} steps)')
    print(f'  AC drive: f={P.F_AC/1e3:.0f} kHz, H0={P.H0_AC/1e3:.0f} kA/m')
    print(f'  C_MNP = {P.C_MNP:.1f} kg/m^3')
    print()

    t_start = time.time()

    print('  [1/4] Building tissue geometry...')
    geo = tissue.build_geometry()
    n_cells_placed = geo['cell_centers'].shape[0]
    cell_area_frac = float(geo['cell_mask'].mean())
    vessel_area_frac = float(geo['vessel_mask'].mean())
    ecm_area_frac = float(geo['ecm_mask'].mean())
    print(f'        {n_cells_placed} cells placed, '
          f'area frac vessel/ECM/cell = '
          f'{vessel_area_frac:.3f}/{ecm_area_frac:.3f}/{cell_area_frac:.3f}')

    print('  [2/4] Loading SAR lookup...')
    lookup = outer_loop.SARLookup(os.path.join(PLOT_DIR, 'lookup_data.npz'))
    print(f'        table shape = {lookup.sar_table.shape} (eta, fint, T)')

    print('  [3/4] Running outer loop:')
    history = outer_loop.run_treatment(geo, lookup, verbose=True)

    print()
    print('  [4/4] Saving history...')
    out_path = os.path.join(PLOT_DIR, 'treatment_data.npz')
    np.savez(out_path,
             # geometry
             eta_field=geo['eta_field'], kint_field=geo['kint_field'],
             vessel_mask=geo['vessel_mask'], ecm_mask=geo['ecm_mask'],
             cell_mask=geo['cell_mask'],
             x=geo['x'], y=geo['y'], dx=geo['dx'],
             cell_centers=geo['cell_centers'],
             # time series
             times=history['times'],
             avg_T=history['avg_T'], max_T=history['max_T'],
             max_CEM=history['max_CEM'],
             avg_fint_cell=history['avg_fint_cell'],
             # snapshots
             snaps_t=history['snaps_t'],
             snaps_T=history['snaps_T'],
             snaps_fint=history['snaps_fint'],
             snaps_CEM=history['snaps_CEM'],
             snaps_SAR=history['snaps_SAR'],
             # final
             T_final=history['T_final'],
             f_int_final=history['f_int_final'],
             CEM43_final=history['CEM43_final'],
             # metadata
             C_MNP=history['C_MNP'],
             dt_outer=history['dt_outer'],
             t_total=history['t_total'])
    elapsed = time.time() - t_start

    print()
    print(f'  Wall time          : {elapsed:.1f} s')
    print(f'  Data saved to      : {out_path}')
    print()
    print('  Final values:')
    print(f'    avg T            = {history["avg_T"][-1]-273.15:7.3f} C')
    print(f'    max T            = {history["max_T"][-1]-273.15:7.3f} C')
    print(f'    max CEM43        = {history["max_CEM"][-1]:7.2e} equiv. min @ 43 C')
    print(f'    avg f_int (cell) = {history["avg_fint_cell"][-1]:7.4f}')
    print()


if __name__ == '__main__':
    main()
