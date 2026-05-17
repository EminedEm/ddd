"""Tissue geometry: compartment masks, eta(x,y), kint(x,y), and the
f_int(x,y,t) evolution operator.

Geometry (100 um x 100 um, 1 um pixels):
  - Vessel: horizontal channel y in [VESSEL_Y_MIN, VESSEL_Y_MAX]
            (low eta, no cellular uptake).
  - Cells:  N_CELLS=15 non-overlapping circles of radius CELL_RADIUS
            packed into the non-vessel band by rejection sampling
            (high eta, fast uptake).
  - ECM:    everywhere else (medium eta, slow uptake).

f_int evolution per pixel:
  df_int/dt = kint(x,y) * (1 - f_int(x,y,t))
which has the closed-form one-step update
  f_int(t+dt) = 1 - (1 - f_int(t)) * exp(-kint * dt).
Kint is time-independent, so this is exact for any dt.
"""

import numpy as np

import parameters as P


def _sample_cell_centers(rng, n_cells, radius, y_exclude=None,
                         attempts=20000):
    """Pack n_cells non-overlapping circles into the domain by rejection
    sampling. y_exclude=(ymin,ymax) bans circle centers whose body would
    intersect that band (so cells never touch the vessel)."""
    centers = []
    D = P.DOMAIN_SIZE
    lo, hi = radius, D - radius
    for _ in range(attempts):
        if len(centers) == n_cells:
            break
        cx = rng.uniform(lo, hi)
        cy = rng.uniform(lo, hi)
        if y_exclude is not None:
            if (cy + radius > y_exclude[0]) and (cy - radius < y_exclude[1]):
                continue
        if any((cx - ex)**2 + (cy - ey)**2 < (2 * radius)**2
               for ex, ey in centers):
            continue
        centers.append((cx, cy))
    if len(centers) < n_cells:
        raise RuntimeError(f'Only placed {len(centers)}/{n_cells} cells '
                           f'after {attempts} attempts')
    cx = np.array([c[0] for c in centers])
    cy = np.array([c[1] for c in centers])
    return cx, cy


def build_geometry(rng=None):
    """Build all geometry arrays for the 100 um x 100 um patch.

    Returns a dict with eta_field, kint_field, masks, and coordinates.
    """
    if rng is None:
        rng = np.random.default_rng(P.DEFAULT_SEED + 1000)
    N = P.N_GRID
    dx = P.DX
    coords = (np.arange(N) + 0.5) * dx        # cell-centered, 0.5 .. N-0.5
    x, y = np.meshgrid(coords, coords, indexing='xy')

    vessel_mask = (y >= P.VESSEL_Y_MIN) & (y <= P.VESSEL_Y_MAX)

    cx, cy = _sample_cell_centers(
        rng, P.N_CELLS, P.CELL_RADIUS,
        y_exclude=(P.VESSEL_Y_MIN, P.VESSEL_Y_MAX))
    cell_mask = np.zeros_like(vessel_mask)
    for i in range(P.N_CELLS):
        cell_mask |= ((x - cx[i])**2 + (y - cy[i])**2 < P.CELL_RADIUS**2)

    ecm_mask = ~(vessel_mask | cell_mask)

    eta_field = np.where(vessel_mask, P.ETA_VESSEL,
                np.where(cell_mask, P.ETA_CELL, P.ETA_ECM))
    kint_field = np.where(vessel_mask, P.KINT_VESSEL,
                 np.where(cell_mask, P.KINT_CELL, P.KINT_ECM))

    return dict(
        x=x, y=y, dx=dx, N=N,
        eta_field=eta_field, kint_field=kint_field,
        vessel_mask=vessel_mask, ecm_mask=ecm_mask, cell_mask=cell_mask,
        cell_centers=np.column_stack([cx, cy]),
    )


def step_fint(f_int, kint_field, dt):
    """Closed-form one-step update of df_int/dt = kint * (1 - f_int)."""
    return 1.0 - (1.0 - f_int) * np.exp(-kint_field * dt)
