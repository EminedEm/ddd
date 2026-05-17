"""Outer-loop integrator: SAR lookup -> Q -> Pennes -> CEM43, with the
f_int(x,y,t) field updated per outer step.

Per outer step (default dt_outer = 1 s):
  1. Advance f_int by closed-form one-step update (tissue.step_fint).
  2. Query SAR(eta, f_int, T) via trilinear interp of the 3 x 5 x 5
     lookup table built by lookup.py.
  3. Form Q = SAR * C_MNP (volumetric heat source, W/m^3).
  4. One implicit-Euler step of the 2D Pennes bioheat:
       rho*c (T^{n+1} - T^n)/dt = k_t Lap(T^{n+1})
                                   - omega_b*c_b (T^{n+1} - T_a) + Q
     Sparse LU is factorized once at construction (A is dt-constant)
     and reused for all 1800 steps -> ~ms per solve.
  5. Accumulate CEM43 using Sapareto-Dewey:
       dCEM/dt = R^(43 - T_C)   with R=0.5 (T>=43 C), 0.25 (else)
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator

import parameters as P
import tissue


# ============================================================
# SAR lookup
# ============================================================

class SARLookup:
    """Trilinear interpolation of the SAR table in (log10 eta, f_int, T).

    log10 eta is used because eta spans two decades; f_int and T are
    interpolated linearly. With our compartment geometry every pixel
    lands exactly on one of the three eta grid points, so the eta axis
    is effectively a lookup (no interpolation error).
    """

    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.eta_grid = data['eta_grid']
        self.fint_grid = data['fint_grid']
        self.T_grid = data['T_grid']
        self.sar_table = data['sar_table']
        self._log_eta = np.log10(self.eta_grid)
        # Inputs are clipped to table support before interpolation, so
        # bounds_error / fill_value never trigger (extrapolation would
        # blow up SAR runaway-style outside the table — particularly bad
        # because the Neel-vs-T trend has stochastic noise).
        self._interp = RegularGridInterpolator(
            (self._log_eta, self.fint_grid, self.T_grid),
            self.sar_table, method='linear',
            bounds_error=False, fill_value=None)

    def query(self, eta, fint, T):
        """SAR [W/kg], same shape as inputs. Inputs clipped to table support."""
        shp = np.asarray(eta).shape
        log_eta = np.clip(np.log10(np.asarray(eta)),
                          self._log_eta[0], self._log_eta[-1])
        fint_c = np.clip(np.asarray(fint),
                         self.fint_grid[0], self.fint_grid[-1])
        T_c = np.clip(np.asarray(T),
                      self.T_grid[0], self.T_grid[-1])
        pts = np.column_stack([log_eta.ravel(), fint_c.ravel(), T_c.ravel()])
        sar = self._interp(pts).reshape(shp)
        return np.clip(sar, 0.0, None)


# ============================================================
# Pennes implicit solver
# ============================================================

def _neumann_laplacian_matrix(N, dx):
    """2D 5-point Laplacian with zero-flux BC, as a sparse CSR matrix.

    Built as the Kronecker sum of two 1D Neumann Laplacians
    L1 = tridiag(1, -2, 1) with corner diagonals set to -1 (zero ghost
    cell). Divided by dx^2.
    """
    e = np.ones(N)
    L1 = sp.diags([e[:-1], -2*e, e[:-1]], [-1, 0, 1], format='lil')
    L1[0, 0] = -1
    L1[-1, -1] = -1
    L1 = L1.tocsr()
    I = sp.eye(N, format='csr')
    return (sp.kron(I, L1) + sp.kron(L1, I)) / dx**2


class PennesImplicitSolver:
    """One-shot LU factorization for implicit-Euler Pennes time-stepping."""

    def __init__(self, N, dx, dt,
                 k_t=None, rho_c=None, omega_bcb=None, T_a=None):
        if k_t is None: k_t = P.K_TISSUE
        if rho_c is None: rho_c = P.RHO_C_TISSUE
        if omega_bcb is None: omega_bcb = P.OMEGA_B_C_B
        if T_a is None: T_a = P.T_ARTERY
        self.N = N
        self.dx = dx
        self.dt = dt
        self.rho_c = rho_c
        self.omega_bcb = omega_bcb
        self.T_a = T_a

        L = _neumann_laplacian_matrix(N, dx)
        a_diag = 1.0 + dt * omega_bcb / rho_c
        A = (a_diag * sp.eye(N*N, format='csr')
             - (dt * k_t / rho_c) * L)
        self._lu = splu(A.tocsc())

    def step(self, T, Q):
        """One implicit-Euler step; returns T^{n+1} as (N,N) array."""
        b = T + self.dt * (self.omega_bcb * self.T_a + Q) / self.rho_c
        x = self._lu.solve(b.ravel())
        return x.reshape(self.N, self.N)


# ============================================================
# CEM43 (Sapareto-Dewey thermal dose)
# ============================================================

def cem43_increment(T_K, dt_seconds):
    """CEM43 accumulated over dt_seconds at temperature T_K [K].

    Returns increment in equivalent minutes at 43 C.
        R = 0.5 if T >= 43 C, else 0.25
        dCEM = R^(43 - T_C) * (dt in minutes)
    """
    T_C = T_K - 273.15
    R = np.where(T_C >= 43.0, 0.5, 0.25)
    return (R ** (43.0 - T_C)) * (dt_seconds / 60.0)


# ============================================================
# Driver
# ============================================================

def run_treatment(geo, lookup,
                  t_total=None, dt_outer=None,
                  T_init=None, C_MNP=None,
                  snapshot_seconds=300.0, verbose=True):
    """Run a full hyperthermia treatment.

    Snapshots taken every `snapshot_seconds` seconds; per-step scalar
    summaries (avg/max T, max CEM, mean cell f_int) recorded every step.
    """
    if t_total is None: t_total = P.T_TREATMENT
    if dt_outer is None: dt_outer = P.DT_OUTER_DEFAULT
    if T_init is None: T_init = P.T_INIT
    if C_MNP is None: C_MNP = P.C_MNP
    snapshot_every = max(1, int(round(snapshot_seconds / dt_outer)))

    N = geo['N']
    dx = geo['dx']
    eta_field = geo['eta_field']
    kint_field = geo['kint_field']
    cell_mask = geo['cell_mask']

    T = np.full((N, N), float(T_init))
    f_int = np.zeros((N, N))
    CEM43 = np.zeros((N, N))

    solver = PennesImplicitSolver(N, dx, dt_outer)
    n_steps = int(round(t_total / dt_outer))

    avg_T = np.empty(n_steps + 1)
    max_T = np.empty(n_steps + 1)
    max_CEM = np.empty(n_steps + 1)
    avg_fint_cell = np.empty(n_steps + 1)
    avg_T[0] = T.mean()
    max_T[0] = T.max()
    max_CEM[0] = 0.0
    avg_fint_cell[0] = 0.0

    snaps_t = [0.0]
    snaps_T = [T.copy()]
    snaps_fint = [f_int.copy()]
    snaps_CEM = [CEM43.copy()]
    snaps_SAR = [lookup.query(eta_field, f_int, T).copy()]

    if verbose:
        print(f'    {"step":>5s} {"t[min]":>7s} {"<T>[C]":>8s} '
              f'{"maxT[C]":>8s} {"maxCEM":>10s} {"<fint>_cell":>12s}')

    for k in range(n_steps):
        f_int = tissue.step_fint(f_int, kint_field, dt_outer)
        SAR = lookup.query(eta_field, f_int, T)
        Q = SAR * C_MNP
        T = solver.step(T, Q)
        CEM43 = CEM43 + cem43_increment(T, dt_outer)

        avg_T[k+1] = T.mean()
        max_T[k+1] = T.max()
        max_CEM[k+1] = CEM43.max()
        avg_fint_cell[k+1] = float(f_int[cell_mask].mean())

        if verbose and ((k + 1) % max(1, int(round(60.0/dt_outer))) == 0):
            print(f'    {k+1:>5d} {(k+1)*dt_outer/60:>7.2f} '
                  f'{avg_T[k+1]-273.15:>8.3f} {max_T[k+1]-273.15:>8.3f} '
                  f'{max_CEM[k+1]:>10.3e} {avg_fint_cell[k+1]:>12.4f}')

        if (k + 1) % snapshot_every == 0:
            snaps_t.append((k + 1) * dt_outer)
            snaps_T.append(T.copy())
            snaps_fint.append(f_int.copy())
            snaps_CEM.append(CEM43.copy())
            snaps_SAR.append(SAR.copy())

    times = np.arange(n_steps + 1) * dt_outer
    return dict(
        times=times,
        avg_T=avg_T, max_T=max_T,
        max_CEM=max_CEM, avg_fint_cell=avg_fint_cell,
        snaps_t=np.array(snaps_t),
        snaps_T=np.array(snaps_T),
        snaps_fint=np.array(snaps_fint),
        snaps_CEM=np.array(snaps_CEM),
        snaps_SAR=np.array(snaps_SAR),
        T_final=T, f_int_final=f_int, CEM43_final=CEM43,
        C_MNP=C_MNP, dt_outer=dt_outer, t_total=t_total,
    )
