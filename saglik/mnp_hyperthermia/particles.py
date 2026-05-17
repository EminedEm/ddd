"""Particle ensemble construction: sizes, magnetic moments, easy axes,
initial moment orientations.

All quantities SI. Arrays are shape (N,) for scalars per particle and
(N, 3) for 3-vectors per particle.
"""

from dataclasses import dataclass
import numpy as np

import parameters as P


@dataclass
class Ensemble:
    """One realization of a polydisperse MNP ensemble.

    Fields:
        d_core   : (N,)   core diameter [m]
        d_hydro  : (N,)   hydrodynamic diameter [m]
        V_core   : (N,)   magnetic core volume [m^3]
        V_hydro  : (N,)   hydrodynamic volume [m^3]
        m_mag    : (N,)   magnetic moment magnitude [A*m^2]
        e_hat    : (N,3)  easy axes (unit vectors, fixed in particle body)
        n_hat    : (N,3)  current moment direction (unit vectors)
    """
    d_core: np.ndarray
    d_hydro: np.ndarray
    V_core: np.ndarray
    V_hydro: np.ndarray
    m_mag: np.ndarray
    e_hat: np.ndarray
    n_hat: np.ndarray


def sample_isotropic_unit_vectors(n, rng):
    """Sample n unit vectors uniformly on S^2 via normalized Gaussians."""
    v = rng.standard_normal((n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def build_ensemble(n_particles, rng,
                   monodisperse=False, d_core_fixed=None,
                   initial_alignment=None):
    """Create a particle ensemble.

    Parameters
    ----------
    n_particles : int
    rng : np.random.Generator
    monodisperse : bool
        If True, every particle gets d_core = d_core_fixed (or P.D_CORE_MEDIAN).
    d_core_fixed : float or None
        Used only when monodisperse=True.
    initial_alignment : (3,) array-like or None
        If None, n_hat sampled isotropically. Otherwise, all n_hat aligned
        with this direction (will be normalized).
    """
    if monodisperse:
        dc = d_core_fixed if d_core_fixed is not None else P.D_CORE_MEDIAN
        d_core = np.full(n_particles, dc)
    else:
        d_core = rng.lognormal(mean=np.log(P.D_CORE_MEDIAN),
                               sigma=P.SIGMA_LOG, size=n_particles)
    d_hydro = d_core + 2.0 * P.T_SHELL
    V_core = (np.pi / 6.0) * d_core**3
    V_hydro = (np.pi / 6.0) * d_hydro**3
    m_mag = P.M_S * V_core
    e_hat = sample_isotropic_unit_vectors(n_particles, rng)
    if initial_alignment is None:
        n_hat = sample_isotropic_unit_vectors(n_particles, rng)
    else:
        v = np.asarray(initial_alignment, dtype=float)
        v = v / np.linalg.norm(v)
        n_hat = np.tile(v, (n_particles, 1))
    return Ensemble(d_core, d_hydro, V_core, V_hydro, m_mag, e_hat, n_hat)
