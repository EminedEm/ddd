"""Physical and numerical parameters for the MNP hyperthermia simulation.

All quantities in SI units (m, kg, s, A, K). Temperatures stored as Kelvin
internally; helpers below convert to/from Celsius for display.
"""

import numpy as np

# ============================================================
# Universal constants
# ============================================================
MU_0 = 4.0 * np.pi * 1e-7              # vacuum permeability [T*m/A]
K_B = 1.380649e-23                     # Boltzmann constant [J/K]
GAMMA_E = 1.76085963e11                # electron gyromagnetic ratio [rad/(s*T)]

# ============================================================
# MNP material: magnetite (Fe3O4)
# ============================================================
M_S = 446.0e3                          # saturation magnetization [A/m]
K_U = 10.0e3                           # uniaxial anisotropy [J/m^3]
RHO_MNP = 5180.0                       # density [kg/m^3]
ALPHA_LLG = 0.1                        # Gilbert damping
T_SHELL = 5.0e-9                       # coating thickness [m]

# ============================================================
# Particle size distribution
# ============================================================
D_CORE_MEDIAN = 20.0e-9                # lognormal median core diameter [m]
SIGMA_LOG = 0.2                        # lognormal sigma (log-space)

# ============================================================
# Applied AC field (clinical default)
# Hergt-Atkinson safety: f * H0 < 5e9 A/(m*s);
# 200 kHz * 15 kA/m = 3e9 -> within limit.
# ============================================================
F_AC = 200.0e3                         # frequency [Hz]
H0_AC = 15.0e3                         # amplitude [A/m]

# ============================================================
# Tissue geometry (microscopic patch)
# ============================================================
DOMAIN_SIZE = 100.0e-6                 # square side [m]
N_GRID = 100                           # cells per side
DX = DOMAIN_SIZE / N_GRID              # cell size [m]

# Compartment viscosities and uptake rates
ETA_VESSEL = 1.0e-3                    # [Pa*s]
ETA_ECM = 10.0e-3
ETA_CELL = 100.0e-3
KINT_VESSEL = 0.0                      # [1/s]
KINT_ECM = 1.0e-3
KINT_CELL = 1.0e-2
ETA_VALUES = np.array([ETA_VESSEL, ETA_ECM, ETA_CELL])

# Vessel: horizontal channel
VESSEL_Y_MIN = 45.0e-6
VESSEL_Y_MAX = 55.0e-6

# Cells: 15 non-overlapping circles, radius 8 um
N_CELLS = 15
CELL_RADIUS = 8.0e-6

# ============================================================
# Pennes bioheat (soft tissue)
# ============================================================
RHO_C_TISSUE = 3.6e6                   # volumetric heat capacity [J/(m^3*K)]
K_TISSUE = 0.5                         # thermal conductivity [W/(m*K)]
OMEGA_B_C_B = 4.0e4                    # perfusion term [W/(m^3*K)]
T_ARTERY = 310.15                      # arterial temp [K] (= 37 C)
T_INIT = 310.15                        # initial tissue temp [K]
C_MNP = 1.0                            # MNP concentration in tissue [kg/m^3]
# Therapeutic-window target (T_ss ~ 43-45 C). At our SAR ~ 320 kW/kg the
# perfusion balance gives ΔT_ss = SAR*C_MNP / (ω_b*c_b) ~ 8 K per 1 kg/m^3.
# C_MNP = 5 gives an ablative regime (T_ss ~ 76 C, CEM43 ~ 5e10).

# ============================================================
# Simulation timing
# ============================================================
T_TREATMENT = 30.0 * 60.0              # total treatment time [s]
DT_OUTER_DEFAULT = 1.0                 # outer-loop timestep [s]
DT_BROWN = 10.0e-9                     # Brown inner step [s]
DT_NEEL = 50.0e-12                     # Neel inner step [s]
N_PERIODS_INNER = 30                   # AC periods per inner-loop run (default)
N_PARTICLES_INNER = 500                # inner-loop ensemble size (default)

# ============================================================
# SAR lookup table axes
# ============================================================
FINT_GRID = np.linspace(0.0, 1.0, 5)
T_GRID = np.linspace(310.15, 323.15, 5)  # 37-50 C in K

# ============================================================
# CEM43 reference temperature
# ============================================================
T_CEM_REF = 316.15                     # 43 C in K

# ============================================================
# Reproducibility
# ============================================================
DEFAULT_SEED = 20260517


def K_to_C(T_K):
    """Kelvin -> Celsius."""
    return T_K - 273.15


def C_to_K(T_C):
    """Celsius -> Kelvin."""
    return T_C + 273.15
