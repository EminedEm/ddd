# MNP hyperthermia simulation

Two-scale 2D simulation of magnetic-nanoparticle (MNP) hyperthermia in a
microscopic tissue patch (100 µm × 100 µm). An **inner** Langevin
Monte-Carlo loop computes the specific absorption rate (SAR) of an MNP
ensemble at fixed compartment viscosity η, internalized fraction
f<sub>int</sub>, and temperature T. An **outer** ODE/PDE loop evolves
f<sub>int</sub>(x,y,t) and T(x,y,t) through a 30-min treatment using a
Pennes bioheat solver, accumulating Sapareto–Dewey CEM43 thermal dose.

The inner loop is run once to build a 3 × 5 × 5 SAR lookup table
(20 underlying simulations); the outer loop queries this table by
trilinear interpolation and finishes a full treatment in ~6 s wall.

## Physical model

**Particles.** Magnetite (Fe₃O₄), M<sub>s</sub> = 446 kA/m,
K<sub>u</sub> = 10 kJ/m³, lognormal core diameter (median 20 nm,
σ<sub>log</sub> = 0.2), 5 nm shell.

**Inner-loop dynamics** (`langevin_inner.py`):
- *Brown* — rigid dipole in a viscous fluid, overdamped Langevin
  integrated with Rodrigues rotations at dt = 10 ns.
- *Néel* — stochastic LLG with anisotropy and Heun–Stratonovich
  predictor–corrector at dt = 50 ps.

Both run polydisperse with volume-weighted M(t); SAR is extracted via
`sar_from_power` (validated to 0.04 % vs `sar_from_loop` on Brown,
0.00 % on Néel).

**Compartments.** Three viscosity/uptake regimes on a 100 × 100 grid:

| Compartment | η [mPa·s] | k<sub>int</sub> [1/s] | Geometry |
|---|---|---|---|
| Vessel | 1 | 0 | horizontal band y ∈ [45, 55] µm |
| ECM | 10 | 1e-3 | background |
| Cell | 100 | 1e-2 | 15 non-overlapping 8 µm circles |

f<sub>int</sub> evolves by closed-form exponential per pixel
(df/dt = k<sub>int</sub>(1 − f)). The mixing rule
SAR = (1 − f<sub>int</sub>) · SAR<sub>Brown</sub> + f<sub>int</sub> · SAR<sub>Néel</sub>
treats internalized particles as Brown-frozen.

**Outer-loop dynamics** (`outer_loop.py`):
- Pennes:  ρc ∂T/∂t = k<sub>t</sub> ∇²T − ω<sub>b</sub>c<sub>b</sub>(T − T<sub>a</sub>) + Q
  with Q = SAR · C<sub>MNP</sub>. Solved by implicit Euler with a
  one-shot sparse-LU factorization on the 2D Neumann Laplacian.
- CEM43 (Sapareto–Dewey): dCEM/dt = R<sup>(43 − T<sub>C</sub>)</sup>,
  R = 0.5 (T ≥ 43 °C), 0.25 (else).

## File layout

```
parameters.py        all physical / numerical constants (SI)
particles.py         ensemble construction (lognormal sizes, isotropic axes)
langevin_inner.py    Brown / Néel integrators, SAR estimators, shared inner_sar_*
bioheat.py           explicit Pennes (validation-grade only)
tissue.py            2D geometry, η(x,y), k_int(x,y), f_int step
outer_loop.py        SAR lookup, implicit Pennes solver, CEM43, run_treatment
lookup.py            inner-loop SAR table builder (3 × 5 × 5) + cross-section plots
validation.py        six analytic-limit tests (Brown autocorr, Langevin L(ξ),
                     Debye χ(ω), Pennes steady-state, Brown energy conservation,
                     Néel-LLG L(ξ) at K_u=0)
check_neel.py        three-check diagnostic for the Néel SAR magnitude
                     (loop vs power, K_u sweep, low-field poly-LRT)
run_main.py          end-to-end driver
plotter.py           final-figure generator
plots/               PDFs and .npz histories
```

## Running

Requires `numpy`, `scipy`, `matplotlib`. From the project root:

```
python validation.py --quick     # 38 s on a laptop; --full ~ 8-10 min
python lookup.py                 # ~17 min; produces lookup_data.npz and crosssections.pdf
python check_neel.py             # ~12 min; validates the Néel SAR (independent gate)
python run_main.py               # 6 s; produces treatment_data.npz
python plotter.py                # 2 s; produces treatment.pdf
```

`lookup_data.npz` is the only file `run_main.py` depends on, so the
outer-loop pipeline can be re-run cheaply after editing parameters
without rebuilding the table.

## Validation

`validation.py` runs six analytic-limit tests. Pass-margin targets are
mode-aware (looser by ~3× in `--quick` to absorb the reduced statistics):

| Test | Quantity | --full | --quick |
|---|---|---|---|
| 1   | Brown τ<sub>B</sub> fit error | <5 % | <12 % |
| 2   | static-field ⟨n<sub>z</sub>⟩ vs L(ξ) | <0.03 | <0.03 |
| 3a  | χ′(ω) vs Debye | <0.03 | <0.03 |
| 3b  | χ″(ω) vs Debye | <0.03 | <0.04 |
| 3c  | χ″ tail vs 1/(ωτ) | <10 % | <10 % |
| 4   | Pennes T<sub>ss</sub> | <100 mK | <100 mK |
| 5   | Brown SAR loop vs power | <10 % | <10 % |
| 5b  | Néel-LLG L(ξ) at K<sub>u</sub>=0 abs error | <0.03 | <0.03 |
| 5b  | Néel-LLG L(ξ) at K<sub>u</sub>=0 rel error | <5 % | <10 % |

`check_neel.py` adds three independent checks on the production Néel
SAR (with anisotropy):

| Check | Quantity | Gate |
|---|---|---|
| A | SAR<sub>loop</sub> vs SAR<sub>power</sub> | <1 % |
| B | SAR(K<sub>u</sub>) over {0, 5, 10, 20} kJ/m³ | single peak |
| C | SAR<sub>sim</sub> vs polydisperse Debye-LRT at H<sub>0</sub>=1.5 kA/m | <30 % |

Last measured: A = 0.00 %, B peak at 10 kJ/m³, C = 7.7 %.

## End-to-end result (default parameters)

C<sub>MNP</sub> = 1 kg/m³, 30-min treatment, f = 200 kHz, H<sub>0</sub> = 15 kA/m:

- T<sub>avg</sub> = T<sub>max</sub> = 43.94 °C (crosses 43 °C at ~16 min)
- max CEM43 = 26 equivalent minutes at 43 °C (moderate hyperthermia,
  necrosis threshold = 240)
- ⟨f<sub>int</sub>⟩<sub>cell</sub> saturates at 1.00 by ~10 min
- wall time: 6 s

Increasing C<sub>MNP</sub> to 5 kg/m³ moves the simulation into the
ablative regime (T<sub>ss</sub> ~ 76 °C, CEM43 ~ 5 × 10¹⁰); see commit
`4ff674c` for that run.

## Known limitations

- **Néel-vs-T noise.** SAR<sub>Néel</sub> at 500 particles × 5 cycles has
  ~10 % point-to-point T-noise because the lognormal d-distribution puts
  only a few dozen particles near the d ≈ 18 nm Debye peak. The
  qualitative story (Néel > Brown at every η in our grid) is robust,
  but tightening the absolute trend requires ~3× more particles
  (~50 min). Outside the table the `SARLookup.query` clips inputs to
  the table support — without that clip, linear extrapolation past
  T = 50 °C drives a positive-feedback runaway (T → 10⁶ °C).
- **Spatial T is uniform.** On a 100 µm patch the thermal diffusion
  length over 1 s is ~370 µm, so T(x,y) equilibrates within a single
  outer step. T<sub>avg</sub> = T<sub>max</sub> to 5 decimals. Spatial
  structure of interest sits in f<sub>int</sub>(x,y,t), SAR(x,y,t), and
  Q(x,y,t). A ≥1 mm patch (or reduced ω<sub>b</sub>) is needed to study
  spatial temperature heterogeneity.
- **Uniform C<sub>MNP</sub>.** The simulation assumes C<sub>MNP</sub> is
  spatially uniform; transport of MNPs from the vessel into ECM and
  cells is not modelled — only the per-pixel f<sub>int</sub> (the
  fraction of locally-present MNPs that have been internalized).
- **Lookup over (η, f<sub>int</sub>, T) only.** Particle size, anisotropy,
  M<sub>s</sub>, and AC drive (f, H<sub>0</sub>) are baked into the
  table at build time. Changing any of these requires rebuilding
  `lookup_data.npz`.
