# SD-TTM: a stage-based system dynamics model of household flood adaptation

SD-TTM is a system dynamics (SD) model of household flood-proofing based on the Transtheoretical Model (TTM) of behavior change. Households move from **Precontemplation** to **Contemplation** and from **Contemplation** to **Action** (flood-proofed). Stage transitions are driven by household flood awareness, which accumulates with an effective flood signal and fades over time. A government subsystem (awareness and artificial ice-jam breakage capacity) feeds back on the flood signal, and expected annual flood damage is computed from the share of flood-proofed households.

The model is calibrated over time (2001–2021) against the baseline scenario of an empirically grounded agent-based model of ice-jam flood risk in Fort McMurray, Canada (ABM-TTM; Ghoreishi et al., 2026). This repository contains the model, the calibration and identifiability analysis, the evaluation scripts, the input data and all results reported in:

> Ghoreishi, M., Lindenschmidt, K.-E. When is a system dynamics model enough? Calibrating a stage-based system dynamics model against an empirically grounded agent-based model of household flood adaptation. *Environmental Modelling & Software* (submitted).

## Repository structure

```
SD-TTM/
├── sdttm/                      Model package
│   ├── model.py                SD-TTM equations, simulation and quasi-steady-state limit
│   ├── objective.py            Objective function for over-time calibration (paper Eq. 12)
│   └── metrics.py              RMSE, NSE, PBIAS and Theil's inequality statistics
├── scripts/                    Analysis pipeline
│   ├── s01_screening.py        Parameter screening (CSS, correlations)       -> Fig. 4
│   ├── s02_calibration.py      Latin hypercube + multi-start calibration, bounds check,
│   │                           quasi-steady-state limit, representative parameter set
│   ├── s03_identifiability.py  Behavioral ensembles and profiles            -> Table 5, Figs. 5-6
│   ├── s04_evaluation.py       Goodness of fit, damage, robustness tests    -> Table 6, Fig. 7
│   └── run_all.py              Runs the four steps in order
├── data/                       Input data (see data/README.md)
├── results/                    Outputs of the pipeline (JSON, CSV, NPZ)
├── figures/                    Figures produced by the pipeline
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/MoGhoreishi/SD-TTM.git
cd SD-TTM
pip install -r requirements.txt
```

The results in this repository were produced with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0 and Matplotlib 3.11.

## Quick start

```python
from sdttm.model import PRIOR, REPRESENTATIVE, run

# Representative calibrated parameter set (rates per 5-year period):
# k_c = 1.8534, k_a = 0.32717, alpha2 = 2.0, delta2 = 10.0
p = dict(PRIOR, **REPRESENTATIVE)
print(run(p)['table'][['year', 'precontemplation', 'contemplation', 'action', 'expected_damage']].round(0))
```

Expected output:

| year | Precontemplation | Contemplation | Action | Expected damage (CAD/yr) |
|---:|---:|---:|---:|---:|
| 2001 | 6,019 | 1,076 | 16 | 5,936,464 |
| 2006 | 4,919 | 2,118 | 74 | 2,534,130 |
| 2011 | 4,015 | 2,931 | 165 | 2,199,904 |
| 2016 | 3,279 | 3,551 | 282 | 3,429,961 |
| 2021 | 1,866 | 4,553 | 692 | 4,285,916 |

## Reproducing the results

```bash
cd scripts
python run_all.py
```

The full pipeline takes about 20–30 minutes on a two-core computer. The Latin hypercube sample (200,000 parameter sets, fixed seed) is stored in `results/lhs_samples.npz` and reused on later runs; `python s02_calibration.py --recompute` regenerates it (about 6 minutes). Each step can also be run on its own, in order:

| Script | Paper | Main outputs |
|---|---|---|
| `s01_screening.py` | Sections 4.2 and 5.1, Fig. 4 | `results/screening.json`, `figures/fig4_screening.png` |
| `s02_calibration.py` | Sections 4.5 and 5.2 | `results/calibration.json`, `results/lhs_samples.npz` |
| `s03_identifiability.py` | Section 5.2, Table 5, Figs. 5 and 6 | `results/identifiability.json`, `results/table5_identifiability.csv`, `figures/fig5_identifiability.png`, `figures/fig6_profiles.png` |
| `s04_evaluation.py` | Sections 5.3 and 5.4, Table 6, Fig. 7 | `results/evaluation.json`, `results/table6_fit.csv`, `results/representative_trajectories.csv`, `figures/fig7_fit.png` |

Notes on reproducibility:

- All simulations reported in the paper use the representative parameter set stored in `sdttm/model.py` (`REPRESENTATIVE`). `s02_calibration.py` recalibrates this set for verification. Because the objective function is nearly flat along δ2 at its upper bound, the recalibrated values agree with the stored set to within 0.2%, and their objective function values to within 0.003%.
- The number of local optimizations that converge to within 0.1% of J* can differ by one or two between library versions; J* itself is reproduced.

## Model

The time unit is one 5-year period: *t* = 0 is 1996 (initial state) and *t* = 1, …, 5 are 2001, 2006, 2011, 2016 and 2021. Stage variables are fractions of the 7,111 households.

```
flood   = max[0, F0 + (W(t) − W_min) − γ1·S_fp − γ2·S_ab]
dS_ind  = α2·flood − δ2·S_ind
dpre    = −k_c·S_ind·pre
dcont   =  k_c·S_ind·pre − k_a·S_ind·cont
S_fp    = 1 − pre − cont
dS_gov  = α1·flood − δ1·S_gov
dS_ab   = β2·S_gov + gov_exog − δ3·S_ab
risk    = max[0, B(t)·(1 − θ_fp·S_fp − θ_gov·S_ab)]
```

Initial values: pre = 1; cont = S_fp = S_ind = S_gov = S_ab = 0.

### Parameters (rates per 5-year period)

| Symbol | Description | Value | Treatment |
|---|---|---:|---|
| k_c | Precontemplation-to-Contemplation coefficient | 1.8534 | calibrated, [0.001, 50] |
| k_a | Contemplation-to-Action coefficient | 0.32717 | calibrated, [0.001, 50] |
| α2 | Awareness formation per unit flood signal (m⁻¹) | 2.0 | calibrated, [0.1, 10]; fixed at 2.0 in the representative set |
| δ2 | Awareness decay rate | 10.0 | calibrated, [0.1, 10] (at the upper bound) |
| F0 | Residual flood signal (m) | 0.5 | fixed |
| γ1, γ2 | Flood-signal reduction per unit S_fp, S_ab (m) | 0.10, 0.05 | fixed |
| α1 | Government awareness formation (m⁻¹) | 0.50 | fixed |
| δ1 | Government awareness decay rate | 2.00 | fixed |
| β2 | Breakage-capacity build-up per unit S_gov | 0.10 | fixed |
| δ3 | Breakage-capacity decay rate | 1.50 | fixed |
| gov_exog | Exogenous breakage forcing | 0 | fixed (baseline scenario) |
| θ_fp | Damage reduction per unit S_fp | 0.3654 | fixed (GIS data) |
| θ_gov | Damage reduction per unit S_ab | 0.30 | fixed |
| W_min | Minimum channel-mouth water level (m a.s.l.) | 247.55 | fixed |

Only the effective transition rates κ_c = k_c·α2/δ2 (0.371) and κ_a = k_a·α2/δ2 (0.0654) are identifiable from the ABM trajectories. Any α2 gives the same stage trajectories if k_c and k_a are multiplied by 2.0/α2.

For implementations in other software (e.g., STELLA or Vensim) with years as the time unit, divide all rates by 5. With fourth-order Runge–Kutta integration, a time step of 1/128 period (or 1/32 year) reproduces the table above to within one household.

## Data

See `data/README.md`. The ABM-TTM reference trajectories are those of the baseline scenario S0 of Ghoreishi et al. (2026). The reference agent-based model, whose agent-level states were used for the mechanism diagnostics in Section 5.5 of the paper, is described in that study.

## Citation

If you use this code, please cite the paper above and this repository (see `CITATION.cff`).

Ghoreishi, M., Bellows, B., Lindenschmidt, K.-E., Aerts, J.C.J.H., 2026. Shielded but unprepared: quantifying the safe-development paradox in ice-jam flood risk management. *Environmental Research Letters* 21, 194009.

## License

MIT License (see `LICENSE`).

## Contact

Mohammad Ghoreishi, Global Institute for Water Security, University of Saskatchewan (mohammad.ghoreishi@usask.ca).
