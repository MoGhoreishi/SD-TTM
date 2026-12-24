# Data

| File | Content | Source |
|---|---|---|
| `abm_reference_S0.csv` | Numbers of households in Precontemplation, Contemplation and Action, and total expected annual damage (CAD/yr), in 2001, 2006, 2011, 2016 and 2021 | Baseline scenario S0 of the ABM-TTM (Ghoreishi et al., 2026); the 2021 values are those of the converged model endpoint |
| `exogenous_inputs.csv` | Channel-mouth water level W (m a.s.l.) and baseline expected damage without adaptation B (CAD/yr) for each 5-year period | W from RIVICE simulations (Lindenschmidt, 2017, 2020); B is the sum of the no-adaptation expected annual damage over the 7,111 residential building cells |

Notes:

- W is constant within each period. B is used for the expected damage at the end of each period.
- The damage reduction factor of flood-proofing is θ_fp = (5,949,100 − 3,775,200) / 5,949,100 = 0.3654, where 3,775,200 CAD/yr is the 2001 expected damage if every household were flood-proofed.
- Calibration targets are the Action and Contemplation trajectories; Precontemplation follows from them, and expected damage is used for evaluation only.

References

- Ghoreishi, M., Bellows, B., Lindenschmidt, K.-E., Aerts, J.C.J.H., 2026. Shielded but unprepared: quantifying the safe-development paradox in ice-jam flood risk management. Environmental Research Letters 21, 194009.
- Lindenschmidt, K.-E., 2017. RIVICE—A non-proprietary, open-source, one-dimensional river-ice model. Water 9, 314.
- Lindenschmidt, K.-E., 2020. River Ice Processes and Ice Flood Forecasting: A Guide for Practitioners and Students. Springer, Cham.
