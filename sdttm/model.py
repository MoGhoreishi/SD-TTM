"""SD-TTM: a stage-based system dynamics model of household flood adaptation.

The model follows the Transtheoretical Model (TTM): households move from
Precontemplation to Contemplation and from Contemplation to Action
(flood-proofing). Stage transitions are driven by household flood awareness,
which accumulates with an effective flood signal and decays over time. A
government subsystem (awareness and artificial ice-jam breakage capacity)
feeds back on the flood signal. The time unit is one 5-year period:
t = 0 is 1996 (initial state) and t = 1, ..., 5 are 2001, 2006, 2011, 2016
and 2021.

Equations (see the accompanying paper, Eqs. 2-9):

    flood   = max[0, F0 + (W(t) - W_min) - gamma1*S_fp - gamma2*S_ab]
    dS_ind  = alpha2*flood - delta2*S_ind
    dpre    = -k_c*S_ind*pre
    dcont   =  k_c*S_ind*pre - k_a*S_ind*cont
    S_fp    = 1 - pre - cont
    dS_gov  = alpha1*flood - delta1*S_gov
    dS_ab   = beta2*S_gov + gov_exog - delta3*S_ab
    risk    = max[0, B(t)*(1 - theta_fp*S_fp - theta_gov*S_ab)]
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import odeint

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'

N_HOUSEHOLDS = 7111
YEARS = np.array([2001, 2006, 2011, 2016, 2021])
T_MAX = 5
T_OUT = [1, 2, 3, 4, 5]

_inputs = pd.read_csv(DATA_DIR / 'exogenous_inputs.csv')
W_LEVELS = _inputs['water_level_m'].tolist()          # m a.s.l., constant within each period
B_BASE = _inputs['baseline_damage_cad'].to_numpy(float)  # CAD/yr, no adaptation
W_MIN = 247.55

# Damage reduction if every household were flood-proofed (2001 GIS data)
THETA_FP = (5949100 - 3775200) / 5949100               # 0.3654
THETA_GOV = 0.30

# Initial parameter values (rates per 5-year period)
PRIOR = {'alpha1': 0.50, 'delta1': 2.00, 'alpha2': 2.00, 'delta2': 3.15, 'k_c': 0.49, 'k_a': 0.29,
         'beta2': 0.10, 'delta3': 1.50, 'gamma1': 0.10, 'gamma2': 0.05, 'F0': 0.50,
         'theta_fp': THETA_FP, 'theta_gov': THETA_GOV, 'gov_threshold': 0.30, 'gov_exog': 0.0}

# Calibrated parameters and their search bounds (log-uniform)
FREE = ['k_c', 'k_a', 'alpha2', 'delta2']
BOUNDS = {'k_c': (1e-3, 50.0), 'k_a': (1e-3, 50.0), 'alpha2': (0.1, 10.0), 'delta2': (0.1, 10.0)}

# Representative calibrated parameter set used for all simulations reported in the paper:
# alpha2 fixed at its initial value; delta2 at its upper bound.
REPRESENTATIVE = {'k_c': 1.8534, 'k_a': 0.32717, 'alpha2': 2.0, 'delta2': 10.0}


def load_reference():
    """ABM-TTM baseline (S0) trajectories used as the calibration reference."""
    ref = pd.read_csv(DATA_DIR / 'abm_reference_S0.csv')
    ref['fp_f'] = ref['action'] / N_HOUSEHOLDS
    ref['cont_f'] = ref['contemplation'] / N_HOUSEHOLDS
    ref['pre_f'] = ref['precontemplation'] / N_HOUSEHOLDS
    ref['newly'] = ref['action'].diff().fillna(ref['action'].iloc[0])
    return ref


def water_level(t):
    """Channel-mouth water level, held constant within each 5-year period."""
    return W_LEVELS[int(np.clip(np.floor(t), 0, 4))]


def flood_signal(t, S_fp, S_ab, p):
    raw = p['F0'] + (water_level(t) - W_MIN)
    return float(np.clip(raw - p['gamma1'] * S_fp - p['gamma2'] * S_ab, 0.0, None))


def odes(y, t, p):
    S_gov, S_ind, pre, cont, S_ab = [float(v) for v in y]
    S_gov = max(0.0, S_gov)
    S_ind = max(0.0, S_ind)
    pre = max(0.0, min(1.0, pre))
    cont = max(0.0, min(max(0.0, 1.0 - pre), cont))
    S_ab = max(0.0, S_ab)
    S_fp = max(0.0, 1.0 - pre - cont)
    fl = flood_signal(t, S_fp, S_ab, p)
    r_pc = p['k_c'] * S_ind * pre       # Precontemplation -> Contemplation
    r_ca = p['k_a'] * S_ind * cont      # Contemplation -> Action
    return [p['alpha1'] * fl - p['delta1'] * S_gov,
            p['alpha2'] * fl - p['delta2'] * S_ind,
            -r_pc,
            r_pc - r_ca,
            p['beta2'] * S_gov + p.get('gov_exog', 0.0) - p['delta3'] * S_ab]


def risk(t_period, S_fp, S_ab, p):
    """Expected annual damage at the end of period t_period (1..5)."""
    B = float(np.interp(t_period - 1, [0, 1, 2, 3, 4], B_BASE))
    return max(0.0, B * (1.0 - p['theta_fp'] * S_fp - p['theta_gov'] * S_ab))


def run(p, n_points=501):
    """Simulate 1996-2021 on a regular grid; returns trajectories and a table at 2001-2021."""
    t = np.linspace(0, T_MAX, n_points)
    sol = odeint(odes, [0, 0, 1, 0, 0], t, args=(p,), mxstep=20000)
    sol[:, [0, 1, 3, 4]] = np.clip(sol[:, [0, 1, 3, 4]], 0, None)
    sol[:, 2] = np.clip(sol[:, 2], 0, 1)
    S_fp = np.clip(1 - sol[:, 2] - sol[:, 3], 0, 1)
    fl = np.array([flood_signal(tt, S_fp[i], sol[i, 4], p) for i, tt in enumerate(t)])
    idx = [min(int(np.searchsorted(t, tc)), len(t) - 1) for tc in T_OUT]
    df = pd.DataFrame({'year': YEARS, 'S_gov': sol[idx, 0], 'S_ind': sol[idx, 1], 'pre_f': sol[idx, 2],
                       'cont_f': sol[idx, 3], 'fp_f': S_fp[idx], 'S_ab': sol[idx, 4]})
    df['action'] = df.fp_f * N_HOUSEHOLDS
    df['contemplation'] = df.cont_f * N_HOUSEHOLDS
    df['precontemplation'] = df.pre_f * N_HOUSEHOLDS
    df['newly'] = np.diff(np.r_[0, df.action.values])
    df['expected_damage'] = [risk(tc, df.fp_f[i], df.S_ab[i], p) for i, tc in enumerate(T_OUT)]
    return {'t': t, 'sol': sol, 'S_fp': S_fp, 'flood': fl, 'table': df}


def snapshots(p):
    """Fast evaluator used in calibration: integrates period by period so that the
    solver never steps across a change in W(t). Returns (S_fp, cont) at t = 1..5."""
    y = [0, 0, 1, 0, 0]
    out = []
    for k in range(5):
        s = odeint(odes, y, [k, k + 0.5, k + 1 - 1e-9], args=(p,), mxstep=20000)
        y = s[-1]
        out.append(y.copy())
    out = np.array(out)
    out[:, 2] = np.clip(out[:, 2], 0, 1)
    out[:, 3] = np.clip(out[:, 3], 0, None)
    return np.clip(1 - out[:, 2] - out[:, 3], 0, 1), out[:, 3]


# ---------------------------------------------------------------------------------------------
# Quasi-steady-state (QSS) limit: delta2 -> infinity, S_ind = (alpha2/delta2)*flood.
# Stage flows then depend only on kappa_c = k_c*alpha2/delta2 and kappa_a = k_a*alpha2/delta2.
# ---------------------------------------------------------------------------------------------
def odes_qss(y, t, p):
    S_gov, pre, cont, S_ab = [float(v) for v in y]
    S_gov = max(0.0, S_gov)
    pre = max(0.0, min(1.0, pre))
    cont = max(0.0, min(max(0.0, 1.0 - pre), cont))
    S_ab = max(0.0, S_ab)
    S_fp = max(0.0, 1.0 - pre - cont)
    fl = flood_signal(t, S_fp, S_ab, p)
    r_pc = p['kappa_c'] * fl * pre
    r_ca = p['kappa_a'] * fl * cont
    return [p['alpha1'] * fl - p['delta1'] * S_gov, -r_pc, r_pc - r_ca,
            p['beta2'] * S_gov + p.get('gov_exog', 0.0) - p['delta3'] * S_ab]


def snapshots_qss(p):
    y = [0, 1, 0, 0]
    out = []
    for k in range(5):
        s = odeint(odes_qss, y, [k, k + 0.5, k + 1 - 1e-9], args=(p,), mxstep=20000)
        y = s[-1]
        out.append(y.copy())
    out = np.array(out)
    out[:, 1] = np.clip(out[:, 1], 0, 1)
    out[:, 2] = np.clip(out[:, 2], 0, None)
    return np.clip(1 - out[:, 1] - out[:, 2], 0, 1), out[:, 2]
