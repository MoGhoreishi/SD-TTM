"""Calibration against the ABM-TTM trajectories (paper Sections 4.4-4.5 and 5.2).

1. Global exploration: Latin hypercube sample of the four calibrated parameters,
   log-uniform within their bounds, evaluated with the objective function J (Eq. 12).
2. Local refinement: the 20 best samples and the initial parameter set are refined with
   Powell's method followed by L-BFGS-B in log-parameter space; the best value is J*.
3. Bounds check: J along the ridge of best fit for delta2 beyond its upper bound, and a
   direct calibration of the quasi-steady-state (QSS) limit (delta2 -> infinity).
4. Representative parameter set: alpha2 fixed at its initial value (2.0) and k_c, k_a
   and delta2 calibrated. The set used for all reported simulations is stored in
   sdttm.model.REPRESENTATIVE; this step recalibrates it for verification.

The Latin hypercube sample (about 6 minutes on two cores) is stored in
results/lhs_samples.npz and reused on later runs; use --recompute to regenerate it.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from common import LHS_SEED, LHS_SIZE, RESULTS, save_json
from sdttm.model import BOUNDS, FREE, PRIOR, REPRESENTATIVE
from sdttm.objective import J, J_of, J_qss, params_from

LO = np.log([BOUNDS[k][0] for k in FREE])
HI = np.log([BOUNDS[k][1] for k in FREE])
POWELL = {'xtol': 1e-8, 'ftol': 1e-12, 'maxfev': 40000}
LBFGSB = {'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 5000}
NM_OPTS = {'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 6000, 'maxfev': 12000}


def latin_hypercube():
    u = qmc.LatinHypercube(d=len(FREE), seed=LHS_SEED).random(LHS_SIZE)
    return LO + u * (HI - LO)


def refine(f, x0, bounds):
    """Powell's method followed by L-BFGS-B; returns the better result."""
    r1 = minimize(f, x0, method='Powell', bounds=bounds, options=POWELL)
    r2 = minimize(f, r1.x, method='L-BFGS-B', bounds=bounds, options=LBFGSB)
    best = r2 if r2.fun <= r1.fun else r1
    return np.asarray(best.x), float(best.fun)


def local_opt(x0):
    x, f = refine(J, x0, list(zip(LO, HI)))
    return x.tolist(), f


def ridge_point(delta2, kappa_c, kappa_a):
    names = ['k_c', 'k_a', 'alpha2']
    fixed = {'delta2': delta2}
    x0 = np.log([kappa_c * delta2 / 2.0, kappa_a * delta2 / 2.0, 2.0])
    r = minimize(lambda x: J_of(params_from(x, fixed, names)), x0, method='Nelder-Mead', options=NM_OPTS)
    return float(r.fun)


def calibrate_qss(kappa_c0, kappa_a0, base=None):
    base = dict(PRIOR, **(base or {}))
    r = minimize(lambda x: J_qss(dict(base, kappa_c=np.exp(x[0]), kappa_a=np.exp(x[1]))),
                 np.log([kappa_c0, kappa_a0]), method='Nelder-Mead', options=NM_OPTS)
    return float(np.exp(r.x[0])), float(np.exp(r.x[1])), float(r.fun)


def lhs_sample():
    path = RESULTS / 'lhs_samples.npz'
    if path.exists() and '--recompute' not in sys.argv:
        d = np.load(path)
        if int(d['seed']) == LHS_SEED and len(d['J']) == LHS_SIZE:
            print('Reusing the stored Latin hypercube sample (use --recompute to regenerate it)')
            return d['x_log'], d['J']
    t0 = time.time()
    X = latin_hypercube()
    with Pool(2) as pool:
        Js = np.array(pool.map(J, list(X), chunksize=500))
    np.savez_compressed(path, x_log=X, J=Js, names=np.array(FREE), seed=LHS_SEED)
    print(f'Latin hypercube: {len(X)} samples evaluated in {time.time() - t0:.0f} s')
    return X, Js


def main():
    t0 = time.time()
    X, Js = lhs_sample()
    print(f'Best sample: J = {Js.min():.4f}')

    starts = [X[i] for i in np.argsort(Js)[:20]] + [np.log([PRIOR[k] for k in FREE])]
    with Pool(2) as pool:
        local = pool.map(local_opt, starts)
    Jloc = np.array([f for _, f in local])
    J_star = float(Jloc.min())
    x_star = np.array(local[int(Jloc.argmin())][0])
    p_star = dict(zip(FREE, np.exp(x_star).tolist()))
    n_conv = int(np.sum(Jloc <= J_star * 1.001))
    print(f'Local optimization: J* = {J_star:.4f}; {n_conv} of {len(starts)} starts within 0.1% of J*')

    kappa_c = p_star['k_c'] * p_star['alpha2'] / p_star['delta2']
    kappa_a = p_star['k_a'] * p_star['alpha2'] / p_star['delta2']
    ridge = {str(d2): ridge_point(d2, kappa_c, kappa_a) for d2 in (3.0, 10.0, 30.0, 100.0)}
    qc, qa, Jq = calibrate_qss(kappa_c, kappa_a)
    print('J along the ridge for delta2 = 3, 10, 30, 100:', [round(v, 3) for v in ridge.values()])
    print(f'QSS limit: kappa_c = {qc:.4f}, kappa_a = {qa:.5f}, J = {Jq:.4f} '
          f'({100 * (Jq / J_star - 1):.1f}% relative to J*)')

    # Representative set: alpha2 fixed at 2.0; k_c, k_a and delta2 calibrated
    names = ['k_c', 'k_a', 'delta2']
    fixed = {'alpha2': 2.0}
    x0 = np.log([p_star['k_c'] * p_star['alpha2'] / 2.0, p_star['k_a'] * p_star['alpha2'] / 2.0,
                 p_star['delta2']])
    bounds = [(np.log(BOUNDS[k][0]), np.log(BOUNDS[k][1])) for k in names]
    x_rep, J_recal = refine(lambda x: J_of(params_from(x, fixed, names)), x0, bounds)
    recal = dict(zip(names, np.exp(x_rep).tolist()), alpha2=2.0)
    J_rep = J_of(dict(PRIOR, **REPRESENTATIVE))
    print('Recalibrated representative set:', {k: round(v, 4) for k, v in recal.items()}, f'J = {J_recal:.6f}')
    print('Representative set used in the paper:', REPRESENTATIVE,
          f'J = {J_rep:.6f} ({100 * (J_rep / J_star - 1):.3f}% above J*)')

    save_json({'lhs': {'seed': LHS_SEED, 'size': LHS_SIZE, 'best_J': float(Js.min())},
               'local_optimization': {'J': Jloc.tolist(), 'n_within_0.1pct': n_conv, 'n_starts': len(starts)},
               'J_star': J_star, 'best_parameters': p_star,
               'kappa_at_best': {'kappa_c': kappa_c, 'kappa_a': kappa_a},
               'ridge_delta2': ridge,
               'qss_limit': {'kappa_c': qc, 'kappa_a': qa, 'J': Jq},
               'representative_recalibrated': recal, 'representative_recalibrated_J': J_recal,
               'representative': REPRESENTATIVE, 'representative_J': J_rep,
               'representative_kappa': {'kappa_c': REPRESENTATIVE['k_c'] * 2.0 / REPRESENTATIVE['delta2'],
                                        'kappa_a': REPRESENTATIVE['k_a'] * 2.0 / REPRESENTATIVE['delta2']},
               'seconds': time.time() - t0}, 'calibration.json')


if __name__ == '__main__':
    main()
