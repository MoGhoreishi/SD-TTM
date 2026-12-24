"""Evaluation of the calibrated model (paper Sections 4.6 and 5.3-5.4, Table 6, Fig. 7).

Use --plot-only to redraw Fig. 7 from the stored results.

Goodness of fit of the representative parameter set, Theil's decomposition, expected
damage (not used in calibration), 5-95% envelopes of the behavioral ensemble, and two
robustness tests: an unnormalized objective function and the residual flood signal F0.
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import BLUE, DARK, FIGURES, GREY, ORANGE, RESULTS, load_json, save_json, style
from sdttm.metrics import all_metrics, nse
from sdttm.model import B_BASE, BOUNDS, FREE, N_HOUSEHOLDS, PRIOR, YEARS, load_reference, run, snapshots_qss
from sdttm.objective import J_of, J_qss, params_from

CAL = load_json('calibration.json')
J_STAR = CAL['J_star']
REP = dict(PRIOR, **CAL['representative'])
REF = load_reference()
LO = np.log([BOUNDS[k][0] for k in FREE])
HI = np.log([BOUNDS[k][1] for k in FREE])
NM_OPTS = {'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 6000, 'maxfev': 12000}
VARIABLES = [('action', 'action', 'Action (households)'),
             ('contemplation', 'contemplation', 'Contemplation (households)'),
             ('precontemplation', 'precontemplation', 'Precontemplation (households)'),
             ('newly', 'newly', 'Newly adapted per period (households)'),
             ('expected_damage', 'expected_damage_cad', 'Expected damage (CAD)')]


def local_opt(task):
    x0, fixed, normalized = task
    f = lambda x: J_of(params_from(x, fixed), normalized=normalized)
    bounds = list(zip(LO, HI))
    r1 = minimize(f, x0, method='Powell', bounds=bounds, options={'xtol': 1e-8, 'ftol': 1e-12, 'maxfev': 40000})
    r2 = minimize(f, r1.x, method='L-BFGS-B', bounds=bounds,
                  options={'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 5000})
    best = r2 if r2.fun <= r1.fun else r1
    return np.asarray(best.x).tolist(), float(best.fun)


def best_of(starts, fixed=None, normalized=True):
    with Pool(2) as pool:
        res = pool.map(local_opt, [(x0, fixed or {}, normalized) for x0 in starts])
    i = int(np.argmin([f for _, f in res]))
    return np.array(res[i][0]), res[i][1]


def counts_qss(p):
    fp, co = snapshots_qss(p)
    return fp * N_HOUSEHOLDS, co * N_HOUSEHOLDS


def qss_sweep(F0):
    base = dict(PRIOR, F0=F0)
    scale = 0.55 / (F0 + 0.05)
    k0 = np.log([CAL['qss_limit']['kappa_c'] * scale, CAL['qss_limit']['kappa_a'] * scale])
    r = minimize(lambda x: J_qss(dict(base, kappa_c=np.exp(x[0]), kappa_a=np.exp(x[1]))), k0,
                 method='Nelder-Mead', options=NM_OPTS)
    p = dict(base, kappa_c=float(np.exp(r.x[0])), kappa_a=float(np.exp(r.x[1])))
    a, c = counts_qss(p)
    return {'F0': F0, 'J': float(r.fun), 'kappa_c': p['kappa_c'], 'kappa_a': p['kappa_a'],
            'NSE_action': nse(a, REF['action']), 'NSE_contemplation': nse(c, REF['contemplation'])}


def main():
    if '--plot-only' in sys.argv:
        env = dict(np.load(RESULTS / 'ensemble_envelopes.npz'))
        plot_fit(pd.read_csv(RESULTS / 'representative_trajectories.csv'), env)
        return
    out = {}
    rep_run = run(REP)
    tab = rep_run['table']
    fit = {name: all_metrics(tab[col].values, REF[rc].values) for col, rc, name in VARIABLES}
    out['fit'] = fit
    rows = ['variable,RMSE,NSE,PBIAS_percent,U_M,U_S,U_C']
    for name, m in fit.items():
        rows.append(f"{name},{m['RMSE']:.1f},{m['NSE']:.3f},{m['PBIAS']:.1f},{m['U_M']:.2f},{m['U_S']:.2f},{m['U_C']:.2f}")
        print(rows[-1])
    (RESULTS / 'table6_fit.csv').write_text('\n'.join(rows) + '\n')
    tab.round(4).to_csv(RESULTS / 'representative_trajectories.csv', index=False)

    # Expected damage
    fp21 = tab['fp_f'].iloc[-1]
    out['damage'] = {
        'relative_error_percent': (100 * (tab['expected_damage'].values / REF['expected_damage_cad'].values - 1)).tolist(),
        'sd_avoided_by_floodproofing_2021': float(B_BASE[-1] * REP['theta_fp'] * fp21),
        'abm_avoided_2021': float(B_BASE[-1] - REF['expected_damage_cad'].iloc[-1]),
        'max_S_ab': float(rep_run['sol'][:, 4].max())}
    print('Damage:', {k: (np.round(v, 1) if not isinstance(v, list) else np.round(v, 1).tolist())
                      for k, v in out['damage'].items()})

    # Behavioral ensemble envelopes
    lhs = np.load(RESULTS / 'lhs_samples.npz')
    sel = lhs['J'] <= 1.25 * J_STAR
    with Pool(2) as pool:
        tabs = pool.map(_table, [params_from(x) for x in lhs['x_log'][sel]])
    env = {}
    for col, _, _ in VARIABLES:
        arr = np.array([t[col] for t in tabs])
        env[col] = np.percentile(arr, [5, 95], axis=0)
    np.savez(RESULTS / 'ensemble_envelopes.npz', **env)

    # Robustness 1: unnormalized objective
    starts = [lhs['x_log'][i] for i in np.argsort(lhs['J'])[:20]] + [np.log([PRIOR[k] for k in FREE])]
    x_u, J_u = best_of(starts, normalized=False)
    t_u = run(params_from(x_u))['table']
    out['unnormalized_objective'] = {'parameters': dict(zip(FREE, np.exp(x_u).tolist())), 'J': J_u,
                                     'NSE_action': nse(t_u['action'], REF['action']),
                                     'NSE_contemplation': nse(t_u['contemplation'], REF['contemplation'])}
    print('Unnormalized objective:', {k: round(v, 2) for k, v in out['unnormalized_objective'].items()
                                      if k.startswith('NSE')})

    # Robustness 2: residual flood signal F0 (full model, recalibrated)
    f0 = {}
    for F0 in (0.25, 1.0):
        x_f, J_f = best_of(starts, fixed={'F0': F0})
        t_f = run(params_from(x_f, {'F0': F0}))['table']
        f0[str(F0)] = {'J_star': J_f, 'change_percent': 100 * (J_f / J_STAR - 1),
                       'NSE_action': nse(t_f['action'], REF['action']),
                       'NSE_contemplation': nse(t_f['contemplation'], REF['contemplation'])}
        print(f'F0 = {F0}: J* = {J_f:.4f} ({f0[str(F0)]["change_percent"]:+.1f}%)')
    out['F0_full_model'] = f0
    with Pool(2) as pool:
        sweep = pool.map(qss_sweep, [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
    out['F0_qss_sweep'] = sweep
    for s in sweep:
        print(f"QSS F0 = {s['F0']:7.2f}: J* = {s['J']:.3f}, NSE action = {s['NSE_action']:.2f}, "
              f"NSE contemplation = {s['NSE_contemplation']:.1f}")
    save_json(out, 'evaluation.json')
    plot_fit(tab, env)


def _table(p):
    return run(p, n_points=101)['table'][[c for c, _, _ in VARIABLES]].to_dict('list')


def plot_fit(tab, env):
    plt = style()
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.9))
    panels = [('action', 'action', '(a) Action'), ('contemplation', 'contemplation', '(b) Contemplation'),
              ('precontemplation', 'precontemplation', '(c) Precontemplation'),
              ('newly', 'newly', '(d) Newly adapted per period'),
              ('expected_damage', 'expected_damage_cad', '(e) Expected damage (not calibrated)')]
    for ax, (col, rc, title) in zip(axes.flat, panels):
        scale = 1e6 if col == 'expected_damage' else 1
        ax.fill_between(YEARS, env[col][0] / scale, env[col][1] / scale, color=BLUE, alpha=0.2, lw=0)
        ax.plot(YEARS, tab[col] / scale, '-', color=BLUE, lw=1.6, label='SD-TTM')
        ax.plot(YEARS, REF[rc] / scale, 's', color=DARK, ms=4.5, label='ABM-TTM')
        ax.set_title(title)
        ax.set_xticks(YEARS)
        ax.set_ylabel('Million CAD' if scale > 1 else 'Households')
    axes.flat[0].legend(frameon=False)
    ax = axes.flat[5]
    width = 0.35
    for i, (yr, row) in enumerate([(2006, 1), (2021, 4)]):
        for j, (src, vals) in enumerate([('ABM', REF.iloc[row]), ('SD', tab.iloc[row])]):
            x = i + (j - 0.5) * width
            bottom = 0
            for stage, color in [('precontemplation', GREY), ('contemplation', ORANGE), ('action', BLUE)]:
                ax.bar(x, vals[stage], width * 0.9, bottom=bottom, color=color,
                       label=stage.capitalize() if i == 0 and j == 0 else None)
                bottom += vals[stage]
            ax.text(x, bottom + 80, src, ha='center', fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['2006', '2021'])
    ax.set_ylim(0, 8000)
    ax.set_title('(f) Stage composition')
    ax.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3,
              handlelength=1.0, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig7_fit.png')


if __name__ == '__main__':
    main()
