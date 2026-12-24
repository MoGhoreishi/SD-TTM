"""Identifiability analysis (paper Sections 4.5 and 5.2, Table 5, Figs. 5 and 6).

Behavioral ensemble: Latin hypercube samples with J <= c * J* (c = 1.10, 1.25, 1.50).
Profiles: each quantity is fixed on a logarithmic grid and J is minimized over the
remaining parameters from three starting points per grid value; ranges are read where
the profile crosses the behavioral threshold 1.25 J*.
"""
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from common import BLUE, DARK, FIGURES, GREY, ORANGE, RESULTS, SYMBOL, load_json, save_json, style
from sdttm.model import BOUNDS, FREE, PRIOR
from sdttm.objective import J_of

CAL = load_json('calibration.json')
J_STAR = CAL['J_star']
REP = CAL['representative']
KC, KA = CAL['representative_kappa']['kappa_c'], CAL['representative_kappa']['kappa_a']
LOGB = {k: (np.log(BOUNDS[k][0]), np.log(BOUNDS[k][1])) for k in FREE}
KAPPA_BOUNDS = {'kappa_c': (np.log(1e-3), np.log(10.0)), 'kappa_a': (np.log(1e-4), np.log(10.0))}
THRESHOLD = 1.25
GRIDS = {'k_c': np.logspace(-2, np.log10(50), 25), 'k_a': np.logspace(np.log10(2e-3), np.log10(50), 25),
         'alpha2': np.logspace(-1, 1, 17), 'delta2': np.logspace(-1, 1, 17),
         'kappa_c': np.logspace(-1, np.log10(1.5), 25), 'kappa_a': np.logspace(-2, np.log10(0.3), 25)}
QUANTITIES = ['k_c', 'k_a', 'alpha2', 'delta2', 'kappa_c', 'kappa_a']


def clip(name, v):
    lo, hi = BOUNDS[name]
    return float(min(max(v, lo), hi))


def ensemble_stats(X, Js, c):
    sel = Js <= c * J_STAR
    kc, ka, a2, d2 = np.exp(X[sel]).T
    vals = {'k_c': kc, 'k_a': ka, 'alpha2': a2, 'delta2': d2, 'kappa_c': kc * a2 / d2, 'kappa_a': ka * a2 / d2}
    out = {'threshold': c, 'n': int(sel.sum())}
    for k, v in vals.items():
        p5, p50, p95 = np.percentile(v, [5, 50, 95])
        out[k] = {'p5': float(p5), 'median': float(p50), 'p95': float(p95), 'width_decades': float(np.log10(p95 / p5))}
    return out


def _minimize(f, starts, bounds):
    best = np.inf
    for x0 in starts:
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        r1 = minimize(f, x0, method='Powell', bounds=bounds)
        r2 = minimize(f, r1.x, method='L-BFGS-B', bounds=bounds)
        best = min(best, r1.fun, r2.fun)
    return float(best)


def profile_value(args):
    q, v = args
    if q in FREE:
        free = [k for k in FREE if k != q]
        bounds = [LOGB[k] for k in free]

        def f(x):
            return J_of(dict(PRIOR, **{q: v}, **dict(zip(free, np.exp(x)))))

        d = dict(REP)
        d[q] = v
        if q == 'k_c':
            d['alpha2'] = clip('alpha2', KC * d['delta2'] / v)
            d['k_a'] = clip('k_a', KA * d['delta2'] / d['alpha2'])
        elif q == 'k_a':
            d['alpha2'] = clip('alpha2', KA * d['delta2'] / v)
            d['k_c'] = clip('k_c', KC * d['delta2'] / d['alpha2'])
        elif q == 'alpha2':
            d['k_c'] = clip('k_c', KC * d['delta2'] / v)
            d['k_a'] = clip('k_a', KA * d['delta2'] / v)
        else:
            d['k_c'] = clip('k_c', KC * v / d['alpha2'])
            d['k_a'] = clip('k_a', KA * v / d['alpha2'])
        starts = [np.log([REP[k] for k in free]), np.log([d[k] for k in free]),
                  np.array([np.mean(LOGB[k]) for k in free])]
    else:
        other = 'kappa_a' if q == 'kappa_c' else 'kappa_c'
        free = ['alpha2', 'delta2', other]
        bounds = [LOGB['alpha2'], LOGB['delta2'], KAPPA_BOUNDS[other]]

        def f(x):
            a2, d2, ko = np.exp(x)
            kap = {q: v, other: ko}
            return J_of(dict(PRIOR, alpha2=a2, delta2=d2, k_c=kap['kappa_c'] * d2 / a2,
                             k_a=kap['kappa_a'] * d2 / a2))

        k_other = KA if other == 'kappa_a' else KC
        starts = [np.log([REP['alpha2'], REP['delta2'], k_other]), np.log([1.0, 3.0, k_other]),
                  np.log([0.3, 1.0, k_other])]
    return _minimize(f, starts, bounds)


def crossings(grid, ratio, level=THRESHOLD):
    """Values where the profile crosses `level` (linear interpolation in log10)."""
    lg = np.log10(grid)
    lower = upper = None
    i_min = int(np.argmin(ratio))
    for i in range(i_min, 0, -1):
        if ratio[i - 1] > level >= ratio[i]:
            lower = 10 ** np.interp(level, [ratio[i], ratio[i - 1]], [lg[i], lg[i - 1]])
            break
    for i in range(i_min, len(grid) - 1):
        if ratio[i + 1] > level >= ratio[i]:
            upper = 10 ** np.interp(level, [ratio[i], ratio[i + 1]], [lg[i], lg[i + 1]])
            break
    flat = lg[ratio <= 1.01]
    return lower, upper, float(flat.max() - flat.min()) if flat.size else 0.0


def main():
    lhs = np.load(RESULTS / 'lhs_samples.npz')
    X, Js = lhs['x_log'], lhs['J']
    ens = {str(c): ensemble_stats(X, Js, c) for c in (1.10, 1.25, 1.50)}
    for c, e in ens.items():
        print(f"threshold {c}: n = {e['n']}; kappa_c {e['kappa_c']['p5']:.3f}-{e['kappa_c']['p95']:.3f}; "
              f"kappa_a {e['kappa_a']['p5']:.4f}-{e['kappa_a']['p95']:.4f}")

    tasks = [(q, float(v)) for q in QUANTITIES for v in GRIDS[q]]
    with Pool(2) as pool:
        vals = pool.map(profile_value, tasks, chunksize=1)
    profiles = {}
    k = 0
    for q in QUANTITIES:
        n = len(GRIDS[q])
        ratio = np.array(vals[k:k + n]) / J_STAR
        k += n
        lower, upper, flat = crossings(GRIDS[q], ratio)
        profiles[q] = {'grid': GRIDS[q].tolist(), 'J_over_Jstar': ratio.tolist(),
                       'lower_at_threshold': lower, 'upper_at_threshold': upper, 'flat_width_decades': flat}
        print(f'profile {q:8s}: range at {THRESHOLD}J* = {lower} - {upper}; flat over {flat:.2f} decades')
    save_json({'J_star': J_STAR, 'ensembles': ens, 'profiles': profiles}, 'identifiability.json')

    # Table 5
    e = ens['1.25']
    rows = ['quantity,representative,median,p5,p95,width_decades,profile_lower,profile_upper']
    rep_vals = dict(REP, kappa_c=KC, kappa_a=KA)
    for q in QUANTITIES:
        pr = profiles[q]
        rows.append(f"{q},{rep_vals[q]:.4g},{e[q]['median']:.4g},{e[q]['p5']:.4g},{e[q]['p95']:.4g},"
                    f"{e[q]['width_decades']:.2f},{pr['lower_at_threshold'] or ''},{pr['upper_at_threshold'] or ''}")
    (RESULTS / 'table5_identifiability.csv').write_text('\n'.join(rows) + '\n')

    plot_ensemble(X, Js)
    plot_profiles(profiles, rep_vals)


def plot_ensemble(X, Js):
    plt = style()
    sel = Js <= THRESHOLD * J_STAR
    P = np.exp(X)
    kc_all, ka_all, a2_all, d2_all = P.T
    kap_c_all, kap_a_all = kc_all * a2_all / d2_all, ka_all * a2_all / d2_all
    norm = []
    for j, k in enumerate(FREE):
        norm.append((X[sel, j] - LOGB[k][0]) / (LOGB[k][1] - LOGB[k][0]))
    for v_all in (kap_c_all, kap_a_all):
        lv = np.log(v_all)
        norm.append((lv[sel] - lv.min()) / (lv.max() - lv.min()))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    bp = a.boxplot(norm, patch_artist=True, widths=0.55, medianprops={'color': DARK},
                   flierprops={'marker': 'o', 'markersize': 2.5, 'markeredgecolor': GREY})
    for i, box in enumerate(bp['boxes']):
        box.set_facecolor(ORANGE if i >= 4 else BLUE)
        box.set_alpha(0.75)
    a.set_xticks(range(1, 7))
    a.set_xticklabels([SYMBOL[q] for q in QUANTITIES])
    a.set_ylabel('Normalized value (log scale)')
    a.set_title(f'(a) Behavioral parameter sets (n = {int(sel.sum())})')
    every = slice(None, None, 40)
    b.scatter(a2_all[every] / d2_all[every], kc_all[every], s=2, color='#e2e8f0', rasterized=True)
    sc = b.scatter(a2_all[sel] / d2_all[sel], kc_all[sel], s=9, c=Js[sel] / J_STAR, cmap='viridis',
                   vmin=1.0, vmax=THRESHOLD)
    xx = np.logspace(-3, 2, 50)
    b.plot(xx, KC / xx, '--', color=ORANGE, lw=1.2, label=rf'$\kappa_c$ = {KC:.3f}')
    b.set_xscale('log')
    b.set_yscale('log')
    b.set_xlim(1e-2, 1e2)
    b.set_ylim(1e-3, 50)
    b.set_xlabel(r'$\alpha_2/\delta_2$')
    b.set_ylabel(r'$k_c$')
    b.set_title('(b) Ridge of behavioral sets')
    b.legend(loc='upper right', frameon=False)
    fig.colorbar(sc, ax=b, label=r'$J/J^*$')
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig5_identifiability.png')


def plot_profiles(profiles, rep_vals):
    plt = style()
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6), sharey=True)
    for ax, q, lab in zip(axes.flat, QUANTITIES, 'abcdef'):
        pr = profiles[q]
        color = ORANGE if q.startswith('kappa') else DARK
        ax.plot(pr['grid'], np.minimum(pr['J_over_Jstar'], 2.6), 'o-', ms=3, lw=1.1, color=color)
        ax.axhline(THRESHOLD, ls='--', color=ORANGE, lw=1)
        ax.axvline(rep_vals[q], ls=':', color=GREY, lw=1)
        ax.set_xscale('log')
        ax.set_title(f'({lab}) {SYMBOL[q]}')
        ax.set_ylim(0.95, 2.65)
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$J/J^*$')
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig6_profiles.png')


if __name__ == '__main__':
    main()
