"""Parameter screening (paper Section 4.2, Fig. 4).

Composite scaled sensitivities (CSS; Hill and Tiedeman, 2007) of the ten calibration
targets (normalized Action and Contemplation fractions in 2001-2021) to every parameter,
computed by central finite differences (+/-1%) at the initial parameter values, and the
correlation matrix of the five informative parameters.
"""
import numpy as np

from common import BLUE, DARK, FIGURES, GREY, ORANGE, SYMBOL, save_json, style
from sdttm.model import PRIOR, snapshots
from sdttm.objective import S_CONT, S_FP

PARAMS = ['k_c', 'k_a', 'alpha2', 'delta2', 'F0', 'gamma1', 'gamma2', 'alpha1', 'delta1', 'beta2',
          'delta3', 'theta_fp', 'theta_gov', 'gov_threshold']
CALIBRATED = ['k_c', 'k_a', 'alpha2', 'delta2']
INFORMATIVE = ['alpha2', 'delta2', 'F0', 'k_a', 'k_c']
H = 0.01


def targets(p):
    fp, co = snapshots(p)
    return np.r_[fp / S_FP, co / S_CONT]


def main():
    dss = {}
    for name in PARAMS:
        up, dn = dict(PRIOR), dict(PRIOR)
        up[name] *= 1 + H
        dn[name] *= 1 - H
        dss[name] = (targets(up) - targets(dn)) / (2 * H)      # (dy/db) * b
    css = {n: float(np.sqrt(np.mean(dss[n] ** 2))) for n in PARAMS}

    X = np.column_stack([dss[n] for n in INFORMATIVE])
    cov = np.linalg.inv(X.T @ X)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    save_json({'css': css, 'correlation_parameters': INFORMATIVE, 'correlation': corr.tolist()},
              'screening.json')
    for n in PARAMS:
        print(f'CSS {n:14s} {css[n]:.4g}')

    plt = style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.6, 1]})
    names = [n for n in PARAMS if css[n] > 0]
    vals = [css[n] for n in names]
    cols = [BLUE if n in CALIBRATED else ORANGE if n == 'F0' else GREY for n in names]
    a.bar(range(len(names)), vals, color=cols)
    a.set_yscale('log')
    a.set_xticks(range(len(names)))
    a.set_xticklabels([SYMBOL[n] for n in names])
    a.set_ylabel('Composite scaled sensitivity')
    a.set_title('(a) Composite scaled sensitivity')
    zero = [SYMBOL[n] for n in PARAMS if css[n] == 0]
    a.text(0.98, 0.95, 'CSS = 0: ' + ', '.join(zero), transform=a.transAxes, ha='right', va='top', fontsize=7)
    im = b.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    labels = [SYMBOL[n] for n in INFORMATIVE]
    b.set_xticks(range(5))
    b.set_xticklabels(labels)
    b.set_yticks(range(5))
    b.set_yticklabels(labels)
    for i in range(5):
        for j in range(5):
            b.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center', fontsize=7,
                   color='white' if abs(corr[i, j]) > 0.7 else DARK)
    b.set_title('(b) Parameter correlation')
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.04)
    fig.savefig(FIGURES / 'fig4_screening.png')


if __name__ == '__main__':
    main()
