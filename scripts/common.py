"""Shared paths, plotting style and helpers for the analysis scripts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# Fixed seed of the Latin hypercube sample (reproduces the results reported in the paper)
LHS_SEED = 7
LHS_SIZE = 200_000

BLUE, ORANGE, GREY, DARK = '#2b6cb0', '#dd6b20', '#a0aec0', '#2d3748'
SYMBOL = {'k_c': r'$k_c$', 'k_a': r'$k_a$', 'alpha2': r'$\alpha_2$', 'delta2': r'$\delta_2$',
          'kappa_c': r'$\kappa_c$', 'kappa_a': r'$\kappa_a$', 'F0': r'$F_0$', 'gamma1': r'$\gamma_1$',
          'gamma2': r'$\gamma_2$', 'alpha1': r'$\alpha_1$', 'delta1': r'$\delta_1$', 'beta2': r'$\beta_2$',
          'delta3': r'$\delta_3$', 'theta_fp': r'$\theta_{fp}$', 'theta_gov': r'$\theta_{gov}$',
          'gov_threshold': 'threshold'}


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5,
                         'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 300, 'savefig.bbox': 'tight'})
    return plt


def save_json(obj, name):
    with open(RESULTS / name, 'w') as f:
        json.dump(obj, f, indent=2)


def load_json(name):
    with open(RESULTS / name) as f:
        return json.load(f)
