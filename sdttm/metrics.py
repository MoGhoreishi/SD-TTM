"""Goodness-of-fit statistics."""
import numpy as np


def rmse(sim, obs):
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    return float(np.sqrt(np.mean((sim - obs) ** 2)))


def nse(sim, obs):
    """Nash-Sutcliffe efficiency."""
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    return float(1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))


def pbias(sim, obs):
    """Percent bias, 100 * sum(sim - obs) / sum(obs); negative values mean underestimation."""
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    return float(100 * np.sum(sim - obs) / np.sum(obs))


def theil(sim, obs):
    """Theil's inequality proportions (bias U_M, variance U_S, covariance U_C) of the MSE."""
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    mse = np.mean((sim - obs) ** 2)
    s_s, s_o = sim.std(), obs.std()
    r = np.corrcoef(sim, obs)[0, 1] if s_s > 0 and s_o > 0 else 0.0
    um = (sim.mean() - obs.mean()) ** 2 / mse
    us = (s_s - s_o) ** 2 / mse
    uc = 2 * (1 - r) * s_s * s_o / mse
    return {'U_M': float(um), 'U_S': float(us), 'U_C': float(uc), 'r': float(r)}


def all_metrics(sim, obs):
    out = {'RMSE': rmse(sim, obs), 'NSE': nse(sim, obs), 'PBIAS': pbias(sim, obs)}
    out.update(theil(sim, obs))
    return out
