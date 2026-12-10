import math

import numpy as np
import torch
from scipy import stats

from rsig_wgan.data import to_numpy
from rsig_wgan.discriminator_models import l2_dist


def cov(x, rowvar=False, bias=True, ddof=None, aweights=None):
    x = to_numpy(x)
    _, L, C = x.shape
    x = x.reshape(-1, L*C)
    return torch.from_numpy(np.cov(x, rowvar=False)).float()


def cov_diff(x_real, x_fake):
    cov_real, cov_fake = cov(x_real), cov(x_fake)
    return torch.norm(cov_real - cov_fake, p = 'fro')


def acf(x, lag, dim=(0, 1)):
    """
    Sample autocorrelation at lags 1..lag inclusive.
    """
    acf_list = list()
    x = x - x.mean((0, 1))
    std = torch.var(x, unbiased=False, dim=(0, 1))
    for i in range(1, lag + 1):
        y = x[:, i:] * x[:, :-i]
        acf_i = torch.mean(y, dim) / std
        acf_list.append(acf_i)
    if dim == (0, 1):
        return torch.stack(acf_list)
    else:
        return torch.cat(acf_list, 1)


def acf_diff(x_real, x_fake, lag, dim=(0, 1)):
    return l2_dist(acf(x_real, lag), acf(x_fake, lag))


def p_val_normaltest(x_fake, timestep):
    x_trunc = to_numpy(x_fake[:, timestep]).reshape(-1)
    return stats.shapiro(x_trunc)[1]


# ---------------------------------------------------------------------------
# Distributional metrics (referee 1, "new metrics")
#
# Cov and ACF are both second-moment statistics, so a generator can match them
# while getting the shape of the marginals badly wrong. The three metrics below
# look at the parts of the law those columns are blind to: tail weight, the
# volatility clustering of real returns, and -- where the true law is known --
# the actual distance to it.
# ---------------------------------------------------------------------------

#: processes whose paths are levels, so the stylised facts live in the increments
LEVEL_PROCESSES = ("BM", "GBM")


def returns(x, data_type):
    """
    The series the stylised facts are stated for. BM and GBM paths are levels, so
    their increments are the object of interest; AR paths are the process itself,
    and the S&P 500 and FOREX paths are already log-returns.
    """
    if data_type == "GBM":
        return torch.log(x[:, 1:]) - torch.log(x[:, :-1])
    if data_type in LEVEL_PROCESSES:
        return x[:, 1:] - x[:, :-1]
    return x


def excess_kurtosis(x):
    """
    Excess kurtosis pooled over paths and time. Zero for a Gaussian; large and
    positive for real log-returns.
    """
    return float(stats.kurtosis(to_numpy(x).reshape(-1), fisher=True, bias=False))


def acf_abs(x, lag, dim=(0, 1)):
    """ACF of absolute deviations -- the standard volatility-clustering diagnostic."""
    return acf((x - x.mean((0, 1))).abs(), lag, dim)


def acf_abs_diff(x_real, x_fake, lag, dim=(0, 1)):
    return l2_dist(acf_abs(x_real, lag, dim), acf_abs(x_fake, lag, dim))


def marginal_w1_gaussian(x, drift, std, h):
    """
    Mean 1-Wasserstein distance between the marginal of x at each time step and the
    true Brownian marginal N(t*drift*h, t*h*std^2) at that step, averaged over
    t = 1..T-1 (t = 0 is the deterministic start).

    Uses the quantile coupling W1 = int_0^1 |F_emp^-1(q) - F_true^-1(q)| dq against
    the exact Gaussian quantile function, so the reference contributes no Monte
    Carlo noise of its own and repeated calls give identical numbers.

    Only meaningful where the true law is known, i.e. for BM. Evaluate it on the
    real test split too: that value is the finite-sample floor at this sample
    size, and a generator cannot be expected to beat it.
    """
    x = to_numpy(x)
    n_paths, n_lags, _ = x.shape
    q = (np.arange(n_paths) + 0.5) / n_paths
    distances = []
    for t in range(1, n_lags):
        empirical = np.sort(x[:, t].reshape(-1))
        true = stats.norm.ppf(q, loc=t * drift * h, scale=math.sqrt(t * h) * std)
        distances.append(np.abs(empirical - true).mean())
    return float(np.mean(distances))
