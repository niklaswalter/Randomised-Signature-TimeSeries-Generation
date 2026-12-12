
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
