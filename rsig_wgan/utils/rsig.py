from typing import Callable

import torch
from sklearn.linear_model import LinearRegression

from .data import to_numpy


def compute_rsig(
    path: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    res_dim: int,
    activation: Callable,
    device: str
) -> torch.tensor:
    rsig = torch.zeros([path.shape[0], res_dim, 1]).to(device)

    for i in range(path.shape[1]):
        rsig = (rsig + activation(A1 @ rsig + xi1)
                + torch.sum(activation(A2 @ rsig.unsqueeze(-3) + xi2) @ path[:, i, :, None, None].to(device), axis=1))

    return rsig


def compute_rsig_td(
    path: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    res_dim: int,
    activation: Callable,
    device: str
) -> torch.tensor:
    """Terminal difference of the randomised signature: the last step's increment only."""
    rsig = torch.zeros([path.shape[0], res_dim, 1]).to(device)
    rsig_penulti = rsig

    for i in range(path.shape[1]):
        if i == path.shape[1] - 1:
            rsig_penulti = rsig.clone()
        rsig = (rsig + activation(A1 @ rsig + xi1)
                + torch.sum(activation(A2 @ rsig.unsqueeze(-3) + xi2) @ path[:, i, :, None, None].to(device), axis=1))

    return rsig - rsig_penulti


def compute_rsig_pad(
    path: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    res_dim: int,
    activation: Callable,
    device: str
) -> torch.tensor:
    """
    Terminal difference of the series extended by an artificial x_{T+1} = 0 (zero padding).
    """
    rsig = compute_rsig(path, A1, A2, xi1, xi2, res_dim, activation, device)
    return activation(A1 @ rsig + xi1)


def select_rsig(zero_pad: bool = False, terminal_diff: bool = False) -> Callable:
    """
    The feature map of the randomised signature used as a discriminator input.
    """
    if zero_pad:
        return compute_rsig_pad
    return compute_rsig_td if terminal_diff else compute_rsig


def reservoir_features(
    x: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    dim: int,
    activation: Callable,
    device: str,
    terminal_diff: bool = False,
    zero_pad: bool = False
):
    """
    Reservoir features of a path.
    """
    rsig = select_rsig(zero_pad, terminal_diff)
    return to_numpy(rsig(x, A1, A2, xi1, xi2, dim, activation, device).reshape([x.shape[0], dim]))


def fit_lr_rsig(
    x_future: torch.tensor,
    x_past: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    dim: int,
    activation: Callable,
    device: str,
    terminal_diff: bool = False,
    zero_pad: bool = False
) -> LinearRegression:
    """
    Fit the conditional expectation of the future randomised signature given the past one
    """
    X = reservoir_features(x_past, A1, A2, xi1, xi2, dim, activation, device, terminal_diff, zero_pad)
    y = reservoir_features(x_future, A1, A2, xi1, xi2, dim, activation, device, terminal_diff, zero_pad)
    estimator = LinearRegression(fit_intercept=True)
    estimator.fit(X, y)
    return estimator


def predict_lr_rsig(
    estimator: LinearRegression,
    x_past: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    dim: int,
    activation: Callable,
    device: str,
    terminal_diff: bool = False,
    zero_pad: bool = False
) -> torch.tensor:
    """
    Apply a fitted estimator to pasts it was not fitted on
    """
    X = reservoir_features(x_past, A1, A2, xi1, xi2, dim, activation, device, terminal_diff, zero_pad)
    return torch.from_numpy(estimator.predict(X)).float()


def lr_rsig(
    x_future: torch.tensor,
    x_past: torch.tensor,
    A1: torch.tensor,
    A2: torch.tensor,
    xi1: torch.tensor,
    xi2: torch.tensor,
    dim: int,
    activation: Callable,
    device: str,
    terminal_diff: bool = False,
    zero_pad: bool = False
) -> torch.tensor:
    estimator = fit_lr_rsig(x_future, x_past, A1, A2, xi1, xi2, dim, activation, device, terminal_diff, zero_pad)
    return predict_lr_rsig(estimator, x_past, A1, A2, xi1, xi2, dim, activation, device, terminal_diff, zero_pad)
