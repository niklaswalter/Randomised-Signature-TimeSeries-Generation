import os
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import yaml
from omegaconf import OmegaConf


EXPERIMENTS_DIR = Path(__file__).parent / "experiments"


def resolve_experiment(name: str) -> Path:
    """
    Accept either a path to a config file or the bare name of one of the
    experiment configs in config/experiments (with or without the .yml suffix).
    """
    candidate = Path(name)
    if candidate.is_file():
        return candidate
    for stem in (name, f"{name}.yml", f"{name}.yaml"):
        candidate = EXPERIMENTS_DIR / stem
        if candidate.is_file():
            return candidate
    available = sorted(p.stem for p in EXPERIMENTS_DIR.glob("*.yml"))
    raise FileNotFoundError(
        f"no experiment config {name!r}; available: {', '.join(available)}"
    )


def load_config(experiment: str | Sequence[str] | None = None) -> dict[str, Any]:
    """
    Load the base config and, if an experiment is given, merge that experiment's
    overrides on top of it. The experiment may be a path or the name of a file in
    config/experiments. Several may be given, as a sequence or comma-separated,
    and are then merged left to right, which is how Table 11 is layered onto one
    of Tables 1-4: load_config("table3_sp500,table11_zeropad"). With no argument
    the RSIG_CONFIG environment variable is consulted, so the per-table runners
    need no code change.

    Raises FileNotFoundError if a named experiment does not exist.

    return:
        Dictionary with the config
    """
    try:
        config = OmegaConf.load(Path(__file__).parent / "config.yml")
    except FileNotFoundError:
        print("Error: The file at config.yml was not found.")
        return None
    except yaml.YAMLError as e:
        print(f"Error reading YAML file: {e}")
        return None

    if experiment is None:
        experiment = os.environ.get("RSIG_CONFIG") or None
    if experiment is None:
        return config

    if isinstance(experiment, str):
        experiment = [part.strip() for part in experiment.split(",") if part.strip()]

    for name in experiment:
        config = OmegaConf.merge(config, OmegaConf.load(resolve_experiment(name)))

    return config



class ShiftedSigmoid(nn.Module):
    """Sigmoid shifted to satisfy sigma(0) = 0."""

    def forward(self, x):
        return torch.sigmoid(x) - 0.5


ACTIVATION_REGISTRY = {
    "Sigmoid": nn.Sigmoid(),
    "ShiftedSigmoid": ShiftedSigmoid(),
    "Tanh": nn.Tanh(),
}
    
__all__ = ["load_config", "resolve_experiment", "EXPERIMENTS_DIR", "ACTIVATION_REGISTRY"]

