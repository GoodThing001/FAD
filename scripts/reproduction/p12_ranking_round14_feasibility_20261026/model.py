"""Unexecuted fixed scalar-network factory."""


def build_predictor():
    from torch import nn

    return nn.Sequential(
        nn.Linear(48, 128), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1),
    )
