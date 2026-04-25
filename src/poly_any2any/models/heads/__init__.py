"""Auxiliary head placeholders for future extensions."""

from __future__ import annotations

from torch import nn


class RegressionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 1) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, inputs):
        return self.proj(inputs)


class ClassificationHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, num_classes)

    def forward(self, inputs):
        return self.proj(inputs)
