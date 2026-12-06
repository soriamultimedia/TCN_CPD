"""Multi-branch temporal convolutional network.

Each TemporalBlock holds two causal dilated convolutions with the same dilation, and
the dilation doubles at every level. The receptive-field helper below counts the
convolutions per block as this implementation does (see the README).
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=0, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=0, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.pad(x, (self.left_pad, 0))
        out = self.conv1(out)
        out = self.drop1(self.act(self.bn1(out)))

        out = F.pad(out, (self.left_pad, 0))
        out = self.conv2(out)
        out = self.drop2(self.act(self.bn2(out)))

        res = x if self.downsample is None else self.downsample(x)
        return self.act(out + res)


class TCNBranch(nn.Module):
    def __init__(self, num_inputs: int, channels: List[int], kernels: List[int], dropouts: List[float]):
        super().__init__()
        assert len(channels) == len(kernels) == len(dropouts), "channels/kernels/dropouts length mismatch"

        layers = []
        for i in range(len(channels)):
            dilation = 2**i
            in_c = num_inputs if i == 0 else channels[i - 1]
            layers.append(
                TemporalBlock(in_c, channels[i], kernel_size=kernels[i], dilation=dilation, dropout=dropouts[i])
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiBranchTCN(nn.Module):
    def __init__(
        self,
        input_channels: int,
        branches_channels: List[List[int]],
        branches_kernels: List[List[int]],
        branches_dropouts: List[List[float]],
        output_channels: Optional[int] = None,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels if output_channels is not None else input_channels

        assert len(branches_channels) == len(branches_kernels) == len(branches_dropouts), "branch list mismatch"

        self.branches = nn.ModuleList([
            TCNBranch(input_channels, ch, k, d)
            for ch, k, d in zip(branches_channels, branches_kernels, branches_dropouts)
        ])

        concat_channels = sum(ch[-1] for ch in branches_channels)
        self.proj = nn.Conv1d(concat_channels, self.output_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        return self.proj(torch.cat(outs, dim=1))


def measured_receptive_field(model: MultiBranchTCN, length: int = 64) -> int:
    """Receptive field read from gradients: which input frames influence the last output."""
    model.eval()
    x = torch.randn(1, model.input_channels, length, requires_grad=True)
    y = model(x)
    y[0, :, -1].sum().backward()
    influenced = (x.grad.abs().sum(dim=(0, 1)) > 0).nonzero()
    return length - int(influenced.min())
