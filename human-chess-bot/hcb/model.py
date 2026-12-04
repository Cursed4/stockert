"""Residual CNN with rating / style / clock conditioning (design §5.3).

Inputs:
  planes: float tensor (B, 91, 8, 8)     -- from hcb.encoding.records_to_planes
  cond:   float tensor (B, COND_DIM)     -- from hcb.dataset.make_cond
Outputs:
  policy logits (B, NUM_MOVES), value (B,) in [-1, 1]

The conditioning vector is turned into a per-channel bias that is added inside every
residual block, so the style/rating settings affect every layer, not only the head.
"""

import torch
from torch import nn
import torch.nn.functional as F

from hcb.encoding import PLANES
from hcb.moves import NUM_MOVES

COND_DIM = 7  # own elo, opp elo, style A, style D, style P, clock (log-scaled), clock missing


class CondBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.cond_bias = nn.Linear(COND_DIM, channels)

    def forward(self, x, cond):
        bias = self.cond_bias(cond)[:, :, None, None]
        y = F.relu(self.bn1(self.conv1(x)) + bias)
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class HumanChessNet(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 12, policy_channels: int = 32,
                 value_channels: int = 8, value_hidden: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([CondBlock(channels) for _ in range(blocks)])

        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, policy_channels, 1, bias=False),
            nn.BatchNorm2d(policy_channels),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(policy_channels * 64, NUM_MOVES)

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, value_channels, 1, bias=False),
            nn.BatchNorm2d(value_channels),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(value_channels * 64, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, planes, cond):
        x = self.stem(planes)
        for block in self.blocks:
            x = block(x, cond)

        p = self.policy_conv(x).flatten(1)
        policy_logits = self.policy_fc(p)

        v = self.value_conv(x).flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(1)
        return policy_logits, value


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
