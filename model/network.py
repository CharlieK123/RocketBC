import torch
import torch.nn as nn


class Policy(nn.Module):
    def __init__(self, encoder, policy):
        super().__init__()
        self.encoder = encoder
        self.policy = policy

    def forward(self, x):
        return self.policy(self.encoder(x))