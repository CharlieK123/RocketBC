import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, residual_dim, num_tokens):
        super().__init__()

        assert residual_dim % 2 == 0

        self.residual_dim = residual_dim
        self.num_tokens = num_tokens

        pos_embed = self.build_emb_table()

        self.register_buffer("pos_embed", pos_embed)

    def build_emb_table(self):
        # Positions: [0, 1, 2, ..., N-1]
        pos = torch.arange(self.num_tokens, dtype=torch.float32)

        # D/2 frequencies because each gives sin + cos
        num_freq = self.residual_dim // 2

        omega = torch.arange(num_freq, dtype=torch.float32)
        omega /= num_freq
        omega = 1 / (10000 ** omega)

        # [N] outer [D/2] -> [N, D/2]
        out = torch.outer(pos, omega)

        sin = torch.sin(out)  # [N, D/2]
        cos = torch.cos(out)  # [N, D/2]

        # [N, D]
        return torch.cat([sin, cos], dim=-1)

    def forward(self, x):
        # x: [B, N, D]
        return x + self.pos_embed.unsqueeze(0)