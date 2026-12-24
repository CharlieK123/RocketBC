import torch
import torch.nn as nn
import torch.nn.functional as F



class TokenFFN(nn.Module):
    def __init__(self, num_tokens, in_dim, h_dim, act=nn.SiLU):
        super().__init__()

        self.w_fused = nn.Parameter(torch.empty(num_tokens, in_dim, h_dim * 2))
        self.w_down = nn.Parameter(torch.empty(num_tokens, h_dim, in_dim))
        self.activation = act()
        nn.init.uniform_(self.w_fused, -in_dim ** -0.5, in_dim ** -0.5)
        nn.init.uniform_(self.w_down, -in_dim ** -0.5, in_dim ** -0.5)

    def forward(self, x):
        # x: [B, T, D]
        h = x.transpose(0, 1)  # [T, B, D] ensures that operations are performed token-wise
        u, g = torch.bmm(h, self.w_fused).chunk(2, dim=-1)
        h = torch.bmm(self.activation(u) * g, self.w_down)
        return h.transpose(0, 1)
