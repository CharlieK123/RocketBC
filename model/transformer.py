from model.observation2 import ObjectEncoder
from model.per_token_ffn import TokenFFN
import torch
import torch.nn as nn
import math




class Transformer(nn.Module):
    def __init__(self, blocks, residual_dim, hidden_dim, att_heads, obj_lengths, emb_dim):
        super().__init__()

        # make essential variables class global
        self.blocks = blocks
        self.dim = residual_dim
        self.tokens = len(obj_lengths)

        # otherwise pytorch will error
        if residual_dim % att_heads != 0:
            raise ValueError("residual_dim must be divisible by att_heads")

        # FFN: 1 layer w GeLU activation
        # MHA: n head attention
        # norm: LayerNorm
        ffn = lambda: TokenFFN(self.tokens, residual_dim, hidden_dim)
        att = lambda: nn.MultiheadAttention(self.dim, att_heads, batch_first=True)
        norm = lambda: nn.LayerNorm(self.dim, eps=1e-6)

        # Transformer assumes the data is already encoded in shape [B, OBJS * HIST, DIM]
        self.embedding = ObjectEncoder(obj_lengths, residual_dim, emb_dim)

        self.attention = nn.ModuleList([att() for _ in range(blocks)])
        self.ffn = nn.ModuleList([ffn() for _ in range(blocks)])
        self.norm = nn.ModuleList([norm() for _ in range(blocks * 2)])

        self.out_norm = nn.LayerNorm(self.dim, eps=1e-6, elementwise_affine=False)

    def block(self, x, i):

        # simple Pre-Norm transformer

        norm_1 = self.norm[2 * i]
        norm_2 = self.norm[2 * i + 1]
        attention = self.attention[i]
        feedforward = self.ffn[i]

        norm_out = norm_1(x)
        att_out, _ = attention(norm_out, norm_out, norm_out, need_weights=False)

        x = x + att_out

        norm_out = norm_2(x)
        ff_out = feedforward(norm_out)

        x = x + ff_out

        return x

    def forward(self, state):
        x = self.embedding.build(state)

        for i in range(self.blocks):
            x = self.block(x, i)

        x = self.out_norm(x)
        x = x.flatten(1)

        return x