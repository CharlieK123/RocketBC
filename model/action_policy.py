import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, in_dim, out_dim, h_dim, num_h, act=nn.GELU):
        super().__init__()

        layers = []
        layers.append(nn.Linear(in_dim, h_dim))

        for _ in range(num_h-1):
            layers.append(nn.Linear(h_dim, h_dim))


        self.activation = act()
        self.out_layer = nn.Linear(h_dim, out_dim)
        self.model = nn.Sequential(*layers)


    def forward(self, x):
        for layer in self.model:
            x = self.activation(layer(x))
        return self.out_layer(x)
