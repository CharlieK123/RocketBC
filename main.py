import torch
from training.bc_loader import build_bc_loader
from model.observation2 import ObjectEncoder
from model.transformer import Transformer
from model.action_policy import Actor
from training.training_loop import train

# Training parameters
EPOCHS = 1000
BATCH_SIZE = 384
LR = 3e-4
WEIGHT_DECAY = 0.01

# State parameters
OBJECT_LENS = (18, 18, 9, 7, 170)

# Transformer parameters


# Action-net parameters
ACT_HDIM = 300
ACT_NUM_HIDDEN = 1

dl, ds = build_bc_loader("data/shards_gc", batch_size=BATCH_SIZE, pad_state=True, mirror=True,
                         action_lookup="training/action_table.npy")

ET = Transformer(
    blocks=ET_BLOCKS,
    residual_dim=DIM,
    hidden_dim=ET_HDIM,
    att_heads=ET_ATTHEADS,
    obj_lengths=OBJECT_LENS,
    emb_dim=ET_EMB_DIM
)

actor = Actor(
    in_dim=DIM*len(OBJECT_LENS),
    out_dim=ds.n_actions,
    h_dim=ACT_HDIM,
    num_h=ACT_NUM_HIDDEN
)


params = list(ET.named_parameters()) + list(actor.named_parameters())
decay = [p for n, p in params if p.ndim >= 2]
no_decay = [p for n, p in params if p.ndim < 2]

opt = torch.optim.AdamW(
    params=[{"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0}],
    lr=LR
)

print('Shared ET params: ', sum(p.numel() for p in ET.parameters() if p.requires_grad))
print('Actor MLP head params: ', sum(p.numel() for p in actor.parameters() if p.requires_grad))

train(
    epochs=EPOCHS,
    optim=opt,
    loader=dl,
    ET=ET,
    act_net=actor
)