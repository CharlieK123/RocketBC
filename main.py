import torch
from itertools import islice
from training.bc_loader import build_bc_loader, BCDataset
from model.observation2 import ObjectEncoder
from model.transformer import Transformer
from model.action_policy import Actor
from training.training_loop import train
from model.network import Policy
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb



# Training parameters
EPOCHS = 1000
BATCH_SIZE = 4600
LR = 3e-4
WEIGHT_DECAY = 0.01

# State parameters
OBJECT_LENS = (24, 20, 9, 7, 170)

# Transformer parameters — "medium" from the scaling benchmark: 23M params,
# ~17 steps/s at B=2000 on the 3060 -> ~670k steps (~4.8 mirrored epochs) in 11h
ET_BLOCKS = 4
DIM = 224
ET_HDIM = 256
ET_ATTHEADS = 4
ET_EMB_DIM = 256

# Action-net parameters
ACT_HDIM = 384
ACT_NUM_HIDDEN = 1


def build_probe(n=2000, stride=50):
    """Fixed eval batch: every `stride`th of the first n*stride deterministic
    (non-shuffled, non-mirrored) frames. Same frames every run/step, so its CE
    only moves when the weights move."""
    ds = BCDataset("data/shards_gc", pad_state=True, mirror=False, shuffle=False,
                   action_lookup="training/action_table.npy",
                   fix_jump_labels=True, opp_buttons=True)
    samples = list(islice(iter(ds), 0, n * stride, stride))
    states = torch.stack([s for s, _ in samples])
    actions = torch.stack([a for _, a in samples])
    return states, actions


# Everything below runs ONLY in the parent process: on Windows the DataLoader
# workers spawn and re-import this module, so module-level work would run once
# per worker (phantom wandb runs, wasted RAM).
if __name__ == '__main__':
    dl, ds = build_bc_loader("data/shards_gc", batch_size=BATCH_SIZE, pad_state=True, mirror=True,
                             action_lookup="training/action_table.npy", num_workers=4,
                             fix_jump_labels=True, opp_buttons=True, batched=True,
                             keep_countdown=True)

    print("building fixed probe batch...")
    probe = build_probe()

    run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="charliekerr07-rl",
        # Set the wandb project where this run will be logged.
        project="RocketBC",
        # Track hyperparameters and run metadata.
        config={
            "learning_rate": LR,
            "architecture": "ET",
            "dataset": "Ballchasing",
            "epochs": EPOCHS,
        },
    )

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
        out_dim=300,
        h_dim=ACT_HDIM,
        num_h=ACT_NUM_HIDDEN
    )

    model = Policy(ET, actor)

    model = torch.compile(model, mode="reduce-overhead")

    params = list(ET.named_parameters()) + list(actor.named_parameters())
    decay = [p for n, p in params if p.ndim >= 2]
    no_decay = [p for n, p in params if p.ndim < 2]

    opt = torch.optim.AdamW(
        params=[{"params": decay, "weight_decay": WEIGHT_DECAY},
                {"params": no_decay, "weight_decay": 0.0}],
        lr=LR
    )

    total_steps = 5_000_000        # ~11h at the measured 17 steps/s; cosine + hard cap

    sched = CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    print('Shared ET params: ', sum(p.numel() for p in ET.parameters() if p.requires_grad))
    print('Actor MLP head params: ', sum(p.numel() for p in actor.parameters() if p.requires_grad))

    train(
        epochs=EPOCHS,
        optim=opt,
        loader=dl,
        model=model,
        run=run,
        sched=sched,
        probe=probe,
        max_steps=total_steps
    )
