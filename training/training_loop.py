import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STEP = 1000
SAVE_EVERY =


def train(epochs, optim, loader, ET, act_net, device="mps", log_every=1000, save_every=5000, save_path="bc_checkpoint.pt"):
    device = torch.device(device)
    ET.to(device).train()
    act_net.to(device).train()

    ema_loss = 0.0
    step = 0

    for epoch in range(epochs):

        for state, action in loader:
            state, action = state.to(device), action.to(device)

            emb = ET(state)
            logits = act_net(emb)

            loss = F.cross_entropy(logits, action)

            optim.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_([p for g in optim.param_groups for p in g["params"]], 1.0)
            optim.step()

            step += 1
            ema_loss = 0.99 * ema_loss + 0.01 * loss.item()

            if step % log_every == 0:
                acc = (logits.argmax(-1) == action).float().mean().item()
                print(f"epoch {epoch} step {step:7d}  "
                      f"loss {ema_loss / (1 - 0.99 ** step):.4f}  acc {acc:.3f}")

            if step % save_every == 0:
                torch.save({"ET": ET.state_dict(), "actor": act_net.state_dict(),
                            "optim": optim.state_dict(), "step": step,
                            "epoch": epoch}, save_path)

    torch.save({"ET": ET.state_dict(), "actor": act_net.state_dict(),
                "optim": optim.state_dict(), "step": step,
                "epoch": epochs}, save_path)
    return ema_loss / (1 - 0.99 ** max(step, 1))
