import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STEP = 500
SAVE_EVERY = 300_000



def save_model(model_c, epoch, optim, step, save_path):
    torch.save({"model": model_c.state_dict(),
                "optim": optim.state_dict(), "step": step,
                "epoch": epoch}, save_path)


def pre_step_params(optim):
    """
    take the currently used weights to compare to the weights after the optim step
    used to see how much the weights are moving from step t -> t+1
    """

    weights = [p for p in optim.param_groups[0]["params"] if p.grad is not None]
    before = [p.detach().clone() for p in weights]
    return weights, before


def post_step_params(optim, weights, before):

    """
    the average movement from the prior weights to the new weights
    """

    with torch.no_grad():
        upd_ratio = torch.stack([
            (p.detach() - b).norm() / (b.norm() + 1e-12)
            for p, b in zip(weights, before)
        ]).mean().item()
    return upd_ratio


def train(epochs, optim, loader, model, run, sched, device="cuda", log_every=500, save_every=5000, save_path="bc_checkpoint_v7.pt", probe=None, max_steps=None):
    device = torch.device(device)
    model.to(device).train()

    # fixed-probe eval: loss on the SAME frames every time, so the metric can't
    # oscillate from batch composition — only from actual weight movement.
    # Runs on the eager module to stay out of the cudagraph/compile path.
    eager = getattr(model, "_orig_mod", model)
    if probe is not None:
        probe = (probe[0].to(device), probe[1].to(device))

    ema_loss = torch.zeros((), device=device)
    step = 0

    for epoch in range(epochs):

        for state, action in loader:
            torch.compiler.cudagraph_mark_step_begin()
            state, action = state.to(device), action.to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(state)
                loss = F.cross_entropy(logits, action)

            step += 1
            optim.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_([p for g in optim.param_groups for p in g["params"]], 1.0)
            if step % log_every == 0: weights, before = pre_step_params(optim)

            optim.step()
            sched.step()

            ema_loss.mul_(0.99).add_(loss.detach(), alpha=0.01)

            if step % log_every == 0:
                # float for average top-1 accuracy for 300-action classification (approx 0.14 for always guessing most common action)
                acc = (logits.argmax(-1) == action).float().mean().item()
                # float for average top-5 accuracy for 300-action classification (approx 0.45 for always guessing top 5 most common)
                topk = (logits.topk(5, dim=-1).indices == action.unsqueeze(-1)).any(-1).float().mean().item()
                w_change = post_step_params(optim, weights, before)

                probe_ce = float("nan")
                if probe is not None:
                    with torch.no_grad(), torch.autocast(device_type=device.type,
                                                         dtype=torch.bfloat16):
                        probe_ce = F.cross_entropy(eager(probe[0]), probe[1]).item()

                print(f"epoch {epoch} step {step:7d}  "
                      f"loss {ema_loss / (1 - 0.99 ** step):.4f}  probe {probe_ce:.4f}  "
                      f"acc (top 1){acc:.3f}, (top k=5){topk:.3f}, delta_w: {w_change:.2e}")

                run.log(
                    {"epoch": epoch, 'step': step, 'ema': ema_loss / (1 - 0.99 ** step),
                     'probe_ce': probe_ce,
                     'top-1 accuracy': acc, 'top-5 accuracy': topk, 'delta_w': w_change
                     })

            if step % save_every == 0:
                save_model(model, epoch, optim, step, save_path)

            if max_steps is not None and step >= max_steps:
                break
        else:
            continue        # inner loop wasn't broken -> next epoch
        break               # inner loop broke at the step cap -> stop training

    save_model(model, epoch, optim, step, save_path)
    return ema_loss / (1 - 0.99 ** max(step, 1))
