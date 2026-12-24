"""Watch RocketPreTrain checkpoints in the existing RocketBC RLViser.

Run from RocketBC (the directory containing rlviser.exe):
    python play_pretrain.py --epoch 1
    python play_pretrain.py --epoch 2 --orange-epoch 1
    python play_pretrain.py --epoch 1 --greedy
    python play_pretrain.py --project "C:/path/to/RocketPreTrain" --epoch 1

CPU is the default so you can watch while the GPU trains. No B2 access,
training-data download, observation preprocessing or retraining is performed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rlgym.api import ActionParser, ObsBuilder, RLGym
from rlgym.rocket_league.action_parsers import RepeatAction
from rlgym.rocket_league.done_conditions import GoalCondition, TimeoutCondition
from rlgym.rocket_league.reward_functions import GoalReward
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import (
    FixedTeamSizeMutator, KickoffMutator, MutatorSequence,
)

ROOT = Path(__file__).resolve().parent
TICK_SKIP = 8
TICK_RATE = 120
FPS = TICK_RATE / TICK_SKIP
DIMS = (26, 22, 9, 7, 170)
ACTS = 279


def find_project(explicit):
    outer = Path.home() / "RocketPreTrain"
    paths = [Path(explicit).expanduser()] if explicit else [outer / "RocketPreTrain", outer]
    for p in paths:
        p = p.resolve()
        for candidate in (p, p / "RocketPreTrain"):
            if all((candidate / name).is_file() for name in (
                    "main.py", "bc_loader.py", "model/observation.py", "actions_279.csv")):
                return candidate
    raise FileNotFoundError("RocketPreTrain source not found. Set --project to the folder containing its main.py.")


def checkpoint_path(project, path, epoch):
    p = Path(path).expanduser() if path else project / f"checkpoint_{epoch}.pt"
    if not p.is_absolute():
        p = project / p
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p.resolve()


def load_policy(model_cls, path, device):
    # Load on CPU first; this avoids moving the saved AdamW state onto the GPU.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["model"]
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model = model_cls()
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    with torch.inference_mode():
        out = model(*(torch.zeros(2, n, device=device) for n in DIMS))
    if tuple(out.shape) != (2, ACTS) or not torch.isfinite(out).all():
        raise RuntimeError(f"Checkpoint produced invalid logits: {path}")
    print(f"Loaded {path.name} | epoch {saved.get('epoch', '?')} | {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    return model


def configure_pad_mapping(builder, engine):
    """Map live timer indices to training pad indices; keep training XY intact.

    RLGym 2.0.1 lists (-940, 3310) where RocketSim uses (-940, 3308).
    Prefer coordinates from the exact arena supplying the timer array.
    """
    try:
        pads = engine._arena.get_boost_pads()
        xy = np.asarray([pad.get_pos().as_tuple()[:2] for pad in pads], dtype=np.float32)
        source = "RocketSim arena"
    except AttributeError:
        from rlgym.rocket_league.common_values import BOOST_LOCATIONS
        xy = np.asarray(BOOST_LOCATIONS, dtype=np.float32)[:, :2]
        source = "RLGym constants"
    if xy.shape != (34, 2):
        raise ValueError(f"Expected 34 Soccar pads, got {xy.shape}")
    distance = np.linalg.norm(builder.pad_xy[:, None, :] - xy[None, :, :], axis=-1)
    order = distance.argmin(axis=1)
    max_error = float(distance[np.arange(34), order].max())
    if len(np.unique(order)) != 34 or max_error > 2.01:
        raise ValueError(f"Cannot match all 34 training pads to {source}: max error {max_error:.3f} uu")
    # Preserve the shared builder's blue/orange canonicalization and exact
    # training coordinates. Only the raw timer indices are remapped.
    builder._sim_pad_order = order
    print(f"Boost mapping: 34/34 | {source} | max error {max_error:.2f} uu", flush=True)


class TableParser(ActionParser):
    def __init__(self, table):
        self.table = table

    def get_action_space(self, agent):
        return "discrete", len(self.table)

    def reset(self, agents, initial_state, shared_info):
        pass

    def parse_actions(self, actions, state, shared_info):
        return {a: self.table[int(np.asarray(i).reshape(-1)[0])] for a, i in actions.items()}


class MatchObs(ObsBuilder):
    """Adapts the shared observation builder without changing feature math.

    Provides a running clock and scoreboard across goal resets. The clock
    starts on the first touch after each kickoff. Overtime is sudden death.
    The regulation horn is simplified (no airborne-ball extension).
    """
    def __init__(self, builder, context_cls):
        self.builder = builder
        self.context_cls = context_cls
        self.new_match()

    def new_match(self):
        self.scores = [0, 0]
        self.remaining = 300.0
        self.hit = False
        self.overtime = False
        self.finished = False
        self.last_tick = None
        self.counted_goal = False
        self.teams = {}

    def get_obs_space(self, agent):
        return "real", sum(DIMS)

    def reset(self, agents, initial_state, shared_info):
        self.hit = False
        self.last_tick = initial_state.tick_count
        self.counted_goal = False

    def build_obs(self, agents, state, shared_info):
        dt = max(0, state.tick_count - self.last_tick) / TICK_RATE if self.last_tick is not None else 0
        touched = any(c.ball_touches > 0 for c in state.cars.values())
        self.hit = self.hit or touched
        self.last_tick = state.tick_count
        if self.hit and not self.overtime:
            self.remaining = max(0.0, self.remaining - dt)

        if state.goal_scored and not self.counted_goal:
            team = state.scoring_team
            if team not in (0, 1):
                raise RuntimeError(f"Invalid scoring team: {team}")
            self.scores[team] += 1
            self.counted_goal = True
            print(f"GOAL | Blue {self.scores[0]} - {self.scores[1]} Orange | {self.remaining:.1f}s left", flush=True)
            if self.overtime:
                self.finished = True

        if self.remaining <= 0 and not self.overtime:
            if self.scores[0] != self.scores[1]:
                self.finished = True
            else:
                self.overtime = True
                print("OVERTIME", flush=True)

        kickoff = not self.hit and np.linalg.norm(state.ball.position[:2]) < 20
        match = self.context_cls(self.remaining, self.overtime, self.hit,
                                 self.scores[0], self.scores[1], kickoff)
        self.teams = {a: state.cars[a].team_num for a in agents}
        result = {}
        for a in agents:
            objects = self.builder.from_sim(a, state, match)
            if tuple(x.shape for x in objects) != tuple((n,) for n in DIMS):
                raise RuntimeError(f"Observation shape mismatch: {[x.shape for x in objects]}")
            flat = self.builder.flatten(objects)
            if not np.isfinite(flat).all():
                raise RuntimeError("Non-finite observation")
            result[a] = flat
        return result


@torch.inference_mode()
def pick_actions(obs, teams, models, device, temperature, greedy):
    actions = {}
    # Batch agents sharing the same model in one forward pass.
    for model in dict.fromkeys(models.values()):
        agents = [a for a in obs if models[teams[a]] is model]
        if not agents:
            continue
        x = torch.from_numpy(np.stack([obs[a] for a in agents])).to(device=device, dtype=torch.float32)
        objects = x.split(DIMS, dim=-1)
        logits = model(*objects).float()
        if greedy:
            indices = logits.argmax(-1)
        else:
            indices = torch.multinomial((logits / temperature).softmax(-1), 1).squeeze(-1)
        for a, idx in zip(agents, indices.cpu().tolist()):
            actions[a] = np.array([idx], dtype=np.int64)
    return actions


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", help="RocketPreTrain directory containing main.py")
    p.add_argument("--epoch", type=int, default=1)
    p.add_argument("--checkpoint", help="Blue checkpoint path; overrides --epoch")
    p.add_argument("--orange-epoch", type=int, help="Different epoch for orange")
    p.add_argument("--orange-checkpoint", help="Orange checkpoint path")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--steps", type=int, default=0, help="Stop after this many actions (0 = unlimited)")
    args = p.parse_args()
    if args.speed <= 0 or args.temperature <= 0 or args.threads < 1 or args.steps < 0:
        p.error("speed, temperature and threads must be positive; steps must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    project = find_project(args.project)
    # PreTrain must precede RocketBC on sys.path: both projects have model/.
    sys.path.insert(0, str(project))
    from main import Model
    from model.observation import ObservationBuilder, MatchContext
    from bc_loader import load_action_table

    device = torch.device(args.device)
    blue = checkpoint_path(project, args.checkpoint, args.epoch)
    orange = (checkpoint_path(project, args.orange_checkpoint, args.orange_epoch or args.epoch)
              if args.orange_checkpoint or args.orange_epoch is not None else blue)
    models = {0: load_policy(Model, blue, device)}
    models[1] = models[0] if orange == blue else load_policy(Model, orange, device)
    builder = ObservationBuilder()
    if builder.obj_lengths != DIMS:
        raise RuntimeError(f"Training observation schema changed: {builder.obj_lengths}")
    table = load_action_table(project / "actions_279.csv")
    obs_builder = MatchObs(builder, MatchContext)
    renderer = None
    os.chdir(ROOT)  # RLViser looks for its executable in the working directory.
    if not args.headless:
        from rlgym.rocket_league.rlviser import RLViserRenderer
        renderer = RLViserRenderer(tick_rate=FPS)

    engine = RocketSimEngine(rlbot_delay=False)
    configure_pad_mapping(builder, engine)
    env = RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator()),
        obs_builder=obs_builder,
        action_parser=RepeatAction(TableParser(table), repeats=TICK_SKIP),
        reward_fn=GoalReward(),
        termination_cond=GoalCondition(),
        truncation_cond=TimeoutCondition(timeout_seconds=600),
        transition_engine=engine,
        renderer=renderer,
    )
    print(f"Blue: {blue.name} | Orange: {orange.name} | {device} | {FPS:g} Hz | {'argmax' if args.greedy else 'sampling'}", flush=True)
    steps = 0
    try:
        obs = env.reset()
        while not args.steps or steps < args.steps:
            start = time.perf_counter()
            if renderer is not None:
                env.render()
            actions = pick_actions(obs, obs_builder.teams, models, device, args.temperature, args.greedy)
            obs, _, terminated, truncated = env.step(actions)
            steps += 1
            if obs_builder.finished:
                print(f"FINAL | Blue {obs_builder.scores[0]} - {obs_builder.scores[1]} Orange", flush=True)
                obs_builder.new_match()
                obs = env.reset()
            elif any(terminated.values()) or any(truncated.values()):
                obs = env.reset()
            if renderer is not None:
                time.sleep(max(0, 1 / (FPS * args.speed) - (time.perf_counter() - start)))
        print(f"Finished {steps} policy steps.", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
