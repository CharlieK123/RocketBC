import time

import numpy as np
import torch

from rlgym.api import RLGym, ObsBuilder, ActionParser
from rlgym.rocket_league.action_parsers import RepeatAction
from rlgym.rocket_league.done_conditions import GoalCondition, TimeoutCondition
from rlgym.rocket_league.reward_functions import GoalReward
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.rlviser import RLViserRenderer
from rlgym.rocket_league.state_mutators import (
    MutatorSequence,
    FixedTeamSizeMutator,
    KickoffMutator,
)
from rlgym.rocket_league.common_values import ORANGE_TEAM
from RocketSim import GameMode

from model.transformer import Transformer
from model.action_policy import Actor
from training.bc_loader import IS_BIG


# ============================================================
# SETTINGS
# ============================================================

CHECKPOINT = "bc_checkpoint_v7.pt"
ACTION_TABLE_PATH = "training/action_table.npy"

# replays are sampled at 10 fps -> 120/10 = 12 ticks per action, matching training
TICK_SKIP = 12

# pick uniform-random actions instead of the model (baseline comparison)
RANDOM_POLICY = False

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# THESE MUST MATCH THE MODEL YOU TRAINED
DIM = 224
ET_BLOCKS = 4
ET_HDIM = 256
ET_ATTHEADS = 4
ET_EMB_DIM = 256

OBJECT_LENS = (24, 20, 9, 7, 170)

ACT_HDIM = 384
ACT_NUM_HIDDEN = 1
,

# ============================================================
# YOUR 300-ACTION LOOKUP TABLE
# ============================================================

ACTION_TABLE = np.load(ACTION_TABLE_PATH).astype(np.float32)

print("Action table:", ACTION_TABLE.shape)


class BCActionParser(ActionParser):
    def __init__(self, action_table):
        super().__init__()
        self.table = action_table

    def get_action_space(self, agent):
        return "discrete", len(self.table)

    def reset(self, agents, initial_state, shared_info):
        pass

    def parse_actions(self, actions, state, shared_info):
        parsed = {}

        for agent, action in actions.items():
            idx = int(np.asarray(action).reshape(-1)[0])
            parsed[agent] = self.table[idx]

        return parsed


# ============================================================
# RECREATE YOUR 92-D BC INPUT
# ============================================================

POS_DIV = np.array(
    [4096.0, 6000.0, 2044.0],
    dtype=np.float32,
)

PAD_RESPAWN = np.where(
    IS_BIG,
    10.0,
    4.0,
).astype(np.float32)


class BCObs(ObsBuilder):
    """
    Produces:

    ball       9
    self      19
    opponent  19
    env        7
    pads      34
    flags      4  (can_flip entries = remaining flip-window fraction)
    opp btns   2  (boosting, jump held — the visible cues)

    total = 94
    """

    def __init__(self):
        super().__init__()

        self.start_tick = 0
        self.ball_has_been_hit = False

    def get_obs_space(self, agent):
        return "real", 94

    def reset(self, agents, initial_state, shared_info):
        self.start_tick = initial_state.tick_count
        self.ball_has_been_hit = False

    def build_obs(self, agents, state, shared_info):

        # Track whether kickoff ball has been touched
        if any(car.ball_touches > 0 for car in state.cars.values()):
            self.ball_has_been_hit = True

        return {
            agent: self._build_one(agent, state)
            for agent in agents
        }

    @staticmethod
    def can_jump(physics):
        """
        Match the approximate reconstruction used in your BC loader.
        """
        x, y, z = physics.position

        return float(
            z < 40.0
            or z > 2004.0
            or abs(x) > 4056.0
            or abs(y) > 5080.0
        )

    @staticmethod
    def flip_frac(car):
        """
        Remaining flip-window fraction, matching the loader's can_flip column:
        1 just after leaving a surface -> 0 at expiry / after the flip is used.
        RocketSim's has_flip already includes ball flip-resets. Gate is
        has_flip & airborne (NOT can_flip: that zeroes while jump is held,
        which the loader reconstruction does not).
        """
        if car.on_ground or not car.has_flip:
            return 0.0

        return float(np.clip(1.0 - car.air_time_since_jump / 1.25, 0.0, 1.0))

    def _build_one(self, agent, state):

        car = state.cars[agent]

        opponent_ids = [
            other
            for other in state.cars
            if other != agent
        ]

        assert len(opponent_ids) == 1, "This viewer is configured for 1v1."

        opponent = state.cars[opponent_ids[0]]

        # ----------------------------------------------------
        # Make orange see the world from the same perspective
        # as blue.
        # ----------------------------------------------------

        if car.team_num == ORANGE_TEAM:
            ball = state.inverted_ball
            self_phys = car.inverted_physics
            opp_phys = opponent.inverted_physics
            pads = state.inverted_boost_pad_timers
        else:
            ball = state.ball
            self_phys = car.physics
            opp_phys = opponent.physics
            pads = state.boost_pad_timers

        # ----------------------------------------------------
        # BALL: 9
        # ----------------------------------------------------

        ball_vec = np.concatenate([
            ball.position / POS_DIV,

            # replay velocities were stored x10, then divided
            # by 60000 -> equivalent to /6000 in RLGym units
            ball.linear_velocity / 6000.0,

            # replay angular velocity was x1000 and divided
            # by 6000 -> equivalent to /6 rad/s
            ball.angular_velocity / 6.0,
        ]).astype(np.float32)

        # ----------------------------------------------------
        # SELF: 19
        # ----------------------------------------------------

        self_vec = np.concatenate([
            self_phys.position / POS_DIV,
            self_phys.linear_velocity / 2300.0,
            self_phys.angular_velocity / 5.5,

            self_phys.forward,
            self_phys.right,
            self_phys.up,

            np.array(
                [car.boost_amount / 100.0],
                dtype=np.float32,
            ),
        ]).astype(np.float32)

        # ----------------------------------------------------
        # OPPONENT: 19
        # ----------------------------------------------------

        opp_vec = np.concatenate([
            opp_phys.position / POS_DIV,
            opp_phys.linear_velocity / 2300.0,
            opp_phys.angular_velocity / 5.5,

            opp_phys.forward,
            opp_phys.right,
            opp_phys.up,

            np.array(
                [opponent.boost_amount / 100.0],
                dtype=np.float32,
            ),
        ]).astype(np.float32)

        # ----------------------------------------------------
        # ENV: 7
        # ----------------------------------------------------

        elapsed_seconds = (
            state.tick_count - self.start_tick
        ) / 120.0

        seconds_remaining = max(
            300.0 - elapsed_seconds,
            0.0,
        ) / 300.0

        # Quick viewer resets after each goal, so scores stay 0.
        blue_score = 0.0
        orange_score = 0.0
        score_diff = 0.0

        # Approximate kickoff indicator.
        kickoff = float(
            not self.ball_has_been_hit
            and np.linalg.norm(ball.position[:2]) < 20.0
        )

        env_vec = np.array([
            seconds_remaining,
            0.0,  # overtime
            float(self.ball_has_been_hit),
            blue_score,
            orange_score,
            score_diff,
            kickoff,
        ], dtype=np.float32)

        # ----------------------------------------------------
        # BOOST PAD RECHARGE: 34
        #
        # RLGym:
        #   timer = seconds until available
        #
        # your dataset:
        #   0 = available
        #   1 = just collected
        # ----------------------------------------------------

        pad_vec = np.clip(
            pads / PAD_RESPAWN,
            0.0,
            1.0,
        ).astype(np.float32)

        # ----------------------------------------------------
        # JUMP FLAGS: 4
        # ----------------------------------------------------

        flags = np.array([
            self.can_jump(self_phys),
            self.flip_frac(car),

            self.can_jump(opp_phys),
            self.flip_frac(opponent),
        ], dtype=np.float32)

        # ----------------------------------------------------
        # OPPONENT VISIBLE BUTTONS: 2 (boost flames, jump held)
        # ----------------------------------------------------

        opp_buttons = np.array([
            float(opponent.boost_active_time > 0.0),
            float(opponent.is_holding_jump),
        ], dtype=np.float32)

        obs = np.concatenate([
            ball_vec,
            self_vec,
            opp_vec,
            env_vec,
            pad_vec,
            flags,
            opp_buttons,
        ]).astype(np.float32)

        assert obs.shape == (94,), obs.shape

        return obs


# ============================================================
# LOAD YOUR MODEL
# ============================================================

ET = Transformer(
    blocks=ET_BLOCKS,
    residual_dim=DIM,
    hidden_dim=ET_HDIM,
    att_heads=ET_ATTHEADS,
    obj_lengths=OBJECT_LENS,
    emb_dim=ET_EMB_DIM,
)

actor = Actor(
    in_dim=DIM * len(OBJECT_LENS),
    out_dim=len(ACTION_TABLE),
    h_dim=ACT_HDIM,
    num_h=ACT_NUM_HIDDEN,
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
)

# new save format: one combined Policy state dict under "model",
# with "_orig_mod." prefixes from torch.compile
state = {
    k.removeprefix("_orig_mod."): v
    for k, v in checkpoint["model"].items()
}

ET.load_state_dict({
    k.removeprefix("encoder."): v
    for k, v in state.items()
    if k.startswith("encoder.")
})
actor.load_state_dict({
    k.removeprefix("policy."): v
    for k, v in state.items()
    if k.startswith("policy.")
})

ET.to(DEVICE).eval()
actor.to(DEVICE).eval()

print("Loaded checkpoint:", CHECKPOINT)
print("Device:", DEVICE)


# ============================================================
# MAKE RLGYM ENVIRONMENT
# ============================================================

env = RLGym(
    state_mutator=MutatorSequence(
        FixedTeamSizeMutator(
            blue_size=1,
            orange_size=1,
        ),
        KickoffMutator(),
    ),

    obs_builder=BCObs(),

    action_parser=RepeatAction(
        BCActionParser(ACTION_TABLE),
        repeats=TICK_SKIP,
    ),

    reward_fn=GoalReward(),

    termination_cond=GoalCondition(),

    truncation_cond=TimeoutCondition(
        timeout_seconds=60.0,
    ),

    transition_engine=RocketSimEngine(),

    renderer=RLViserRenderer(),
)


# ============================================================
# PLAY
# ============================================================

print("Starting self-play...")

while True:

    obs_dict = env.reset()

    while True:

        env.render()

        actions = {}

        with torch.inference_mode():

            for agent, obs in obs_dict.items():

                if RANDOM_POLICY:
                    actions[agent] = np.array(
                        [np.random.randint(len(ACTION_TABLE))],
                        dtype=np.int64,
                    )
                    continue

                state_tensor = torch.from_numpy(obs).to(
                    DEVICE
                ).unsqueeze(0)

                embedding = ET(state_tensor)

                logits = actor(embedding)

                # sample, don't argmax: greedy locks into the no-op action
                # (idx 4, p~0.92) at stationary states and the car never moves
                probs = torch.softmax(logits, dim=-1)

                action_idx = torch.multinomial(
                    probs, num_samples=1
                ).item()

                actions[agent] = np.array(
                    [action_idx],
                    dtype=np.int64,
                )

        obs_dict, rewards, terminated, truncated = env.step(
            actions
        )

        # 120 Rocket League ticks / second.
        # We simulate 8 ticks per policy action.
        time.sleep(TICK_SKIP / 120.0)

        if any(terminated.values()) or any(truncated.values()):
            break