import torch
import torch.nn as nn

from training.bc_loader import PAD_XY, IS_BIG


# --- physical-normalization constants (MUST match training.bc_loader._phys_divisor) ---
# The state reaching build_obs is the BC loader's output with pad_state=True and
# jump_flags=True (92 dims): positions normalized PER AXIS (x/4096, y/6000, z/2044)
# and linear velocity PER OBJECT (car /23000, ball /60000).
# Relative coordinates must be formed in a single ISOTROPIC metric: a rotation does
# not commute with per-axis scaling (R·S ≠ S·R unless S is uniform), so rotating an
# anisotropically-normalized vector into the agent frame is geometrically wrong, and
# subtracting two velocities normalized by different divisors is meaningless. We
# therefore un-normalize the operands to raw units, subtract + rotate, then re-scale
# by ONE scalar per quantity.
POS_DIV = (4096.0, 6000.0, 2044.0)   # per-axis position divisors (all objects)
CAR_VEL_DIV = 23000.0                # player/opponent linear-velocity divisor
BALL_VEL_DIV = 60000.0               # ball linear-velocity divisor
POS_SCALE = 5120.0                   # single isotropic scale for relative positions
VEL_SCALE = 23000.0                  # single isotropic scale for relative velocities
#                                    # (= car velocity scale, so self-speed and
#                                    #  relative-speed read on the same ruler)
# goal mouth centers in RAW world coords. The mirror canonicalization means the
# player ALWAYS attacks +y, so these are constants for every sample. Derived
# inside build_obs (agent-local, /POS_SCALE) — the 94-dim state is unchanged.
GOAL_CENTER_Z = 642.775 / 2.0
GOALS_RAW = ((0.0, -5120.0, GOAL_CENTER_Z),   # own goal
             (0.0, 5120.0, GOAL_CENTER_Z))    # opponent goal

# --- loader state layout (pad_state=True, jump_flags=True, opp_buttons=True
# -> 94 dims) -------------------------------------------------------------------------
# ball 0:9 | player 9:28 (pos 9:12, vel 12:15, ang_vel 15:18, fwd 18:21, right 21:24,
# up 24:27, boost 27) | opponent 28:47 (same order) | env 47:54 | pad recharge 54:88 |
# flags 88:92 (player.can_jump, player.can_flip, opponent.can_jump, opponent.can_flip;
# can_flip = remaining flip-window FRACTION, not a boolean) |
# opp buttons 92:94 (opponent.boosting, opponent.jump_held — visible cues)
STATE_DIM = 94
# per-object vector lengths returned by build_obs, for ObjectEncoder(obj_lengths=...)
# self = 18 + 6 derived rel-goal dims (own/opp goal in agent-local frame)
OBJ_LENGTHS = (24, 20, 9, 7, 170)    # self(+goals), opp(+buttons), ball, env, boost


def build_obs(state, pos_div=None, pad_xyz=None, is_big=None, goals=None):
    """state [..., 94] -> (self_vec[...,24], opp_vec[...,20], ball_vec[...,9],
    env_vec[...,7], boost_vec[...,170]). Works on [B, 94] and [B, T, 94]."""
    assert state.shape[-1] == STATE_DIM, f"expected {STATE_DIM} dims, got {state.shape[-1]}"

    agent_position = state[..., 9:12]
    agent_lin_vel = state[..., 12:15]
    agent_ang_vel = state[..., 15:18]
    agent_fwd = state[..., 18:21]
    agent_right = state[..., 21:24]
    agent_up = state[..., 24:27]

    agent_boost = state[..., 27:28]
    agent_can_jump = state[..., 88:89]
    agent_can_flip = state[..., 89:90]

    # Columns are the agent's local basis vectors expressed in world coordinates.
    # Transposing the final two dimensions gives world -> agent-local rotation.
    rot = torch.stack([agent_fwd, agent_right, agent_up], dim=-1)
    world_to_local = rot.transpose(-1, -2)

    def to_local(vector):
        return torch.einsum("...ij,...j->...i", world_to_local, vector)

    # raw-unit agent state, used as the common origin for every relative coordinate
    if pos_div is None:
        pos_div = torch.tensor(POS_DIV, dtype=state.dtype, device=state.device)
    agent_pos_raw = agent_position * pos_div
    agent_vel_raw = agent_lin_vel * CAR_VEL_DIV

    # agent-local vectors to both goal mouths (derived; not stored in the state)
    if goals is None:
        goals = torch.tensor(GOALS_RAW, dtype=state.dtype, device=state.device)
    rel_goals = goals - agent_pos_raw.unsqueeze(-2)                # [..., 2, 3]
    rel_goals = torch.einsum("...ij,...gj->...gi",
                             world_to_local, rel_goals) / POS_SCALE
    rel_goals = rel_goals.flatten(-2, -1)                          # [..., 6]

    self_vec = torch.cat(
        [
            agent_position,
            to_local(agent_lin_vel),
            to_local(agent_ang_vel),
            agent_fwd,
            agent_up,
            agent_boost,
            agent_can_jump,
            agent_can_flip,
            rel_goals,
        ],
        dim=-1,
    )

    """
    ---------------------->
    OPP VECTOR
    ---------------------->
    """

    opp_position = state[..., 28:31]
    opp_lin_vel = state[..., 31:34]
    opp_ang_vel = state[..., 34:37]
    opp_fwd = state[..., 37:40]
    opp_up = state[..., 43:46]

    rel_opp_position = to_local(opp_position * pos_div - agent_pos_raw) / POS_SCALE
    rel_opp_lin_vel = to_local(opp_lin_vel * CAR_VEL_DIV - agent_vel_raw) / VEL_SCALE
    opp_ang_vel = to_local(opp_ang_vel)
    opp_fwd = to_local(opp_fwd)
    opp_up = to_local(opp_up)

    opp_boost = state[..., 46:47]
    opp_can_jump = state[..., 90:91]
    opp_can_flip = state[..., 91:92]
    opp_boosting = state[..., 92:93]
    opp_jump_held = state[..., 93:94]

    opp_vec = torch.cat(
        [
            rel_opp_position,
            rel_opp_lin_vel,
            opp_ang_vel,
            opp_fwd,
            opp_up,
            opp_boost,
            opp_can_jump,
            opp_can_flip,
            opp_boosting,
            opp_jump_held,
        ],
        dim=-1,
    )

    """
    ---------------------->
    BALL VECTOR
    ---------------------->
    """

    ball_position = state[..., 0:3]
    ball_lin_vel = state[..., 3:6]
    ball_ang_vel = state[..., 6:9]

    rel_ball_pos = to_local(ball_position * pos_div - agent_pos_raw) / POS_SCALE
    rel_ball_lin_vel = to_local(ball_lin_vel * BALL_VEL_DIV - agent_vel_raw) / VEL_SCALE
    ball_ang_vel = to_local(ball_ang_vel)

    ball_vec = torch.cat([rel_ball_pos, rel_ball_lin_vel, ball_ang_vel], dim=-1)

    """
    ---------------------->
    ENV VECTOR
    ---------------------->
    """
    # seconds_remaining, is_overtime, ball_has_been_hit, own(blue)_score,
    # opp(orange)_score, score_diff, kickoff — self is always blue in the shards,
    # and the mirror augmentation swaps the score columns, so "own = blue slot" holds.
    env_vec = state[..., 47:54]

    """
    ---------------------->
    BOOST VECTOR
    ---------------------->
    """
    # per pad: [is_big, recharge_frac, rel_position(3)] -> 34 x 5, pad-major
    pad_frac = state[..., 54:88]                                       # [..., 34]
    if pad_xyz is None:
        pad_xyz = torch.zeros(34, 3, dtype=state.dtype, device=state.device)
        pad_xyz[:, :2] = torch.as_tensor(PAD_XY, dtype=state.dtype, device=state.device)
    if is_big is None:
        is_big = torch.as_tensor(IS_BIG, dtype=state.dtype, device=state.device)

    rel_pads = pad_xyz - agent_pos_raw.unsqueeze(-2)                   # [..., 34, 3]
    rel_pads = torch.einsum("...ij,...pj->...pi", world_to_local, rel_pads) / POS_SCALE

    is_big = is_big.expand_as(pad_frac).unsqueeze(-1)                  # [..., 34, 1]
    boost_vec = torch.cat([is_big, pad_frac.unsqueeze(-1), rel_pads], dim=-1)
    boost_vec = boost_vec.flatten(-2, -1)                              # [..., 170]

    return self_vec, opp_vec, ball_vec, env_vec, boost_vec


class ObjectEncoder(nn.Module):
    def __init__(self, obj_lengths, latent_dim, hdim):
        super().__init__()

        # build a unique single layer MLP which takes the length of the object
        # and upscales it to the necessary residual dim to be used as a token
        embedding = lambda i: nn.Sequential(nn.Linear(obj_lengths[i], hdim), nn.GELU(), nn.Linear(hdim, latent_dim))

        self.objects = len(obj_lengths)
        self.object_lengths = obj_lengths
        self.object_projections = nn.ModuleList([embedding(i) for i in range(self.objects)])

        # build_obs constants, built ONCE as buffers (per-call creation costs a
        # host->device copy every step and breaks torch.compile without MSVC)
        pad_xyz = torch.zeros(34, 3)
        pad_xyz[:, :2] = torch.as_tensor(PAD_XY, dtype=torch.float32)
        self.register_buffer("pos_div", torch.tensor(POS_DIV), persistent=False)
        self.register_buffer("pad_xyz", pad_xyz, persistent=False)
        self.register_buffer("is_big", torch.as_tensor(IS_BIG, dtype=torch.float32), persistent=False)
        self.register_buffer("goals", torch.tensor(GOALS_RAW), persistent=False)


    def build(self, x):
        """
        x: loader state, [B, 92] or [B, T, 92]. Parses it into the 5 object vectors
        (lengths OBJ_LENGTHS) and encodes each with its own embedding MLP.
        Returns [B, OBJS, D] for single states, [B, T*OBJS, D] for sequences
        (time-major: state 0's objects, then state 1's, ...).
        """
        single = x.dim() == 2
        if single:
            x = x.unsqueeze(1)
        objs = build_obs(x, self.pos_div, self.pad_xyz, self.is_big, self.goals)
        out = torch.stack([proj(o) for proj, o in zip(self.object_projections, objs)], dim=2).flatten(1, 2)


        return out
