"""bc_loader.py — SELF-CONTAINED behavioral-cloning (state, action) loader.

Single-file extract of the BC path from loader.py, with the boost-pad
reconstruction (boost_pad_state.py) inlined so this file has NO local-module
imports. Drop it next to the shards and go. Third-party deps only: torch, numpy,
zstandard.

    from bc_loader import build_bc_loader
    dl, ds = build_bc_loader("data/shards_gc", batch_size=256, discretize=True)
    for state, action in dl:          # state[B,60] float32 ; action[B,8] int64
        logits = policy(state)        # list of 8 tensors sized ds.bin_counts
        loss = sum(F.cross_entropy(logits[j], action[:, j]) for j in range(8))

CLI sanity check:
    python bc_loader.py --shards data/shards_gc --discretize [--mirror] [--pad-state]

--------------------------------------------------------------------------------
What it yields
--------------------------------------------------------------------------------
Per timestep: (state, action), aligned at the same frame t.
  state  = the OBSERVATION: ball(9) + self-car physical(22) + opp-car physical(22)
           + env(7) = 60 dims. BOTH cars' 8 action columns are EXCLUDED (the
           opponent's controller inputs aren't observable at play time). 94 dims
           if pad_state=True (appends 34 boost-pad recharge cols).
  action = the self player's 8 controls (throttle, steer, pitch, yaw, roll, jump,
           boost, handbrake). float32 in [-1,1]/{0,1} by default, OR int64
           multi-discrete class indices when discretize=True.

Shard format (feature values are RAW carball units; see _phys_divisor for scales):
  shard_NNNNN.zst   zstd-compressed float16 bytes, reshape to [total_frames, feat]
  shard_NNNNN.json  {dtype, shape, fps, feature_names, replays:[{id,start,length,...}]}
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd
from torch.utils.data import IterableDataset, get_worker_info


# =========================================================================== #
# Shard IO
# =========================================================================== #
def load_shard(zst_path):
    """Return (arr[frames, feat] float array, meta dict)."""
    zst_path = Path(zst_path)
    meta = json.loads(zst_path.with_suffix(".json").read_text())
    raw = zstd.ZstdDecompressor().decompress(zst_path.read_bytes())
    arr = np.frombuffer(raw, dtype=np.dtype(meta["dtype"])).reshape(meta["shape"])
    return arr, meta


# =========================================================================== #
# Normalization
# =========================================================================== #
def compute_norm_stats(shards_dir, max_frames=1_000_000, save=True):
    """Streaming per-feature mean/std over up to `max_frames` frames. Constant
    columns get std=1 (no scaling). Saved to shards/norm_stats.npz if save=True.
    Only needed if you use normalize=True (z-score); the default is 'physical'."""
    files = sorted(glob.glob(str(Path(shards_dir) / "shard_*.zst")))
    if not files:
        raise FileNotFoundError(f"no shard_*.zst in {shards_dir}")
    s = ss = None
    n = 0
    names = None
    for f in files:
        arr, meta = load_shard(f)
        a = arr.astype(np.float64)
        names = meta["feature_names"]
        s = a.sum(0) if s is None else s + a.sum(0)
        ss = (a * a).sum(0) if ss is None else ss + (a * a).sum(0)
        n += len(a)
        if n >= max_frames:
            break
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
    std = np.where(std < 1e-6, 1.0, std)          # constant cols -> leave as-is
    mean, std = mean.astype(np.float32), std.astype(np.float32)
    if save:
        np.savez(Path(shards_dir) / "norm_stats.npz",
                 mean=mean, std=std, feature_names=np.array(names))
    return mean, std


def _load_norm(shards_dir, normalize):
    """Resolve the `normalize` arg -> (mean, std) or None."""
    if normalize is False or normalize is None:
        return None
    if isinstance(normalize, (tuple, list)):
        return np.asarray(normalize[0], np.float32), np.asarray(normalize[1], np.float32)
    p = Path(shards_dir) / "norm_stats.npz"
    if not p.exists():
        raise FileNotFoundError("normalize=True but norm_stats.npz missing — "
                                "run compute_norm_stats(shards_dir) first")
    d = np.load(p, allow_pickle=True)
    return d["mean"], d["std"]


# --- Physical-constant normalization (the default) ------------------------- #
# Divide each feature by its KNOWN game bound so inputs land in ~[-1,1], then clip.
# Deterministic, train/deploy-consistent, RLGym-style. Raw-unit reminders: velocity
# is x10 uu/s, angular velocity is x1000 rad/s, boost is a 0-255 byte, orientation
# is fwd/right/up unit vectors, actions already normalized.
# NOTE: the three *_active columns are treated as >0 flags here — but they are
# actually climbing COUNTERS, not booleans, so this flag treatment is imperfect.
# For BC they live in the opponent/self physical block; consider dropping or
# converting to event-onsets upstream if they hurt.
_PI = float(np.pi)


def _phys_divisor(name):
    """(divisor, is_flag) for one feature. is_flag -> threshold >0 to {0,1}
    instead of scaling. divisor 1.0 -> leave as-is (already normalized)."""
    if ".act." in name:                      # controller inputs already in [-1,1]/{0,1}
        return 1.0, False
    if name.endswith(("jump_active", "dodge_active", "double_jump_active")):
        return 1.0, True                     # counter -> boolean (imperfect; see note)
    if name.startswith("ball."):
        if "ang_vel" in name: return 6000.0, False       # 6 rad/s x1000
        if "vel" in name:     return 60000.0, False      # 6000 uu/s x10
        if name.endswith("pos_x"): return 4096.0, False
        if name.endswith("pos_y"): return 6000.0, False  # back NET (goal recess), not wall
        if name.endswith("pos_z"): return 2044.0, False
        if "rot" in name: return _PI, False
    if name.startswith("player.") or name.startswith("opponent."):
        if "ang_vel" in name: return 5500.0, False       # 5.5 rad/s x1000
        if "vel" in name:     return 23000.0, False      # 2300 uu/s x10
        if name.endswith("pos_x"): return 4096.0, False
        if name.endswith("pos_y"): return 6000.0, False  # back NET (goal recess), not wall
        if name.endswith("pos_z"): return 2044.0, False
        if "rot" in name: return _PI, False
        if name.endswith(".boost"): return 255.0, False
    if name.startswith("env."):
        if name.endswith("seconds_remaining"): return 300.0, False
        if name.endswith(("blue_score", "orange_score", "score_diff")): return 10.0, False
        # is_overtime / ball_has_been_hit / kickoff / pad_recharge_* -> already 0-1
    return 1.0, False


def build_physical_norm(feature_names):
    """-> (scale[F] float32 multiplier = 1/bound, flag_mask[F] bool)."""
    scale = np.ones(len(feature_names), np.float32)
    flag = np.zeros(len(feature_names), dtype=bool)
    for i, n in enumerate(feature_names):
        div, is_flag = _phys_divisor(n)
        scale[i] = 1.0 / div
        flag[i] = is_flag
    return scale, flag


def apply_physical_norm(a, scale, flag):
    """a[N,F] raw -> physically normalized, clipped to [-1,1]. Flag columns become
    (x>0) booleans; already-[0,1] columns (booleans, pads) pass through unclipped."""
    out = a * scale
    if flag.any():
        out[:, flag] = (a[:, flag] > 0.0).astype(np.float32)
    np.clip(out, -1.0, 1.0, out=out)
    return out


# =========================================================================== #
# Team-perspective mirror (RLGym-sim invert): 180deg rotation about z. Flips
# every world vector's x,y (z stays), swaps the two cars (incl their actions —
# car-relative controls are invariant under the rotation, they just travel with
# the car), swaps blue<->orange score. Used for the mirror=True 2x augmentation.
# =========================================================================== #
def build_invert_plan(feature_names):
    """Precompute the team invert -> (neg[F], yaw_cols, perm[F])."""
    F = len(feature_names)
    neg = np.ones(F, np.float32)
    yaw_cols = []                                   # orientation is fwd/right/up, no euler yaw
    idx = {n: i for i, n in enumerate(feature_names)}
    for i, n in enumerate(feature_names):
        base = n.rsplit(".", 1)[-1]
        if base.endswith("_x") or base.endswith("_y") or base == "score_diff":
            neg[i] = -1.0
    perm = list(range(F))
    for i, n in enumerate(feature_names):
        if n.startswith("player."):
            j = idx.get("opponent." + n.split(".", 1)[1])
            if j is not None:
                perm[i], perm[j] = j, i
    if "env.blue_score" in idx and "env.orange_score" in idx:
        b, o = idx["env.blue_score"], idx["env.orange_score"]
        perm[b], perm[o] = o, b
    return neg, np.array(yaw_cols, dtype=int), np.array(perm, dtype=int)


def apply_invert(a, plan):
    """Invert a frame [N,F] (RAW units) to the opposite team perspective. Apply
    BEFORE normalization."""
    neg, yaw_cols, perm = plan
    out = a * neg
    if len(yaw_cols):
        out[:, yaw_cols] = (out[:, yaw_cols] + np.pi + np.pi) % (2 * np.pi) - np.pi
    return out[:, perm]


# =========================================================================== #
# Live-play mask — drop dead-time noise (kickoff freeze / post-goal / demos).
# =========================================================================== #
def live_play_mask(seg, feature_names, resume="go", freeze_speed=1000.0,
                   keep_countdown=False, keep_post_goal=False):
    """Per-frame boolean over ONE replay's rows: True = live play, False = noise.
    Drops the kickoff freeze/pre-touch, the post-goal explosion+reset window, and
    demolished-car frames (position nan->0). `resume`: "go" keeps the kickoff
    drive-to-ball, "first_touch" drops the whole pre-touch kickoff. Call PER replay
    (scores are cumulative within a replay).
      keep_countdown : keep the pre-touch kickoff frames, INCLUDING the frozen
        countdown. Deploy starts from exactly this stationary state; dropping it
        leaves a coverage hole the model fills with the no-op action.
      keep_post_goal : keep the goal->reset window. CAUTION: the recorded ball is
        frozen (vel=0) for the whole ~7s window, so these obs are physically
        inconsistent; car physics is real but labels are ~30% celebration idle."""
    def col(name):
        return seg[:, feature_names.index(name)]

    bhh = col("env.ball_has_been_hit") >= 0.5
    total_score = col("env.blue_score") + col("env.orange_score")
    dead = ~bhh                                  # freeze + pre-first-touch
    goal_dead = np.zeros(len(seg), dtype=bool)
    goal_frames = np.where(np.diff(total_score) > 0)[0] + 1
    for g in goal_frames:                        # goals are few per game
        j = g
        while j < len(seg) and bhh[j]:           # explosion: goal -> reset
            goal_dead[j] = True
            j += 1
    dead |= goal_dead

    if resume == "go":
        # keep the drive-to-ball: within each dead span, un-drop everything after
        # the last frozen frame (the countdown ends -> car may move).
        vel = np.stack([col("player.vel_x"), col("player.vel_y"),
                        col("player.vel_z")], axis=1).astype(np.float32)
        speed = np.sqrt((vel ** 2).sum(axis=1))   # float32: fp16 vels overflow squared
        frozen = speed < freeze_speed
        d = dead.astype(np.int8)
        edges = np.where(np.diff(np.concatenate([[0], d, [0]])) != 0)[0]
        for k in range(0, len(edges), 2):        # each dead run [a, b)
            a, b = edges[k], edges[k + 1]
            fz = np.where(frozen[a:b])[0]
            if len(fz):                          # resume after last frozen frame
                dead[a + fz[-1] + 1: b] = False

    # keep-flags apply AFTER the resume logic so its spans (and therefore the
    # base mask) are unchanged: each flag strictly ADDS frames back.
    if keep_countdown:
        dead &= bhh                              # un-drop all pre-touch frames
    if keep_post_goal:
        dead &= ~goal_dead                       # un-drop goal -> reset windows

    # demolished car: position comes through as all-zero for ~3s; mark dead.
    for who in ("player", "opponent"):
        dead |= ((col(f"{who}.pos_x") == 0) & (col(f"{who}.pos_y") == 0)
                 & (col(f"{who}.pos_z") == 0))
    return ~dead


# =========================================================================== #
# Boost-pad reconstruction (inlined from boost_pad_state.py) — only used when
# pad_state=True. Replays don't store pad state; rebuild it from car positions.
# =========================================================================== #
BOOST_PADS = np.array([
    [    0.0, -4240.0, 0], [-1792.0, -4184.0, 0], [ 1792.0, -4184.0, 0],
    [-3072.0, -4096.0, 1], [ 3072.0, -4096.0, 1], [ -940.0, -3308.0, 0],
    [  940.0, -3308.0, 0], [    0.0, -2816.0, 0], [-3584.0, -2484.0, 0],
    [ 3584.0, -2484.0, 0], [-1788.0, -2300.0, 0], [ 1788.0, -2300.0, 0],
    [-2048.0, -1036.0, 0], [    0.0, -1024.0, 0], [ 2048.0, -1036.0, 0],
    [-3584.0,     0.0, 1], [-1024.0,     0.0, 0], [ 1024.0,     0.0, 0],
    [ 3584.0,     0.0, 1], [-2048.0,  1036.0, 0], [    0.0,  1024.0, 0],
    [ 2048.0,  1036.0, 0], [-1788.0,  2300.0, 0], [ 1788.0,  2300.0, 0],
    [-3584.0,  2484.0, 0], [ 3584.0,  2484.0, 0], [    0.0,  2816.0, 0],
    [ -940.0,  3308.0, 0], [  940.0,  3308.0, 0], [-3072.0,  4096.0, 1],
    [ 3072.0,  4096.0, 1], [-1792.0,  4184.0, 0], [ 1792.0,  4184.0, 0],
    [    0.0,  4240.0, 0],
], dtype=np.float64)
PAD_XY   = BOOST_PADS[:, :2]                       # [34, 2]
IS_BIG   = BOOST_PADS[:, 2].astype(bool)           # [34]
PAD_R    = np.where(IS_BIG, 208.0, 144.0)          # pickup radius (uu)
RESPAWN  = np.where(IS_BIG, 10.0, 4.0)             # seconds
N_PADS   = len(BOOST_PADS)
CAR_MARGIN_DEFAULT = 30.0
Z_MAX_DEFAULT = 200.0
# names for the 34 appended env columns (recharge fraction: 0=available, ->1 just picked)
PAD_FEATURE_NAMES = [f"env.pad_recharge_{i:02d}" for i in range(N_PADS)]


def _seg_pad_dist(xy):
    """Point-to-segment distance from every pad to each consecutive car segment."""
    a = xy[:-1]
    d = xy[1:] - a
    dd = (d * d).sum(1)
    ap = PAD_XY[None] - a[:, None]
    t = (ap * d[:, None]).sum(2) / np.maximum(dd[:, None], 1e-9)
    t = np.clip(t, 0.0, 1.0)
    proj = a[:, None] + t[..., None] * d[:, None]
    return np.linalg.norm(PAD_XY[None] - proj, axis=2)


def reconstruct_replay(seg, fnames, fps=10, car_margin=CAR_MARGIN_DEFAULT,
                       z_max=Z_MAX_DEFAULT, with_recharge=False):
    """seg: [n, feat] one replay. Returns pad_active[n, 34] (1=available, 0=recharging);
    optionally also pad_recharge[n, 34] in [0,1]."""
    ix = {n: i for i, n in enumerate(fnames)}
    n = len(seg)
    eff_r2 = (PAD_R + car_margin) ** 2

    def car(prefix):
        return (np.stack([seg[:, ix[f"{prefix}.pos_x"]],
                          seg[:, ix[f"{prefix}.pos_y"]]], axis=1).astype(np.float64),
                seg[:, ix[f"{prefix}.pos_z"]].astype(np.float64))

    self_xy, self_z = car("player")
    opp_xy,  opp_z  = car("opponent")

    overlap = np.zeros((n, N_PADS), dtype=bool)
    for xy, z in ((self_xy, self_z), (opp_xy, opp_z)):
        dist = _seg_pad_dist(xy)
        on_ground = (np.minimum(z[:-1], z[1:]) < z_max)[:, None]
        overlap[1:] |= (dist * dist < eff_r2) & on_ground

    respawn_frames = np.ceil(RESPAWN * fps).astype(int)
    available_at = np.zeros(N_PADS, dtype=int)
    active = np.ones((n, N_PADS), dtype=np.float32)
    recharge = np.zeros((n, N_PADS), dtype=np.float32) if with_recharge else None

    for p in range(N_PADS):
        rf = int(respawn_frames[p])
        hit_frames = np.nonzero(overlap[:, p])[0]
        picks = []
        for f in hit_frames:
            if f >= available_at[p]:
                picks.append(f)
                available_at[p] = f + rf
        for f in picks:
            end = min(n, f + rf)
            active[f:end, p] = 0.0
            if with_recharge:
                k = np.arange(f, end)
                recharge[f:end, p] = 1.0 - (k - f) / rf
    return (active, recharge) if with_recharge else active


def replay_pad_recharge(seg, fnames, fps=10, car_margin=CAR_MARGIN_DEFAULT,
                        z_max=Z_MAX_DEFAULT):
    """[n, 34] recharge fraction per pad for ONE replay (0=available, 1=just picked)."""
    _, recharge = reconstruct_replay(seg, fnames, fps=fps, car_margin=car_margin,
                                     z_max=z_max, with_recharge=True)
    return recharge


def shard_pad_recharge(arr, meta, car_margin=CAR_MARGIN_DEFAULT, z_max=Z_MAX_DEFAULT):
    """[total, 34] pad-recharge columns for a whole shard, reconstructed PER REPLAY
    from RAW positions (before any normalization)."""
    fnames = meta["feature_names"]
    fps = meta.get("fps", 10)
    a = arr.astype(np.float32)
    pads = np.zeros((len(a), N_PADS), dtype=np.float32)
    for r in meta["replays"]:
        lo, L = r["start"], r["start"] + r["length"]
        pads[lo:L] = replay_pad_recharge(a[lo:L], fnames, fps=fps,
                                         car_margin=car_margin, z_max=z_max)
    return pads


# =========================================================================== #
# Jump / flip availability reconstruction (jump_flags=True). Replays do NOT store
# the car's jump-state machine, so the raw `*_active` columns are climbing COUNTERS
# (useless as-is). We reconstruct two clean 0/1 flags PER CAR:
#   can_jump : a first jump is available  -> car is on a surface (floor/wall/ceiling).
#   can_flip : a dodge/double-jump is available -> airborne, within 1.25s of leaving
#              a surface, and not yet consumed this air-period.
# Validated on GC data: 96% of observed flip/double-jump events fall in the 1.25s
# window; the consume-once refinement makes the flag 87% consistent with the first
# flip per air-period. This is a reconstruction (not ground truth) — wall/ceiling
# contact and ledge "coyote" jumps are approximated. Counter DELTAS are the reliable
# event signal (corroborated by z-motion + act.jump); the raw counts are not.
# =========================================================================== #
JF_FLOOR_Z = 40.0        # resting car sits ~17uu; <40 = on floor (bumps included)
JF_CEIL_Z = 2004.0       # ceiling at 2044
JF_WALL_X = 4056.0       # side walls at 4096
JF_WALL_Y = 5080.0       # back walls at 5120
JF_FLIP_WINDOW_S = 1.25  # dodge is available for 1.25s after leaving the ground
JF_BALL_TOUCH_R = 170.0  # ball radius ~93 + belly/wheel clearance: flip-reset range
# can_flip is emitted as the REMAINING WINDOW FRACTION (1 just after leaving a
# surface -> 0 at expiry/after consumption), not a boolean — "flip expires in
# 0.1s" and "flip fresh for 1.1s" are different states. Airborne underside
# contact with the ball restarts the window (flip reset). can_jump stays the
# position-threshold boolean (deploy mirrors it; see play.py).
JUMP_FLAG_NAMES = ["player.can_jump", "player.can_flip",
                   "opponent.can_jump", "opponent.can_flip"]
# the 6 raw counter columns these flags REPLACE in the observation
_COUNTER_SUFFIXES = ("jump_active", "dodge_active", "double_jump_active")

# opp_buttons=True: append the opponent's two VISUALLY OBSERVABLE inputs (boost
# flames, jump animation) to the obs. Demonstrators reacted to these on screen;
# they are NOT hidden information like the rest of opponent.act.*.
OPP_BUTTON_NAMES = ["opponent.boosting", "opponent.jump_held"]
_OPP_BUTTON_COLS = ["opponent.act.boost", "opponent.act.jump"]


def _car_jump_flags(seg, ix, prefix, win):
    """(can_jump[n], flip_frac[n]) float32 for one car in one replay segment.
    flip_frac = remaining flip-window fraction in (0,1], 0 when unavailable."""
    z = seg[:, ix[f"{prefix}.pos_z"]]
    x = seg[:, ix[f"{prefix}.pos_x"]]
    y = seg[:, ix[f"{prefix}.pos_y"]]
    on_surf = (z < JF_FLOOR_Z) | (z > JF_CEIL_Z) | (np.abs(x) > JF_WALL_X) | (np.abs(y) > JF_WALL_Y)
    n = len(seg)
    idx = np.arange(n)
    can_jump = on_surf.astype(np.float32)            # (ledge coyote-jump not modeled)

    # flip reset: airborne underside ball contact restarts the flip window
    car = np.stack([x, y, z], axis=1).astype(np.float64)
    ball = np.stack([seg[:, ix["ball.pos_x"]], seg[:, ix["ball.pos_y"]],
                     seg[:, ix["ball.pos_z"]]], axis=1).astype(np.float64)
    up = np.stack([seg[:, ix[f"{prefix}.up_x"]], seg[:, ix[f"{prefix}.up_y"]],
                   seg[:, ix[f"{prefix}.up_z"]]], axis=1).astype(np.float64)
    rel = ball - car
    touch = (((rel ** 2).sum(1) < JF_BALL_TOUCH_R ** 2)
             & ((rel * up).sum(1) < 0.0) & ~on_surf)
    surf_or_reset = on_surf | touch

    last_surf = np.maximum.accumulate(np.where(surf_or_reset, idx, -1))
    since = idx - last_surf                          # 0 on surface/reset, else airborne
    flip_frac = np.where(since > 0,
                         np.clip((win - since + 1) / win, 0.0, 1.0),
                         0.0).astype(np.float32)
    # consume-once: after the first dodge/double-jump of an air-period, flip is gone.
    dc = np.round(seg[:, ix[f"{prefix}.dodge_active"]])
    dj = np.round(seg[:, ix[f"{prefix}.double_jump_active"]])
    consume = (np.concatenate([[False], np.diff(dc) > 0])
               | np.concatenate([[False], np.diff(dj) > 0]))
    nxt = np.minimum.accumulate(np.where(surf_or_reset, idx, n)[::-1])[::-1]
    for e in np.nonzero(consume)[0]:
        flip_frac[e + 1: nxt[e]] = 0.0
    return can_jump, flip_frac


def reconstruct_jump_flags(seg, fnames, fps=10):
    """[n, 4] float32: (player.can_jump, player.can_flip, opponent.can_jump,
    opponent.can_flip) for ONE replay segment (RAW units)."""
    ix = {n: i for i, n in enumerate(fnames)}
    win = int(round(JF_FLIP_WINDOW_S * fps))
    pj, pf = _car_jump_flags(seg, ix, "player", win)
    oj, of = _car_jump_flags(seg, ix, "opponent", win)
    return np.stack([pj, pf, oj, of], axis=1).astype(np.float32)


def shard_jump_flags(arr, meta):
    """[total, 4] jump/flip flags for a whole shard, reconstructed PER REPLAY from
    RAW positions (row ranges never cross a replay)."""
    fnames = meta["feature_names"]
    fps = meta.get("fps", 10)
    a = arr.astype(np.float32)
    out = np.zeros((len(a), 4), np.float32)
    for r in meta["replays"]:
        lo, L = r["start"], r["start"] + r["length"]
        out[lo:L] = reconstruct_jump_flags(a[lo:L], fnames, fps=fps)
    return out


# =========================================================================== #
# Jump-label repair (fix_jump_labels=True). At 10 fps act.jump is a BUTTON-STATE
# sample: ~50% of dodges show jump=0 at the event frame (the tap fell between
# samples) and ~15% read as an ambiguous hold, so the labels cannot express most
# flips. The jump/dodge/double-jump COUNTER DELTAS are the reliable event signal
# (see jump-flag notes above) — inject the lost press: jump=1 at the event frame,
# jump=0 the frame before (projects held-through dodges onto the release->press
# the game's state machine actually requires; behaviorally identical).
# =========================================================================== #
def _counter_events(seg, ix, who, counter):
    cnt = np.round(seg[:, ix[f"{who}.{counter}"]])
    return np.nonzero(np.diff(cnt) > 0)[0] + 1


def fix_jump_labels(seg, fnames):
    """In-place act.jump repair for BOTH cars over ONE replay segment (RAW units).
    Flip events (dodge/double-jump) get a hard press at the event frame and a hard
    release the frame before. A first-jump press colliding with that release (fast
    jump->dodge, ~40%% of flips) is retimed ONE frame earlier — press(e-2),
    release(e-1), press(e) — so the sequence stays executable with hold semantics.
    Returns the number of frames whose jump label changed."""
    ix = {n: i for i, n in enumerate(fnames)}
    changed = 0
    for who in ("player", "opponent"):
        jcol = ix[f"{who}.act.jump"]
        j = seg[:, jcol]
        before = j.copy()
        flips = set(np.concatenate([_counter_events(seg, ix, who, "dodge_active"),
                                    _counter_events(seg, ix, who, "double_jump_active")]).tolist())
        # adjacent flip events are carball jitter (one flip per air period): keep the first
        flips = {e for e in flips if (e - 1) not in flips}
        firsts = _counter_events(seg, ix, who, "jump_active")
        firsts = firsts[~np.isin(firsts - 1, firsts)]      # same climb dedup
        for e in flips:                          # hard: press at e, release at e-1
            j[e] = 1.0
            if e >= 1:
                j[e - 1] = 0.0
        for f in firsts:
            if (f in flips) or (f + 1 in flips):  # collides with a flip's release
                t = f - 1 if (f + 1 in flips) else f - 2
            else:
                t = f
            if t < 0:
                continue
            j[t] = 1.0                           # the (possibly retimed) first press
            if t >= 1 and (t - 1) not in flips:
                j[t - 1] = 0.0                   # guarantee a fresh 0->1 edge
        changed += int((j != before).sum())
    return changed


def fix_dodge_directions(seg, fnames):
    """In-place act.pitch/act.yaw repair for BOTH cars over ONE replay segment
    (RAW units). ~90% of dodge events carry a neutral stick label (the ~50ms
    flick falls between 10 fps samples), so the press injected by
    fix_jump_labels decodes as a DIRECTIONLESS double-jump. The dodge impulse
    is recoverable from physics: horizontal delta-v over (e-1, e], rotated into
    the car's pre-dodge heading, IS the applied dodge direction. Surviving
    stick labels are overridden too — a large share are flip-cancel artifacts
    (label points opposite the measured impulse). Writes a full-deflection
    stick (max component +-1) at the event frame and zeroes roll there;
    downstream discretization snaps to bins. Returns events repaired."""
    ix = {n: i for i, n in enumerate(fnames)}
    changed = 0
    for who in ("player", "opponent"):
        dodges = _counter_events(seg, ix, who, "dodge_active")
        if not len(dodges):
            continue
        djs = set(_counter_events(seg, ix, who, "double_jump_active").tolist())
        keep = set()
        for e in dodges:
            if e >= 1 and e not in djs and (e - 1) not in keep:
                keep.add(e)
        vel = seg[:, [ix[f"{who}.vel_x"], ix[f"{who}.vel_y"]]]
        fwd = seg[:, [ix[f"{who}.fwd_x"], ix[f"{who}.fwd_y"]]]
        pcol, ycol, rcol = (ix[f"{who}.act.pitch"], ix[f"{who}.act.yaw"],
                            ix[f"{who}.act.roll"])
        tcol, scol, hcol = (ix[f"{who}.act.throttle"], ix[f"{who}.act.steer"],
                            ix[f"{who}.act.handbrake"])
        for e in keep:
            dv = vel[e] - vel[e - 1]
            f2 = fwd[e - 1]
            fn = np.linalg.norm(f2)
            if fn < 1e-3 or np.linalg.norm(dv) < 1e-3:
                continue                       # nose-vertical / no impulse: skip
            f2 = f2 / fn
            ahead = float(dv @ f2)
            side = float(dv @ np.array([f2[1], -f2[0]]))   # car-right component
            m = max(abs(ahead), abs(side))
            seg[e, pcol] = -ahead / m          # stick fwd = pitch -1 (front flip)
            seg[e, ycol] = side / m
            seg[e, rcol] = 0.0
            # canonicalize the flip-irrelevant axes so the lookup snap cannot
            # trade the stick away for a throttle/steer match (game ignores
            # these during the dodge tick anyway)
            seg[e, tcol] = 1.0
            seg[e, scol] = 0.0
            seg[e, hcol] = 0.0
            changed += 1
    return changed


# =========================================================================== #
# BC state/action split + multi-discrete quantization
# =========================================================================== #
BC_ACTION_PREFIX = "player.act."
_ACTION_PREFIXES = ("player.act.", "opponent.act.")

# Multi-discrete bin CENTERS per axis, from the empirical action distribution over
# ~1.8M GC+ frames: steer needs fine bins (34% intermediate mass); throttle near
# bang-bang; pitch/yaw/roll ~80% zero + reconstructed/noisy -> 5 bins; buttons binary.
# ODD counts on continuous axes so 0 (neutral) is always an exact center.
# Head sizes -> [3, 7, 5, 5, 5, 2, 2, 2]. Persist this as the action schema so
# training and RLGym deploy use IDENTICAL bins.
_T = 1.0 / 3.0
BC_BINS = {
    "throttle":  [-1.0, 0.0, 1.0],
    "steer":     [-1.0, -2 * _T, -_T, 0.0, _T, 2 * _T, 1.0],
    "pitch":     [-1.0, -0.5, 0.0, 0.5, 1.0],
    "yaw":       [-1.0, -0.5, 0.0, 0.5, 1.0],
    "roll":      [-1.0, -0.5, 0.0, 0.5, 1.0],
    "jump":      [0.0, 1.0],
    "boost":     [0.0, 1.0],
    "handbrake": [0.0, 1.0],
}


def bc_bin_centers(action_names):
    """Bin-center arrays per action column, in the order `action_names` gives."""
    return [np.asarray(BC_BINS[n.split(".")[-1]], np.float32) for n in action_names]


def discretize_actions(act, centers):
    """Continuous act[N,8] -> int64 class indices[N,8] (nearest bin center per axis)."""
    out = np.empty(act.shape, np.int64)
    for j, c in enumerate(centers):
        edges = (c[:-1] + c[1:]) / 2.0
        out[:, j] = np.digitize(act[:, j], edges)
    return out


def decode_actions(idx, centers):
    """Inverse of discretize: int class indices[...,8] -> continuous values[...,8]."""
    idx = np.asarray(idx)
    out = np.empty(idx.shape, np.float32)
    for j, c in enumerate(centers):
        out[..., j] = c[np.clip(idx[..., j], 0, len(c) - 1)]
    return out


# Lookup-table action space (action_lookup=...): instead of 8 per-axis class
# indices, each frame's action maps to its nearest entry of a [K, 8] table of
# controller values (e.g. training/action_table.npy, mined from the replays) and
# the loader yields ONE int64 label in [0, K). Buttons are weighted 3x in the
# nearest-entry metric so a match never trades a jump/boost/handbrake flip for
# analog error. Deploy decode is table[label].
_LOOKUP_BUTTON_WEIGHT = np.array([1, 1, 1, 1, 1, 3, 3, 3], np.float32)


def build_lookup_relabel(table, centers, chunk=4096):
    """[prod(bin_counts)] int64: nearest table row for every 8-axis combo id."""
    sizes = [len(c) for c in centers]
    combos = np.stack(np.unravel_index(np.arange(int(np.prod(sizes))), sizes,
                                       order="F"), axis=1)
    dec = decode_actions(combos, centers)                       # [N, 8] bin centers
    out = np.empty(len(dec), np.int64)
    for i in range(0, len(dec), chunk):
        c = dec[i:i + chunk]
        dist = (((c[:, None] - table[None]) * _LOOKUP_BUTTON_WEIGHT) ** 2).sum(-1)
        out[i:i + chunk] = dist.argmin(1)
    return out


def bc_split_indices(feature_names):
    """(obs_idx, action_idx): action = the 8 self `player.act.*` (BC target);
    obs = every column that is NOT a controller input of either car."""
    action_idx = [i for i, n in enumerate(feature_names) if n.startswith(BC_ACTION_PREFIX)]
    obs_idx = [i for i, n in enumerate(feature_names)
               if not any(n.startswith(p) for p in _ACTION_PREFIXES)]
    return obs_idx, action_idx


# =========================================================================== #
# BC dataset + loader
# =========================================================================== #
class BCDataset(IterableDataset):
    """Streams (state, action) timesteps for behavioral cloning.

    state[obs_dim] float32  — normalized observation (no action cols)
    action[8]     float32 (or int64 if discretize=True) — the self player's controls

      normalize : "physical" (default, fixed game-bound scaling -> [-1,1]),
                  True/(mean,std) (z-score via norm_stats.npz), or False (raw).
      drop_noise: skip kickoff-freeze / post-goal / demo frames (live_play_mask).
      resume    : "go" | "first_touch" — where each dead span ends.
      pad_state : append the 34 boost-pad recharge cols to the observation.
      mirror    : also emit the RLGym team-inverted view (correct free 2x data).
      discretize: yield int64 multi-discrete class indices (head sizes bin_counts)
                  instead of floats; map back with self.decode(idx).
      action_lookup: path to (or array of) a [K, 8] lookup table of controller
                  values; yields ONE int64 label in [0, K) per frame (nearest
                  table entry). Mutually exclusive with discretize. Decode with
                  self.decode(label) -> continuous 8-dim action.
    """

    def __init__(self, shards_dir, normalize="physical", shuffle=True, seed=0,
                 drop_noise=True, resume="go", pad_state=False, mirror=False,
                 discretize=False, jump_flags=True, action_lookup=None,
                 fix_jump_labels=False, opp_buttons=False, batch_frames=None,
                 keep_countdown=False, keep_post_goal=False):
        self.files = sorted(glob.glob(str(Path(shards_dir) / "shard_*.zst")))
        if not self.files:
            raise FileNotFoundError(f"no shard_*.zst in {shards_dir}")
        self.shuffle, self.seed = shuffle, seed
        self.drop_noise, self.resume = drop_noise, resume
        # keep_countdown/keep_post_goal: un-drop dead-time classes (see live_play_mask)
        self.keep_countdown, self.keep_post_goal = keep_countdown, keep_post_goal
        self.pad_state, self.mirror = pad_state, mirror
        self.discretize = discretize
        # jump_flags=True: drop the 6 broken *_active counter columns from the obs
        # and append 4 reconstructed 0/1 flags (player/opponent can_jump/can_flip).
        self.jump_flags = jump_flags
        # fix_jump_labels=True: repair act.jump from the counter-delta events so
        # dodges lost by 10 fps button-state sampling become expressible labels.
        self.fix_jump_labels = fix_jump_labels
        # opp_buttons=True: append opponent boosting/jump_held (visible cues).
        self.opp_buttons = opp_buttons
        # batch_frames=N: yield pre-stacked batches [N, state_dim]/[N] instead of
        # single frames — avoids per-frame python/collate overhead (~10x+ faster).
        # Use DataLoader(batch_size=None) with this.
        self.batch_frames = batch_frames

        _, meta = load_shard(self.files[0])
        self.base_names = list(meta["feature_names"])            # full frame (raw)
        self.obs_idx, self.action_idx = bc_split_indices(self.base_names)
        if jump_flags:                                           # drop counter cols from obs
            self.obs_idx = [i for i in self.obs_idx
                            if not self.base_names[i].endswith(_COUNTER_SUFFIXES)]
        self.obs_idx = np.array(self.obs_idx)
        self.action_idx = np.array(self.action_idx)
        self.obs_names = [self.base_names[i] for i in self.obs_idx]
        self.action_names = [self.base_names[i] for i in self.action_idx]

        # physical norm is built on the OBS feature subset (name-based divisors)
        self.physical = isinstance(normalize, str) and normalize == "physical"
        if self.physical:
            self.phys_scale, self.phys_flag = build_physical_norm(self.obs_names)
            self.mean = self.std = None
        else:
            norm = _load_norm(shards_dir, normalize)
            if norm is not None:                                 # subset stats to obs cols
                self.mean, self.std = norm[0][self.obs_idx], norm[1][self.obs_idx]
            else:
                self.mean = self.std = None

        # obs column order: [physics/env (minus counters)] + [pads?] + [jump flags?]
        # + [opp buttons?]
        self.feature_names = list(self.obs_names)
        if pad_state:
            self.feature_names = self.feature_names + PAD_FEATURE_NAMES
        if jump_flags:
            self.feature_names = self.feature_names + JUMP_FLAG_NAMES
        if opp_buttons:
            self.feature_names = self.feature_names + OPP_BUTTON_NAMES
        self._opp_btn_idx = np.array([self.base_names.index(c)
                                      for c in _OPP_BUTTON_COLS])
        self.state_dim = len(self.feature_names)
        self.action_dim = len(self.action_idx)
        self.invert_plan = build_invert_plan(self.base_names) if mirror else None
        self.bin_centers = bc_bin_centers(self.action_names)
        self.bin_counts = [len(c) for c in self.bin_centers]

        self.lookup_table = None
        if action_lookup is not None:
            if discretize:
                raise ValueError("discretize and action_lookup are mutually exclusive")
            if isinstance(action_lookup, (str, Path)):
                action_lookup = np.load(action_lookup)
            self.lookup_table = np.asarray(action_lookup, np.float32)   # [K, 8]
            if self.lookup_table.shape[1] != self.action_dim:
                raise ValueError(f"lookup table must be [K, {self.action_dim}]")
            self.n_actions = len(self.lookup_table)
            self._radix = np.concatenate(
                [[1], np.cumprod(self.bin_counts[:-1])]).astype(np.int64)
            self._relabel = build_lookup_relabel(self.lookup_table, self.bin_centers)

    def decode(self, idx):
        """Class indices -> continuous controller values[...,8].
        Lookup mode: labels[...] -> table rows. Multi-discrete: indices[...,8]."""
        if self.lookup_table is not None:
            return self.lookup_table[np.asarray(idx)]
        return decode_actions(idx, self.bin_centers)

    def _finalize_obs(self, obs, pads, flags, buttons=None):
        if self.physical:
            obs = apply_physical_norm(obs, self.phys_scale, self.phys_flag)
        elif self.mean is not None:
            obs = (obs - self.mean) / self.std
        parts = [obs]
        if pads is not None:
            parts.append(pads)                 # already 0-1
        if flags is not None:
            parts.append(flags)                # already 0-1
        if buttons is not None:
            parts.append(buttons)              # already 0/1
        return np.concatenate(parts, axis=1) if len(parts) > 1 else obs

    def __iter__(self):
        info = get_worker_info()
        files = self.files[info.id:: info.num_workers] if info else self.files
        # fresh order every epoch: worker seeds change per DataLoader iteration;
        # single-process falls back to an internal epoch counter.
        if info is not None:
            rng = np.random.default_rng(info.seed)
        else:
            self._epoch = getattr(self, "_epoch", -1) + 1
            rng = np.random.default_rng((self.seed, self._epoch))
        order = rng.permutation(len(files)) if self.shuffle else range(len(files))

        for fi in order:
            arr, meta = load_shard(files[fi])
            base_names = meta["feature_names"]
            a = arr.astype(np.float32)

            if self.fix_jump_labels:         # BEFORE variants: mirror swaps whole
                for r in meta["replays"]:    # car blocks, so repaired labels travel
                    lo, L = r["start"], r["start"] + r["length"]
                    fix_jump_labels(a[lo:L], base_names)
                    fix_dodge_directions(a[lo:L], base_names)

            live = None
            if self.drop_noise:
                live = np.ones(len(a), dtype=bool)
                for r in meta["replays"]:
                    lo, L = r["start"], r["length"]
                    live[lo:lo + L] = live_play_mask(a[lo:lo + L], base_names,
                                                     resume=self.resume,
                                                     keep_countdown=self.keep_countdown,
                                                     keep_post_goal=self.keep_post_goal)
            pads = None
            if self.pad_state:
                pads = shard_pad_recharge(arr, meta)             # [total, 34] raw [0,1]

            variants = [(a, pads)]
            if self.mirror:
                variants.append((apply_invert(a, self.invert_plan),  # RAW invert (swaps actions too)
                                 pads[:, ::-1].copy() if pads is not None else None))

            rows = rng.permutation(len(a)) if self.shuffle else np.arange(len(a))
            if live is not None:
                rows = rows[live[rows]]
            prepared = []
            for frame, frame_pads in variants:
                # jump/flip flags from THIS frame (mirror frame already has cars
                # swapped, so player.* holds the inverted-perspective self -> correct)
                flags = shard_jump_flags(frame, meta) if self.jump_flags else None
                btns = (np.clip(frame[:, self._opp_btn_idx], 0.0, 1.0)
                        if self.opp_buttons else None)
                obs = self._finalize_obs(frame[:, self.obs_idx],
                                         frame_pads, flags, btns).astype(np.float32)
                act = frame[:, self.action_idx].astype(np.float32)  # already normalized
                if self.lookup_table is not None:
                    ids = discretize_actions(np.clip(act, -1.0, 1.0),
                                             self.bin_centers) @ self._radix
                    act = self._relabel[ids]                        # [N] int64 labels
                elif self.discretize:
                    act = discretize_actions(np.clip(act, -1.0, 1.0), self.bin_centers)
                prepared.append((obs, act))
            del variants, arr, a, pads              # keep worker RAM to the obs arrays

            # joint (variant, row) order: every batch mixes base+mirror uniformly.
            # Emitting the two views as sequential blocks (~700 steps each) leans
            # the weights toward one perspective at a time -> loss oscillation.
            pairs = np.stack([np.repeat(np.arange(len(prepared)), len(rows)),
                              np.tile(rows, len(prepared))], axis=1)
            if self.shuffle:
                pairs = pairs[rng.permutation(len(pairs))]
            if self.batch_frames:
                B = self.batch_frames
                a0 = prepared[0][1]
                for i in range(0, len(pairs) - B + 1, B):   # drop ragged tail
                    vs, ts = pairs[i:i + B, 0], pairs[i:i + B, 1]
                    out_s = np.empty((B, prepared[0][0].shape[1]), np.float32)
                    out_a = np.empty((B, *a0.shape[1:]), a0.dtype)
                    for v in range(len(prepared)):
                        m = vs == v
                        obs, act = prepared[v]
                        out_s[m] = obs[ts[m]]
                        out_a[m] = act[ts[m]]
                    yield torch.from_numpy(out_s), torch.from_numpy(out_a)
            else:
                for v, t in pairs:
                    obs, act = prepared[v]
                    yield torch.as_tensor(obs[t]), torch.as_tensor(act[t])


def build_bc_loader(shards_dir, batch_size=256, normalize="physical", shuffle=True,
                    num_workers=0, seed=0, drop_noise=True, resume="go",
                    pad_state=False, mirror=False, discretize=False, jump_flags=True,
                    action_lookup=None, fix_jump_labels=False, opp_buttons=False,
                    batched=False, keep_countdown=False, keep_post_goal=False):
    """DataLoader yielding (state[B, state_dim], action[B, 8]) for behavioral cloning.
    Defaults: physical obs normalization, kickoff/goal/demo frames dropped, and
    jump_flags=True (drop the 6 broken *_active counters, add 4 reconstructed
    can_jump/can_flip flags). Set mirror=True for the team-inverted 2x view;
    discretize=True for int64 multi-discrete class indices (head sizes ds.bin_counts),
    decode with ds.decode(idx); action_lookup=<path or [K,8] array> for single int64
    labels[B] over a lookup table (train one K-way softmax, decode ds.decode(label));
    fix_jump_labels=True to repair act.jump from dodge/jump counter events (10 fps
    button-state sampling loses ~65%% of dodge presses otherwise); opp_buttons=True
    to append the opponent's visible boost/jump inputs to the obs; batched=True to
    have the DATASET emit pre-stacked [batch_size, ...] tensors (fast path — skips
    per-frame collation; the DataLoader passes batches through); keep_countdown=True
    to keep the stationary kickoff-countdown frames (deploy starts from exactly that
    state); keep_post_goal=True to keep the goal->reset window (CAUTION: recorded
    ball is frozen there — see live_play_mask)."""
    ds = BCDataset(shards_dir, normalize=normalize, shuffle=shuffle, seed=seed,
                   drop_noise=drop_noise, resume=resume, pad_state=pad_state,
                   mirror=mirror, discretize=discretize, jump_flags=jump_flags,
                   action_lookup=action_lookup, fix_jump_labels=fix_jump_labels,
                   opp_buttons=opp_buttons,
                   batch_frames=batch_size if batched else None,
                   keep_countdown=keep_countdown, keep_post_goal=keep_post_goal)
    return torch.utils.data.DataLoader(ds, batch_size=None if batched else batch_size,
                                       num_workers=num_workers), ds


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Sanity-check the self-contained BC loader")
    p.add_argument("--shards", default="data/shards_gc")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--pad-state", action="store_true")
    p.add_argument("--discretize", action="store_true")
    args = p.parse_args()
    dl, ds = build_bc_loader(args.shards, batch_size=args.batch_size,
                             mirror=args.mirror, pad_state=args.pad_state,
                             discretize=args.discretize)
    print(f"[BC] state_dim={ds.state_dim} action_dim={ds.action_dim} "
          f"shards={len(ds.files)} mirror={args.mirror} pad_state={args.pad_state} "
          f"discretize={args.discretize}")
    print(f"[BC] action targets: {ds.action_names}")
    if args.discretize:
        print(f"[BC] bin_counts (head sizes): {ds.bin_counts}")
    s, a = next(iter(dl))
    print("[BC] batch state:", tuple(s.shape), "action:", tuple(a.shape), "dtype", a.dtype)
    if args.discretize:
        print(f"[BC] class-index range per head: "
              f"min={a.min(0).values.tolist()} max={a.max(0).values.tolist()}")
        print(f"[BC] decoded row0: {ds.decode(a[0].numpy()).round(3).tolist()}")
    else:
        print(f"[BC] state range [{s.min():.2f}, {s.max():.2f}]  "
              f"action range [{a.min():.2f}, {a.max():.2f}]")

