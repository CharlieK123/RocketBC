"""view_expert.py — replay a recorded EXPERT sequence from the training shards
in RLViser, so you can eyeball whether the data (states + actions) is coherent.

No model involved: each shard frame's raw physics (ball + both cars) is force-set
into a GameState and rendered directly, while the expert's 8 controller values
are printed per frame. Dodge / jump / double-jump events (from the counter
deltas — the reliable signal) are flagged in the printout.

    python view_expert.py --list                       # list replays in shard 0
    python view_expert.py --replay 3                   # play replay 3 of shard 0
    python view_expert.py --shard 2 --replay 0 --start 30 --duration 20
    python view_expert.py --replay 3 --repair          # view REPAIRED jump/dodge labels
    python view_expert.py --replay 3 --speed 0.5       # half speed

Run from the RocketBC directory (same as play.py).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from rlgym.rocket_league.api import Car, GameState, PhysicsObject
from rlgym.rocket_league.common_values import BLUE_TEAM, ORANGE_TEAM, OCTANE
from rlgym.rocket_league.rlviser import RLViserRenderer

from idm_io import (
    DEFAULT_B2_BUCKET,
    DEFAULT_SHARDS_DIR,
    is_v2_shard,
    odd_counter_onsets,
    resolve_shard_pair,
    set_phys as set_phys_idm,
)
from training.bc_loader import (
    load_shard,
    replay_pad_recharge,
    fix_jump_labels,
    fix_dodge_directions,
)

ACT_NAMES = ["throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake"]


def make_car(team):
    car = Car()
    car.hitbox_type = OCTANE
    car.team_num = team
    car.ball_touches = 0
    car.physics = PhysicsObject()
    car.demo_respawn_timer = 0.0
    car.on_ground = True
    car.supersonic_time = 0.0
    car.boost_amount = 0.0
    car.boost_active_time = 0.0
    car.handbrake = 0.0
    car.has_jumped = False
    car.is_holding_jump = False
    car.is_jumping = False
    car.jump_time = 0.0
    car.has_flipped = False
    car.has_double_jumped = False
    car.air_time_since_jump = 0.0
    car.flip_time = 0.0
    car.flip_torque = np.zeros(3, dtype=np.float32)
    car.is_autoflipping = False
    car.autoflip_timer = 0.0
    car.autoflip_direction = 0.0
    return car


def set_phys(phys, seg, ix, prefix, i):
    """Write one frame's raw shard columns into a PhysicsObject (RLGym units:
    raw vel is x10 uu/s, raw ang_vel is x1000 rad/s)."""
    def v3(base):
        return np.array([seg[i, ix[f"{prefix}.{base}_x"]],
                         seg[i, ix[f"{prefix}.{base}_y"]],
                         seg[i, ix[f"{prefix}.{base}_z"]]], dtype=np.float32)

    phys.position = v3("pos")
    phys.linear_velocity = v3("vel") / 10.0
    phys.angular_velocity = v3("ang_vel") / 1000.0
    if f"{prefix}.fwd_x" in ix:
        # rotation_mtx columns are [forward, right, up]
        phys.rotation_mtx = np.stack([v3("fwd"), v3("right"), v3("up")], axis=1)
    else:
        phys.rotation_mtx = np.eye(3, dtype=np.float32)


def counter_events(seg, ix, prefix, name):
    """Frames where a jump-state counter climbs (the reliable event signal)."""
    cnt = np.round(seg[:, ix[f"{prefix}.{name}"]])
    return set((np.nonzero(np.diff(cnt) > 0)[0] + 1).tolist())


def fmt_actions(act):
    analog = "  ".join(f"{n[:3]}:{act[j]:+.2f}" for j, n in enumerate(ACT_NAMES[:5]))
    buttons = " ".join(n[0].upper() if act[5 + j] > 0 else "." for j, n in enumerate(ACT_NAMES[5:]))
    return f"{analog}  [{buttons}]"


def main():
    p = argparse.ArgumentParser(description="Replay an expert sequence from the shards in RLViser")
    p.add_argument("--shards", default=DEFAULT_SHARDS_DIR)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--b2-bucket", default=DEFAULT_B2_BUCKET)
    p.add_argument("--split", default="")
    p.add_argument("--replay", type=int, default=0, help="replay index within the shard")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the replay")
    p.add_argument("--duration", type=float, default=0.0, help="seconds to play (0 = to the end)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    p.add_argument("--repair", action="store_true",
                   help="apply fix_jump_labels + fix_dodge_directions before viewing")
    p.add_argument("--list", action="store_true", help="list replays in the shard and exit")
    args = p.parse_args()

    zst, _ = resolve_shard_pair(
        args.shards,
        args.shard,
        need_idm=False,
        b2_bucket=args.b2_bucket,
        split=args.split or None,
    )
    arr, meta = load_shard(zst)
    fnames = meta["feature_names"]
    fps = meta.get("fps", 10)
    ix = {n: i for i, n in enumerate(fnames)}
    v2 = is_v2_shard(meta)

    if args.list:
        print(f"{zst.name}: {len(meta['replays'])} replays")
        for k, r in enumerate(meta["replays"]):
            print(f"  {k:3d}  {r['id']}  {r['length'] / fps:6.1f}s  "
                  f"{' vs '.join(r.get('players', []))}  (self={r.get('self_team', '?')})")
        return

    rep = meta["replays"][args.replay]
    seg = arr[rep["start"]: rep["start"] + rep["length"]].astype(np.float32)

    has_actions = f"player.act.{ACT_NAMES[0]}" in ix
    if args.repair and has_actions:
        nj = fix_jump_labels(seg, fnames)
        nd = fix_dodge_directions(seg, fnames)
        print(f"label repair: {nj} jump frames changed, {nd} dodge directions rewritten")

    pads = replay_pad_recharge(seg, fnames, fps=fps)  # 0 = available (renderer wants timer==0)

    lo = int(args.start * fps)
    hi = len(seg) if args.duration <= 0 else min(len(seg), lo + int(args.duration * fps))

    events = {}
    for prefix in ("player", "opponent"):
        if v2:
            events[prefix] = {
                "JUMP": odd_counter_onsets(seg, ix, prefix, "jump_active"),
                "DODGE": odd_counter_onsets(seg, ix, prefix, "dodge_active"),
                "DBL-JUMP": odd_counter_onsets(seg, ix, prefix, "double_jump_active"),
            }
        else:
            events[prefix] = {
                "JUMP": counter_events(seg, ix, prefix, "jump_active"),
                "DODGE": counter_events(seg, ix, prefix, "dodge_active"),
                "DBL-JUMP": counter_events(seg, ix, prefix, "double_jump_active"),
            }

    state = GameState()
    state.tick_count = 0
    state.goal_scored = False
    state.ball = PhysicsObject()
    state.cars = {"player": make_car(BLUE_TEAM), "opponent": make_car(ORANGE_TEAM)}
    state.boost_pad_timers = np.zeros(34, dtype=np.float32)

    print(f"replay {rep['id']}  {' vs '.join(rep.get('players', []))}  "
          f"(self={rep.get('self_team', '?')})  {rep['length'] / fps:.1f}s total, "
          f"playing {lo / fps:.1f}s -> {hi / fps:.1f}s at {args.speed}x")

    renderer = RLViserRenderer(tick_rate=fps)
    act_cols = (
        {prefix: [ix[f"{prefix}.act.{n}"] for n in ACT_NAMES]
         for prefix in ("player", "opponent")}
        if has_actions else None
    )

    try:
        t0 = time.perf_counter()
        for i in range(lo, hi):
            for prefix in ("player", "opponent"):
                car = state.cars[prefix]
                set_phys_idm(car.physics, seg, ix, prefix, i, fix_v2_rot=v2)
                car.boost_amount = float(seg[i, ix[f"{prefix}.boost"]]) / 2.55
                if has_actions:
                    act = seg[i, act_cols[prefix]]
                    car.boost_active_time = 1.0 if act[6] > 0 else 0.0  # boost flames
                    car.is_holding_jump = bool(act[5] > 0)
                else:
                    ba_col = ix.get(f"{prefix}.boost_active")
                    car.boost_active_time = 1.0 if (ba_col is not None and seg[i, ba_col] > 0.5) else 0.0
                    car.is_holding_jump = False
                z = car.physics.position[2]
                car.on_ground = bool(z < 40.0)
            set_phys(state.ball, seg, ix, "ball", i)
            state._inverted_ball = None
            state.boost_pad_timers = pads[i]

            renderer.render(state, {})

            tags = [name for name, ev in events["player"].items() if i in ev]
            demo = (seg[i, ix["player.pos_x"]] == 0 and seg[i, ix["player.pos_y"]] == 0
                    and seg[i, ix["player.pos_z"]] == 0)
            if demo:
                tags.append("DEMOLISHED")
            act_str = fmt_actions(seg[i, act_cols["player"]]) if has_actions else "[states-only]"
            line = f"t={i / fps:7.1f}s  {act_str}"
            if tags:
                print(f"{line}  <-- {' + '.join(tags)}")
            else:
                print(line, end="\r")

            target = t0 + (i - lo + 1) / (fps * args.speed)
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        print()
        print("done.")
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        renderer.close()
        # rlviser_py leaves a non-daemon socket thread alive after quit(),
        # which keeps the process (and UDP port 34254) hanging forever
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
