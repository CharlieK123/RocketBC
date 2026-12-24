"""relabel_actions.py — INVERSE-DYNAMICS action relabeling via RocketSim search.

For every live transition t -> t+1 of a replay: simulate ALL K actions of the
lookup table from the recorded state t (12 ticks each, player car + ball in a
bare RocketSim arena) and pick the action whose simulated t+1 best matches the
recorded t+1 (position + velocity + orientation). This infers the action that
actually EXPLAINS the motion, replacing carball's reconstructed controls.

Then compares against the dataset's (repaired) labels:
  - one-step reproduction error: relabeled vs dataset-label vs coast
  - per-axis label agreement and airborne rotation activity
  - side-by-side samples on airborne frames

    python relabel_actions.py --shard 529 --replay 26 --stride 3
    python relabel_actions.py --shard 529 --replay 26 --save out.npz

Run from the RocketBC directory.
"""
import argparse
from pathlib import Path

import numpy as np
import RocketSim as rsim

from training.bc_loader import (
    load_shard,
    live_play_mask,
    reconstruct_jump_flags,
    fix_jump_labels,
    fix_dodge_directions,
    JF_FLIP_WINDOW_S,
)
from view_expert import ACT_NAMES

BLUE = 0
W_VEL = 0.05      # uu/s -> uu-equivalent
W_ORI = 100.0     # unit-vector diff -> uu-equivalent (0.28 diff ~ 16deg ~ 28uu)


def v3(seg, ix, prefix, base, i):
    return np.array([seg[i, ix[f"{prefix}.{base}_x"]],
                     seg[i, ix[f"{prefix}.{base}_y"]],
                     seg[i, ix[f"{prefix}.{base}_z"]]], dtype=np.float64)


def rot_mat(seg, ix, prefix, i):
    m = np.stack([v3(seg, ix, prefix, "fwd", i),
                  v3(seg, ix, prefix, "right", i),
                  v3(seg, ix, prefix, "up", i)], axis=1)
    return m


def make_controls(row):
    c = rsim.CarControls()
    c.throttle, c.steer = float(row[0]), float(row[1])
    c.pitch, c.yaw, c.roll = float(row[2]), float(row[3]), float(row[4])
    c.jump, c.boost, c.handbrake = bool(row[5] > 0), bool(row[6] > 0), bool(row[7] > 0)
    return c


def car_state_at(seg, ix, flags, i, prefix="player", flag_off=0):
    cs = rsim.CarState()
    cs.pos = rsim.Vec(*v3(seg, ix, prefix, "pos", i))
    cs.vel = rsim.Vec(*(v3(seg, ix, prefix, "vel", i) / 10.0))
    cs.ang_vel = rsim.Vec(*(v3(seg, ix, prefix, "ang_vel", i) / 1000.0))
    cs.rot_mat = rsim.RotMat(*rot_mat(seg, ix, prefix, i).transpose().flatten())
    cs.boost = float(seg[i, ix[f"{prefix}.boost"]]) / 2.55
    grounded = bool(flags[i, flag_off] > 0.5)
    cs.is_on_ground = grounded
    if not grounded:
        cs.has_jumped = True
        flip_frac = float(flags[i, flag_off + 1])
        if flip_frac > 0.0:
            cs.air_time_since_jump = (1.0 - flip_frac) * JF_FLIP_WINDOW_S
        else:
            cs.has_flipped = True
            cs.air_time_since_jump = JF_FLIP_WINDOW_S
    return cs


def init_rocketsim():
    import rlgym.rocket_league.sim as _sim_pkg
    import os
    try:
        rsim.init(os.path.join(os.path.dirname(_sim_pkg.__file__), "collision_meshes"))
    except Exception:
        pass  # already initialized


def relabel_segment(seg, ix, fnames, fps, table, lo, hi, match_buttons=True,
                    prefixes=("player", "opponent")):
    """Infer actions for frames [lo, hi-1) of BOTH cars by one-step table search
    (button-locked by default). Returns {prefix: [hi-lo-1, 8] float32}. Frames
    whose target state is degenerate keep the dataset action."""
    init_rocketsim()
    tick_skip = 120 // fps
    flags = reconstruct_jump_flags(seg, fnames, fps=fps)
    controls = [make_controls(row) for row in table]
    tsig = (table[:, 5] > 0).astype(int) * 2 + (table[:, 6] > 0).astype(int)
    by_sig = {s: np.nonzero(tsig == s)[0] for s in range(4)}
    arena = rsim.Arena(rsim.GameMode.SOCCAR)
    car = arena.add_car(BLUE, rsim.CarConfig())

    out = {}
    for prefix, flag_off in zip(prefixes, (0, 2)):
        act_cols = [ix[f"{prefix}.act.{n}"] for n in ACT_NAMES]
        acts = seg[lo: hi - 1, act_cols].astype(np.float32).copy()
        for t in range(lo, hi - 1):
            tgt_pos = v3(seg, ix, prefix, "pos", t + 1)
            if not np.any(tgt_pos):                    # demolished / degenerate
                continue
            cs = car_state_at(seg, ix, flags, t, prefix, flag_off)
            bs = ball_state_at(seg, ix, t)
            tgt_vel = v3(seg, ix, prefix, "vel", t + 1) / 10.0
            tr = rot_mat(seg, ix, prefix, t + 1)
            tgt_fwd = tr[:, 0] / max(np.linalg.norm(tr[:, 0]), 1e-8)
            tgt_up = tr[:, 2] / max(np.linalg.norm(tr[:, 2]), 1e-8)
            if match_buttons:
                row = seg[t, act_cols]
                sig = int(row[5] > 0) * 2 + int(row[6] > 0)
                cand = by_sig[sig] if len(by_sig[sig]) else np.arange(len(table))
            else:
                cand = np.arange(len(table))
            best_k, best_e = -1, np.inf
            for k in cand:
                car.set_state(cs)
                arena.ball.set_state(bs)
                car.set_controls(controls[k])
                arena.step(tick_skip)
                st = car.get_state()
                m = st.rot_mat.as_numpy().reshape(3, 3).transpose()
                e = (np.linalg.norm(st.pos.as_numpy() - tgt_pos)
                     + W_VEL * np.linalg.norm(st.vel.as_numpy() - tgt_vel)
                     + W_ORI * (np.linalg.norm(m[:, 0] - tgt_fwd)
                                + np.linalg.norm(m[:, 2] - tgt_up)))
                if e < best_e:
                    best_k, best_e = int(k), e
            acts[t - lo] = table[best_k]
        out[prefix] = acts
    return out


def ball_state_at(seg, ix, i):
    bs = rsim.BallState()
    bs.pos = rsim.Vec(*v3(seg, ix, "ball", "pos", i))
    bs.vel = rsim.Vec(*(v3(seg, ix, "ball", "vel", i) / 10.0))
    bs.ang_vel = rsim.Vec(*(v3(seg, ix, "ball", "ang_vel", i) / 1000.0))
    return bs


def fmt(row):
    a = " ".join(f"{row[j]:+.1f}" for j in range(5))
    b = "".join(n[0].upper() if row[5 + j] > 0 else "." for j, n in enumerate(ACT_NAMES[5:]))
    return f"{a} {b}"


def main():
    p = argparse.ArgumentParser(description="Inverse-dynamics relabeling via table search")
    p.add_argument("--shards", default="data/shards_gc")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--replay", type=int, default=0)
    p.add_argument("--table-path", default="training/action_table.npy")
    p.add_argument("--stride", type=int, default=3, help="evaluate every Nth live frame")
    p.add_argument("--frames", type=int, default=0, help="cap evaluated frames (0 = all)")
    p.add_argument("--save", default="", help="save relabeled actions to this .npz")
    p.add_argument("--match-buttons", action="store_true",
                   help="only search table entries whose jump/boost match the "
                        "dataset label (those come from reliable replay events); "
                        "infer analog axes only")
    args = p.parse_args()

    zst = sorted(Path(args.shards).glob("shard_*.zst"))[args.shard]
    arr, meta = load_shard(zst)
    fnames = meta["feature_names"]
    fps = meta.get("fps", 10)
    tick_skip = 120 // fps
    ix = {n: i for i, n in enumerate(fnames)}

    rep = meta["replays"][args.replay]
    seg = arr[rep["start"]: rep["start"] + rep["length"]].astype(np.float32)
    fix_jump_labels(seg, fnames)
    fix_dodge_directions(seg, fnames)

    live = live_play_mask(seg, fnames)
    flags = reconstruct_jump_flags(seg, fnames, fps=fps)
    act_cols = [ix[f"player.act.{n}"] for n in ACT_NAMES]

    import rlgym.rocket_league.sim as _sim_pkg
    import os
    try:
        rsim.init(os.path.join(os.path.dirname(_sim_pkg.__file__), "collision_meshes"))
    except Exception:
        pass  # already initialized

    table = np.load(args.table_path).astype(np.float32)
    controls = [make_controls(row) for row in table]
    print(f"replay {rep['id']}  {' vs '.join(rep.get('players', []))}  "
          f"table: {len(table)} actions, stride {args.stride}")

    arena = rsim.Arena(rsim.GameMode.SOCCAR)
    car = arena.add_car(BLUE, rsim.CarConfig())

    # candidate index lists per (jump, boost) signature, for --match-buttons
    tsig = (table[:, 5] > 0).astype(int) * 2 + (table[:, 6] > 0).astype(int)
    by_sig = {s: np.nonzero(tsig == s)[0] for s in range(4)}

    results = []   # (t, best_idx, best_err, ds_err, coast_err, airborne)
    for t in range(0, len(seg) - 1, args.stride):
        if not (live[t] and live[t + 1]):
            continue
        if args.frames and len(results) >= args.frames:
            break

        cs, bs = car_state_at(seg, ix, flags, t), ball_state_at(seg, ix, t)
        tgt_pos = v3(seg, ix, "player", "pos", t + 1)
        tgt_vel = v3(seg, ix, "player", "vel", t + 1) / 10.0
        tgt_rot = rot_mat(seg, ix, "player", t + 1)
        tgt_fwd = tgt_rot[:, 0] / max(np.linalg.norm(tgt_rot[:, 0]), 1e-8)
        tgt_up = tgt_rot[:, 2] / max(np.linalg.norm(tgt_rot[:, 2]), 1e-8)

        def score(ctrl):
            car.set_state(cs)
            arena.ball.set_state(bs)
            car.set_controls(ctrl)
            arena.step(tick_skip)
            st = car.get_state()
            m = st.rot_mat.as_numpy().reshape(3, 3).transpose()
            return (np.linalg.norm(st.pos.as_numpy() - tgt_pos)
                    + W_VEL * np.linalg.norm(st.vel.as_numpy() - tgt_vel)
                    + W_ORI * (np.linalg.norm(m[:, 0] - tgt_fwd)
                               + np.linalg.norm(m[:, 2] - tgt_up)))

        if args.match_buttons:
            ds_row = seg[t, act_cols]
            sig = int(ds_row[5] > 0) * 2 + int(ds_row[6] > 0)
            cand = by_sig[sig] if len(by_sig[sig]) else np.arange(len(table))
        else:
            cand = np.arange(len(table))
        errs = np.array([score(controls[k]) for k in cand])
        best = int(cand[errs.argmin()])
        ds_err = score(make_controls(seg[t, act_cols]))
        p0 = v3(seg, ix, "player", "pos", t)
        pv0 = v3(seg, ix, "player", "vel", t) / 10.0
        coast_err = (np.linalg.norm(p0 + pv0 / fps - tgt_pos)
                     + W_VEL * np.linalg.norm(pv0 - tgt_vel))
        r0 = rot_mat(seg, ix, "player", t)
        coast_err += W_ORI * (np.linalg.norm(r0[:, 0] / max(np.linalg.norm(r0[:, 0]), 1e-8) - tgt_fwd)
                              + np.linalg.norm(r0[:, 2] / max(np.linalg.norm(r0[:, 2]), 1e-8) - tgt_up))
        results.append((t, best, float(errs.min()), ds_err, coast_err, flags[t, 0] < 0.5))

    ts = np.array([r[0] for r in results])
    best_idx = np.array([r[1] for r in results])
    best_e = np.array([r[2] for r in results])
    ds_e = np.array([r[3] for r in results])
    co_e = np.array([r[4] for r in results])
    air = np.array([r[5] for r in results])

    def stats(a):
        return f"med {np.median(a):7.1f}   p90 {np.percentile(a, 90):7.1f}"

    print(f"\nframes evaluated: {len(results)}  (airborne: {air.sum()})")
    print("one-step combined error (pos + 0.05*vel + orientation, uu-equivalent):")
    print(f"  relabeled (best of table): {stats(best_e)}")
    print(f"  dataset label:             {stats(ds_e)}")
    print(f"  coast (no action):         {stats(co_e)}")
    print("airborne frames only:")
    print(f"  relabeled: {stats(best_e[air])}    dataset: {stats(ds_e[air])}    "
          f"coast: {stats(co_e[air])}")
    print("grounded frames only:")
    print(f"  relabeled: {stats(best_e[~air])}    dataset: {stats(ds_e[~air])}    "
          f"coast: {stats(co_e[~air])}")

    # ---- how do the ACTIONS differ? ----
    rel_act = table[best_idx]                       # [N, 8]
    ds_act = seg[ts][:, act_cols]                   # [N, 8]
    print("\nper-axis comparison (dataset vs relabeled):")
    for j, n in enumerate(ACT_NAMES):
        if j < 5:
            print(f"  {n:9s}  mean|ds| {np.abs(ds_act[:, j]).mean():5.2f}   "
                  f"mean|rel| {np.abs(rel_act[:, j]).mean():5.2f}   "
                  f"mean|diff| {np.abs(ds_act[:, j] - rel_act[:, j]).mean():5.2f}")
        else:
            agree = ((ds_act[:, j] > 0) == (rel_act[:, j] > 0)).mean()
            print(f"  {n:9s}  ds on {100 * (ds_act[:, j] > 0).mean():4.1f}%   "
                  f"rel on {100 * (rel_act[:, j] > 0).mean():4.1f}%   agree {100 * agree:5.1f}%")

    rot_ds = np.abs(ds_act[air][:, 2:5]).max(axis=1) > 0.05
    rot_rel = np.abs(rel_act[air][:, 2:5]).max(axis=1) > 0.05
    print(f"\nairborne rotation-input activity: dataset {100 * rot_ds.mean():.1f}%  "
          f"vs relabeled {100 * rot_rel.mean():.1f}% of air frames")

    print("\nsample airborne frames (t, dataset -> relabeled) [thr ste pit yaw rol JBH]:")
    air_ts = np.nonzero(air)[0]
    for k in air_ts[:: max(1, len(air_ts) // 12)][:12]:
        print(f"  t={ts[k] / fps:6.1f}s   {fmt(ds_act[k])}   ->   {fmt(rel_act[k])}"
              f"    err {ds_e[k]:6.1f} -> {best_e[k]:6.1f}")

    if args.save:
        np.savez(args.save, t=ts, action_idx=best_idx, action=rel_act,
                 err_relabel=best_e, err_dataset=ds_e, err_coast=co_e, airborne=air)
        print(f"\nsaved: {args.save}")


if __name__ == "__main__":
    main()
