"""check_action_fidelity.py — ONE-STEP and MULTI-STEP action fidelity check
(headless, no viewer).

Supports:
  - v2-15hz state shards + v2-15hz-idm discrete 279-action predictions (default):
      * Verifies action table SHA-256 against `.idm.json`.
      * Uses Backblaze -> RocketSim angular-velocity sign correction `[-1, -1, +1]`,
        Unreal odd/even jump/dodge counters, and `round(env.dt[t+1] * 120)` ticks.
      * Skips `valid == False` hard discontinuities (goal resets / pauses).
      * In 1-step mode, bridges frozen `ReplicatedRBState` car rows (~12 Hz
        async updates inside 15 Hz shards) by stepping to the next updated car
        state (disable with --no-bridge-frozen).
      * Auto-downloads missing shards from Backblaze B2 when `B2_KEY_ID` and
        `B2_APP_KEY` are set.
  - Legacy v1 10Hz shards (with embedded `player.act.*` columns).

Examples (run from RocketBC/):
    python check_action_fidelity.py --shard 0 --replay 0
    python check_action_fidelity.py --shard 0 --replay 0 --horizon 45 --stride 10
    python check_action_fidelity.py --shard 0 --replay 0 --shift 1
"""
import argparse

import numpy as np

from idm_io import (
    ACT_NAMES,
    DEFAULT_B2_BUCKET,
    DEFAULT_SHARDS_DIR,
    DEFAULT_TABLE_PATH,
    FWD_V2_SIGN,
    build_rocketsim_state,
    decode_idm_action,
    is_v2_shard,
    load_idm_shard,
    odd_counter_onsets,
    resolve_shard_pair,
    step_ticks_for_frame,
)
from training.bc_loader import (
    BC_BINS,
    build_lookup_relabel,
    decode_actions,
    discretize_actions,
    fix_dodge_directions,
    fix_jump_labels,
    live_play_mask,
    load_shard,
    reconstruct_jump_flags,
    replay_pad_recharge,
)

PREFIXES = ("player", "opponent")


def rec_vec(seg, ix, prefix, base, i):
    return np.array([
        seg[i, ix[f"{prefix}.{base}_x"]],
        seg[i, ix[f"{prefix}.{base}_y"]],
        seg[i, ix[f"{prefix}.{base}_z"]],
    ], dtype=np.float64)


def pct(a):
    a = np.asarray(a)
    if len(a) == 0:
        return "n/a"
    return f"med {np.median(a):7.1f}   p90 {np.percentile(a, 90):7.1f}   max {a.max():8.1f}"


def is_frozen_car_row(seg, ix, prefix, i):
    """True when row i has bit-identical car pos+vel as row i-1 while moving
    (asynchronous ~12 Hz ReplicatedRBState inside 15 Hz shards)."""
    if i <= 0:
        return False
    p_cur = rec_vec(seg, ix, prefix, "pos", i)
    p_prv = rec_vec(seg, ix, prefix, "pos", i - 1)
    v_cur = rec_vec(seg, ix, prefix, "vel", i)
    v_prv = rec_vec(seg, ix, prefix, "vel", i - 1)
    return bool(np.array_equal(p_cur, p_prv) and np.array_equal(v_cur, v_prv)
                and np.linalg.norm(v_prv) > 100.0)


def step_actions_at(t, v2, seg, act_cols, idm_top1, idm_table, idm_sentinel, n_ticks):
    if v2:
        p_act = decode_idm_action(int(idm_top1[t, 0]), idm_table, idm_sentinel)
        o_act = decode_idm_action(int(idm_top1[t, 1]), idm_table, idm_sentinel)
        return {
            "player": np.tile(p_act, (n_ticks, 1)),
            "opponent": np.tile(o_act, (n_ticks, 1)),
        }, p_act
    acts = {
        prefix: np.tile(seg[t, act_cols[prefix]].astype(np.float32), (n_ticks, 1))
        for prefix in PREFIXES
    }
    return acts, seg[t, act_cols["player"]].astype(np.float32)


def run_multistep(engine, seg, ix, live, pads, flags, v2, act_cols, idm_top1,
                  idm_valid, idm_table, idm_sentinel, default_ticks, tick_hz, fps, args):
    """From anchors spaced --stride apart, roll --horizon frames open-loop;
    report player/ball position error vs recorded trajectory against coast baseline."""
    H = args.horizon
    candidates = (1, 2, 3, 5, 8, 12, 15, 20, 30, 45, 60, 75, 100, 120, 150)
    report = [h for h in candidates if h <= H]
    if not report or report[-1] != H:
        report.append(H)
    p_err = {h: [] for h in report}
    p_coast = {h: [] for h in report}
    b_err = {h: [] for h in report}
    b_coast = {h: [] for h in report}
    o_err = {h: [] for h in report}

    n_anchor = 0
    for t in range(0, len(seg) - H - 1, args.stride):
        if not live[t: t + H + 1].all():
            continue
        if v2:
            # Never cross a hard discontinuity or sentinel action inside an anchor window
            if not idm_valid[t: t + H].all():
                continue
            if (idm_top1[t: t + H] == idm_sentinel).any():
                continue
            if is_frozen_car_row(seg, ix, "player", t):
                continue

        gs0 = build_rocketsim_state(engine, seg, ix, pads, flags, t, is_v2=v2)
        engine.set_state(gs0, {})
        p0 = rec_vec(seg, ix, "player", "pos", t)
        pv0 = rec_vec(seg, ix, "player", "vel", t) / 10.0
        b0 = rec_vec(seg, ix, "ball", "pos", t)
        bv0 = rec_vec(seg, ix, "ball", "vel", t) / 10.0
        dt_cum = 0.0

        for h in range(1, H + 1):
            tk = t + h - 1
            n_ticks = (default_ticks if (args.fixed_dt or not v2)
                       else step_ticks_for_frame(seg, ix, tk, default_ticks, tick_hz))
            actions, _ = step_actions_at(
                tk, v2, seg, act_cols, idm_top1, idm_table, idm_sentinel, n_ticks
            )
            gs = engine.step(actions, {})
            dt_cum += n_ticks / float(tick_hz)
            if h not in p_err:
                continue
            p_err[h].append(float(np.linalg.norm(
                gs.cars["player"].physics.position - rec_vec(seg, ix, "player", "pos", t + h))))
            p_coast[h].append(float(np.linalg.norm(
                p0 + pv0 * dt_cum - rec_vec(seg, ix, "player", "pos", t + h))))
            b_err[h].append(float(np.linalg.norm(
                gs.ball.position - rec_vec(seg, ix, "ball", "pos", t + h))))
            b_coast[h].append(float(np.linalg.norm(
                b0 + bv0 * dt_cum - rec_vec(seg, ix, "ball", "pos", t + h))))
            f_rec = rec_vec(seg, ix, "player", "fwd", t + h)
            if v2:
                f_rec = f_rec * FWD_V2_SIGN
            f_rec /= max(np.linalg.norm(f_rec), 1e-8)
            o_err[h].append(float(np.degrees(np.arccos(np.clip(
                np.dot(gs.cars["player"].physics.forward, f_rec), -1.0, 1.0)))))
        n_anchor += 1

    print(f"anchors: {n_anchor} (stride {args.stride}, horizon {H} frames = {H / fps:.2f}s)")
    print()
    print("            --- player pos err (uu) ---   --- ball pos err (uu) ---    player ori (deg)")
    print("horizon      sim med    p90   coast med     sim med    p90   coast med    med     p90")
    for h in report:
        if not p_err[h]:
            continue
        print(f"  {h / fps:4.2f}s    {np.median(p_err[h]):8.1f} {np.percentile(p_err[h], 90):7.1f} "
              f"{np.median(p_coast[h]):9.1f}    {np.median(b_err[h]):8.1f} "
              f"{np.percentile(b_err[h], 90):7.1f} {np.median(b_coast[h]):9.1f}   "
              f"{np.median(o_err[h]):6.1f} {np.percentile(o_err[h], 90):7.1f}")


def main():
    p = argparse.ArgumentParser(description="One-step & multi-step action fidelity check")
    p.add_argument("--shards", default=DEFAULT_SHARDS_DIR,
                   help=f"state shards directory (default: {DEFAULT_SHARDS_DIR})")
    p.add_argument("--idm-dir", default="",
                   help="IDM shards directory (default: inferred from --shards)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--replay", type=int, default=0)
    p.add_argument("--frames", type=int, default=0, help="cap evaluated frames (0 = all)")
    p.add_argument("--table-path", default=DEFAULT_TABLE_PATH,
                   help=f"action lookup table (.csv for IDM, .npy for legacy; default: {DEFAULT_TABLE_PATH})")
    p.add_argument("--b2-bucket", default=DEFAULT_B2_BUCKET)
    p.add_argument("--split", default="")
    p.add_argument("--fixed-dt", action="store_true",
                   help="use fixed tick_hz//fps ticks instead of round(env.dt[t+1] * tick_hz)")
    p.add_argument("--no-bridge-frozen", action="store_true",
                   help="[v2] evaluate raw t->t+1 without bridging frozen ~12Hz car packets")
    p.add_argument("--shift", type=int, default=0,
                   help="apply action from frame t+shift instead of t "
                        "(alignment test: if shift=1 wins, actions lag states)")
    p.add_argument("--horizon", type=int, default=1,
                   help="frames to roll per anchor (>1 switches to multi-step mode)")
    p.add_argument("--stride", type=int, default=5,
                   help="anchor spacing in frames (multi-step mode only)")
    # Legacy v1 options
    p.add_argument("--raw-labels", action="store_true",
                   help="[legacy v1] skip fix_jump_labels/fix_dodge_directions")
    p.add_argument("--quantize", choices=["none", "bins", "table"], default="none",
                   help="[legacy v1] snap actions through training quantization first")
    args = p.parse_args()

    from rlgym.rocket_league.sim import RocketSimEngine  # heavy import after arg errors

    zst, _ = resolve_shard_pair(
        args.shards,
        args.shard,
        idm_dir=args.idm_dir or None,
        need_idm=False,
        b2_bucket=args.b2_bucket,
        split=args.split or None,
    )
    arr, meta = load_shard(zst)
    fnames = meta["feature_names"]
    fps = int(meta.get("fps", 15))
    tick_hz = int(meta.get("tick_hz", 120))
    default_ticks = max(1, tick_hz // fps)
    ix = {n: i for i, n in enumerate(fnames)}
    v2 = is_v2_shard(meta)

    rep = meta["replays"][args.replay]
    r_start = rep["start"]
    r_end = r_start + rep["length"]
    seg = arr[r_start:r_end].astype(np.float32)

    idm_top1 = idm_valid = idm_table = None
    idm_sentinel = 65535
    act_cols = None

    if v2:
        _, idm_path = resolve_shard_pair(
            args.shards,
            args.shard,
            idm_dir=args.idm_dir or None,
            need_idm=True,
            b2_bucket=args.b2_bucket,
            split=args.split or None,
        )
        idm = load_idm_shard(idm_path, table_path=args.table_path)
        idm_top1 = idm["top1"][r_start:r_end]
        idm_valid = idm["valid"][r_start:r_end]
        idm_table = idm["table"]
        idm_sentinel = idm["sentinel"]
        ckpt_name = idm["meta"].get("checkpoint", {}).get("name", "unknown")
        label_desc = f"IDM ({ckpt_name}, {len(idm_table)} actions, sha256 OK)"
    else:
        label_desc = "RAW" if args.raw_labels else "repaired"
        if not args.raw_labels:
            fix_jump_labels(seg, fnames)
            fix_dodge_directions(seg, fnames)
        act_cols = {prefix: [ix[f"{prefix}.act.{n}"] for n in ACT_NAMES] for prefix in PREFIXES}
        if args.quantize != "none":
            centers = [np.asarray(BC_BINS[n], np.float32) for n in ACT_NAMES]
            table = relabel = None
            if args.quantize == "table":
                table = np.load(args.table_path).astype(np.float32)
                relabel = build_lookup_relabel(table, centers)
                radix = np.concatenate([[1], np.cumprod([len(c) for c in centers][:-1])]).astype(np.int64)
            for prefix in PREFIXES:
                act = np.clip(seg[:, act_cols[prefix]], -1.0, 1.0)
                ids = discretize_actions(act, centers)
                if args.quantize == "bins":
                    seg[:, act_cols[prefix]] = decode_actions(ids, centers)
                else:
                    seg[:, act_cols[prefix]] = table[relabel[ids @ radix]]
            print(f"actions quantized via: {args.quantize}"
                  + (f" ({len(table)} entries)" if table is not None else ""))

    print(f"replay {rep['id']}  {' vs '.join(rep.get('players', []))}  "
          f"{len(seg) / fps:.1f}s @ {fps}Hz  labels={label_desc}")

    live = live_play_mask(seg, fnames)
    pads = replay_pad_recharge(seg, fnames, fps=fps)
    flags = reconstruct_jump_flags(seg, fnames, fps=fps)

    # Dodge onset frames (for v2: odd/even counter entering odd state)
    if v2:
        dodge_onsets = odd_counter_onsets(seg, ix, "player", "dodge_active")
    else:
        dc = np.round(seg[:, ix["player.dodge_active"]])
        dodge_onsets = set((np.nonzero(np.diff(dc) > 0)[0] + 1).tolist())

    engine = RocketSimEngine(rlbot_delay=False)

    if args.horizon > 1:
        run_multistep(
            engine, seg, ix, live, pads, flags, v2, act_cols, idm_top1,
            idm_valid, idm_table, idm_sentinel, default_ticks, tick_hz, fps, args,
        )
        return

    err = {k: [] for k in ("ball", "player", "opponent")}
    coast = {k: [] for k in ("ball", "player", "opponent")}
    vel_err = {k: [] for k in ("player", "opponent")}
    vel_coast = []
    ori_err = []
    speed = []
    regime = []
    bridged_spans = []

    if args.shift:
        print(f"ALIGNMENT TEST: applying action from frame t{args.shift:+d}")

    bridge_frozen = v2 and not args.no_bridge_frozen
    n_eval = 0
    max_t = len(seg) - 1 - max(0, args.shift)
    t = max(0, -args.shift)
    while t < max_t:
        if args.frames and n_eval >= args.frames:
            break
        if not live[t]:
            t += 1
            continue
        if v2 and bridge_frozen and is_frozen_car_row(seg, ix, "player", t):
            t += 1
            continue

        # Determine target frame t2 (for v2 with bridge_frozen, bridge across up to 3
        # consecutive frozen player packets so we compare against an updated packet)
        t2 = t + 1
        if bridge_frozen:
            while (t2 < max_t and (t2 - t) < 4
                   and is_frozen_car_row(seg, ix, "player", t2)):
                t2 += 1
            if is_frozen_car_row(seg, ix, "player", t2):
                t += 1
                continue

        if not live[t: t2 + 1].all():
            t += 1
            continue
        if v2:
            if not idm_valid[t:t2].all():
                t += 1
                continue
            ta_lo = t + args.shift
            ta_hi = t2 + args.shift
            if ta_lo < 0 or ta_hi > len(seg):
                t += 1
                continue
            if (idm_top1[ta_lo:ta_hi] == idm_sentinel).any():
                t += 1
                continue

        gs0 = build_rocketsim_state(engine, seg, ix, pads, flags, t, is_v2=v2)
        engine.set_state(gs0, {})
        dt_total = 0.0
        first_p_act = None
        gs = gs0
        for k in range(t, t2):
            n_ticks = (default_ticks if (args.fixed_dt or not v2)
                       else step_ticks_for_frame(seg, ix, k, default_ticks, tick_hz))
            actions, p_act = step_actions_at(
                k + args.shift, v2, seg, act_cols, idm_top1, idm_table, idm_sentinel, n_ticks
            )
            if first_p_act is None:
                first_p_act = p_act
            gs = engine.step(actions, {})
            dt_total += n_ticks / float(tick_hz)

        objs = {
            "ball": gs.ball.position,
            "player": gs.cars["player"].physics.position,
            "opponent": gs.cars["opponent"].physics.position,
        }
        for key, sim_pos in objs.items():
            rec1 = rec_vec(seg, ix, key, "pos", t2)
            rec0 = rec_vec(seg, ix, key, "pos", t)
            v0 = rec_vec(seg, ix, key, "vel", t) / 10.0
            e = float(np.linalg.norm(sim_pos - rec1))
            err[key].append(e)
            coast[key].append(float(np.linalg.norm(rec0 + v0 * dt_total - rec1)))
            if key == "player":
                speed.append(float(np.linalg.norm(rec1 - rec0)))
                has_dodge = any(k in dodge_onsets for k in range(t + 1, t2 + 1))
                if has_dodge:
                    regime.append("dodge")
                elif flags[t, 0] < 0.5:
                    regime.append("air")
                elif abs(float(first_p_act[1])) >= 0.5:
                    regime.append("turn")
                else:
                    regime.append("straight")

        for key in PREFIXES:
            v_sim = gs.cars[key].physics.linear_velocity
            v_rec = rec_vec(seg, ix, key, "vel", t2) / 10.0
            vel_err[key].append(float(np.linalg.norm(v_sim - v_rec)))
        vel_coast.append(float(np.linalg.norm(
            rec_vec(seg, ix, "player", "vel", t2) / 10.0
            - rec_vec(seg, ix, "player", "vel", t) / 10.0)))
        f_sim = gs.cars["player"].physics.forward
        f_rec = rec_vec(seg, ix, "player", "fwd", t2)
        if v2:
            f_rec = f_rec * FWD_V2_SIGN
        f_rec /= max(np.linalg.norm(f_rec), 1e-8)
        ori_err.append(float(np.degrees(np.arccos(np.clip(np.dot(f_sim, f_rec), -1.0, 1.0)))))
        bridged_spans.append(t2 - t)
        n_eval += 1
        t = t2 if bridge_frozen else (t + 1)

    span_note = ""
    if bridge_frozen and bridged_spans:
        s_arr = np.asarray(bridged_spans)
        span_note = f", non-frozen bridging ON (mean span {s_arr.mean():.2f} frames)"
    print(f"transitions evaluated: {n_eval}{span_note}, "
          f"median player displacement: {np.median(speed):.1f} uu")
    print()
    print("one-step position error (uu), sim(state_t, action_t) vs recorded next:")
    for key in ("player", "opponent", "ball"):
        print(f"  {key:8s} {pct(err[key])}    [coast baseline: {pct(coast[key])}]")
    print()
    print("one-step player velocity error (uu/s): " + pct(vel_err["player"]))
    print(f"   (recorded |v(next)-v(t)| for scale: {pct(vel_coast)})")
    print(f"one-step player orientation error (deg): {pct(ori_err)}")
    print()
    print("player pos err by regime, sim vs coast baseline:")
    reg = np.array(regime)
    pe, ce = np.array(err["player"]), np.array(coast["player"])
    oe = np.array(ori_err)
    for r in ("straight", "turn", "air", "dodge"):
        m = reg == r
        if m.any():
            print(f"  {r:9s} (n={m.sum():5d})  sim med {np.median(pe[m]):7.1f}  "
                  f"p90 {np.percentile(pe[m], 90):7.1f}   "
                  f"coast med {np.median(ce[m]):7.1f}  "
                  f"p90 {np.percentile(ce[m], 90):7.1f}")
    print()
    print("player ORIENTATION err (deg/step) by regime:")
    for r in ("straight", "turn", "air", "dodge"):
        m = reg == r
        if m.any():
            print(f"  {r:9s} (n={m.sum():5d})  med {np.median(oe[m]):6.1f}   "
                  f"p90 {np.percentile(oe[m], 90):6.1f}   max {oe[m].max():6.1f}")


if __name__ == "__main__":
    main()
