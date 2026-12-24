"""view_expert_rollout.py — OPEN-LOOP action replay in RocketSim + RLViser.

Grabs the recorded starting state from a shard, then rolls RocketSim forward
using ONLY the expert's actions for both cars.

Supports:
  - v2-15hz state shards + v2-15hz-idm actions (default):
      Decodes discrete 279-action IDM predictions (`top1`) for both cars,
      steps RocketSim by `round(env.dt[t+1] * 120)` ticks per frame, applies
      Backblaze -> RocketSim angular-velocity sign correction `[-1, -1, +1]`,
      and automatically re-syncs RocketSim across `valid == False` hard
      discontinuities (goal resets / collapsed pauses).
      Missing shards are auto-downloaded from Backblaze B2 when `B2_KEY_ID`
      and `B2_APP_KEY` environment variables are set.
  - Legacy v1 10Hz shards (with embedded `player.act.*` columns):
      Preserves original `--raw-labels` and `--relabel` modes.

Examples (run from RocketBC/):
    python view_expert_rollout.py --replay 0 --start 10 --duration 20
    python view_expert_rollout.py --shard 0 --replay 3 --speed 0.5
    python view_expert_rollout.py --shards data/v2-15hz/champ3 --shard 0 --replay 0
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from rlgym.rocket_league.common_values import BLUE_TEAM, ORANGE_TEAM
from rlgym.rocket_league.rlviser import RLViserRenderer
from rlgym.rocket_league.sim import RocketSimEngine

from idm_io import (
    ACT_NAMES,
    DEFAULT_B2_BUCKET,
    DEFAULT_SHARDS_DIR,
    DEFAULT_TABLE_PATH,
    build_rocketsim_state,
    decode_idm_action,
    is_v2_shard,
    load_idm_shard,
    resolve_shard_pair,
    step_ticks_for_frame,
)
from training.bc_loader import (
    load_shard,
    replay_pad_recharge,
    reconstruct_jump_flags,
    fix_jump_labels,
    fix_dodge_directions,
)
from view_expert import fmt_actions

PREFIXES = ("player", "opponent")


def main():
    p = argparse.ArgumentParser(
        description="Open-loop RocketSim rollout of expert / IDM actions")
    p.add_argument("--shards", default=DEFAULT_SHARDS_DIR,
                   help=f"state shards directory (default: {DEFAULT_SHARDS_DIR})")
    p.add_argument("--idm-dir", default="",
                   help="IDM shards directory (default: inferred from --shards)")
    p.add_argument("--shard", type=int, default=0, help="shard number / index")
    p.add_argument("--replay", type=int, default=0, help="replay index within the shard")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the replay")
    p.add_argument("--duration", type=float, default=0.0, help="seconds to play (0 = to the end)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    p.add_argument("--table-path", default=DEFAULT_TABLE_PATH,
                   help=f"action lookup table (.csv for IDM, .npy for legacy; default: {DEFAULT_TABLE_PATH})")
    p.add_argument("--b2-bucket", default=DEFAULT_B2_BUCKET,
                   help="Backblaze B2 bucket for on-demand shard downloads")
    p.add_argument("--split", default="",
                   help="B2 split name ('gc' or 'champ3'); inferred from --shards if omitted")
    p.add_argument("--fixed-dt", action="store_true",
                   help="use fixed tick_hz//fps ticks instead of round(env.dt[t+1] * tick_hz)")
    p.add_argument("--sample-topk", action="store_true",
                   help="sample from topk_ids/topk_probs instead of argmax top1")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for --sample-topk")
    p.add_argument("--no-render", action="store_true",
                   help="run rollout headless without launching RLViser (smoke test)")
    # Legacy v1 options
    p.add_argument("--raw-labels", action="store_true",
                   help="[legacy v1] skip fix_jump_labels/fix_dodge_directions")
    p.add_argument("--relabel", action="store_true",
                   help="[legacy v1] replace both cars' actions via sim table search")
    args = p.parse_args()

    # Resolve state shard first (auto-downloads from B2 if missing and creds present)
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

    idm_top1 = idm_conf = idm_valid = idm_table = None
    idm_topk_ids = idm_topk_probs = None
    idm_sentinel = 65535
    act_cols = None
    rng = np.random.default_rng(args.seed)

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
        idm_conf = idm["conf"][r_start:r_end]
        idm_valid = idm["valid"][r_start:r_end]
        idm_topk_ids = idm["topk_ids"][r_start:r_end]
        idm_topk_probs = idm["topk_probs"][r_start:r_end]
        idm_table = idm["table"]
        idm_sentinel = idm["sentinel"]
        ckpt_name = idm["meta"].get("checkpoint", {}).get("name", "unknown")
        print(f"IDM actions loaded: {idm_path}  ckpt={ckpt_name}  "
              f"table={len(idm_table)} (sha256 OK)")
    else:
        if not args.raw_labels:
            nj = fix_jump_labels(seg, fnames)
            nd = fix_dodge_directions(seg, fnames)
            print(f"label repair: {nj} jump frames changed, {nd} dodge directions rewritten")
        act_cols = {prefix: [ix[f"{prefix}.act.{n}"] for n in ACT_NAMES] for prefix in PREFIXES}

    pads = replay_pad_recharge(seg, fnames, fps=fps)
    flags = reconstruct_jump_flags(seg, fnames, fps=fps)

    lo = int(args.start * fps)
    hi = len(seg) if args.duration <= 0 else min(len(seg), lo + int(args.duration * fps))
    if lo >= hi - 1:
        raise ValueError(f"Empty range [{lo}, {hi}) for replay of length {len(seg)}")

    if not v2 and args.relabel:
        from relabel_actions import relabel_segment
        print("relabeling actions via sim search (this takes a moment)...")
        table = np.load(args.table_path).astype(np.float32)
        rel = relabel_segment(seg, ix, fnames, fps, table, lo, hi)
        for prefix in PREFIXES:
            seg[lo: hi - 1, act_cols[prefix]] = rel[prefix]
        print("done: playing RELABELED actions")

    # Advance lo past any initial invalid frame so rollout starts on a clean transition
    if v2:
        while lo < hi - 1 and not bool(idm_valid[lo]):
            lo += 1

    engine = RocketSimEngine(rlbot_delay=False)
    init_state = build_rocketsim_state(engine, seg, ix, pads, flags, lo, is_v2=v2)
    gs = engine.set_state(init_state, {})

    mode_str = "IDM (v2-15hz)" if v2 else ("legacy RAW" if args.raw_labels else "legacy repaired")
    print(f"replay {rep['id']}  {' vs '.join(rep.get('players', []))}  "
          f"[{mode_str}]  open-loop {lo / fps:.1f}s -> {hi / fps:.1f}s at {args.speed}x")

    renderer = None if args.no_render else RLViserRenderer(tick_rate=fps)
    resync_count = 0
    steps_taken = 0

    try:
        if renderer is not None:
            renderer.render(gs, {})
        sim_elapsed = 0.0
        t0 = time.perf_counter()

        for i in range(lo, hi - 1):
            if v2:
                p_id = int(idm_top1[i, 0])
                o_id = int(idm_top1[i, 1])
                valid_step = bool(idm_valid[i]) and p_id != idm_sentinel and o_id != idm_sentinel
                if not valid_step:
                    # Hard discontinuity (goal reset / collapsed pause / terminal):
                    # break open-loop rollout and re-sync RocketSim to recorded state i+1.
                    resync_state = build_rocketsim_state(engine, seg, ix, pads, flags, i + 1, is_v2=True)
                    gs = engine.set_state(resync_state, {})
                    resync_count += 1
                    if renderer is not None:
                        renderer.render(gs, {})
                    dt_gap = float(seg[i + 1, ix["env.dt"]]) if "env.dt" in ix else 0.0
                    print(f"\nt={(i + 1) / fps:7.1f}s  <-- GAP (dt={dt_gap:.2f}s): re-synced RocketSim to recorded state")
                    t0 = time.perf_counter()
                    sim_elapsed = 0.0
                    continue

                if args.sample_topk:
                    def _pick(col):
                        probs = idm_topk_probs[i, col].astype(np.float64)
                        ids = idm_topk_ids[i, col]
                        ok = (ids != idm_sentinel) & (probs > 0)
                        if not ok.any():
                            return int(idm_top1[i, col])
                        probs = probs[ok] / probs[ok].sum()
                        return int(rng.choice(ids[ok], p=probs))
                    p_id = _pick(0)
                    o_id = _pick(1)
                else:
                    p_id = int(idm_top1[i, 0])
                    o_id = int(idm_top1[i, 1])
                p_act = decode_idm_action(p_id, idm_table, idm_sentinel)
                o_act = decode_idm_action(o_id, idm_table, idm_sentinel)
                n_ticks = default_ticks if args.fixed_dt else step_ticks_for_frame(seg, ix, i, default_ticks, tick_hz)
                actions = {
                    "player": np.tile(p_act, (n_ticks, 1)),
                    "opponent": np.tile(o_act, (n_ticks, 1)),
                }
                gs = engine.step(actions, {})
                steps_taken += 1
                if renderer is not None:
                    renderer.render(gs, {})

                p_conf = float(idm_conf[i, 0])
                line = (f"t={(i + 1) / fps:7.1f}s  id={p_id:3d}({p_conf:.2f})  "
                        f"{fmt_actions(p_act)}  ticks={n_ticks:2d}")
            else:
                n_ticks = default_ticks
                actions = {
                    prefix: np.tile(seg[i, act_cols[prefix]].astype(np.float32), (n_ticks, 1))
                    for prefix in PREFIXES
                }
                gs = engine.step(actions, {})
                steps_taken += 1
                if renderer is not None:
                    renderer.render(gs, {})
                line = f"t={(i + 1) / fps:7.1f}s  {fmt_actions(seg[i, act_cols['player']])}"

            if (i + 1 - lo) % fps == 0:
                print(line)
            else:
                print(line, end="\r")

            if renderer is not None:
                sim_elapsed += n_ticks / float(tick_hz)
                target = t0 + sim_elapsed / args.speed
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)

        print()
        print(f"done. ({steps_taken} sim steps, {resync_count} gap re-syncs)")
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        if renderer is not None:
            renderer.close()
            # rlviser_py leaves a non-daemon socket thread alive after quit(),
            # which keeps the process (and UDP port 34254) hanging forever
            sys.stdout.flush()
            os._exit(0)


if __name__ == "__main__":
    main()
