"""idm_io.py — Shared loader for v2-15hz state shards, v2-15hz-idm actions,
the 279-action table (with SHA-256 verification), optional Backblaze B2
on-demand downloads, and RocketSim state spawning helpers.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import zstandard as zstd

from rlgym.rocket_league.api import Car, PhysicsObject
from rlgym.rocket_league.common_values import BLUE_TEAM, ORANGE_TEAM, OCTANE

from training.bc_loader import JF_FLIP_WINDOW_S, RESPAWN

ACT_NAMES = ["throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake"]
DEFAULT_SHARDS_DIR = "data/v2-15hz/gc"
DEFAULT_IDM_PREFIX = "v2-15hz-idm-v2"
DEFAULT_TABLE_PATH = "training/actions_279.csv"
DEFAULT_B2_BUCKET = "BC-data-rl"
INVALID_ACTION_SENTINEL = 65535
# Raw v2-15hz state shards store car rotation matrices with a Z-reflection
# (D @ M_true @ D, D = diag(1, 1, -1)), which flips fwd_z, right_z, up_x, up_y
# while raw ang_vel / 1000.0 is already in RocketSim coordinates [+1, +1, +1].
# v2-15hz-idm-v2 was inferred with this orientation fix applied, so its actions
# map directly through actions_279.csv with NO pitch/roll sign flips.
ROT_V2_DIAG = np.diag([1.0, 1.0, -1.0]).astype(np.float32)
FWD_V2_SIGN = np.array([1.0, 1.0, -1.0], dtype=np.float64)
IDM_CTRL_LEGACY_V1_SIGN = np.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)


def table_fingerprint(controls: np.ndarray) -> str:
    return hashlib.sha256(controls.astype("<f4", copy=False).tobytes()).hexdigest()


def load_action_table(path: str | Path, expected_sha256: str | None = None):
    """Load action table (.csv like actions_279.csv or legacy .npy).
    Returns (controls[K, 8] float32, regimes[K] | None, sha256)."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with p.open(newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["idx"]))
        ids = [int(r["idx"]) for r in rows]
        if ids != list(range(len(rows))):
            raise ValueError(f"{p} must have contiguous indices 0..{len(rows) - 1}")
        regimes = [r.get("regime", "") for r in rows]
        controls = np.array(
            [[float(r[k]) for k in ACT_NAMES] for r in rows],
            dtype=np.float32,
        )
    else:
        controls = np.load(p).astype(np.float32)
        regimes = None

    sha = table_fingerprint(controls)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(
            f"Action table SHA-256 mismatch for {p}:\n"
            f"  loaded:   {sha}\n"
            f"  expected: {expected_sha256}"
        )
    return controls, regimes, sha


def is_v2_shard(meta: dict) -> bool:
    """True for v2-15hz states_only shards (70 features + env.dt)."""
    if meta.get("states_only", False):
        return True
    fnames = meta.get("feature_names", [])
    return "env.dt" in fnames and "player.act.throttle" not in fnames


def infer_split_name(shards_dir: str | Path) -> str:
    """Infer B2 split subfolder (e.g. 'gc' or 'champ3') from shards_dir."""
    name = Path(shards_dir).name.lower()
    if name in ("gc", "champ3"):
        return name
    if "champ3" in name:
        return "champ3"
    return "gc"


def infer_idm_dir(shards_dir: str | Path, idm_prefix: str = DEFAULT_IDM_PREFIX) -> Path:
    """Derive matching v2-15hz-idm-v2 directory from a v2-15hz shards directory."""
    p = Path(shards_dir)
    parts = list(p.parts)
    for i, part in enumerate(parts):
        if part == "v2-15hz":
            parts[i] = idm_prefix
            return Path(*parts)
    return p.parent / f"{p.name}_idm"


def _download_from_b2(remote_keys: list[tuple[str, Path]], bucket_name: str):
    """Download missing files from Backblaze B2 using B2_KEY_ID / B2_APP_KEY."""
    missing = [(rk, lp) for rk, lp in remote_keys if not lp.exists()]
    if not missing:
        return
    key_id = os.environ.get("B2_KEY_ID")
    app_key = os.environ.get("B2_APP_KEY")
    if not key_id or not app_key:
        missing_str = ", ".join(str(lp) for _, lp in missing)
        raise FileNotFoundError(
            f"Missing local shard file(s): {missing_str}\n"
            "Set B2_KEY_ID and B2_APP_KEY environment variables to auto-download "
            f"from Backblaze bucket '{bucket_name}', or pass --shards/--idm-dir "
            "pointing to pre-downloaded files."
        )

    from b2sdk.v2 import B2Api, InMemoryAccountInfo

    info = InMemoryAccountInfo()
    api = B2Api(info)
    api.authorize_account("production", key_id, app_key)
    bucket = api.get_bucket_by_name(bucket_name)
    for remote_key, local_path in missing:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        print(f"Downloading b2://{bucket_name}/{remote_key} -> {local_path} ...")
        bucket.download_file_by_name(remote_key).save_to(str(tmp_path))
        tmp_path.replace(local_path)


def resolve_shard_pair(
    shards_dir: str | Path,
    shard_idx: int,
    idm_dir: str | Path | None = None,
    need_idm: bool = True,
    b2_bucket: str = DEFAULT_B2_BUCKET,
    split: str | None = None,
) -> tuple[Path, Path | None]:
    """Locate local state shard (.zst + .json) and optional IDM shard
    (.idm.npz.zst + .idm.json), auto-downloading from Backblaze B2 if missing
    and B2_KEY_ID/B2_APP_KEY are set.
    """
    sdir = Path(shards_dir)
    exact_zst = sdir / f"shard_{shard_idx:05d}.zst"
    local_zsts = sorted(sdir.glob("shard_*.zst")) if sdir.exists() else []

    if exact_zst.exists() and exact_zst.with_suffix(".json").exists():
        zst_path = exact_zst
    elif len(local_zsts) > shard_idx and not exact_zst.exists():
        zst_path = local_zsts[shard_idx]
    else:
        zst_path = exact_zst

    json_path = zst_path.with_suffix(".json")
    split_name = split or infer_split_name(sdir)
    shard_stem = zst_path.stem

    downloads: list[tuple[str, Path]] = [
        (f"v2-15hz/{split_name}/{shard_stem}.json", json_path),
        (f"v2-15hz/{split_name}/{shard_stem}.zst", zst_path),
    ]

    idm_path: Path | None = None
    if need_idm:
        idir = Path(idm_dir) if idm_dir else infer_idm_dir(sdir)
        idm_prefix = DEFAULT_IDM_PREFIX
        for part in idir.parts:
            if part.startswith("v2-15hz-idm"):
                idm_prefix = part
                break
        idm_path = idir / f"{shard_stem}.idm.npz.zst"
        idm_json = idir / f"{shard_stem}.idm.json"
        downloads.extend([
            (f"{idm_prefix}/{split_name}/{shard_stem}.idm.json", idm_json),
            (f"{idm_prefix}/{split_name}/{shard_stem}.idm.npz.zst", idm_path),
        ])

    _download_from_b2(downloads, b2_bucket)
    return zst_path, idm_path


def load_idm_shard(idm_npz_zst_path: str | Path, table_path: str | Path = DEFAULT_TABLE_PATH):
    """Load compressed IDM action predictions (.idm.npz.zst + .idm.json) and
    verify the action table SHA-256 against the shard metadata.
    """
    p = Path(idm_npz_zst_path)
    meta_path = p.with_name(p.name.removesuffix(".npz.zst") + ".json")
    idm_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    expected_sha = idm_meta.get("checkpoint", {}).get("table_sha256")
    controls, regimes, sha = load_action_table(table_path, expected_sha256=expected_sha)

    raw = zstd.ZstdDecompressor().decompress(p.read_bytes())
    npz = np.load(io.BytesIO(raw))
    return {
        "top1": npz["top1"],              # [N, 2] uint16 (col 0 = player, col 1 = opponent)
        "conf": npz["conf"],              # [N, 2] float16
        "valid": npz["valid"],            # [N] bool
        "topk_ids": npz["topk_ids"],      # [N, 2, K] uint16
        "topk_probs": npz["topk_probs"],  # [N, 2, K] float16
        "meta": idm_meta,
        "table": controls,                # [279, 8] float32
        "regimes": regimes,
        "table_sha256": sha,
        "sentinel": int(idm_meta.get("invalid_action_sentinel", INVALID_ACTION_SENTINEL)),
    }


def decode_idm_action(action_id: int, table: np.ndarray, sentinel: int = INVALID_ACTION_SENTINEL,
                      fix_pitch_roll: bool = False) -> np.ndarray:
    """Decode one discrete IDM action ID -> float32[8] controls (zeros if invalid).
    v2-15hz-idm-v2 uses raw actions_279.csv directly (fix_pitch_roll=False).
    Pass fix_pitch_roll=True only when reading legacy v2-15hz-idm shards."""
    idx = int(action_id)
    if idx == sentinel or idx < 0 or idx >= len(table):
        return np.zeros(8, dtype=np.float32)
    act = table[idx]
    return (act * IDM_CTRL_LEGACY_V1_SIGN) if fix_pitch_roll else act.copy()


def step_ticks_for_frame(seg: np.ndarray, ix: dict[str, int], t: int, default_ticks: int, tick_hz: int = 120) -> int:
    """Number of RocketSim ticks for transition t -> t+1 using env.dt[t+1] when present."""
    dt_col = ix.get("env.dt")
    if dt_col is None or t + 1 >= len(seg):
        return default_ticks
    dt_next = float(seg[t + 1, dt_col])
    if not np.isfinite(dt_next) or dt_next <= 0.0:
        return default_ticks
    return max(1, int(round(dt_next * tick_hz)))


def make_car(team: int) -> Car:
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


def set_phys(phys: PhysicsObject, seg: np.ndarray, ix: dict[str, int], prefix: str, i: int,
             fix_v2_rot: bool = False):
    """Write one frame's raw shard columns into a PhysicsObject.
    Raw vel is x10 uu/s, raw ang_vel is x1000 rad/s.
    For v2-15hz shards, rotation matrices have a Z-reflection bug (M_shard = D @ M_true @ D,
    D = diag(1, 1, -1)) while raw ang_vel is already in RocketSim coordinates.
    """
    def v3(base: str) -> np.ndarray:
        return np.array([
            seg[i, ix[f"{prefix}.{base}_x"]],
            seg[i, ix[f"{prefix}.{base}_y"]],
            seg[i, ix[f"{prefix}.{base}_z"]],
        ], dtype=np.float32)

    phys.position = v3("pos")
    phys.linear_velocity = v3("vel") / 10.0
    phys.angular_velocity = v3("ang_vel") / 1000.0
    if f"{prefix}.fwd_x" in ix:
        mtx = np.stack([v3("fwd"), v3("right"), v3("up")], axis=1)
        if fix_v2_rot:
            mtx = ROT_V2_DIAG @ mtx @ ROT_V2_DIAG
        phys.rotation_mtx = mtx
    else:
        phys.rotation_mtx = np.eye(3, dtype=np.float32)


def is_odd_active(seg: np.ndarray, ix: dict[str, int], prefix: str, col_suffix: str, i: int) -> bool:
    """Unreal odd/even active counter check: round(x) % 2 == 1 -> active."""
    col = ix.get(f"{prefix}.{col_suffix}")
    if col is None:
        return False
    return int(round(float(seg[i, col]))) % 2 == 1


def build_rocketsim_state(engine, seg: np.ndarray, ix: dict[str, int], pads: np.ndarray,
                          flags: np.ndarray, i: int, is_v2: bool = True):
    """Construct an RLGym/RocketSim GameState from recorded frame i."""
    state = engine.create_base_state()
    set_phys(state.ball, seg, ix, "ball", i, fix_v2_rot=is_v2)
    state.cars = {}
    for k, (prefix, team) in enumerate((("player", BLUE_TEAM), ("opponent", ORANGE_TEAM))):
        car = make_car(team)
        set_phys(car.physics, seg, ix, prefix, i, fix_v2_rot=is_v2)
        car.boost_amount = float(np.clip(seg[i, ix[f"{prefix}.boost"]] / 2.55, 0.0, 100.0))

        pos = car.physics.position
        on_corner_wall = (abs(float(pos[0])) + abs(float(pos[1]))) > 8000.0
        grounded = bool(flags[i, 2 * k] > 0.5) or on_corner_wall
        flip_frac = float(flags[i, 2 * k + 1])
        car.on_ground = grounded

        if is_v2:
            jump_act = is_odd_active(seg, ix, prefix, "jump_active", i)
            dodge_act = is_odd_active(seg, ix, prefix, "dodge_active", i)
            dj_act = is_odd_active(seg, ix, prefix, "double_jump_active", i)
            car.is_jumping = jump_act
            car.is_holding_jump = jump_act
            ba_col = ix.get(f"{prefix}.boost_active")
            if ba_col is not None and seg[i, ba_col] > 0.5:
                car.boost_active_time = 0.1
            if dodge_act:
                car.has_flipped = True
            if dj_act:
                car.has_double_jumped = True

        if not grounded:
            car.has_jumped = True
            if flip_frac > 0.0 and not (car.has_flipped or car.has_double_jumped):
                car.air_time_since_jump = (1.0 - flip_frac) * JF_FLIP_WINDOW_S
            else:
                car.has_flipped = True
                car.air_time_since_jump = JF_FLIP_WINDOW_S

        state.cars[prefix] = car

    state.boost_pad_timers = (pads[i] * RESPAWN).astype(np.float32)
    return state


def odd_counter_onsets(seg: np.ndarray, ix: dict[str, int], prefix: str, col_suffix: str) -> set[int]:
    """Frames where an Unreal odd/even counter transitions into an odd (active) state."""
    col = ix.get(f"{prefix}.{col_suffix}")
    if col is None:
        return set()
    cnt = np.round(seg[:, col]).astype(np.int64)
    changed = np.concatenate([[False], cnt[1:] != cnt[:-1]])
    return set(np.nonzero(changed & ((cnt % 2) == 1))[0].tolist())
