"""
DWA Race Duel (PyBullet)
=======================

Two-player race mini-game:
- Two balls (Green, Purple) start near the same short side, separated in Y.
- Players move their own target cross with keyboard (20cm per key press).
- Each ball uses a local DWA planner to drive along curved trajectories toward the target.
- Only RED obstacles are avoided by the planner (BLUE obstacles are ignored for planning).
- Touching a BLUE obstacle halves that player's speed.
- First to reach the opposite short side wins (printed in terminal).

Run:
  python game/dwa_race_duel.py
"""

import argparse
import ctypes
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import pybullet as p
import pybullet_data


@dataclass(frozen=True)
class ArenaConfig:
    length_m: float = 15.0
    width_m: float = 5.0
    wall_height_m: float = 0.35
    wall_thickness_m: float = 0.05

    small_count: int = 120
    small_xy_min_m: float = 0.05
    small_xy_max_m: float = 0.50
    small_h_min_m: float = 0.02
    small_h_max_m: float = 0.08

    big_count: int = 28
    big_xy_min_m: float = 0.10
    big_xy_max_m: float = 0.30
    big_h_min_m: float = 0.15
    big_h_max_m: float = 0.50

    max_place_attempts: int = 5000
    min_clearance_m: float = 0.03


@dataclass(frozen=True)
class Obstacle:
    kind: str  # "small" (blue) or "big" (red)
    body_id: int
    center_xy: Tuple[float, float]
    size_xy: Tuple[float, float]
    height_m: float
    aabb_xy: Tuple[float, float, float, float]


@dataclass(frozen=True)
class DWAConfig:
    radius_m: float = 0.12
    view_length_m: float = 2.0
    view_width_m: float = 3.0

    w_max: float = 1.3
    v_samples: int = 9
    w_samples: int = 13
    horizon_s: float = 1.5
    dt_s: float = 0.08
    control_dt_s: float = 0.10

    w_goal: float = 2.0
    w_clear: float = 1.2
    w_speed: float = 0.3
    w_smooth: float = 0.15


@dataclass
class PlayerState:
    name: str
    color_rgba: Tuple[float, float, float, float]
    path_color_rgb: Tuple[float, float, float]
    trace_color_rgb: Tuple[float, float, float]
    body_id: int
    x: float
    y: float
    yaw: float
    goal_x: float
    goal_y: float
    prev_w: float = 0.0
    target_line_ids: List[int] = field(default_factory=lambda: [-1, -1])
    path_line_ids: List[int] = field(default_factory=list)
    last_trace_xy: Tuple[float, float] = (0.0, 0.0)


class KeyTriggerReader:
    def __init__(self, use_windows_global: bool) -> None:
        self.use_windows_global = use_windows_global and sys.platform.startswith("win")
        self.prev_down = {}
        self.win_vk = {
            "w": 0x57,
            "a": 0x41,
            "s": 0x53,
            "d": 0x44,
            "up": 0x26,
            "down": 0x28,
            "left": 0x25,
            "right": 0x27,
        }

    def _is_down_windows(self, key_name: str) -> bool:
        vk = self.win_vk[key_name]
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)

    def was_triggered(self, key_name: str, pybullet_keys: dict) -> bool:
        if self.use_windows_global:
            now_down = self._is_down_windows(key_name)
            prev = bool(self.prev_down.get(key_name, False))
            self.prev_down[key_name] = now_down
            return now_down and (not prev)

        # Fallback: PyBullet keyboard event (requires GUI focus).
        if key_name == "w":
            return (pybullet_keys.get(ord("w"), 0) & p.KEY_WAS_TRIGGERED) or (pybullet_keys.get(ord("W"), 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "a":
            return (pybullet_keys.get(ord("a"), 0) & p.KEY_WAS_TRIGGERED) or (pybullet_keys.get(ord("A"), 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "s":
            return (pybullet_keys.get(ord("s"), 0) & p.KEY_WAS_TRIGGERED) or (pybullet_keys.get(ord("S"), 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "d":
            return (pybullet_keys.get(ord("d"), 0) & p.KEY_WAS_TRIGGERED) or (pybullet_keys.get(ord("D"), 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "up":
            return bool(pybullet_keys.get(p.B3G_UP_ARROW, 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "down":
            return bool(pybullet_keys.get(p.B3G_DOWN_ARROW, 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "left":
            return bool(pybullet_keys.get(p.B3G_LEFT_ARROW, 0) & p.KEY_WAS_TRIGGERED)
        if key_name == "right":
            return bool(pybullet_keys.get(p.B3G_RIGHT_ARROW, 0) & p.KEY_WAS_TRIGGERED)
        return False


def _yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    return p.getQuaternionFromEuler([0.0, 0.0, yaw])


def _aabb_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    ax0, ax1, ay0, ay1 = a
    bx0, bx1, by0, by1 = b
    return (ax0 <= bx1) and (ax1 >= bx0) and (ay0 <= by1) and (ay1 >= by0)


def _inflate_aabb(a: Tuple[float, float, float, float], r: float) -> Tuple[float, float, float, float]:
    ax0, ax1, ay0, ay1 = a
    return (ax0 - r, ax1 + r, ay0 - r, ay1 + r)


def _box_aabb_xy(center_xy: Tuple[float, float], size_xy: Tuple[float, float]) -> Tuple[float, float, float, float]:
    cx, cy = center_xy
    sx, sy = size_xy
    hx = sx / 2.0
    hy = sy / 2.0
    return (cx - hx, cx + hx, cy - hy, cy + hy)


def _box_distance_xy(point_xy: Tuple[float, float], aabb_xy: Tuple[float, float, float, float]) -> float:
    px, py = point_xy
    x0, x1, y0, y1 = aabb_xy
    cx = 0.0
    if px < x0:
        cx = x0 - px
    elif px > x1:
        cx = px - x1

    cy = 0.0
    if py < y0:
        cy = y0 - py
    elif py > y1:
        cy = py - y1
    return math.hypot(cx, cy)


def _rotate_into_local(dx: float, dy: float, yaw: float) -> Tuple[float, float]:
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    return (c * dx - s * dy, s * dx + c * dy)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def create_floor_and_walls(cfg: ArenaConfig) -> None:
    floor_half = [cfg.length_m / 2.0, cfg.width_m / 2.0, 0.01]
    floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=floor_half)
    floor_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=floor_half, rgbaColor=[0.85, 0.85, 0.85, 1.0])
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=floor_col, baseVisualShapeIndex=floor_vis, basePosition=[0, 0, -0.01])

    t = cfg.wall_thickness_m
    h = cfg.wall_height_m
    long_half = [cfg.length_m / 2.0 + t, t / 2.0, h / 2.0]
    short_half = [t / 2.0, cfg.width_m / 2.0 + t, h / 2.0]
    wall_col_long = p.createCollisionShape(p.GEOM_BOX, halfExtents=long_half)
    wall_vis_long = p.createVisualShape(p.GEOM_BOX, halfExtents=long_half, rgbaColor=[0.2, 0.2, 0.2, 1.0])
    wall_col_short = p.createCollisionShape(p.GEOM_BOX, halfExtents=short_half)
    wall_vis_short = p.createVisualShape(p.GEOM_BOX, halfExtents=short_half, rgbaColor=[0.2, 0.2, 0.2, 1.0])

    y_edge = cfg.width_m / 2.0 + t / 2.0
    x_edge = cfg.length_m / 2.0 + t / 2.0
    z = h / 2.0
    p.createMultiBody(0, wall_col_long, wall_vis_long, basePosition=[0, +y_edge, z])
    p.createMultiBody(0, wall_col_long, wall_vis_long, basePosition=[0, -y_edge, z])
    p.createMultiBody(0, wall_col_short, wall_vis_short, basePosition=[+x_edge, 0, z])
    p.createMultiBody(0, wall_col_short, wall_vis_short, basePosition=[-x_edge, 0, z])


def _spawn_keepout_rect(xy: Tuple[float, float], half_size: float) -> Tuple[float, float, float, float]:
    x, y = xy
    return (x - half_size, x + half_size, y - half_size, y + half_size)


def place_obstacles(cfg: ArenaConfig, rng: random.Random, keepouts: List[Tuple[float, float, float, float]]) -> List[Obstacle]:
    placed: List[Tuple[float, float, float, float]] = []
    obstacles: List[Obstacle] = []

    def try_place_one(kind: str, xy_min: float, xy_max: float, h_min: float, h_max: float, rgba: List[float]) -> None:
        for _ in range(cfg.max_place_attempts):
            sx = rng.uniform(xy_min, xy_max)
            sy = rng.uniform(xy_min, xy_max)
            h = rng.uniform(h_min, h_max)
            margin_x = sx / 2.0 + cfg.wall_thickness_m + 0.02
            margin_y = sy / 2.0 + cfg.wall_thickness_m + 0.02
            x = rng.uniform(-cfg.length_m / 2.0 + margin_x, cfg.length_m / 2.0 - margin_x)
            y = rng.uniform(-cfg.width_m / 2.0 + margin_y, cfg.width_m / 2.0 - margin_y)

            aabb = _box_aabb_xy((x, y), (sx, sy))
            aabb_inflated = _inflate_aabb(aabb, cfg.min_clearance_m)

            if any(_aabb_overlap(aabb_inflated, ko) for ko in keepouts):
                continue
            if any(_aabb_overlap(aabb_inflated, other) for other in placed):
                continue

            half = [sx / 2.0, sy / 2.0, h / 2.0]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba)
            body_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[x, y, h / 2.0])

            placed.append(aabb_inflated)
            obstacles.append(Obstacle(kind=kind, body_id=body_id, center_xy=(x, y), size_xy=(sx, sy), height_m=h, aabb_xy=aabb))
            return
        raise RuntimeError("Failed to place obstacle after many attempts. Try reducing counts.")

    for _ in range(cfg.small_count):
        try_place_one("small", cfg.small_xy_min_m, cfg.small_xy_max_m, cfg.small_h_min_m, cfg.small_h_max_m, [0.1, 0.4, 1.0, 1.0])
    for _ in range(cfg.big_count):
        try_place_one("big", cfg.big_xy_min_m, cfg.big_xy_max_m, cfg.big_h_min_m, cfg.big_h_max_m, [1.0, 0.1, 0.1, 1.0])
    return obstacles


def _in_local_view(ball_xy: Tuple[float, float], yaw: float, obs_xy: Tuple[float, float], cfg: DWAConfig) -> bool:
    dx = obs_xy[0] - ball_xy[0]
    dy = obs_xy[1] - ball_xy[1]
    lx, ly = _rotate_into_local(dx, dy, yaw)
    return (0.0 <= lx <= cfg.view_length_m) and (abs(ly) <= cfg.view_width_m / 2.0)


def _rollout(ball_xy: Tuple[float, float], yaw: float, v: float, w: float, horizon_s: float, dt_s: float) -> List[Tuple[float, float]]:
    x, y = ball_xy
    th = yaw
    pts: List[Tuple[float, float]] = []
    steps = max(1, int(horizon_s / dt_s))
    for _ in range(steps):
        x += v * math.cos(th) * dt_s
        y += v * math.sin(th) * dt_s
        th += w * dt_s
        pts.append((x, y))
    return pts


def _dwa_choose_control(
    ball_xy: Tuple[float, float],
    yaw: float,
    goal_xy: Tuple[float, float],
    red_obstacles: List[Obstacle],
    arena_cfg: ArenaConfig,
    cfg: DWAConfig,
    prev_w: float,
    v_cap: float,
) -> Tuple[float, float, List[Tuple[float, float]]]:
    local_obs = [o for o in red_obstacles if _in_local_view(ball_xy, yaw, o.center_xy, cfg)]
    v_cap = max(0.0, v_cap)

    best_score = -1e18
    best_v = 0.0
    best_w = 0.0
    best_path: List[Tuple[float, float]] = []

    for i in range(cfg.v_samples):
        v = v_cap * (i / max(1, cfg.v_samples - 1))
        for j in range(cfg.w_samples):
            w = -cfg.w_max + (2.0 * cfg.w_max) * (j / max(1, cfg.w_samples - 1))
            path = _rollout(ball_xy, yaw, v, w, cfg.horizon_s, cfg.dt_s)
            if not path:
                continue

            min_clear = 1e9
            ok = True
            for px, py in path:
                if abs(py) > (arena_cfg.width_m / 2.0 - cfg.radius_m - 0.02):
                    ok = False
                    break
                if px < (-arena_cfg.length_m / 2.0 + cfg.radius_m + 0.02) or px > (arena_cfg.length_m / 2.0 - cfg.radius_m - 0.02):
                    ok = False
                    break

                for obs in local_obs:
                    d = _box_distance_xy((px, py), obs.aabb_xy)
                    min_clear = min(min_clear, d)
                    if d < cfg.radius_m:
                        ok = False
                        break
                if not ok:
                    break

            if not ok:
                continue

            end_x, end_y = path[-1]
            dist_goal = math.hypot(goal_xy[0] - end_x, goal_xy[1] - end_y)
            score_goal = -dist_goal
            score_clear = min(min_clear, 1.5)
            score_speed = v
            score_smooth = -abs(w - prev_w)
            score = cfg.w_goal * score_goal + cfg.w_clear * score_clear + cfg.w_speed * score_speed + cfg.w_smooth * score_smooth

            if score > best_score:
                best_score = score
                best_v = v
                best_w = w
                best_path = path

    return best_v, best_w, best_path


def _safe_add_line(a, b, rgb, width, replace_item=-1, life_time=0) -> int:
    try:
        return p.addUserDebugLine(a, b, rgb, lineWidth=width, lifeTime=life_time, replaceItemUniqueId=replace_item)
    except p.error:
        return -1


def _clear_lines(line_ids: List[int]) -> None:
    for lid in line_ids:
        try:
            p.removeUserDebugItem(lid)
        except Exception:
            pass


def _update_target_cross(player: PlayerState, z: float = 0.08, arm_len: float = 0.06) -> None:
    x = player.goal_x
    y = player.goal_y
    rgb = [player.color_rgba[0], player.color_rgba[1], player.color_rgba[2]]

    a0 = [x - arm_len / 2.0, y, z]
    b0 = [x + arm_len / 2.0, y, z]
    a1 = [x, y - arm_len / 2.0, z]
    b1 = [x, y + arm_len / 2.0, z]

    player.target_line_ids[0] = _safe_add_line(a0, b0, rgb, width=3.0, replace_item=player.target_line_ids[0], life_time=0)
    player.target_line_ids[1] = _safe_add_line(a1, b1, rgb, width=3.0, replace_item=player.target_line_ids[1], life_time=0)


def _clamp_goal(goal_x: float, goal_y: float, arena_cfg: ArenaConfig, dwa_cfg: DWAConfig) -> Tuple[float, float]:
    x_lim = arena_cfg.length_m / 2.0 - dwa_cfg.radius_m - 0.03
    y_lim = arena_cfg.width_m / 2.0 - dwa_cfg.radius_m - 0.03
    return _clamp(goal_x, -x_lim, x_lim), _clamp(goal_y, -y_lim, y_lim)


def _is_touching_blue(ball_xy: Tuple[float, float], radius_m: float, blue_obstacles: List[Obstacle]) -> bool:
    for obs in blue_obstacles:
        if _box_distance_xy(ball_xy, obs.aabb_xy) < radius_m:
            return True
    return False


def _handle_keyboard_goal_updates(
    players: List[PlayerState],
    arena_cfg: ArenaConfig,
    dwa_cfg: DWAConfig,
    key_reader: KeyTriggerReader,
    step_m: float,
) -> None:
    p1 = players[0]
    p2 = players[1]
    keys = {} if key_reader.use_windows_global else p.getKeyboardEvents()

    # Player 1 (Green): WASD
    if key_reader.was_triggered("w", keys):
        p1.goal_y += step_m
    if key_reader.was_triggered("s", keys):
        p1.goal_y -= step_m
    if key_reader.was_triggered("a", keys):
        p1.goal_x -= step_m
    if key_reader.was_triggered("d", keys):
        p1.goal_x += step_m

    # Player 2 (Purple): Arrow keys
    if key_reader.was_triggered("up", keys):
        p2.goal_y += step_m
    if key_reader.was_triggered("down", keys):
        p2.goal_y -= step_m
    if key_reader.was_triggered("left", keys):
        p2.goal_x -= step_m
    if key_reader.was_triggered("right", keys):
        p2.goal_x += step_m

    p1.goal_x, p1.goal_y = _clamp_goal(p1.goal_x, p1.goal_y, arena_cfg, dwa_cfg)
    p2.goal_x, p2.goal_y = _clamp_goal(p2.goal_x, p2.goal_y, arena_cfg, dwa_cfg)


def _update_player_control(
    player: PlayerState,
    shared_vmax_mps: float,
    blue_obstacles: List[Obstacle],
    red_obstacles: List[Obstacle],
    arena_cfg: ArenaConfig,
    dwa_cfg: DWAConfig,
) -> None:
    pos_xy = (player.x, player.y)
    touching_blue = _is_touching_blue(pos_xy, dwa_cfg.radius_m, blue_obstacles)
    v_cap = shared_vmax_mps * (0.5 if touching_blue else 1.0)

    v, w, local_path = _dwa_choose_control(
        ball_xy=pos_xy,
        yaw=player.yaw,
        goal_xy=(player.goal_x, player.goal_y),
        red_obstacles=red_obstacles,
        arena_cfg=arena_cfg,
        cfg=dwa_cfg,
        prev_w=player.prev_w,
        v_cap=v_cap,
    )

    dt = dwa_cfg.control_dt_s
    player.x += v * math.cos(player.yaw) * dt
    player.y += v * math.sin(player.yaw) * dt
    player.yaw += w * dt
    player.prev_w = w

    x_lim = arena_cfg.length_m / 2.0 - dwa_cfg.radius_m - 0.02
    y_lim = arena_cfg.width_m / 2.0 - dwa_cfg.radius_m - 0.02
    player.x = _clamp(player.x, -x_lim, x_lim)
    player.y = _clamp(player.y, -y_lim, y_lim)

    p.resetBasePositionAndOrientation(player.body_id, [player.x, player.y, dwa_cfg.radius_m], _yaw_to_quat(player.yaw))

    _clear_lines(player.path_line_ids)
    player.path_line_ids = []
    if local_path:
        px, py = player.x, player.y
        for nx, ny in local_path[::2]:
            lid = _safe_add_line([px, py, 0.03], [nx, ny, 0.03], player.path_color_rgb, width=2.4, life_time=0)
            if lid >= 0:
                player.path_line_ids.append(lid)
            px, py = nx, ny

    if math.hypot(player.x - player.last_trace_xy[0], player.y - player.last_trace_xy[1]) > 0.02:
        _safe_add_line([player.last_trace_xy[0], player.last_trace_xy[1], 0.02], [player.x, player.y, 0.02], player.trace_color_rgb, width=2.6, life_time=0)
        player.last_trace_xy = (player.x, player.y)


def _create_player_ball(color_rgba: Tuple[float, float, float, float], radius_m: float, x: float, y: float, yaw: float) -> int:
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=radius_m)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius_m, rgbaColor=list(color_rgba))
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[x, y, radius_m], baseOrientation=_yaw_to_quat(yaw))


def main() -> None:
    parser = argparse.ArgumentParser(description="DWA Race Duel: two-player PyBullet race game.")
    parser.add_argument("--seed", type=int, default=None, help="Obstacle seed. Omit for random map each run.")
    parser.add_argument("--small_count", type=int, default=120, help="Blue obstacle count (fixed per run).")
    parser.add_argument("--big_count", type=int, default=28, help="Red obstacle count (fixed per run).")
    parser.add_argument("--connection", choices=["GUI", "DIRECT"], default="GUI", help="PyBullet connection mode.")
    parser.add_argument("--keyboard_mode", choices=["auto", "pybullet"], default="auto", help="auto uses Windows global key polling when available.")
    args = parser.parse_args()

    arena_cfg = ArenaConfig(small_count=args.small_count, big_count=args.big_count)
    dwa_cfg = DWAConfig()
    seed = args.seed if args.seed is not None else (time.time_ns() & 0xFFFFFFFF)
    rng = random.Random(int(seed))

    if args.connection == "GUI":
        cid = p.connect(p.GUI)
        if cid < 0:
            raise RuntimeError("Failed to connect PyBullet in GUI mode.")
    else:
        p.connect(p.DIRECT)

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetDebugVisualizerCamera(cameraDistance=6.2, cameraYaw=0, cameraPitch=-78, cameraTargetPosition=[0, 0, 0])
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    create_floor_and_walls(arena_cfg)

    start_x = -arena_cfg.length_m / 2.0 + 1.0
    start_sep_y = 0.40
    p1_spawn = (start_x, +start_sep_y / 2.0)
    p2_spawn = (start_x, -start_sep_y / 2.0)

    keepouts = [_spawn_keepout_rect(p1_spawn, 0.9), _spawn_keepout_rect(p2_spawn, 0.9)]
    obstacles = place_obstacles(arena_cfg, rng, keepouts=keepouts)
    blue_obstacles = [o for o in obstacles if o.kind == "small"]
    red_obstacles = [o for o in obstacles if o.kind == "big"]

    p1_id = _create_player_ball((0.20, 0.90, 0.20, 1.0), dwa_cfg.radius_m, p1_spawn[0], p1_spawn[1], 0.0)
    p2_id = _create_player_ball((0.66, 0.30, 0.95, 1.0), dwa_cfg.radius_m, p2_spawn[0], p2_spawn[1], 0.0)

    players: List[PlayerState] = [
        PlayerState("Green", (0.20, 0.90, 0.20, 1.0), (0.20, 0.90, 0.20), (0.45, 0.95, 0.45), p1_id, p1_spawn[0], p1_spawn[1], 0.0, p1_spawn[0], p1_spawn[1], last_trace_xy=p1_spawn),
        PlayerState("Purple", (0.66, 0.30, 0.95, 1.0), (0.66, 0.30, 0.95), (0.78, 0.56, 0.98), p2_id, p2_spawn[0], p2_spawn[1], 0.0, p2_spawn[0], p2_spawn[1], last_trace_xy=p2_spawn),
    ]

    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    speed_slider = p.addUserDebugParameter("Shared speed limit (m/s)", 0.10, 1.40, 0.20)
    key_reader = KeyTriggerReader(use_windows_global=(args.keyboard_mode == "auto"))

    print("DWA Race Duel controls:")
    print("  Player 1 (Green):  W/A/S/D  -> target cross moves 20cm each press")
    print("  Player 2 (Purple): Arrow keys -> target cross moves 20cm each press")
    print(f"  Map seed: {int(seed)}  (replay with: --seed {int(seed)})")
    print(f"  Keyboard mode: {'Windows global' if key_reader.use_windows_global else 'PyBullet events'}")

    for pl in players:
        _update_target_cross(pl)

    finish_x = arena_cfg.length_m / 2.0 - dwa_cfg.radius_m - 0.05
    last_control_t = time.time()

    while True:
        _handle_keyboard_goal_updates(players, arena_cfg, dwa_cfg, key_reader=key_reader, step_m=0.20)
        for pl in players:
            _update_target_cross(pl)

        now = time.time()
        if now - last_control_t >= dwa_cfg.control_dt_s:
            last_control_t = now
            shared_vmax = float(p.readUserDebugParameter(speed_slider))
            for pl in players:
                _update_player_control(pl, shared_vmax, blue_obstacles, red_obstacles, arena_cfg, dwa_cfg)

            for pl in players:
                if pl.x >= finish_x:
                    print(f"[WIN] {pl.name} wins! (reached x >= {finish_x:.2f} m)")
                    return

        try:
            p.stepSimulation()
        except p.error:
            break
        time.sleep(1.0 / 240.0)


if __name__ == "__main__":
    main()

