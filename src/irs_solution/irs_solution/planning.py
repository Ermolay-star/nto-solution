"""Grid-based safe path planning on /map and /global_costmap/costmap."""

from dataclasses import dataclass
import heapq
import math
from typing import Optional

import numpy as np

from .math_utils import wrap_angle


@dataclass
class GridData:
    """Lightweight representation of nav_msgs/OccupancyGrid."""

    resolution: float
    width: int
    height: int
    origin_x: float
    origin_y: float
    data: np.ndarray  # int16 shape (height, width)

    @classmethod
    def from_ros_msg(cls, msg) -> 'GridData':
        arr = np.asarray(msg.data, dtype=np.int16).reshape(
            int(msg.info.height), int(msg.info.width)
        )
        return cls(
            resolution=float(msg.info.resolution),
            width=int(msg.info.width),
            height=int(msg.info.height),
            origin_x=float(msg.info.origin.position.x),
            origin_y=float(msg.info.origin.position.y),
            data=arr,
        )

    def sample_world(self, x: float, y: float, default: int = -1) -> int:
        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        if 0 <= row < self.height and 0 <= col < self.width:
            return int(self.data[row, col])
        return default


def _euclidean_distance_transform(free_mask: np.ndarray, resolution: float) -> np.ndarray:
    """Compute distance in meters to nearest False cell in free_mask."""
    try:
        import cv2

        uint8_mask = free_mask.astype(np.uint8)
        dist_px = cv2.distanceTransform(uint8_mask, cv2.DIST_L2, 5)
        return dist_px.astype(np.float64) * resolution
    except ImportError:
        pass

    # Pure-NumPy multi-directional chamfer fallback (3x3 Euclidean approximation).
    h, w = free_mask.shape
    inf = 1e9
    dist = np.where(free_mask, inf, 0.0).astype(np.float64)
    d1 = resolution
    d2 = resolution * math.sqrt(2.0)

    for r in range(h):
        for c in range(w):
            v = dist[r, c]
            if v == 0.0:
                continue
            if r > 0:
                v = min(v, dist[r - 1, c] + d1)
                if c > 0:
                    v = min(v, dist[r - 1, c - 1] + d2)
                if c + 1 < w:
                    v = min(v, dist[r - 1, c + 1] + d2)
            if c > 0:
                v = min(v, dist[r, c - 1] + d1)
            dist[r, c] = v

    for r in range(h - 1, -1, -1):
        for c in range(w - 1, -1, -1):
            v = dist[r, c]
            if v == 0.0:
                continue
            if r + 1 < h:
                v = min(v, dist[r + 1, c] + d1)
                if c > 0:
                    v = min(v, dist[r + 1, c - 1] + d2)
                if c + 1 < w:
                    v = min(v, dist[r + 1, c + 1] + d2)
            if c + 1 < w:
                v = min(v, dist[r, c + 1] + d1)
            dist[r, c] = v

    return dist


class SafeMapModel:
    """Combines /map and /global_costmap/costmap into a fine clearance-aware grid."""

    def __init__(
        self,
        raw_map: Optional[GridData],
        costmap: Optional[GridData],
        planning_res: float = 0.05,
        hard_clearance: float = 0.155,
        preferred_clearance: float = 0.42,
    ):
        self._raw_map = raw_map
        self._costmap = costmap
        self.planning_res = planning_res
        self.hard_clearance = hard_clearance
        self.preferred_clearance = preferred_clearance

        ref = raw_map if raw_map is not None else costmap
        if ref is None:
            raise ValueError('At least one of raw_map or costmap must be provided.')

        # Determine bounding box.
        min_x = ref.origin_x
        min_y = ref.origin_y
        max_x = ref.origin_x + ref.width * ref.resolution
        max_y = ref.origin_y + ref.height * ref.resolution
        if raw_map is not None and costmap is not None:
            min_x = min(min_x, costmap.origin_x)
            min_y = min(min_y, costmap.origin_y)
            max_x = max(max_x, costmap.origin_x + costmap.width * costmap.resolution)
            max_y = max(max_y, costmap.origin_y + costmap.height * costmap.resolution)

        self.origin_x = min_x
        self.origin_y = min_y
        self.width = max(1, int(math.ceil((max_x - min_x) / planning_res)))
        self.height = max(1, int(math.ceil((max_y - min_y) / planning_res)))

        xs = self.origin_x + (np.arange(self.width, dtype=np.float64) + 0.5) * planning_res
        ys = self.origin_y + (np.arange(self.height, dtype=np.float64) + 0.5) * planning_res
        grid_x, grid_y = np.meshgrid(xs, ys)

        # Sample raw_map onto fine grid.
        if raw_map is not None:
            cols_m = np.floor((grid_x - raw_map.origin_x) / raw_map.resolution).astype(np.int32)
            rows_m = np.floor((grid_y - raw_map.origin_y) / raw_map.resolution).astype(np.int32)
            in_m = (cols_m >= 0) & (cols_m < raw_map.width) & (rows_m >= 0) & (rows_m < raw_map.height)
            vals_m = np.full((self.height, self.width), -1, dtype=np.int16)
            vals_m[in_m] = raw_map.data[rows_m[in_m], cols_m[in_m]]
            raw_free = (vals_m >= 0) & (vals_m < 65)
        else:
            raw_free = np.ones((self.height, self.width), dtype=bool)

        # Sample costmap onto fine grid.
        if costmap is not None:
            cols_c = np.floor((grid_x - costmap.origin_x) / costmap.resolution).astype(np.int32)
            rows_c = np.floor((grid_y - costmap.origin_y) / costmap.resolution).astype(np.int32)
            in_c = (cols_c >= 0) & (cols_c < costmap.width) & (rows_c >= 0) & (rows_c < costmap.height)
            vals_c = np.full((self.height, self.width), 100, dtype=np.int16)
            vals_c[in_c] = costmap.data[rows_c[in_c], cols_c[in_c]]
            cost_already_inflated = bool(np.any((vals_c > 0) & (vals_c < 99)))
            if raw_map is None:
                raw_free = (vals_c >= 0) & (vals_c < 99)
            cost_lethal = vals_c >= 99
            cost_norm = np.clip(vals_c.astype(np.float64), 0.0, 100.0) / 100.0
        else:
            cost_already_inflated = False
            cost_lethal = np.zeros((self.height, self.width), dtype=bool)
            cost_norm = np.zeros((self.height, self.width), dtype=np.float64)

        self.raw_free = raw_free
        self.cost_already_inflated = cost_already_inflated
        raw_dist = _euclidean_distance_transform(raw_free, planning_res)
        # Subtract half pixel diagonal so chamfer EDT never overestimates corner clearance.
        self.dist_to_wall = np.maximum(0.0, raw_dist - 0.5 * math.sqrt(2.0) * planning_res)
        if raw_map is not None:
            # Inflate raw /map by >= hard_clearance; avoid double inflation from pre-inflated costmap.
            # Keep unmapped lethal costmap cells only when far from raw /map walls.
            unmapped_lethal = cost_lethal & (self.dist_to_wall >= 0.45)
            self.blocked = (self.dist_to_wall < hard_clearance) | unmapped_lethal
        elif cost_already_inflated:
            # Simulator costmap is already inflated; block unknown (<0) and lethal (>=99) without double inflation.
            self.blocked = (vals_c < 0) | cost_lethal
        else:
            self.blocked = (self.dist_to_wall < hard_clearance) | cost_lethal
        # Extra penalty keeps trajectories away from walls / along corridor centerlines.
        wall_penalty = np.clip((preferred_clearance - self.dist_to_wall) / preferred_clearance, 0.0, 1.0)
        self.traversal_penalty = 4.0 * wall_penalty + 0.8 * cost_norm

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = int(math.floor((x - self.origin_x) / self.planning_res))
        row = int(math.floor((y - self.origin_y) / self.planning_res))
        return row, col

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        x = self.origin_x + (col + 0.5) * self.planning_res
        y = self.origin_y + (row + 0.5) * self.planning_res
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def is_raw_free(self, x: float, y: float) -> bool:
        row, col = self.world_to_cell(x, y)
        if not self.in_bounds(row, col):
            return False
        return bool(self.raw_free[row, col])

    def clearance_at(self, x: float, y: float) -> float:
        row, col = self.world_to_cell(x, y)
        if not self.in_bounds(row, col):
            return 0.0
        if self.blocked[row, col]:
            return 0.0
        return float(self.dist_to_wall[row, col])

    def is_safe_point(self, x: float, y: float, min_clearance: float = 0.0) -> bool:
        row, col = self.world_to_cell(x, y)
        if not self.in_bounds(row, col):
            return False
        if self.blocked[row, col]:
            return False
        if min_clearance > 0.0 and float(self.dist_to_wall[row, col]) < min_clearance:
            return False
        return True

    def is_segment_safe(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        min_clearance: float = 0.0,
        step: float = 0.025,
    ) -> bool:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        steps = max(2, int(math.ceil(dist / step)))
        for i in range(steps + 1):
            t = i / steps
            x = p0[0] + t * dx
            y = p0[1] + t * dy
            if not self.is_safe_point(x, y, min_clearance=min_clearance):
                return False
        return True

    def nearest_safe_cell(self, x: float, y: float, max_radius_m: float = 0.30) -> Optional[tuple[int, int]]:
        r0, c0 = self.world_to_cell(x, y)
        if self.in_bounds(r0, c0) and not self.blocked[r0, c0]:
            return (r0, c0)
        max_r = int(math.ceil(max_radius_m / self.planning_res))
        best: Optional[tuple[int, int]] = None
        best_d2 = 1e18
        for dr in range(-max_r, max_r + 1):
            for dc in range(-max_r, max_r + 1):
                r, c = r0 + dr, c0 + dc
                if not self.in_bounds(r, c) or self.blocked[r, c]:
                    continue
                d2 = dr * dr + dc * dc
                if d2 < best_d2:
                    best_d2 = d2
                    best = (r, c)
        return best


def plan_safe_path(
    map_model: SafeMapModel,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    goal_yaw: float,
    sample_step: float = 0.05,
) -> Optional[list[tuple[float, float, float]]]:
    """Plan an obstacle-free, smoothed, densely sampled path [(x, y, yaw), ...]."""
    res = _plan_with_model(map_model, start_xy, goal_xy, goal_yaw, sample_step)
    endpoints_ok = (
        res is not None
        and len(res) >= 1
        and math.hypot(res[0][0] - start_xy[0], res[0][1] - start_xy[1]) <= 0.14
        and math.hypot(res[-1][0] - goal_xy[0], res[-1][1] - goal_xy[1]) <= 0.14
    )
    if endpoints_ok:
        return res
    # Fallback when start/goal or tight passages were clipped by unmapped costmap cells.
    if map_model._raw_map is not None or map_model._costmap is not None:
        relaxed = SafeMapModel(
            map_model._raw_map,
            None if map_model._raw_map is not None else map_model._costmap,
            planning_res=map_model.planning_res,
            hard_clearance=0.145,
            preferred_clearance=0.32,
        )
        res_relaxed = _plan_with_model(relaxed, start_xy, goal_xy, goal_yaw, sample_step)
        if res_relaxed is not None:
            return res_relaxed
    return res


def _plan_with_model(
    map_model: SafeMapModel,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    goal_yaw: float,
    sample_step: float,
) -> Optional[list[tuple[float, float, float]]]:
    start_cell = map_model.nearest_safe_cell(start_xy[0], start_xy[1], max_radius_m=0.40)
    goal_cell = map_model.nearest_safe_cell(goal_xy[0], goal_xy[1], max_radius_m=0.40)
    if start_cell is None or goal_cell is None:
        return None

    # Fast check for clean straight corridor (Task 1): stay >= 0.28 m from walls if possible.
    if map_model.is_segment_safe(start_xy, goal_xy, min_clearance=0.28):
        waypoints = [start_xy, goal_xy]
        return _resample_waypoints(waypoints, goal_yaw, sample_step)

    # 8-connected A* search with clearance preference.
    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ]

    gr, gc = goal_cell
    g_score: dict[tuple[int, int], float] = {start_cell: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    open_heap: list[tuple[float, int, tuple[int, int]]] = []
    counter = 0

    def heuristic(r: int, c: int) -> float:
        return math.hypot(r - gr, c - gc)

    heapq.heappush(open_heap, (heuristic(*start_cell), counter, start_cell))
    closed: set[tuple[int, int]] = set()
    blocked = map_model.blocked
    penalty = map_model.traversal_penalty
    h_grid, w_grid = map_model.height, map_model.width

    found = False
    while open_heap:
        _, _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        if curr == goal_cell:
            found = True
            break
        closed.add(curr)
        cr, cc = curr
        curr_g = g_score[curr]

        for dr, dc, step_cost in neighbors:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < h_grid and 0 <= nc < w_grid):
                continue
            if blocked[nr, nc]:
                continue
            # Prevent diagonal corner-cutting through adjacent blocked cells.
            if dr != 0 and dc != 0:
                if blocked[cr + dr, cc] or blocked[cr, cc + dc]:
                    continue
            nxt = (nr, nc)
            if nxt in closed:
                continue
            edge_cost = step_cost * (1.0 + float(penalty[nr, nc]))
            tentative_g = curr_g + edge_cost
            if tentative_g < g_score.get(nxt, 1e18):
                g_score[nxt] = tentative_g
                came_from[nxt] = curr
                counter += 1
                f_val = tentative_g + heuristic(nr, nc)
                heapq.heappush(open_heap, (f_val, counter, nxt))

    if not found:
        return None

    raw_cells: list[tuple[int, int]] = []
    curr = goal_cell
    while curr != start_cell:
        raw_cells.append(curr)
        curr = came_from[curr]
    raw_cells.append(start_cell)
    raw_cells.reverse()

    pts = [map_model.cell_to_world(r, c) for r, c in raw_cells]
    pts[0] = start_xy
    pts[-1] = goal_xy

    # Ensure start_xy -> pts[1] and pts[-2] -> goal_xy are safe if snapped.
    if len(pts) >= 2 and not map_model.is_segment_safe(pts[0], pts[1]):
        pts[0] = map_model.cell_to_world(*start_cell)
    if len(pts) >= 2 and not map_model.is_segment_safe(pts[-2], pts[-1]):
        pts[-1] = map_model.cell_to_world(*goal_cell)

    # Safe string-pulling shortcutting preserving corridor clearance, followed by corner smoothing.
    shortcut = _shortcut_path(map_model, pts)
    smoothed = _smooth_corners(map_model, shortcut)
    return _resample_waypoints(smoothed, goal_yaw, sample_step)


def _shortcut_path(
    map_model: SafeMapModel, pts: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    clearances = [map_model.clearance_at(x, y) for x, y in pts]
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        chosen = i + 1
        for j in range(len(pts) - 1, i + 1, -1):
            sub_min = min(clearances[i:j + 1])
            req_c = max(0.0, min(sub_min - 0.01, 0.30))
            if map_model.is_segment_safe(pts[i], pts[j], min_clearance=req_c):
                chosen = j
                break
        out.append(pts[chosen])
        i = chosen
    return out


def _smooth_corners(
    map_model: SafeMapModel, pts: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Insert local fillet anchors at sharp turns and apply safe Chaikin corner rounding."""
    if len(pts) <= 2:
        return pts

    # 1) Insert approach/departure anchors around sharp corners so straightaways stay straight.
    anchored: list[tuple[float, float]] = [pts[0]]
    for i in range(1, len(pts) - 1):
        ax, ay = anchored[-1]
        bx, by = pts[i]
        cx, cy = pts[i + 1]
        d_in = math.hypot(bx - ax, by - ay)
        d_out = math.hypot(cx - bx, cy - by)
        if d_in > 0.15 and d_out > 0.15:
            ang_in = math.atan2(by - ay, bx - ax)
            ang_out = math.atan2(cy - by, cx - bx)
            turn = abs(wrap_angle(ang_out - ang_in))
            if turn > 0.22:
                arm_in = min(0.45, 0.42 * d_in)
                arm_out = min(0.45, 0.42 * d_out)
                p_in = (bx - arm_in * math.cos(ang_in), by - arm_in * math.sin(ang_in))
                p_out = (bx + arm_out * math.cos(ang_out), by + arm_out * math.sin(ang_out))
                if math.hypot(p_in[0] - ax, p_in[1] - ay) > 0.04:
                    anchored.append(p_in)
                anchored.append((bx, by))
                if math.hypot(cx - p_out[0], cy - p_out[1]) > 0.04:
                    anchored.append(p_out)
                continue
        anchored.append((bx, by))
    anchored.append(pts[-1])

    # 2) Two safe Chaikin passes, accepting each local corner rounding only if clearance holds.
    curr = anchored
    for _ in range(2):
        if len(curr) <= 2:
            break
        nxt = [curr[0]]
        for i in range(1, len(curr) - 1):
            a = nxt[-1]
            b = curr[i]
            c = curr[i + 1]
            q1 = (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])
            q2 = (0.75 * b[0] + 0.25 * c[0], 0.75 * b[1] + 0.25 * c[1])
            req_c = max(
                0.0,
                min(
                    map_model.clearance_at(*a),
                    map_model.clearance_at(*b),
                    map_model.clearance_at(*c),
                    0.28,
                ) - 0.01,
            )
            if (
                map_model.is_segment_safe(a, q1, min_clearance=req_c)
                and map_model.is_segment_safe(q1, q2, min_clearance=req_c)
                and map_model.is_segment_safe(q2, c, min_clearance=req_c)
            ):
                nxt.append(q1)
                nxt.append(q2)
            else:
                nxt.append(b)
        nxt.append(curr[-1])
        curr = nxt
    return curr


def _resample_waypoints(
    waypoints: list[tuple[float, float]],
    goal_yaw: float,
    sample_step: float,
) -> list[tuple[float, float, float]]:
    if not waypoints:
        return []
    if len(waypoints) == 1:
        return [(waypoints[0][0], waypoints[0][1], wrap_angle(goal_yaw))]

    dense: list[tuple[float, float]] = [waypoints[0]]
    for k in range(len(waypoints) - 1):
        x0, y0 = waypoints[k]
        x1, y1 = waypoints[k + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-6:
            continue
        n_steps = max(1, int(math.ceil(seg_len / sample_step)))
        for s in range(1, n_steps + 1):
            t = s / n_steps
            dense.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    poses: list[tuple[float, float, float]] = []
    for idx, (x, y) in enumerate(dense):
        if idx < len(dense) - 1:
            nx, ny = dense[idx + 1]
            dx, dy = nx - x, ny - y
            yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else goal_yaw
        else:
            yaw = wrap_angle(goal_yaw)
        poses.append((x, y, yaw))
    return poses
