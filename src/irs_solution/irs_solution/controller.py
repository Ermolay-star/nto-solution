"""Path following and precision stopping controller for differential-drive rover."""

from enum import Enum
import math
from typing import Optional

from .math_utils import wrap_angle


class ControlPhase(str, Enum):
    ALIGN_START = 'align_start'
    FOLLOW_PATH = 'follow_path'
    FINAL_APPROACH = 'final_approach'
    FINAL_YAW = 'final_yaw'
    RECOVERING = 'recovering'
    HOLDING = 'holding'
    DONE = 'done'


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _p_turn(err: float, kp: float, max_w: float, min_w: float) -> float:
    w = _clamp(kp * err, -max_w, max_w)
    if abs(w) < min_w:
        w = math.copysign(min_w, err)
    return w


class PathFollowerController:
    """Tracks a dense 2D path and holds within strict endpoint tolerances."""

    def __init__(
        self,
        path_xy: list[tuple[float, float]],
        goal_pose: tuple[float, float, float],
        start_time_sec: float,
        hold_duration_sec: float = 3.3,
        max_reapproaches: int = 3,
    ):
        self.path = path_xy if path_xy else [(goal_pose[0], goal_pose[1])]
        self.goal_pose = goal_pose
        self.start_time_sec = start_time_sec
        self.hold_duration_sec = hold_duration_sec
        self._max_reapproaches = max_reapproaches

        self.phase = ControlPhase.ALIGN_START
        self.progress_idx = 0
        self.hold_start_sec: Optional[float] = None
        self._hold_motion_streak = 0
        self._reapproach_count = 0
        self._last_cmd_v = 0.0
        self._last_cmd_w = 0.0
        self._last_step_sec = start_time_sec
        self._stall_elapsed = 0.0
        self._recover_until_sec = -1e9
        self._recover_resume_phase = ControlPhase.FOLLOW_PATH
        self._recover_w = 0.0
        self._recovery_count = 0
        self._close_stall_recoveries = 0
        self._recovery_cooldown_until = -1e9

        # Precompute cumulative arc length remaining from each waypoint to end.
        n = len(self.path)
        self._rem_dist = [0.0] * n
        for i in range(n - 2, -1, -1):
            seg = math.hypot(self.path[i + 1][0] - self.path[i][0], self.path[i + 1][1] - self.path[i][1])
            self._rem_dist[i] = self._rem_dist[i + 1] + seg

    def remaining_distance(self, pose: tuple[float, float, float]) -> float:
        x, y, _ = pose
        px, py = self.path[self.progress_idx]
        return self._rem_dist[self.progress_idx] + math.hypot(px - x, py - y)

    def step(
        self,
        pose: tuple[float, float, float],
        v_odom: float,
        w_odom: float,
        now_sec: float,
        allow_reapproach: bool = True,
        latest_ranges: Optional[tuple[Optional[float], Optional[float]]] = None,
    ) -> tuple[float, float]:
        """Compute (linear.x, angular.z) command for current simulation time."""
        dt = max(1e-3, min(0.2, now_sec - self._last_step_sec))
        self._last_step_sec = now_sec

        x, y, th = pose
        gx, gy, gth = self.goal_pose
        d_goal = math.hypot(gx - x, gy - y)
        yaw_err = wrap_angle(gth - th)

        rl_raw = latest_ranges[0] if latest_ranges is not None and len(latest_ranges) >= 2 else None
        rr_raw = latest_ranges[1] if latest_ranges is not None and len(latest_ranges) >= 2 else None
        rl_val = float(rl_raw) if (rl_raw is not None and math.isfinite(rl_raw) and 0.01 <= rl_raw <= 2.45) else None
        rr_val = float(rr_raw) if (rr_raw is not None and math.isfinite(rr_raw) and 0.01 <= rr_raw <= 2.45) else None
        valid_ranges = [r for r in (rl_val, rr_val) if r is not None]
        min_range = min(valid_ranges) if valid_ranges else None

        # Detect physical obstacle stall and recover without replanning /planned_path.
        if self.phase in (
            ControlPhase.ALIGN_START,
            ControlPhase.FOLLOW_PATH,
            ControlPhase.FINAL_APPROACH,
            ControlPhase.FINAL_YAW,
        ):
            commanding_motion = abs(self._last_cmd_v) > 0.05 or abs(self._last_cmd_w) > 0.15
            if (
                commanding_motion
                and now_sec >= self._recovery_cooldown_until
                and abs(v_odom) < 0.015
                and abs(w_odom) < 0.030
            ):
                self._stall_elapsed += dt
            else:
                self._stall_elapsed = 0.0

            if self._stall_elapsed >= 0.75:
                self._stall_elapsed = 0.0
                if (
                    self.phase == ControlPhase.FINAL_APPROACH
                    and d_goal <= 0.12
                    and self._close_stall_recoveries >= 1
                ):
                    self.phase = ControlPhase.FINAL_YAW
                elif self._recovery_count < 4:
                    self._recovery_count += 1
                    if d_goal <= 0.12:
                        self._close_stall_recoveries += 1
                    self._recover_resume_phase = self.phase
                    self._recover_until_sec = now_sec + 0.65
                    if rl_val is not None and rr_val is not None and rl_val < rr_val - 0.02:
                        self._recover_w = -0.45
                    elif rl_val is not None and rr_val is not None and rr_val < rl_val - 0.02:
                        self._recover_w = 0.45
                    elif rl_val is not None and rl_val < 0.18 and (rr_val is None or rr_val >= 0.25):
                        self._recover_w = -0.45
                    elif rr_val is not None and rr_val < 0.18 and (rl_val is None or rl_val >= 0.25):
                        self._recover_w = 0.45
                    elif abs(self._last_cmd_w) >= 0.15:
                        self._recover_w = -math.copysign(0.35, self._last_cmd_w)
                    else:
                        self._recover_w = 0.0
                    self.phase = ControlPhase.RECOVERING
        else:
            self._stall_elapsed = 0.0

        v_des = 0.0
        w_des = 0.0

        if self.phase == ControlPhase.RECOVERING:
            if now_sec >= self._recover_until_sec:
                resume = self._recover_resume_phase
                self.phase = resume if resume != ControlPhase.FINAL_YAW else ControlPhase.FINAL_APPROACH
                if self.phase == ControlPhase.FOLLOW_PATH:
                    self._advance_progress(x, y)
                self._recovery_cooldown_until = now_sec + 1.5
                self._stall_elapsed = 0.0
            else:
                v_des = -0.15
                w_des = self._recover_w

        if self.phase == ControlPhase.ALIGN_START:
            self._advance_progress(x, y)
            tx, ty, _ = self._find_lookahead(pose, lookahead=0.22)
            if math.hypot(tx - x, ty - y) < 0.05:
                tx, ty = gx, gy
            if math.hypot(tx - x, ty - y) < 0.035:
                self.phase = ControlPhase.FINAL_YAW
            else:
                alpha = wrap_angle(math.atan2(ty - y, tx - x) - th)
                if abs(alpha) <= 0.20:
                    self.phase = ControlPhase.FOLLOW_PATH
                else:
                    v_des = 0.0
                    w_des = _p_turn(alpha, kp=2.2, max_w=1.0, min_w=0.15)

        if self.phase == ControlPhase.FOLLOW_PATH:
            self._advance_progress(x, y)
            d_rem = self.remaining_distance(pose)
            if (
                d_goal < 0.22
                and d_rem < 0.26
                and self.progress_idx >= max(0, len(self.path) - 6)
            ):
                self.phase = ControlPhase.FINAL_APPROACH
            else:
                upcoming_turn = self._upcoming_turn_angle(horizon_pts=9)
                lookahead_dist = 0.17 if upcoming_turn > 0.30 else 0.24
                lx, ly, dist_l = self._find_lookahead(pose, lookahead=lookahead_dist)
                alpha = wrap_angle(math.atan2(ly - y, lx - x) - th)
                if abs(alpha) > 0.55:
                    v_des = 0.0
                    w_des = _p_turn(alpha, kp=2.2, max_w=1.1, min_w=0.15)
                else:
                    kappa = 2.0 * math.sin(alpha) / max(0.10, dist_l)
                    v_brake = math.sqrt(2.0 * 0.40 * max(0.0, d_rem))
                    turn_scale = max(0.0, 1.0 - abs(alpha) / 0.70)
                    corner_cap = max(0.14, 0.35 * (1.0 - min(1.0, upcoming_turn / 1.45) * 0.55))
                    v_des = min(corner_cap, max(0.06, v_brake)) * turn_scale
                    w_des = _clamp(v_des * kappa + 1.5 * alpha, -1.1, 1.1)
                    if d_goal > 0.35 and min_range is not None and min_range < 0.16:
                        v_des = min(v_des, 0.08)
                        if rl_val is not None and (rr_val is None or rl_val < rr_val - 0.015):
                            w_des = _clamp(w_des - 0.50, -1.1, 1.1)
                        elif rr_val is not None and (rl_val is None or rr_val < rl_val - 0.015):
                            w_des = _clamp(w_des + 0.50, -1.1, 1.1)

        if self.phase == ControlPhase.FINAL_APPROACH:
            if d_goal <= 0.045:
                self.phase = ControlPhase.FINAL_YAW
            else:
                alpha = wrap_angle(math.atan2(gy - y, gx - x) - th)
                if abs(alpha) > 2.35 and d_goal < 0.10:
                    alpha_back = wrap_angle(alpha - math.pi)
                    v_des = -_clamp(1.0 * d_goal, 0.04, 0.12)
                    w_des = _clamp(1.8 * alpha_back, -0.6, 0.6)
                elif abs(alpha) > 0.30:
                    v_des = 0.0
                    w_des = _p_turn(alpha, kp=2.2, max_w=0.9, min_w=0.14)
                else:
                    v_des = _clamp(1.1 * d_goal, 0.04, 0.20)
                    w_des = _clamp(2.2 * alpha, -0.9, 0.9)

        if self.phase == ControlPhase.FINAL_YAW:
            if d_goal > 0.09 and self._reapproach_count <= self._max_reapproaches:
                self.phase = ControlPhase.FINAL_APPROACH
                alpha = wrap_angle(math.atan2(gy - y, gx - x) - th)
                if abs(alpha) > 0.30:
                    v_des = 0.0
                    w_des = _p_turn(alpha, kp=2.2, max_w=0.9, min_w=0.14)
                else:
                    v_des = _clamp(1.1 * d_goal, 0.04, 0.20)
                    w_des = _clamp(2.2 * alpha, -0.9, 0.9)
            elif abs(yaw_err) <= 0.04:
                self.phase = ControlPhase.HOLDING
                self.hold_start_sec = None
                self._last_cmd_v = 0.0
                self._last_cmd_w = 0.0
                return (0.0, 0.0)
            else:
                v_des = 0.0
                w_des = _p_turn(yaw_err, kp=2.0, max_w=0.9, min_w=0.12)

        if self.phase == ControlPhase.HOLDING:
            self._last_cmd_v = 0.0
            self._last_cmd_w = 0.0
            if allow_reapproach and self._reapproach_count < self._max_reapproaches:
                if d_goal > 0.12:
                    self._reapproach_count += 1
                    self.phase = ControlPhase.FINAL_APPROACH
                    self.hold_start_sec = None
                    self._hold_motion_streak = 0
                    return (0.0, 0.0)
                if abs(yaw_err) > 0.18:
                    self._reapproach_count += 1
                    self.phase = ControlPhase.FINAL_YAW
                    self.hold_start_sec = None
                    self._hold_motion_streak = 0
                    return (0.0, 0.0)

            if abs(v_odom) <= 0.008 and abs(w_odom) <= 0.035:
                self._hold_motion_streak = 0
                if self.hold_start_sec is None:
                    self.hold_start_sec = now_sec
                elif now_sec - self.hold_start_sec >= self.hold_duration_sec:
                    self.phase = ControlPhase.DONE
            else:
                # Debounce isolated encoder noise spikes once stationary hold has started.
                if self.hold_start_sec is not None and abs(v_odom) <= 0.014 and abs(w_odom) <= 0.055:
                    self._hold_motion_streak += 1
                    if self._hold_motion_streak >= 3:
                        self.hold_start_sec = None
                        self._hold_motion_streak = 0
                else:
                    self.hold_start_sec = None
                    self._hold_motion_streak = 0
            return (0.0, 0.0)

        if self.phase == ControlPhase.DONE:
            self._last_cmd_v = 0.0
            self._last_cmd_w = 0.0
            return (0.0, 0.0)

        # Smooth acceleration limits to avoid wheel slip and camera blur.
        max_dv_up = 0.55 * dt
        max_dv_dn = 0.85 * dt
        if v_des > self._last_cmd_v:
            v_cmd = min(v_des, self._last_cmd_v + max_dv_up)
        else:
            v_cmd = max(v_des, self._last_cmd_v - max_dv_dn)

        max_dw = 2.5 * dt
        w_cmd = _clamp(w_des, self._last_cmd_w - max_dw, self._last_cmd_w + max_dw)

        self._last_cmd_v = v_cmd
        self._last_cmd_w = w_cmd
        return (v_cmd, w_cmd)

    def _advance_progress(self, x: float, y: float) -> None:
        end_idx = min(len(self.path), self.progress_idx + 16)
        best_idx = self.progress_idx
        best_d2 = (self.path[best_idx][0] - x) ** 2 + (self.path[best_idx][1] - y) ** 2
        for idx in range(self.progress_idx + 1, end_idx):
            d2 = (self.path[idx][0] - x) ** 2 + (self.path[idx][1] - y) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_idx = idx
        self.progress_idx = best_idx

    def _upcoming_turn_angle(self, horizon_pts: int = 9) -> float:
        n = len(self.path)
        if self.progress_idx + 2 >= n:
            return 0.0
        end_idx = min(n - 1, self.progress_idx + horizon_pts)
        base_dx = self.path[self.progress_idx + 1][0] - self.path[self.progress_idx][0]
        base_dy = self.path[self.progress_idx + 1][1] - self.path[self.progress_idx][1]
        if math.hypot(base_dx, base_dy) < 1e-6:
            return 0.0
        base_ang = math.atan2(base_dy, base_dx)
        max_turn = 0.0
        for idx in range(self.progress_idx + 1, end_idx):
            dx = self.path[idx + 1][0] - self.path[idx][0]
            dy = self.path[idx + 1][1] - self.path[idx][1]
            if math.hypot(dx, dy) < 1e-6:
                continue
            turn = abs(wrap_angle(math.atan2(dy, dx) - base_ang))
            if turn > max_turn:
                max_turn = turn
        return max_turn

    def _find_lookahead(self, pose: tuple[float, float, float], lookahead: float) -> tuple[float, float, float]:
        x, y, _ = pose
        for idx in range(self.progress_idx, len(self.path)):
            px, py = self.path[idx]
            d = math.hypot(px - x, py - y)
            if d >= lookahead:
                return (px, py, d)
        gx, gy = self.path[-1]
        return (gx, gy, math.hypot(gx - x, gy - y))
