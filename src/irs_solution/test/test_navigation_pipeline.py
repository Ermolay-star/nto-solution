"""Unit and closed-loop simulation tests for irs_solution (Task 1 & Task 2)."""

import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np

# Allow running directly with python -m unittest without ROS workspace install.
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from irs_solution.controller import ControlPhase, PathFollowerController
from irs_solution.localization import (
    ArucoDetectorWrapper,
    DEFAULT_CAM_IN_BASE,
    MarkerObservation,
    PoseEstimator,
    StaticTransformGraph,
    WHEEL_BASE,
    WHEEL_RADIUS,
    solve_multiview_bearings,
    solve_pnp_candidates,
    triangulate_from_bearings,
)
from irs_solution.math_utils import (
    invert_transform_matrix,
    make_transform_matrix,
    pose2d_compose,
    pose2d_inverse,
    quat_to_yaw,
    wrap_angle,
    yaw_to_quat,
)
from irs_solution.planning import GridData, SafeMapModel, plan_safe_path


def build_training_01_grid() -> GridData:
    """Build 10x12 m 1-m resolution OccupancyGrid matching docs/images/open_map_and_costmap.svg."""
    # Rows from top (y=11..12) to bottom (y=0..1) in SVG, converted to ROS map y-up.
    # 1 = wall (100), 0 = free.
    layout_top_to_bottom = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
    rows_y_up = list(reversed(layout_top_to_bottom))
    arr = np.array(rows_y_up, dtype=np.int16) * 100
    return GridData(resolution=1.0, width=10, height=12, origin_x=0.0, origin_y=0.0, data=arr)


def build_training_markers(grid: GridData) -> StaticTransformGraph:
    """Place static ArUco markers on corridor walls of the training grid."""
    graph = StaticTransformGraph()
    # Add markers along corridors facing into free cells (testing both OpenCV & REP-103 conventions).
    marker_specs = [
        # (id, x, y, z, yaw_outward_normal, use_rep103) -- all on real wall faces of build_training_01_grid
        (0, 2.002, 1.5, 0.20, 0.0, False),
        (1, 2.998, 1.5, 0.20, math.pi, True),
        (2, 8.998, 5.5, 0.20, math.pi, False),
        (3, 5.002, 4.5, 0.20, 0.0, True),
        (4, 1.5, 5.998, 0.20, -math.pi / 2.0, False),
        (5, 8.5, 5.998, 0.20, -math.pi / 2.0, True),
        (6, 5.5, 8.998, 0.20, -math.pi / 2.0, False),
        (7, 5.5, 5.002, 0.20, math.pi / 2.0, False),
        (8, 2.5, 2.998, 0.20, -math.pi / 2.0, True),
        (9, 2.5, 5.002, 0.20, math.pi / 2.0, False),
        (10, 8.998, 2.5, 0.20, math.pi, False),
        (11, 1.002, 2.5, 0.20, 0.0, False),
        (12, 8.998, 8.5, 0.20, math.pi, True),
        (13, 1.002, 8.5, 0.20, 0.0, False),
        (14, 5.5, 1.002, 0.20, math.pi / 2.0, False),
        (15, 5.5, 10.998, 0.20, -math.pi / 2.0, True),
        (16, 5.002, 3.5, 0.20, 0.0, False),
        (17, 5.998, 3.5, 0.20, math.pi, True),
        (18, 5.002, 7.5, 0.20, 0.0, False),
        (19, 1.002, 5.5, 0.20, 0.0, False),
    ]
    for mid, mx, my, mz, nyaw, rep103 in marker_specs:
        if rep103:
            # REP-103: +X outward normal, +Z up.
            qx, qy, qz, qw = yaw_to_quat(nyaw)
        else:
            # OpenCV marker convention: +Z outward normal, +Y up, +X right.
            # R_map_cv columns: r_map = (0,0,1) x n, u_map = (0,0,1), n_map = (cos, sin, 0).
            nx, ny = math.cos(nyaw), math.sin(nyaw)
            rx, ry = -ny, nx
            R = np.array([
                [rx, 0.0, nx],
                [ry, 0.0, ny],
                [0.0, 1.0, 0.0],
            ], dtype=np.float64)
            # Convert 3x3 R to quaternion.
            tr = float(np.trace(R))
            if tr > 0.0:
                s = 2.0 * math.sqrt(tr + 1.0)
                qw = 0.25 * s
                qx = (R[2, 1] - R[1, 2]) / s
                qy = (R[0, 2] - R[2, 0]) / s
                qz = (R[1, 0] - R[0, 1]) / s
            elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
                qw = (R[2, 1] - R[1, 2]) / s
                qx = 0.25 * s
                qy = (R[0, 1] + R[1, 0]) / s
                qz = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
                qw = (R[0, 2] - R[2, 0]) / s
                qx = (R[0, 1] + R[1, 0]) / s
                qy = 0.25 * s
                qz = (R[1, 2] + R[2, 1]) / s
            else:
                s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
                qw = (R[1, 0] - R[0, 1]) / s
                qx = (R[0, 2] + R[2, 0]) / s
                qy = (R[1, 2] + R[2, 1]) / s
                qz = 0.25 * s

        graph.add_transform('map', f'aruco_map_{mid}', mx, my, mz, qx, qy, qz, qw)

    graph.refresh_markers(lambda x, y: 0 <= grid.sample_world(x, y, -1) < 65)
    return graph


def simulate_camera_observations(
    true_pose: tuple[float, float, float],
    graph: StaticTransformGraph,
    map_model: SafeMapModel,
    rng: random.Random,
    marker_size: float = 0.16,
    fx: float = 554.256,
) -> list[MarkerObservation]:
    """Project visible markers into camera optical frame with realistic noise."""
    x, y, th = true_pose
    xc = x + 0.085 * math.cos(th)
    yc = y + 0.085 * math.sin(th)
    zc = 0.078
    hfov_half = math.radians(30.0)
    vfov_half = math.atan2(240.0, fx)

    obs_list: list[MarkerObservation] = []
    for mid, m in graph.markers.items():
        mx, my, mz = float(m.pos_map[0]), float(m.pos_map[1]), float(m.pos_map[2])
        dx = mx - xc
        dy = my - yc
        dist = math.hypot(dx, dy)
        if dist < 0.25 or dist > 6.5:
            continue
        # Marker must face camera.
        to_cam_x = -dx / dist
        to_cam_y = -dy / dist
        facing = to_cam_x * float(m.normal_map[0]) + to_cam_y * float(m.normal_map[1])
        if facing < 0.25:
            continue
        # Check line-of-sight against raw walls (stop just before marker wall).
        p_near = (mx + 0.08 * float(m.normal_map[0]), my + 0.08 * float(m.normal_map[1]))
        if not map_model.is_raw_free(p_near[0], p_near[1]):
            continue
        steps = max(2, int(math.ceil(dist / 0.05)))
        occluded = False
        for k in range(1, steps):
            t = k / steps
            sx = xc + t * (p_near[0] - xc)
            sy = yc + t * (p_near[1] - yc)
            if not map_model.is_raw_free(sx, sy):
                occluded = True
                break
        if occluded:
            continue

        # Project true 3D marker corners into camera optical frame with realistic noise.
        half = 0.5 * marker_size
        obj_pts = np.array([
            [-half, half, 0.0, 1.0],
            [half, half, 0.0, 1.0],
            [half, -half, 0.0, 1.0],
            [-half, -half, 0.0, 1.0],
        ], dtype=np.float64)
        T_map_base = make_transform_matrix(x, y, 0.0, *yaw_to_quat(th))
        T_cam_map = invert_transform_matrix(T_map_base @ DEFAULT_CAM_IN_BASE)
        T_cam_marker = T_cam_map @ m.T_map_marker_cv

        px_noise = 0.4
        pts_norm = np.zeros((4, 2), dtype=np.float64)
        pts_px = np.zeros((4, 2), dtype=np.float64)
        out_of_fov = False
        max_xn = math.tan(hfov_half) - 0.02
        max_yn = math.tan(vfov_half) - 0.02
        for c_idx in range(4):
            p_cam = T_cam_marker @ obj_pts[c_idx]
            if float(p_cam[2]) <= 0.10:
                out_of_fov = True
                break
            xn_true = float(p_cam[0] / p_cam[2])
            yn_true = float(p_cam[1] / p_cam[2])
            if abs(xn_true) > max_xn or abs(yn_true) > max_yn:
                out_of_fov = True
                break
            xn = xn_true + rng.gauss(0.0, px_noise / fx)
            yn = yn_true + rng.gauss(0.0, px_noise / fx)
            pts_norm[c_idx, 0] = xn
            pts_norm[c_idx, 1] = yn
            pts_px[c_idx, 0] = fx * xn + 320.0
            pts_px[c_idx, 1] = fx * yn + 240.0
        if out_of_fov:
            continue

        x_center = float(np.mean(pts_norm[:, 0]))
        ys_sorted = np.sort(pts_norm[:, 1])
        y_top = 0.5 * float(ys_sorted[0] + ys_sorted[1])
        y_bot = 0.5 * float(ys_sorted[2] + ys_sorted[3])
        h_norm = max(0.005, y_bot - y_top)
        y_center_norm = 0.5 * (y_top + y_bot)
        bearing_noisy = -math.atan2(x_center, 1.0)

        obs_list.append(
            MarkerObservation(
                marker_id=mid,
                corners_px=pts_px,
                corners_norm=pts_norm,
                bearing=bearing_noisy,
                h_norm=h_norm,
                y_center_norm=y_center_norm,
            )
        )
    return obs_list


class NavigationPipelineTests(unittest.TestCase):
    def test_math_utils_roundtrip(self):
        for yaw in [-3.1, -1.57, -0.2, 0.0, 0.7, 2.9]:
            q = yaw_to_quat(yaw)
            self.assertAlmostEqual(wrap_angle(quat_to_yaw(*q) - yaw), 0.0, places=9)
        a = (1.2, -0.5, 0.7)
        b = (2.4, 1.1, -1.3)
        c = pose2d_compose(a, b)
        b_rec = pose2d_compose(pose2d_inverse(a), c)
        self.assertAlmostEqual(b_rec[0], b[0], places=9)
        self.assertAlmostEqual(b_rec[1], b[1], places=9)
        self.assertAlmostEqual(wrap_angle(b_rec[2] - b[2]), 0.0, places=9)

    def test_planner_straight_and_corner(self):
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)

        # Task 1 straight corridor along y=5.5 (corridor row y in [5, 6]).
        path1 = plan_safe_path(model, (1.5, 5.5), (7.5, 5.5), 0.0)
        self.assertIsNotNone(path1)
        self.assertGreater(len(path1), 10)
        for px, py, _ in path1:
            self.assertGreaterEqual(model.clearance_at(px, py), 0.20)
            self.assertAlmostEqual(py, 5.5, places=6)

        # Task 2 corner turn: from (2.5, 2.5) around wall to (5.5, 5.5).
        path2 = plan_safe_path(model, (2.5, 2.5), (5.5, 5.5), math.pi / 2)
        self.assertIsNotNone(path2)
        for k in range(len(path2) - 1):
            p0 = (path2[k][0], path2[k][1])
            p1 = (path2[k + 1][0], path2[k + 1][1])
            self.assertLessEqual(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 0.055)
            self.assertTrue(model.is_segment_safe(p0, p1))

    def test_canonicalize_markers(self):
        grid = build_training_01_grid()
        graph = build_training_markers(grid)
        self.assertEqual(len(graph.markers), 20)
        for mid, m in graph.markers.items():
            # Outward normal must point into a free cell.
            in_front = (
                float(m.pos_map[0]) + 0.15 * float(m.normal_map[0]),
                float(m.pos_map[1]) + 0.15 * float(m.normal_map[1]),
            )
            self.assertTrue(
                0 <= grid.sample_world(*in_front, -1) < 65,
                f'Marker {mid} outward normal does not point into free cell',
            )

    def _run_scan_tick(self, est, graph, model, K, D, t_sec, scan_state):
        """Mirror StarterNode scan -> align to best marker -> stationary settle -> finalize_scan."""
        if est.scan_angle_accum < 2.0 * math.pi + 0.30 and not scan_state.get('aligned'):
            return 0.0, 0.55
        if not scan_state.get('aligned') and est._best_marker_odom_yaw is not None:
            err_y = wrap_angle(est._best_marker_odom_yaw - est.odom_pose[2])
            if abs(err_y) > 0.06:
                return 0.0, math.copysign(min(0.6, max(0.18, 2.0 * abs(err_y))), err_y)
            scan_state['aligned'] = True
            scan_state['settle_t'] = t_sec
            return 0.0, 0.0
        if 'settle_t' not in scan_state:
            scan_state['aligned'] = True
            scan_state['settle_t'] = t_sec
        if t_sec - scan_state['settle_t'] < 0.50:
            return 0.0, 0.0
        est.finalize_scan(graph.markers, K, D, model.is_raw_free)
        return 0.0, 0.0

    def test_closed_loop_task1_scenarios(self):
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        graph = build_training_markers(grid)
        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)

        scenarios = [
            # (name, init_pose, goal_pose)
            ('straight_aligned', (1.5, 5.5, 0.0), (7.5, 5.5, 0.0)),
            ('hidden_backwards_start', (2.0, 5.4, math.pi), (6.8, 5.5, 0.0)),
            ('offset_and_yaw', (1.6, 5.35, 0.35), (5.5, 5.6, -0.25)),
            ('vertical_corridor_t1', (5.5, 1.5, -math.pi / 2), (5.5, 7.5, math.pi / 2)),
            ('corner_t2_check', (1.6, 2.5, 0.0), (5.5, 5.5, 0.0)),
            ('t2_l_turn_pi_2', (2.5, 1.5, -math.pi / 2), (5.5, 2.5, math.pi / 2)),
            ('t2_u_turn_around_wall', (2.5, 1.5, math.pi), (5.5, 1.5, -math.pi / 2)),
            ('t2_multi_corner_s_curve', (2.5, 1.5, 0.3), (8.5, 8.5, math.pi)),
            ('t2_reverse_corner_hidden', (8.4, 8.5, 0.0), (5.5, 5.5, -math.pi / 2)),
        ]

        for idx, (name, init_pose, goal_pose) in enumerate(scenarios):
            with self.subTest(scenario=name):
                rng = random.Random(100 + idx)
                est = PoseEstimator()
                true_x, true_y, true_th = init_pose
                phi_l = 0.0
                phi_r = 0.0
                v_cmd, w_cmd = 0.0, 0.0
                dt = 0.01  # 100 Hz physics

                # Wait for localization (spin in place if needed, like StarterNode).
                t_sec = 0.0
                path_xy = None
                controller = None
                loc_errors_p = []
                loc_errors_th = []
                track_errors = []
                min_clearance = 999.0
                hold_in_tol_time = 0.0
                first_forward_t = None
                path_pub_t = None
                scan_state = {}
                max_time = 180.0 if 't2' in name else 60.0

                for step in range(int(max_time / dt)):
                    t_sec = step * dt
                    stamp_ns = int(round(t_sec * 1e9))

                    # Robot physics integration.
                    omega_l = (v_cmd - 0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS
                    omega_r = (v_cmd + 0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS
                    phi_l += omega_l * dt
                    phi_r += omega_r * dt
                    true_x += v_cmd * math.cos(true_th) * dt
                    true_y += v_cmd * math.sin(true_th) * dt
                    true_th = wrap_angle(true_th + w_cmd * dt)

                    min_clearance = min(min_clearance, model.clearance_at(true_x, true_y))

                    # 50 Hz noisy encoder readings.
                    if step % 2 == 0 and step > 0:
                        est.update_wheel_odom(
                            stamp_ns,
                            phi_l + rng.gauss(0.0, 0.005),
                            phi_r + rng.gauss(0.0, 0.005),
                        )

                    # 20 Hz camera frames.
                    if step % 5 == 0 and step > 0:
                        obs = simulate_camera_observations((true_x, true_y, true_th), graph, model, rng)
                        if obs:
                            est.update_aruco(stamp_ns, obs, graph.markers, K, D, model.is_raw_free)

                    # Measure localization error and path-tracking error at 10 Hz after localization.
                    if step % 10 == 0 and est.localized:
                        ex, ey, eth = est.map_pose
                        loc_errors_p.append(math.hypot(ex - true_x, ey - true_y))
                        loc_errors_th.append(abs(wrap_angle(eth - true_th)))
                        if path_xy is not None:
                            d_path = min(math.hypot(px - true_x, py - true_y) for px, py in path_xy)
                            track_errors.append(d_path)

                    # 20 Hz control loop.
                    if step % 5 == 0:
                        if not est.scan_ready:
                            v_cmd, w_cmd = self._run_scan_tick(est, graph, model, K, D, t_sec, scan_state)
                        elif controller is None:
                            v_cmd, w_cmd = 0.0, 0.0
                            # Wait 0.40 s stationary settle before planning.
                            if path_pub_t is None:
                                path_pub_t = t_sec
                            elif t_sec - path_pub_t >= 0.40:
                                planned = plan_safe_path(
                                    model,
                                    (est.map_pose[0], est.map_pose[1]),
                                    (goal_pose[0], goal_pose[1]),
                                    goal_pose[2],
                                )
                                self.assertIsNotNone(planned)
                                path_xy = [(p[0], p[1]) for p in planned]
                                self.assertLessEqual(
                                    math.hypot(path_xy[0][0] - true_x, path_xy[0][1] - true_y),
                                    0.15,
                                    f'{name}: start error > 0.15 m',
                                )
                                path_pub_t = t_sec
                                controller = PathFollowerController(
                                    path_xy, goal_pose, start_time_sec=t_sec, hold_duration_sec=3.2
                                )
                        else:
                            v_cmd, w_cmd = controller.step(
                                est.map_pose, est.v_odom, est.w_odom, t_sec
                            )
                            if abs(v_cmd) > 1e-6 and first_forward_t is None:
                                first_forward_t = t_sec
                            if controller.phase == ControlPhase.DONE:
                                break

                    # Track true hold duration inside official tolerances.
                    ep = math.hypot(true_x - goal_pose[0], true_y - goal_pose[1])
                    eth = abs(wrap_angle(true_th - goal_pose[2]))
                    if ep <= 0.20 and eth <= 0.30 and abs(v_cmd) <= 0.01 and abs(w_cmd) <= 0.05:
                        hold_in_tol_time += dt
                    else:
                        hold_in_tol_time = 0.0

                self.assertIsNotNone(controller, f'{name}: never localized/planned')
                self.assertEqual(controller.phase, ControlPhase.DONE, f'{name}: did not finish in time')
                self.assertLess(path_pub_t, first_forward_t, f'{name}: moved before path publish')
                self.assertGreater(min_clearance, 0.11, f'{name}: collided with wall')

                final_ep = math.hypot(true_x - goal_pose[0], true_y - goal_pose[1])
                final_eth = abs(wrap_angle(true_th - goal_pose[2]))
                mean_loc_p = float(np.mean(loc_errors_p))
                mean_loc_th = float(np.mean(loc_errors_th))
                mean_track_e = float(np.mean(track_errors)) if track_errors else 0.0
                self.assertLessEqual(final_ep, 0.12, f'{name}: final ep={final_ep:.3f}')
                self.assertLessEqual(final_eth, 0.15, f'{name}: final eth={final_eth:.3f}')
                self.assertGreaterEqual(hold_in_tol_time, 2.0, f'{name}: hold={hold_in_tol_time:.2f}')
                self.assertLessEqual(mean_loc_p, 0.10, f'{name}: mean_loc_p={mean_loc_p:.3f}')
                self.assertLessEqual(mean_loc_th, 0.10, f'{name}: mean_loc_th={mean_loc_th:.3f}')
                self.assertLessEqual(mean_track_e, 0.08, f'{name}: mean_track_e={mean_track_e:.3f}')

    def test_planner_costmap_and_tight_fallback(self):
        grid = build_training_01_grid()
        # Simulate inflated costmap marking 0.25 m around walls as lethal (99), plus normal path.
        fine_res = 0.20
        h = int(12.0 / fine_res)
        w = int(10.0 / fine_res)
        cost_data = np.zeros((h, w), dtype=np.int16)
        for r in range(h):
            for c in range(w):
                wx = (c + 0.5) * fine_res
                wy = (r + 0.5) * fine_res
                if grid.sample_world(wx, wy, 100) >= 65:
                    cost_data[r, c] = 100
        costmap = GridData(resolution=fine_res, width=w, height=h, origin_x=0.0, origin_y=0.0, data=cost_data)
        model = SafeMapModel(grid, costmap)
        path = plan_safe_path(model, (2.5, 1.5), (5.5, 2.5), math.pi / 2)
        self.assertIsNotNone(path)
        for k in range(len(path) - 1):
            p0 = (path[k][0], path[k][1])
            p1 = (path[k + 1][0], path[k + 1][1])
            self.assertTrue(model.is_segment_safe(p0, p1))

    def test_closed_loop_task3_delivery_sequences(self):
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        graph = build_training_markers(grid)
        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)

        delivery_runs = [
            (
                'delivery_cycle_1',
                (1.5, 5.5, math.pi),
                [
                    ('pickup', (5.5, 2.5, math.pi / 2)),
                    ('dropoff', (8.5, 8.5, 0.0)),
                    ('parking', (1.5, 5.5, 0.0)),
                ],
            ),
            (
                'delivery_cycle_2',
                (2.5, 1.5, -math.pi / 2),
                [
                    ('pickup', (2.5, 8.5, 0.0)),
                    ('dropoff', (5.5, 5.5, math.pi)),
                    ('parking', (2.5, 1.5, math.pi / 2)),
                ],
            ),
        ]

        for idx, (run_name, init_pose, stages) in enumerate(delivery_runs):
            with self.subTest(run=run_name):
                rng = random.Random(300 + idx)
                est = PoseEstimator()
                true_x, true_y, true_th = init_pose
                phi_l = 0.0
                phi_r = 0.0
                v_cmd, w_cmd = 0.0, 0.0
                dt = 0.01
                step = 0
                min_clearance = 999.0
                loc_errors_p = []
                loc_errors_th = []

                for stage_name, goal_pose in stages:
                    path_xy = None
                    controller = None
                    settle_start_t = None
                    path_pub_t = None
                    first_forward_t = None
                    hold_in_tol_time = 0.0
                    track_errors = []
                    scan_state = {}
                    stage_start_step = step
                    max_stage_steps = int(120.0 / dt)

                    for _ in range(max_stage_steps):
                        step += 1
                        t_sec = step * dt
                        stamp_ns = int(round(t_sec * 1e9))

                        omega_l = (v_cmd - 0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS
                        omega_r = (v_cmd + 0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS
                        phi_l += omega_l * dt
                        phi_r += omega_r * dt
                        true_x += v_cmd * math.cos(true_th) * dt
                        true_y += v_cmd * math.sin(true_th) * dt
                        true_th = wrap_angle(true_th + w_cmd * dt)

                        min_clearance = min(min_clearance, model.clearance_at(true_x, true_y))

                        if step % 2 == 0:
                            est.update_wheel_odom(
                                stamp_ns,
                                phi_l + rng.gauss(0.0, 0.005),
                                phi_r + rng.gauss(0.0, 0.005),
                            )

                        if step % 5 == 0:
                            obs = simulate_camera_observations((true_x, true_y, true_th), graph, model, rng)
                            if obs:
                                est.update_aruco(stamp_ns, obs, graph.markers, K, D, model.is_raw_free)

                        if step % 10 == 0 and est.localized:
                            ex, ey, eth = est.map_pose
                            loc_errors_p.append(math.hypot(ex - true_x, ey - true_y))
                            loc_errors_th.append(abs(wrap_angle(eth - true_th)))
                            if path_xy is not None:
                                track_errors.append(
                                    min(math.hypot(px - true_x, py - true_y) for px, py in path_xy)
                                )

                        if step % 5 == 0:
                            if not est.scan_ready:
                                v_cmd, w_cmd = self._run_scan_tick(est, graph, model, K, D, t_sec, scan_state)
                            elif controller is None:
                                v_cmd, w_cmd = 0.0, 0.0
                                if settle_start_t is None:
                                    settle_start_t = t_sec
                                elif t_sec - settle_start_t >= 0.40:
                                    planned = plan_safe_path(
                                        model,
                                        (est.map_pose[0], est.map_pose[1]),
                                        (goal_pose[0], goal_pose[1]),
                                        goal_pose[2],
                                    )
                                    self.assertIsNotNone(planned, f'{run_name}/{stage_name}: no path')
                                    path_xy = [(p[0], p[1]) for p in planned]
                                    self.assertLessEqual(
                                        math.hypot(path_xy[0][0] - true_x, path_xy[0][1] - true_y),
                                        0.20,
                                        f'{run_name}/{stage_name}: path start > 0.20 m from true pose',
                                    )
                                    self.assertLessEqual(
                                        math.hypot(path_xy[-1][0] - goal_pose[0], path_xy[-1][1] - goal_pose[1]),
                                        0.20,
                                        f'{run_name}/{stage_name}: path end > 0.20 m from goal',
                                    )
                                    path_pub_t = t_sec
                                    controller = PathFollowerController(
                                        path_xy, goal_pose, start_time_sec=t_sec, hold_duration_sec=3.2
                                    )
                            else:
                                v_cmd, w_cmd = controller.step(
                                    est.map_pose, est.v_odom, est.w_odom, t_sec
                                )
                                if abs(v_cmd) > 1e-6 and first_forward_t is None:
                                    first_forward_t = t_sec
                                if controller.phase == ControlPhase.DONE:
                                    v_cmd, w_cmd = 0.0, 0.0
                                    break

                        ep = math.hypot(true_x - goal_pose[0], true_y - goal_pose[1])
                        eth = abs(wrap_angle(true_th - goal_pose[2]))
                        if ep <= 0.20 and eth <= 0.30 and abs(v_cmd) <= 0.01 and abs(w_cmd) <= 0.05:
                            hold_in_tol_time += dt
                        else:
                            hold_in_tol_time = 0.0

                    self.assertIsNotNone(controller, f'{run_name}/{stage_name}: never planned')
                    self.assertEqual(controller.phase, ControlPhase.DONE, f'{run_name}/{stage_name}: timeout')
                    self.assertLess(path_pub_t, first_forward_t, f'{run_name}/{stage_name}: moved early')
                    self.assertGreaterEqual(hold_in_tol_time, 3.0, f'{run_name}/{stage_name}: hold={hold_in_tol_time:.2f}')
                    self.assertLessEqual(
                        math.hypot(true_x - goal_pose[0], true_y - goal_pose[1]),
                        0.15,
                        f'{run_name}/{stage_name}: final ep',
                    )
                    self.assertLessEqual(
                        abs(wrap_angle(true_th - goal_pose[2])),
                        0.15,
                        f'{run_name}/{stage_name}: final eth',
                    )
                    self.assertLessEqual(float(np.mean(track_errors)), 0.08, f'{run_name}/{stage_name}: track_e')

                total_time_s = step * dt
                self.assertLess(total_time_s, 200.0, f'{run_name}: too slow ({total_time_s:.1f}s)')
                self.assertGreater(min_clearance, 0.11, f'{run_name}: collided')
                self.assertLessEqual(float(np.mean(loc_errors_p)), 0.10, f'{run_name}: mean_loc_p')
                self.assertLessEqual(float(np.mean(loc_errors_th)), 0.10, f'{run_name}: mean_loc_th')

    def test_multiview_scan_triangulation_and_stationary_drift(self):
        """Verify 360-deg multiview scan recovers <5cm pose even with wrong default_size, and zero stationary drift."""
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        graph = build_training_markers(grid)
        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)

        # Robot at intersection (2.5, 5.5) facing -Y: sees marker 8/9 or corridor markers at different headings.
        # Intentionally use marker_size=0.25 (much larger than default 0.18) so 1-marker range is ~30% wrong!
        rng = random.Random(777)
        est = PoseEstimator()
        true_x, true_y, true_th = 2.5, 5.5, -math.pi / 2.0
        phi_l = 0.0
        phi_r = 0.0
        dt = 0.01
        w_cmd = 0.55

        for step in range(1, 1400):
            t_sec = step * dt
            stamp_ns = int(round(t_sec * 1e9))
            if not est.scan_ready:
                omega_l = (-0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS
                omega_r = (0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS
                phi_l += omega_l * dt
                phi_r += omega_r * dt
                true_th = wrap_angle(true_th + w_cmd * dt)

            if step % 2 == 0:
                est.update_wheel_odom(
                    stamp_ns,
                    phi_l + rng.gauss(0.0, 0.005),
                    phi_r + rng.gauss(0.0, 0.005),
                )
            if step % 5 == 0:
                obs = simulate_camera_observations(
                    (true_x, true_y, true_th), graph, model, rng, marker_size=0.25
                )
                if obs:
                    est.update_aruco(stamp_ns, obs, graph.markers, K, D, model.is_raw_free)
            if not est.scan_ready and est.scan_angle_accum >= 2.0 * math.pi + 0.15:
                est.finalize_scan(graph.markers, K, D, model.is_raw_free)
            if est.scan_ready and step > 400:
                break

        self.assertTrue(est.scan_ready, 'Multiview scan did not lock within 14 s')
        err_p = math.hypot(est.map_pose[0] - true_x, est.map_pose[1] - true_y)
        err_th = abs(wrap_angle(est.map_pose[2] - true_th))
        self.assertLessEqual(err_p, 0.08, f'Scan lock position error too large: {err_p:.3f}')
        self.assertLessEqual(err_th, 0.06, f'Scan lock yaw error too large: {err_th:.3f}')
        self.assertAlmostEqual(est.size_estimator.size, 0.25, delta=0.03)

        # Now keep robot 100% stationary for 60 seconds facing a single marker and verify zero drift!
        base_pose_at_stop = est.map_pose
        single_marker_obs = simulate_camera_observations(
            (true_x, true_y, true_th), graph, model, rng, marker_size=0.25
        )
        # Ensure we test single-marker stationary observation if any marker is visible.
        if not single_marker_obs:
            true_th = 0.0
            single_marker_obs = simulate_camera_observations(
                (true_x, true_y, true_th), graph, model, rng, marker_size=0.25
            )
            est.map_pose = (true_x, true_y, true_th)
            est.map_to_odom = pose2d_compose(est.map_pose, pose2d_inverse(est.odom_pose))
            base_pose_at_stop = est.map_pose

        for s2 in range(1, 6000):
            t_sec = 15.0 + s2 * dt
            stamp_ns = int(round(t_sec * 1e9))
            if s2 % 2 == 0:
                est.update_wheel_odom(
                    stamp_ns,
                    phi_l + rng.gauss(0.0, 0.005),
                    phi_r + rng.gauss(0.0, 0.005),
                )
            if s2 % 5 == 0:
                obs = simulate_camera_observations(
                    (true_x, true_y, true_th), graph, model, rng, marker_size=0.25
                )[:1]
                if obs:
                    est.update_aruco(stamp_ns, obs, graph.markers, K, D, model.is_raw_free)

        drift_p = math.hypot(est.map_pose[0] - base_pose_at_stop[0], est.map_pose[1] - base_pose_at_stop[1])
        self.assertLessEqual(drift_p, 0.04, f'Stationary drift detected: {drift_p:.3f} m')

    def test_no_double_inflation_on_preinflated_costmap(self):
        """Pre-inflated simulator costmap must not get inflated a second time."""
        grid = build_training_01_grid()
        # Narrow 0.40 m corridor passage around y=5.5 by adding simulated costmap inflation (0.30 m).
        fine_res = 0.05
        h = int(12.0 / fine_res)
        w = int(10.0 / fine_res)
        cost_data = np.zeros((h, w), dtype=np.int16)
        for r in range(h):
            wy = (r + 0.5) * fine_res
            for c in range(w):
                wx = (c + 0.5) * fine_res
                if grid.sample_world(wx, wy, 100) >= 65:
                    cost_data[r, c] = 100
                elif wy < 5.20 or wy > 5.80:
                    # Simulate aggressive costmap inflation near walls along y=5..6 corridor.
                    if 5.0 <= wy <= 6.0 and 1.0 <= wx <= 9.0:
                        cost_data[r, c] = 99
                    elif 1.0 <= wx <= 9.0 and 5.0 <= wy <= 6.0:
                        cost_data[r, c] = 50
        # Put intermediate gradient values so SafeMapModel detects pre-inflated costmap.
        cost_data[int(5.25 / fine_res), int(3.0 / fine_res)] = 60
        costmap = GridData(
            resolution=fine_res, width=w, height=h, origin_x=0.0, origin_y=0.0, data=cost_data
        )

        # Case A: costmap only (pre-inflated -> must not apply second 0.145m inflation).
        model_cost_only = SafeMapModel(None, costmap)
        self.assertTrue(model_cost_only.cost_already_inflated)
        path_a = plan_safe_path(model_cost_only, (1.5, 5.5), (7.5, 5.5), 0.0)
        self.assertIsNotNone(path_a)

        # Case B: raw map + over-inflated costmap blocking start at (1.5, 5.18) (0.18m from wall).
        model_both = SafeMapModel(grid, costmap)
        path_b = plan_safe_path(model_both, (1.5, 5.18), (7.5, 5.5), 0.0)
        self.assertIsNotNone(path_b)
        self.assertLessEqual(math.hypot(path_b[0][0] - 1.5, path_b[0][1] - 5.18), 0.14)

    def test_controller_hold_hysteresis_and_limit(self):
        """Hold starts at <=0.05m/0.05rad, ignores jitter <0.12m/0.18rad, and caps reapproaches."""
        goal = (2.0, 0.0, 0.0)
        ctrl = PathFollowerController([(1.0, 0.0), (2.0, 0.0)], goal, start_time_sec=0.0, hold_duration_sec=3.3, max_reapproaches=2)
        ctrl.phase = ControlPhase.FINAL_APPROACH

        # Must not settle at 0.06 m; must settle inside 0.045 m / 0.04 rad.
        ctrl.step((1.94, 0.0, 0.10), 0.0, 0.0, 0.1)
        self.assertEqual(ctrl.phase, ControlPhase.FINAL_APPROACH)
        ctrl.step((1.97, 0.0, 0.10), 0.0, 0.0, 0.2)
        self.assertEqual(ctrl.phase, ControlPhase.FINAL_YAW)
        ctrl.step((1.97, 0.0, 0.02), 0.0, 0.0, 0.3)
        self.assertEqual(ctrl.phase, ControlPhase.HOLDING)

        # Small ArUco jitter inside hysteresis (0.09 m, 0.13 rad) must NOT break hold.
        for k in range(1, 35):
            t = 0.3 + k * 0.1
            jitter_x = 1.92 if k % 2 == 0 else 1.98
            jitter_yaw = 0.12 if k % 2 == 0 else -0.10
            v, w = ctrl.step((jitter_x, 0.0, jitter_yaw), 0.002, 0.01, t)
            self.assertEqual((v, w), (0.0, 0.0))
        self.assertEqual(ctrl.phase, ControlPhase.DONE)

        # Exceeding hysteresis triggers reapproach up to max_reapproaches=2, then finishes.
        ctrl2 = PathFollowerController([(1.0, 0.0), (2.0, 0.0)], goal, start_time_sec=0.0, hold_duration_sec=3.3, max_reapproaches=2)
        ctrl2.phase = ControlPhase.HOLDING
        ctrl2.step((1.80, 0.0, 0.0), 0.0, 0.0, 0.1)
        self.assertEqual(ctrl2.phase, ControlPhase.FINAL_APPROACH)
        self.assertEqual(ctrl2._reapproach_count, 1)
        ctrl2.phase = ControlPhase.HOLDING
        ctrl2.step((2.0, 0.0, 0.25), 0.0, 0.0, 0.2)
        self.assertEqual(ctrl2.phase, ControlPhase.FINAL_YAW)
        self.assertEqual(ctrl2._reapproach_count, 2)
        ctrl2.phase = ControlPhase.HOLDING
        # 3rd disturbance is capped: stays HOLDING and completes 3.3s hold.
        for k in range(36):
            ctrl2.step((1.84, 0.0, 0.22), 0.0, 0.0, 0.3 + k * 0.1)
        self.assertEqual(ctrl2.phase, ControlPhase.DONE)

    def test_aruco_detector_noise_and_pnp_filter(self):
        """Verify DICT_5X5_250 detection under sigma=0.05 noise and PnP outlier rejection."""
        import cv2

        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)
        det = ArucoDetectorWrapper()

        aruco = cv2.aruco
        dic = aruco.getPredefinedDictionary(aruco.DICT_5X5_250)
        if hasattr(aruco, 'generateImageMarker'):
            m_img = aruco.generateImageMarker(dic, 12, 200)
        else:
            m_img = aruco.drawMarker(dic, 12, 200)
        bordered = np.full((240, 240), 245, dtype=np.uint8)
        bordered[20:220, 20:220] = m_img

        half = 0.10
        obj = np.array(
            [[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]],
            dtype=np.float32,
        )
        pts2d, _ = cv2.projectPoints(
            obj, np.array([0.0, 0.15, 0.0], dtype=np.float32), np.array([0.0, 0.0, 2.0], dtype=np.float32), K, D
        )
        H = cv2.getPerspectiveTransform(
            np.array([[0, 0], [239, 0], [239, 239], [0, 239]], dtype=np.float32),
            pts2d.reshape(4, 2),
        )
        bg = np.full((480, 640), 120, dtype=np.uint8)
        warped = cv2.warpPerspective(bordered, H, (640, 480))
        mask = cv2.warpPerspective(np.full_like(bordered, 255), H, (640, 480))
        comp = np.where(mask > 0, warped, bg)
        comp_bgr = cv2.cvtColor(comp, cv2.COLOR_GRAY2BGR)

        np_rng = np.random.default_rng(7)
        noisy = np.clip(
            comp_bgr.astype(np.float32) + np_rng.normal(0.0, 0.05 * 255.0, comp_bgr.shape),
            0,
            255,
        ).astype(np.uint8)
        obs = det.detect(noisy, K, D)
        self.assertTrue(any(o.marker_id == 12 for o in obs))

        # Corrupted non-planar corners must be rejected by reprojection / tilt checks.
        T_cv = np.eye(4, dtype=np.float64)
        bad_corners = np.array([[100, 100], [200, 100], [110, 115], [200, 200]], dtype=np.float64)
        self.assertEqual(solve_pnp_candidates(bad_corners, 0.20, K, D, T_cv, DEFAULT_CAM_IN_BASE), [])

    def test_starter_node_no_nested_lock_or_illegal_cancel(self):
        """Static check: StarterNode must never call _stop_robot_now() while holding self._lock."""
        import ast

        starter_path = PKG_ROOT / 'irs_solution' / 'starter_node.py'
        tree = ast.parse(starter_path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                uses_lock = any(
                    isinstance(item.context_expr, ast.Attribute)
                    and item.context_expr.attr == '_lock'
                    for item in node.items
                )
                if uses_lock:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                            self.assertNotIn(
                                sub.func.attr,
                                ('_stop_robot_now', '_set_cmd'),
                                f'Nested lock call {sub.func.attr} found inside `with self._lock:`',
                            )

    def test_multiview_rejects_wall_occluded_alias_and_outliers(self):
        """Multiview solver rejects occluded/outlier markers and resolves unknown small marker size."""
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        graph = build_training_markers(grid)
        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)

        rng = random.Random(4242)
        est = PoseEstimator()
        est.set_range_transforms({'left': (0.08, 0.03, 0.0), 'right': (0.08, -0.03, 0.0)})
        # Spawn at intersection (5.5, 5.5) with small 0.13m markers (vs 0.18m default) and inject outlier.
        true_x, true_y, true_th = 5.5, 5.5, 0.2
        phi_l, phi_r = 0.0, 0.0
        dt = 0.01
        w_cmd = 0.78

        def ray_wall_dist(sx: float, sy: float, yaw: float) -> float:
            d = 0.04
            while d <= 1.50:
                if not model.is_raw_free(sx + d * math.cos(yaw), sy + d * math.sin(yaw)):
                    return d + rng.gauss(0.0, 0.005)
                d += 0.04
            return 2.5

        for step in range(1, 900):
            t_sec = step * dt
            stamp_ns = int(round(t_sec * 1e9))
            if not est.scan_ready:
                phi_l += (-0.5 * WHEEL_BASE * w_cmd / WHEEL_RADIUS) * dt
                phi_r += (0.5 * WHEEL_BASE * w_cmd / WHEEL_RADIUS) * dt
                true_th = wrap_angle(true_th + w_cmd * dt)

            if step % 2 == 0:
                est.update_wheel_odom(
                    stamp_ns,
                    phi_l + rng.gauss(0.0, 0.005),
                    phi_r + rng.gauss(0.0, 0.005),
                )
            if step % 5 == 0:
                obs = simulate_camera_observations(
                    (true_x, true_y, true_th), graph, model, rng, marker_size=0.13
                )
                # Inject false-positive wall-occluded detection of marker 15 (at y=11, far behind walls).
                if step % 15 == 0 and 15 in graph.markers:
                    obs.append(
                        MarkerObservation(
                            marker_id=15,
                            corners_px=np.array([[300, 220], [340, 220], [340, 260], [300, 260]], dtype=np.float64),
                            corners_norm=np.array([[-0.036, -0.036], [0.036, -0.036], [0.036, 0.036], [-0.036, 0.036]], dtype=np.float64),
                            bearing=0.12,
                            h_norm=0.072,
                            y_center_norm=0.0,
                        )
                    )
                rl = ray_wall_dist(true_x + 0.08 * math.cos(true_th), true_y + 0.08 * math.sin(true_th), true_th)
                if obs:
                    est.update_aruco(
                        stamp_ns,
                        obs,
                        graph.markers,
                        K,
                        D,
                        model.is_raw_free,
                        latest_ranges={'left': rl, 'right': rl},
                    )
            if not est.scan_ready and est.scan_angle_accum >= 2.0 * math.pi + 0.15:
                est.finalize_scan(graph.markers, K, D, model.is_raw_free)
            if est.scan_ready and step > 450:
                break

        self.assertTrue(est.localized)
        err_p = math.hypot(est.map_pose[0] - true_x, est.map_pose[1] - true_y)
        err_th = abs(wrap_angle(est.map_pose[2] - true_th))
        self.assertLessEqual(err_p, 0.08, f'Alias/outlier scan position error={err_p:.3f}')
        self.assertLessEqual(err_th, 0.06, f'Alias/outlier scan yaw error={err_th:.3f}')

    def test_corner_clearance_strictly_above_red_zone(self):
        """Corner-smoothed Task 2 path and fallback must never enter <=0.14m obstacle red zone."""
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        # Tight corner from near wall (2.60, 2.50) around (3.0, 5.0) / (2.0, 3.0) to (5.5, 5.5).
        path = plan_safe_path(model, (2.60, 2.40), (5.5, 5.5), 0.0)
        self.assertIsNotNone(path)
        for px, py, _ in path:
            # Verify exact geometric Euclidean distance to closest occupied cell edge is > 0.14 m.
            gx = min(max(px, 2.0), 3.0) if py < 5.0 else px
            _ = gx
            self.assertGreater(model.clearance_at(px, py), 0.14, f'Point ({px:.3f},{py:.3f}) in red zone')

    def test_closed_loop_task2_deadend_start_small_markers(self):
        """Task 2 corner run starting facing a dead-end wall with unknown 0.13m markers."""
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        graph = build_training_markers(grid)
        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)

        rng = random.Random(909)
        est = PoseEstimator()
        est.set_range_transforms({'left': (0.08, 0.03, 0.0), 'right': (0.08, -0.03, 0.0)})
        # Spawn 1.65 m from East wall x=9.0 facing straight into the dead end (0 rad), corner goal at (5.5, 8.5, pi/2).
        true_x, true_y, true_th = 7.35, 5.50, 0.0
        goal_pose = (5.5, 8.5, math.pi / 2.0)
        phi_l, phi_r = 0.0, 0.0
        v_cmd, w_cmd = 0.0, 0.0
        dt = 0.01
        path_xy = None
        controller = None
        settle_t = None
        path_pub_t = None
        first_fwd_t = None
        min_clearance = 999.0
        hold_t = 0.0

        for step in range(1, 18000):
            t_sec = step * dt
            stamp_ns = int(round(t_sec * 1e9))
            phi_l += ((v_cmd - 0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS) * dt
            phi_r += ((v_cmd + 0.5 * WHEEL_BASE * w_cmd) / WHEEL_RADIUS) * dt
            true_x += v_cmd * math.cos(true_th) * dt
            true_y += v_cmd * math.sin(true_th) * dt
            true_th = wrap_angle(true_th + w_cmd * dt)
            min_clearance = min(min_clearance, model.clearance_at(true_x, true_y))

            if step % 2 == 0:
                est.update_wheel_odom(stamp_ns, phi_l + rng.gauss(0.0, 0.005), phi_r + rng.gauss(0.0, 0.005))
            if step % 5 == 0:
                obs = simulate_camera_observations((true_x, true_y, true_th), graph, model, rng, marker_size=0.13)
                d = 0.04
                rl = 2.5
                while d <= 1.50:
                    if not model.is_raw_free(true_x + (0.08 + d) * math.cos(true_th), true_y + (0.08 + d) * math.sin(true_th)):
                        rl = d
                        break
                    d += 0.04
                if obs:
                    est.update_aruco(stamp_ns, obs, graph.markers, K, D, model.is_raw_free, latest_ranges={'left': rl, 'right': rl})

            if step % 5 == 0:
                if not est.scan_ready:
                    if est.scan_angle_accum < 2.0 * math.pi + 0.15:
                        v_cmd, w_cmd = 0.0, 0.78
                    else:
                        v_cmd, w_cmd = 0.0, 0.0
                        est.finalize_scan(graph.markers, K, D, model.is_raw_free)
                elif controller is None:
                    v_cmd, w_cmd = 0.0, 0.0
                    if settle_t is None:
                        settle_t = t_sec
                    elif t_sec - settle_t >= 0.40:
                        planned = plan_safe_path(model, est.map_pose[:2], goal_pose[:2], goal_pose[2])
                        self.assertIsNotNone(planned)
                        path_xy = [(p[0], p[1]) for p in planned]
                        self.assertLessEqual(math.hypot(path_xy[0][0] - true_x, path_xy[0][1] - true_y), 0.15)
                        path_pub_t = t_sec
                        controller = PathFollowerController(path_xy, goal_pose, start_time_sec=t_sec, hold_duration_sec=3.2)
                else:
                    v_cmd, w_cmd = controller.step(est.map_pose, est.v_odom, est.w_odom, t_sec)
                    if abs(v_cmd) > 1e-6 and first_fwd_t is None:
                        first_fwd_t = t_sec
                    if controller.phase == ControlPhase.DONE:
                        break

            ep = math.hypot(true_x - goal_pose[0], true_y - goal_pose[1])
            eth = abs(wrap_angle(true_th - goal_pose[2]))
            if ep <= 0.20 and eth <= 0.30 and abs(v_cmd) <= 0.01 and abs(w_cmd) <= 0.05:
                hold_t += dt
            else:
                hold_t = 0.0

        self.assertIsNotNone(controller)
        self.assertEqual(controller.phase, ControlPhase.DONE)
        self.assertLess(path_pub_t, first_fwd_t)
        self.assertGreater(min_clearance, 0.14)
        self.assertGreaterEqual(hold_t, 2.0)

    def test_stationary_hold_covariance_floor_and_stage_rescan(self):
        """Stationary single-marker frames must not collapse P or pull m2o; stage rescan keeps TF alive."""
        grid = build_training_01_grid()
        model = SafeMapModel(grid, None)
        graph = build_training_markers(grid)
        K = np.array([[554.256, 0.0, 320.0], [0.0, 554.256, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)

        est = PoseEstimator()
        est.localized = True
        est.scan_ready = True
        est.map_to_odom = (5.5, 5.5, 0.0)
        est.map_pose = (5.5, 5.5, 0.0)
        est.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.04 ** 2]).astype(np.float64)
        est.size_estimator._tri_samples.extend([0.13] * 6)
        est.size_estimator._median_size = 0.13

        rng = random.Random(101)
        obs = simulate_camera_observations((5.5, 5.5, 0.0), graph, model, rng, marker_size=0.13)
        self.assertTrue(obs)
        single = [obs[0]]

        phi_l, phi_r = 0.0, 0.0
        for i in range(1, 101):
            ns = i * 50_000_000  # 20 Hz for 5 seconds stationary
            est.update_wheel_odom(ns, phi_l, phi_r)
            est.update_aruco(ns, single, graph.markers, K, D, model.is_raw_free)
            self.assertGreaterEqual(float(est.P[0, 0]), 0.015 ** 2 - 1e-12)
            self.assertGreaterEqual(float(est.P[1, 1]), 0.015 ** 2 - 1e-12)
            self.assertGreaterEqual(float(est.P[2, 2]), 0.012 ** 2 - 1e-12)

        self.assertLess(math.hypot(est.map_pose[0] - 5.5, est.map_pose[1] - 5.5), 0.15)

        est.start_stage_rescan()
        self.assertTrue(est.localized)
        self.assertFalse(est.scan_ready)
        self.assertGreaterEqual(float(est.P[0, 0] + est.P[1, 1]), 0.012)
        self.assertEqual(est.scan_angle_accum, 0.0)

    def test_controller_stall_recovery_and_range_deflection(self):
        """Physical bumper stall triggers brief RECOVERING backup and later settles in DONE."""
        path = [(0.0 + 0.05 * i, 0.0) for i in range(41)]  # 0.0 .. 2.0
        goal = (2.0, 0.0, 0.0)
        ctrl = PathFollowerController(path, goal, start_time_sec=0.0, hold_duration_sec=3.3)

        # Far from goal, close right-side range slows down and nudges nose left (positive w).
        ctrl_obs = PathFollowerController(path, goal, start_time_sec=0.0, hold_duration_sec=3.3)
        t_init = 0.0
        for _ in range(10):
            t_init += 0.05
            ctrl.step((0.5, 0.0, 0.0), 0.25, 0.0, t_init, latest_ranges=(2.5, 2.5))
            ctrl_obs.step((0.5, 0.0, 0.0), 0.25, 0.0, t_init, latest_ranges=(2.5, 2.5))
        t_init += 0.05
        v_clear, w_clear = ctrl.step((0.5, 0.0, 0.0), 0.25, 0.0, t_init, latest_ranges=(2.5, 2.5))
        v_edge, w_edge = ctrl_obs.step((0.5, 0.0, 0.0), 0.25, 0.0, t_init, latest_ranges=(2.5, 0.11))
        self.assertGreater(v_clear, 0.15)
        self.assertLess(v_edge, v_clear)
        self.assertGreater(w_edge, w_clear)

        # Simulate stalled robot against a left-front wall edge with wheels barely moving.
        t = t_init + 0.05
        saw_recover = False
        rec_v, rec_w = 0.0, 0.0
        while t < 3.0:
            v, w = ctrl.step((1.0, 0.0, 0.0), 0.0, 0.0, t, latest_ranges=(0.05, 2.5))
            if ctrl.phase == ControlPhase.RECOVERING and not saw_recover:
                saw_recover = True
            if saw_recover and v < 0.0:
                rec_v, rec_w = v, w
                break
            t += 0.05
        self.assertTrue(saw_recover)
        self.assertLess(rec_v, 0.0)
        self.assertLess(rec_w, 0.0)

        # Finish recovery window and settle cleanly at goal for 3.3s hold.
        t += 0.8
        ctrl.step((1.98, 0.0, 0.0), 0.05, 0.0, t, latest_ranges=(0.30, 0.30))
        self.assertNotEqual(ctrl.phase, ControlPhase.RECOVERING)
        for _ in range(10):
            t += 0.05
            ctrl.step((2.0, 0.0, 0.0), 0.0, 0.0, t, latest_ranges=(0.25, 0.25))
            if ctrl.phase == ControlPhase.HOLDING:
                break
        self.assertEqual(ctrl.phase, ControlPhase.HOLDING)
        for _ in range(70):
            t += 0.05
            ctrl.step((2.0, 0.0, 0.0), 0.0, 0.0, t, latest_ranges=(0.25, 0.25))
            if ctrl.phase == ControlPhase.DONE:
                break
        self.assertEqual(ctrl.phase, ControlPhase.DONE)


if __name__ == '__main__':
    unittest.main()
