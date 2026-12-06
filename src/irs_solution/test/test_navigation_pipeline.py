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
    MarkerObservation,
    PoseEstimator,
    StaticTransformGraph,
    WHEEL_BASE,
    WHEEL_RADIUS,
    triangulate_from_bearings,
)
from irs_solution.math_utils import (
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

        # Transform marker center to camera optical frame.
        bearing_true = wrap_angle(math.atan2(dy, dx) - th)
        if abs(bearing_true) > hfov_half - 0.03:
            continue
        z_opt = dist * math.cos(bearing_true)
        x_opt = -dist * math.sin(bearing_true)
        y_opt = -(mz - zc)
        if abs(y_opt / z_opt) > math.tan(vfov_half) - 0.03:
            continue

        # Add 0.4 px noise in normalized coordinates.
        px_noise = 0.4 / fx
        x_norm = (x_opt / z_opt) + rng.gauss(0.0, px_noise)
        y_center_norm = (y_opt / z_opt) + rng.gauss(0.0, px_noise)
        h_norm = (marker_size / z_opt) + rng.gauss(0.0, px_noise * 1.4)
        bearing_noisy = -math.atan2(x_norm, 1.0)

        dummy_px = np.zeros((4, 2), dtype=np.float64)
        dummy_norm = np.zeros((4, 2), dtype=np.float64)
        obs_list.append(
            MarkerObservation(
                marker_id=mid,
                corners_px=dummy_px,
                corners_norm=dummy_norm,
                bearing=bearing_noisy,
                h_norm=max(0.005, h_norm),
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
                        if not est.localized and len(obs) >= 2:
                            # Use triangulation with elevation range hints (without cv2 PnP in local test).
                            hints = {}
                            for o in obs:
                                dz = float(graph.markers[o.marker_id].pos_map[2]) - 0.078
                                if abs(o.y_center_norm) > 0.02:
                                    hints[o.marker_id] = abs(dz / o.y_center_norm) / max(0.3, math.cos(o.bearing))
                            tri = triangulate_from_bearings(obs, graph.markers, (0.085, 0.0, 0.0), range_hints=hints)
                            if tri is not None:
                                est.localized = True
                                est.map_to_odom = pose2d_compose(tri, pose2d_inverse(est.odom_pose))
                                est.map_pose = pose2d_compose(est.map_to_odom, est.odom_pose)
                                est.P = np.diag([0.04 ** 2, 0.04 ** 2, 0.05 ** 2])
                        if est.localized and obs:
                            est.update_aruco(stamp_ns, obs, graph.markers, K, D)
                        elif not est.localized and len(obs) == 1:
                            # Simulate single-marker PnP initialization (realistic 3 cm / 0.04 rad noise).
                            seed = (
                                true_x + rng.gauss(0.0, 0.03),
                                true_y + rng.gauss(0.0, 0.03),
                                wrap_angle(true_th + rng.gauss(0.0, 0.04)),
                            )
                            est.localized = True
                            est.map_to_odom = pose2d_compose(seed, pose2d_inverse(est.odom_pose))
                            est.map_pose = pose2d_compose(est.map_to_odom, est.odom_pose)
                            est.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.06 ** 2])
                            est.update_aruco(stamp_ns, obs, graph.markers, K, D)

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
                        if not est.localized:
                            v_cmd, w_cmd = 0.0, 0.55
                        elif controller is None:
                            v_cmd, w_cmd = 0.0, 0.0
                            # Wait 0.25 s stationary settle before planning.
                            if path_pub_t is None:
                                path_pub_t = t_sec
                            elif t_sec - path_pub_t >= 0.25:
                                planned = plan_safe_path(
                                    model,
                                    (est.map_pose[0], est.map_pose[1]),
                                    (goal_pose[0], goal_pose[1]),
                                    goal_pose[2],
                                )
                                self.assertIsNotNone(planned)
                                path_xy = [(p[0], p[1]) for p in planned]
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
                            if not est.localized and len(obs) >= 2:
                                hints = {}
                                for o in obs:
                                    dz = float(graph.markers[o.marker_id].pos_map[2]) - 0.078
                                    if abs(o.y_center_norm) > 0.02:
                                        hints[o.marker_id] = abs(dz / o.y_center_norm) / max(0.3, math.cos(o.bearing))
                                tri = triangulate_from_bearings(obs, graph.markers, (0.085, 0.0, 0.0), range_hints=hints)
                                if tri is not None:
                                    est.localized = True
                                    est.map_to_odom = pose2d_compose(tri, pose2d_inverse(est.odom_pose))
                                    est.map_pose = pose2d_compose(est.map_to_odom, est.odom_pose)
                                    est.P = np.diag([0.07 ** 2, 0.07 ** 2, 0.05 ** 2])
                            if est.localized and obs:
                                est.update_aruco(stamp_ns, obs, graph.markers, K, D)
                            elif not est.localized and len(obs) == 1:
                                seed = (
                                    true_x + rng.gauss(0.0, 0.03),
                                    true_y + rng.gauss(0.0, 0.03),
                                    wrap_angle(true_th + rng.gauss(0.0, 0.04)),
                                )
                                est.localized = True
                                est.map_to_odom = pose2d_compose(seed, pose2d_inverse(est.odom_pose))
                                est.map_pose = pose2d_compose(est.map_to_odom, est.odom_pose)
                                est.P = np.diag([0.22 ** 2, 0.22 ** 2, 0.12 ** 2])
                                est.update_aruco(stamp_ns, obs, graph.markers, K, D)

                        if step % 10 == 0 and est.localized:
                            ex, ey, eth = est.map_pose
                            loc_errors_p.append(math.hypot(ex - true_x, ey - true_y))
                            loc_errors_th.append(abs(wrap_angle(eth - true_th)))
                            if path_xy is not None:
                                track_errors.append(
                                    min(math.hypot(px - true_x, py - true_y) for px, py in path_xy)
                                )

                        if step % 5 == 0:
                            if not est.localized:
                                v_cmd, w_cmd = 0.0, 0.45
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
                        0.12,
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


if __name__ == '__main__':
    unittest.main()
