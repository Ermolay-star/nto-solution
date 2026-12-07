"""Localization module: static TF graph, ArUco detection, and 2D wheel+ArUco EKF."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Optional

import numpy as np

from .math_utils import (
    interpolate_pose2d,
    invert_transform_matrix,
    make_transform_matrix,
    pose2d_compose,
    pose2d_inverse,
    rot_to_rpy,
    wrap_angle,
)

# Robot physical constants from task specification (Section 1.3 & 1.4).
WHEEL_RADIUS = 0.022124
WHEEL_BASE = 0.11535586
DEFAULT_CAM_IN_BASE = np.array([
    [0.0, 0.0, 1.0, 0.085],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.078],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


@dataclass
class MarkerInfo:
    """Known static marker pose in map frame."""

    marker_id: int
    T_map_marker_raw: np.ndarray
    T_map_marker_cv: np.ndarray
    pos_map: np.ndarray
    normal_map: np.ndarray  # Outward unit normal in XY plane


@dataclass
class MarkerObservation:
    """Single detected ArUco marker measurement in camera optical frame."""

    marker_id: int
    corners_px: np.ndarray  # (4, 2) float64
    corners_norm: np.ndarray  # (4, 2) undistorted normalized coordinates
    bearing: float  # Horizontal CCW angle from camera +Z (forward) in rad
    h_norm: float  # Apparent vertical span in normalized coordinates
    y_center_norm: float  # Vertical center in normalized coordinates (+down)


class StaticTransformGraph:
    """Maintains /tf_static graph and resolves camera and ArUco marker poses."""

    def __init__(self):
        self._edges: dict[str, dict[str, np.ndarray]] = {}
        self.raw_markers: dict[int, np.ndarray] = {}
        self.markers: dict[int, MarkerInfo] = {}

    @staticmethod
    def _clean_frame(frame_id: str) -> str:
        return frame_id.lstrip('/')

    def add_transform(
        self,
        parent_frame: str,
        child_frame: str,
        tx: float,
        ty: float,
        tz: float,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
    ) -> None:
        parent = self._clean_frame(parent_frame)
        child = self._clean_frame(child_frame)
        T = make_transform_matrix(tx, ty, tz, qx, qy, qz, qw)
        self._edges.setdefault(parent, {})[child] = T
        self._edges.setdefault(child, {})[parent] = invert_transform_matrix(T)

        if child.startswith('aruco_map_'):
            try:
                marker_id = int(child.split('aruco_map_', 1)[1])
            except ValueError:
                return
            T_map = self.lookup('map', child)
            if T_map is not None:
                self.raw_markers[marker_id] = T_map

    def refresh_markers(self, is_free_fn: Optional[Callable[[float, float], bool]] = None) -> None:
        """Canonicalize all known aruco_map_<id> transforms to OpenCV marker axes."""
        for frame_name in list(self._edges.keys()):
            if frame_name.startswith('aruco_map_'):
                try:
                    mid = int(frame_name.split('aruco_map_', 1)[1])
                    T_map = self.lookup('map', frame_name)
                    if T_map is not None:
                        self.raw_markers[mid] = T_map
                except ValueError:
                    pass

        for marker_id, T_raw in self.raw_markers.items():
            T_cv, normal = canonicalize_marker_pose(T_raw, is_free_fn)
            self.markers[marker_id] = MarkerInfo(
                marker_id=marker_id,
                T_map_marker_raw=T_raw,
                T_map_marker_cv=T_cv,
                pos_map=T_cv[:3, 3].copy(),
                normal_map=normal,
            )

    def lookup(self, source_frame: str, target_frame: str) -> Optional[np.ndarray]:
        """Find T_{source, target} transforming points in target_frame to source_frame."""
        src = self._clean_frame(source_frame)
        dst = self._clean_frame(target_frame)
        if src == dst:
            return np.eye(4, dtype=np.float64)
        visited = {src}
        queue = deque([(src, np.eye(4, dtype=np.float64))])
        while queue:
            curr, T_curr = queue.popleft()
            for nxt, T_edge in self._edges.get(curr, {}).items():
                if nxt in visited:
                    continue
                T_nxt = T_curr @ T_edge
                if nxt == dst:
                    return T_nxt
                visited.add(nxt)
                queue.append((nxt, T_nxt))
        return None


def canonicalize_marker_pose(
    T_map_marker: np.ndarray,
    is_free_fn: Optional[Callable[[float, float], bool]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure marker frame uses OpenCV axes (+X right, +Y up, +Z outward normal).

    Handles both OpenCV-convention TF (+Z out of wall, +Y up) and Gazebo REP-103
    convention (+X out of wall, +Z up) by checking axis alignment with +Z_map and
    testing map free space along candidate horizontal normals.
    """
    R = T_map_marker[:3, :3]
    p = T_map_marker[:3, 3]
    axes = [R[:, 0], R[:, 1], R[:, 2]]

    # Find horizontal candidate normals (|z_component| < 0.35).
    horiz_candidates: list[np.ndarray] = []
    for ax in axes:
        if abs(float(ax[2])) < 0.35:
            h = np.array([float(ax[0]), float(ax[1]), 0.0], dtype=np.float64)
            nrm = np.linalg.norm(h)
            if nrm > 1e-6:
                h /= nrm
                horiz_candidates.append(h)
                horiz_candidates.append(-h)

    chosen_normal: Optional[np.ndarray] = None
    if is_free_fn is not None and horiz_candidates:
        # Prefer raw TF +Z / +X direction on ties (e.g. thin posts/fences free on both sides).
        pref_vec = np.array([float(R[0, 2]), float(R[1, 2]), 0.0], dtype=np.float64)
        if np.linalg.norm(pref_vec) < 0.3:
            pref_vec = np.array([float(R[0, 0]), float(R[1, 0]), 0.0], dtype=np.float64)
        pn = np.linalg.norm(pref_vec)
        if pn > 1e-6:
            pref_vec /= pn

        best_score = -1e9
        for cand in horiz_candidates:
            px_in = float(p[0] + 0.12 * cand[0])
            py_in = float(p[1] + 0.12 * cand[1])
            px_out1 = float(p[0] - 0.12 * cand[0])
            py_out1 = float(p[1] - 0.12 * cand[1])
            px_out2 = float(p[0] - 0.22 * cand[0])
            py_out2 = float(p[1] - 0.22 * cand[1])
            in_free = 2.0 if is_free_fn(px_in, py_in) else 0.0
            out_wall = 1.0 if (not is_free_fn(px_out1, py_out1) or not is_free_fn(px_out2, py_out2)) else 0.0
            tie = 0.15 * float(np.dot(cand, pref_vec))
            score = in_free + out_wall + tie
            if score > best_score:
                best_score = score
                chosen_normal = cand

    if chosen_normal is None:
        # Fallback without map: prefer +Z if horizontal, else +X.
        if abs(float(R[2, 2])) < 0.35:
            h = np.array([float(R[0, 2]), float(R[1, 2]), 0.0], dtype=np.float64)
            chosen_normal = h / max(1e-9, np.linalg.norm(h))
        elif abs(float(R[2, 0])) < 0.35:
            h = np.array([float(R[0, 0]), float(R[1, 0]), 0.0], dtype=np.float64)
            chosen_normal = h / max(1e-9, np.linalg.norm(h))
        else:
            chosen_normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    u_map = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r_map = np.cross(u_map, chosen_normal)
    r_norm = np.linalg.norm(r_map)
    if r_norm < 1e-6:
        r_map = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        r_map /= r_norm

    T_cv = np.eye(4, dtype=np.float64)
    T_cv[:3, 0] = r_map
    T_cv[:3, 1] = u_map
    T_cv[:3, 2] = chosen_normal
    T_cv[:3, 3] = p
    return T_cv, chosen_normal


class ArucoDetectorWrapper:
    """OpenCV 4.6 / 4.7+ compatible DICT_5X5_250 ArUco detector."""

    def __init__(self):
        import cv2

        self._cv2 = cv2
        aruco = cv2.aruco
        if hasattr(aruco, 'ArucoDetector') and hasattr(aruco, 'getPredefinedDictionary'):
            self._dict = aruco.getPredefinedDictionary(aruco.DICT_5X5_250)
            params = (
                aruco.DetectorParameters()
                if hasattr(aruco, 'DetectorParameters')
                else aruco.DetectorParameters_create()
            )
            self._configure_params(params, aruco)
            self._detector = aruco.ArucoDetector(self._dict, params)
            self._use_new_api = True
        else:
            self._dict = (
                aruco.Dictionary_get(aruco.DICT_5X5_250)
                if hasattr(aruco, 'Dictionary_get')
                else aruco.getPredefinedDictionary(aruco.DICT_5X5_250)
            )
            self._params = (
                aruco.DetectorParameters_create()
                if hasattr(aruco, 'DetectorParameters_create')
                else aruco.DetectorParameters()
            )
            self._configure_params(self._params, aruco)
            self._use_new_api = False

    @staticmethod
    def _configure_params(params, aruco) -> None:
        if hasattr(aruco, 'CORNER_REFINE_SUBPIX') and hasattr(params, 'cornerRefinementMethod'):
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        for attr, val in (
            ('cornerRefinementWinSize', 5),
            ('cornerRefinementMaxIterations', 30),
            ('minMarkerPerimeterRate', 0.018),
            ('adaptiveThreshWinSizeMin', 5),
            ('adaptiveThreshWinSizeMax', 29),
            ('adaptiveThreshWinSizeStep', 6),
            ('adaptiveThreshConstant', 7.0),
            ('errorCorrectionRate', 0.6),
        ):
            if hasattr(params, attr):
                setattr(params, attr, val)

    @staticmethod
    def _merge_detections(corners, ids, merged: dict[int, np.ndarray]) -> None:
        if ids is None or corners is None:
            return
        flat_ids = np.asarray(ids).reshape(-1)
        for idx, mid_val in enumerate(flat_ids):
            if idx >= len(corners):
                break
            mid = int(mid_val)
            if mid in merged:
                continue
            pts = np.asarray(corners[idx], dtype=np.float64).reshape(4, 2)
            if np.all(np.isfinite(pts)):
                merged[mid] = pts

    def detect(
        self,
        image_bgr: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
    ) -> list[MarkerObservation]:
        """Detect markers and return undistorted observations."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        cv2 = self._cv2
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr

        merged: dict[int, np.ndarray] = {}
        corners, ids = self._run_detect(gray)
        self._merge_detections(corners, ids, merged)

        if len(merged) < 2:
            blurred = cv2.GaussianBlur(gray, (3, 3), 0.75)
            b_corners, b_ids = self._run_detect(blurred)
            self._merge_detections(b_corners, b_ids, merged)

        if not merged:
            blurred5 = cv2.GaussianBlur(gray, (5, 5), 1.1)
            b5_corners, b5_ids = self._run_detect(blurred5)
            self._merge_detections(b5_corners, b5_ids, merged)

        if not merged:
            return []

        observations: list[MarkerObservation] = []
        for marker_id, pts_px in merged.items():
            try:
                pts_norm = cv2.undistortPoints(
                    pts_px.reshape(-1, 1, 2), K, D
                ).reshape(4, 2)
            except cv2.error:
                continue
            if not np.all(np.isfinite(pts_norm)):
                continue

            x_center = float(np.mean(pts_norm[:, 0]))
            ys_sorted = np.sort(pts_norm[:, 1])
            y_top = 0.5 * float(ys_sorted[0] + ys_sorted[1])
            y_bot = 0.5 * float(ys_sorted[2] + ys_sorted[3])
            h_norm = max(0.0, y_bot - y_top)
            y_center = 0.5 * (y_top + y_bot)
            bearing = -math.atan2(x_center, 1.0)

            observations.append(
                MarkerObservation(
                    marker_id=marker_id,
                    corners_px=pts_px,
                    corners_norm=pts_norm,
                    bearing=bearing,
                    h_norm=h_norm,
                    y_center_norm=y_center,
                )
            )
        return observations

    def _run_detect(self, gray: np.ndarray):
        if self._use_new_api:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = self._cv2.aruco.detectMarkers(
                gray, self._dict, parameters=self._params
            )
        return corners, ids


class MarkerSizeEstimator:
    """Online robust estimator for physical ArUco marker side length (meters)."""

    def __init__(self, default_size: float = 0.18):
        self._default_size = default_size
        self._elev_samples: deque[float] = deque(maxlen=60)
        self._tri_samples: deque[float] = deque(maxlen=60)

    @property
    def sample_count(self) -> int:
        return len(self._tri_samples) + len(self._elev_samples)

    @property
    def size(self) -> float:
        # Prefer pure triangulation-calibrated sizes when available (zero feedback drift).
        if len(self._tri_samples) >= 2:
            return float(np.median(np.asarray(self._tri_samples, dtype=np.float64)))
        if self._elev_samples:
            return float(np.median(np.asarray(self._elev_samples, dtype=np.float64)))
        return self._default_size

    def update_from_elevation(
        self, h_norm: float, y_center_norm: float, z_marker: float, z_cam: float
    ) -> None:
        if not (
            math.isfinite(h_norm)
            and math.isfinite(y_center_norm)
            and math.isfinite(z_marker)
            and math.isfinite(z_cam)
        ):
            return
        dz = z_marker - z_cam
        if abs(dz) < 0.025 or abs(y_center_norm) < 0.020 or h_norm < 0.020:
            return
        # In optical frame (+Y down), marker above camera gives y_center_norm < 0.
        if dz * (-y_center_norm) <= 0.0:
            return
        s_est = abs(dz) * h_norm / abs(y_center_norm)
        if 0.05 <= s_est <= 0.40:
            self._elev_samples.append(s_est)

    def update_from_known_depth(self, h_norm: float, depth: float) -> None:
        if not (math.isfinite(h_norm) and math.isfinite(depth)):
            return
        if h_norm < 0.020 or depth < 0.25 or depth > 6.5:
            return
        s_est = depth * h_norm
        if 0.05 <= s_est <= 0.40:
            self._tri_samples.append(s_est)


def _homography_pnp_fallback(
    corners_px: np.ndarray,
    marker_size: float,
    K: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pure-NumPy planar homography pose fallback when OpenCV is unavailable."""
    pts_px = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(pts_px)) or float(np.ptp(pts_px)) < 1e-3:
        return []
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 1.0 or fy <= 1.0:
        return []

    half = 0.5 * marker_size
    if half <= 1e-6:
        return []
    # Normalize object square to [-1, +1] for well-conditioned DLT SVD.
    obj_norm = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
    M = []
    for (X, Y), (u_px, v_px) in zip(obj_norm, pts_px):
        x = (u_px - cx) / fx
        y = (v_px - cy) / fy
        M.append([-X, -Y, -1.0, 0.0, 0.0, 0.0, x * X, x * Y, x])
        M.append([0.0, 0.0, 0.0, -X, -Y, -1.0, y * X, y * Y, y])
    _, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    H = Vt[-1].reshape(3, 3)
    if abs(H[2, 2]) < 1e-9:
        return []
    if H[2, 2] < 0.0:
        H = -H
    n1 = float(np.linalg.norm(H[:, 0]))
    n2 = float(np.linalg.norm(H[:, 1]))
    if n1 < 1e-9 or n2 < 1e-9:
        return []
    scale = 0.5 * (n1 + n2)
    r1 = H[:, 0] / n1
    r2 = H[:, 1] / n2
    r3 = np.cross(r1, r2)
    R_raw = np.column_stack((r1, r2, r3))
    U, _, Vt_r = np.linalg.svd(R_raw)
    R_cm = U @ Vt_r
    if np.linalg.det(R_cm) < 0.0:
        U[:, 2] *= -1.0
        R_cm = U @ Vt_r
    t = (H[:, 2] / scale) * half
    return [(R_cm, t)]


def solve_pnp_candidates(
    corners_px: np.ndarray,
    marker_size: float,
    K: np.ndarray,
    D: np.ndarray,
    T_map_marker_cv: np.ndarray,
    T_base_cam: np.ndarray,
) -> list[tuple[tuple[float, float, float], float, float]]:
    """Estimate candidate robot base poses (x, y, yaw) in map using IPPE_SQUARE.

    Returns list of (pose2d, tilt_score, pnp_depth_horiz) sorted by plausibility.
    """
    half = 0.5 * marker_size
    # Standard OpenCV marker corners: top-left, top-right, bottom-right, bottom-left.
    obj_pts = np.array([
        [-half, half, 0.0],
        [half, half, 0.0],
        [half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)
    img_pts = np.asarray(corners_px, dtype=np.float32).reshape(4, 1, 2)

    pts2d = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(pts2d)):
        return []
    diag_px = max(
        float(np.linalg.norm(pts2d[0] - pts2d[2])),
        float(np.linalg.norm(pts2d[1] - pts2d[3])),
    )
    if diag_px < 4.0:
        return []

    rt_pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
    try:
        import cv2

        try:
            retval, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if retval:
                for rvec, tvec in zip(rvecs, tvecs):
                    if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
                        continue
                    R_cm, _ = cv2.Rodrigues(rvec)
                    t_arr = np.asarray(tvec, dtype=np.float64).reshape(3)
                    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
                    proj_2d = np.asarray(proj, dtype=np.float64).reshape(4, 2)
                    if not np.all(np.isfinite(proj_2d)):
                        continue
                    reproj_err = math.sqrt(
                        float(np.mean(np.sum((proj_2d - pts2d) ** 2, axis=1)))
                    )
                    if reproj_err > max(5.0, 0.12 * diag_px):
                        continue
                    rt_pairs.append((R_cm, t_arr, reproj_err))
        except cv2.error:
            pass
    except ImportError:
        for R_cm, t_arr in _homography_pnp_fallback(corners_px, marker_size, K):
            rt_pairs.append((R_cm, t_arr, 0.0))

    if not rt_pairs:
        return []

    T_cam_base = invert_transform_matrix(T_base_cam)
    candidates: list[tuple[tuple[float, float, float], float, float]] = []
    for R_cm, t, reproj_err in rt_pairs:
        if not np.all(np.isfinite(t)) or float(t[2]) <= 0.08 or float(t[2]) > 10.0:
            continue
        T_cam_marker = np.eye(4, dtype=np.float64)
        T_cam_marker[:3, :3] = R_cm
        T_cam_marker[:3, 3] = t

        T_map_cam = T_map_marker_cv @ invert_transform_matrix(T_cam_marker)
        T_map_base = T_map_cam @ T_cam_base

        roll, pitch, yaw = rot_to_rpy(T_map_base[:3, :3])
        z_base = float(T_map_base[2, 3])
        # Reject inverted / out-of-plane solutions on flat ground.
        if abs(roll) > 0.55 or abs(pitch) > 0.55 or abs(z_base) > 0.35:
            continue
        px, py = float(T_map_base[0, 3]), float(T_map_base[1, 3])
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(yaw)):
            continue
        tilt_score = abs(roll) + abs(pitch) + 2.0 * abs(z_base) + 0.03 * reproj_err
        depth_horiz = math.hypot(float(t[0]), float(t[2]))
        pose2d = (px, py, wrap_angle(yaw))
        candidates.append((pose2d, tilt_score, depth_horiz))

    candidates.sort(key=lambda item: item[1])
    return candidates


def triangulate_from_bearings(
    observations: list[MarkerObservation],
    markers: dict[int, MarkerInfo],
    cam_offset_xy_yaw: tuple[float, float, float],
    initial_guess: Optional[tuple[float, float, float]] = None,
    range_hints: Optional[dict[int, float]] = None,
) -> Optional[tuple[float, float, float]]:
    """Estimate planar robot pose (x, y, theta) from >= 2 marker bearings (+ optional ranges)."""
    usable = [obs for obs in observations if obs.marker_id in markers]
    if len(usable) < 2:
        return None

    cx_b, cy_b, cth_b = cam_offset_xy_yaw
    if initial_guess is None:
        # Geometric fallback seed: centroid offset along average marker normals.
        pts = np.array([markers[o.marker_id].pos_map[:2] for o in usable], dtype=np.float64)
        nrms = np.array([markers[o.marker_id].normal_map[:2] for o in usable], dtype=np.float64)
        seed_xy = np.mean(pts, axis=0) + 1.5 * np.mean(nrms, axis=0)
        mean_m = np.mean(pts, axis=0)
        seed_th = math.atan2(float(mean_m[1] - seed_xy[1]), float(mean_m[0] - seed_xy[0]))
        state = np.array([float(seed_xy[0]), float(seed_xy[1]), wrap_angle(seed_th)], dtype=np.float64)
    else:
        state = np.array(initial_guess, dtype=np.float64)

    for _ in range(15):
        H_rows = []
        r_vals = []
        w_vals = []
        x, y, th = float(state[0]), float(state[1]), float(state[2])
        cos_t, sin_t = math.cos(th), math.sin(th)
        xc = x + cx_b * cos_t - cy_b * sin_t
        yc = y + cx_b * sin_t + cy_b * cos_t
        dxc_dth = -cx_b * sin_t - cy_b * cos_t
        dyc_dth = cx_b * cos_t - cy_b * sin_t

        for obs in usable:
            m = markers[obs.marker_id]
            dx = float(m.pos_map[0]) - xc
            dy = float(m.pos_map[1]) - yc
            r2 = dx * dx + dy * dy
            if r2 < 1e-4:
                continue
            r = math.sqrt(r2)
            pred_b = wrap_angle(math.atan2(dy, dx) - (th + cth_b))
            err_b = wrap_angle(obs.bearing - pred_b)
            dh_dx = dy / r2
            dh_dy = -dx / r2
            dh_dth = (-dy * dxc_dth + dx * dyc_dth) / r2 - 1.0
            H_rows.append([dh_dx, dh_dy, dh_dth])
            r_vals.append(err_b)
            w_vals.append(1.0 / (0.015 ** 2))

            if range_hints and obs.marker_id in range_hints:
                d_meas = range_hints[obs.marker_id]
                sigma_d = max(0.08, 0.08 * d_meas)
                err_d = d_meas - r
                dd_dx = -dx / r
                dd_dy = -dy / r
                dd_dth = -(dx * dxc_dth + dy * dyc_dth) / r
                H_rows.append([dd_dx, dd_dy, dd_dth])
                r_vals.append(err_d)
                w_vals.append(1.0 / (sigma_d ** 2))

        if len(H_rows) < 2:
            return None
        H = np.asarray(H_rows, dtype=np.float64)
        res = np.asarray(r_vals, dtype=np.float64)
        w_arr = np.asarray(w_vals, dtype=np.float64)
        HTW = H.T * w_arr
        info_mat = HTW @ H
        A = info_mat + 1e-4 * np.eye(3)
        b = HTW @ res
        try:
            delta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(delta)):
            return None
        state[0] += float(delta[0])
        state[1] += float(delta[1])
        state[2] = wrap_angle(float(state[2] + delta[2]))
        if np.linalg.norm(delta) < 1e-4:
            break

    # Reject poorly conditioned (e.g. collinear) solutions when no range hints exist.
    if not range_hints:
        eigs = np.linalg.eigvalsh(info_mat)
        if float(np.min(eigs)) < 20.0:
            return None

    # Verify residual quality.
    x, y, th = float(state[0]), float(state[1]), float(state[2])
    xc = x + cx_b * math.cos(th) - cy_b * math.sin(th)
    yc = y + cx_b * math.sin(th) + cy_b * math.cos(th)
    max_b_err = 0.0
    for obs in usable:
        m = markers[obs.marker_id]
        pred_b = wrap_angle(math.atan2(float(m.pos_map[1]) - yc, float(m.pos_map[0]) - xc) - (th + cth_b))
        max_b_err = max(max_b_err, abs(wrap_angle(obs.bearing - pred_b)))
    if max_b_err > 0.15:
        return None
    return (x, y, th)


def solve_multiview_bearings(
    scan_frames: list[tuple[tuple[float, float, float], float, list[MarkerObservation], list[tuple[float, float, float]], dict[int, float]]],
    markers: dict[int, MarkerInfo],
    cam_xy_yaw: tuple[float, float, float],
    is_free_fn: Optional[Callable[[float, float], bool]] = None,
    use_range_hints: bool = False,
) -> Optional[tuple[tuple[float, float, float], float, set[int], float]]:
    """Solve map->odom=(mx, my, mth) jointly from observations across multiple scan poses."""
    distinct_ids: set[int] = set()
    obs_entries = []
    seed_m2o: list[tuple[float, float, float]] = []
    seen_seed_mids: set[int] = set()

    cx_b, cy_b, cth_b = cam_xy_yaw
    for odom_i, w_odom_i, obs_list, pnp_bases, r_hints in scan_frames:
        ox, oy, oth = odom_i
        cos_o, sin_o = math.cos(oth), math.sin(oth)
        px = ox + cx_b * cos_o - cy_b * sin_o
        py = oy + cx_b * sin_o + cy_b * cos_o
        cam_th_in_odom = oth + cth_b

        for idx_o, obs in enumerate(obs_list):
            if obs.marker_id not in markers:
                continue
            distinct_ids.add(obs.marker_id)
            r_h = r_hints.get(obs.marker_id)
            obs_entries.append((odom_i, w_odom_i, px, py, cam_th_in_odom, obs, r_h))

        for pb in pnp_bases:
            m2o = pose2d_compose(pb, pose2d_inverse(odom_i))
            if len(seed_m2o) < 8:
                first_mid = obs_list[0].marker_id if obs_list else -1
                if first_mid not in seen_seed_mids or len(seed_m2o) < 3:
                    seen_seed_mids.add(first_mid)
                    seed_m2o.append(m2o)

    if not obs_entries:
        return None
    if not use_range_hints and len(distinct_ids) < 2:
        return None

    # Geometric fallback seeds if PnP failed (e.g. unit tests with dummy corners).
    if not seed_m2o:
        id_list = sorted(distinct_ids)
        pts = np.array([markers[mid].pos_map[:2] for mid in id_list], dtype=np.float64)
        nrms = np.array([markers[mid].normal_map[:2] for mid in id_list], dtype=np.float64)
        base_guess_xy = np.mean(pts, axis=0) + 1.5 * np.mean(nrms, axis=0)
        ref_odom, _, _, _, _, ref_obs, _ = obs_entries[0]
        ref_m = markers[ref_obs.marker_id]
        ref_b_ang = math.atan2(float(ref_m.pos_map[1] - base_guess_xy[1]), float(ref_m.pos_map[0] - base_guess_xy[0]))
        ref_th = wrap_angle(ref_b_ang - ref_obs.bearing - cth_b)
        guess_base = (float(base_guess_xy[0]), float(base_guess_xy[1]), ref_th)
        seed_m2o.append(pose2d_compose(guess_base, pose2d_inverse(ref_odom)))

    best_sol = None
    best_score = 1e18

    for init_m2o in seed_m2o:
        state = np.array(init_m2o, dtype=np.float64)
        info_b_final: Optional[np.ndarray] = None

        for _ in range(25):
            mx, my, mth = float(state[0]), float(state[1]), float(state[2])
            c_m, s_m = math.cos(mth), math.sin(mth)
            H_rows = []
            r_vals = []
            w_vals = []
            H_b_rows = []
            w_b_vals = []

            for _, w_odom_i, px, py, cam_th_in_odom, obs, r_h in obs_entries:
                m = markers[obs.marker_id]
                rx = c_m * px - s_m * py
                ry = s_m * px + c_m * py
                xc = mx + rx
                yc = my + ry
                dxc_dmth = -ry
                dyc_dmth = rx
                cam_th = mth + cam_th_in_odom

                dx = float(m.pos_map[0]) - xc
                dy = float(m.pos_map[1]) - yc
                r2 = dx * dx + dy * dy
                if r2 < 0.02:
                    continue
                r = math.sqrt(r2)
                pred_b = wrap_angle(math.atan2(dy, dx) - cam_th)
                err_b = wrap_angle(obs.bearing - pred_b)
                sig_b = 0.018 + 0.025 * abs(w_odom_i)
                wb = 1.0 / (sig_b * sig_b)
                hb_row = [
                    dy / r2,
                    -dx / r2,
                    (-dy * dxc_dmth + dx * dyc_dmth) / r2 - 1.0,
                ]
                H_rows.append(hb_row)
                r_vals.append(err_b)
                w_vals.append(wb)
                H_b_rows.append(hb_row)
                w_b_vals.append(wb)

                if use_range_hints and r_h is not None and 0.2 < r_h < 8.0:
                    sig_d = max(0.06, 0.07 * r_h) + 0.04 * abs(w_odom_i)
                    wd = 1.0 / (sig_d * sig_d)
                    err_d = r_h - r
                    H_rows.append([
                        -dx / r,
                        -dy / r,
                        -(dx * dxc_dmth + dy * dyc_dmth) / r,
                    ])
                    r_vals.append(err_d)
                    w_vals.append(wd)

            if len(H_rows) < 2:
                break
            H = np.asarray(H_rows, dtype=np.float64)
            res = np.asarray(r_vals, dtype=np.float64)
            w_arr = np.asarray(w_vals, dtype=np.float64)
            HTW = H.T * w_arr

            H_b_arr = np.asarray(H_b_rows, dtype=np.float64)
            w_b_arr = np.asarray(w_b_vals, dtype=np.float64)
            info_b_final = (H_b_arr.T * w_b_arr) @ H_b_arr

            A = HTW @ H + 1e-3 * np.eye(3)
            b = HTW @ res
            try:
                delta = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(delta)):
                break
            # Clamp step for stability.
            step_pos = math.hypot(float(delta[0]), float(delta[1]))
            if step_pos > 1.0:
                scale = 1.0 / step_pos
                delta[0] *= scale
                delta[1] *= scale
                delta[2] *= scale
            state[0] += float(delta[0])
            state[1] += float(delta[1])
            state[2] = wrap_angle(float(state[2] + delta[2]))
            if np.linalg.norm(delta) < 1e-4:
                break

        if info_b_final is None or not np.all(np.isfinite(info_b_final)):
            continue

        eigs_b = np.linalg.eigvalsh(info_b_final)
        min_eig_b = float(np.min(eigs_b))
        # Compute actual 2D positional uncertainty (m) from the bearing Fisher information matrix.
        try:
            cov3 = np.linalg.inv(info_b_final + 1e-6 * np.eye(3))
            pos_std = math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(cov3[:2, :2])))))
        except np.linalg.LinAlgError:
            pos_std = 999.0
        if not use_range_hints and (len(distinct_ids) < 3 or pos_std > 0.06 or min_eig_b < 50.0):
            continue

        # Validate residuals and physical plausibility (robot free & in front of markers).
        mx, my, mth = float(state[0]), float(state[1]), float(state[2])
        c_m, s_m = math.cos(mth), math.sin(mth)
        b_errs = []
        valid_geom = True
        for odom_i, _, px, py, cam_th_in_odom, obs, _ in obs_entries:
            m = markers[obs.marker_id]
            xc = mx + c_m * px - s_m * py
            yc = my + s_m * px + c_m * py
            dot_front = (xc - float(m.pos_map[0])) * float(m.normal_map[0]) + (
                yc - float(m.pos_map[1])
            ) * float(m.normal_map[1])
            if dot_front <= 0.0:
                valid_geom = False
                break
            cam_th = mth + cam_th_in_odom
            pred_b = wrap_angle(math.atan2(float(m.pos_map[1]) - yc, float(m.pos_map[0]) - xc) - cam_th)
            b_errs.append(abs(wrap_angle(obs.bearing - pred_b)))

        if not valid_geom or not b_errs:
            continue
        max_b_err = max(b_errs)
        rms_b = math.sqrt(sum(e * e for e in b_errs) / len(b_errs))
        if max_b_err > 0.16:
            continue

        ref_odom = obs_entries[0][0]
        base_check = pose2d_compose((mx, my, mth), ref_odom)
        if is_free_fn is not None and not is_free_fn(base_check[0], base_check[1]):
            continue

        if rms_b < best_score:
            best_score = rms_b
            best_sol = ((mx, my, mth), min_eig_b, distinct_ids, max_b_err)

    return best_sol


class PoseEstimator:
    """Fuses 50 Hz wheel encoder odometry with 20 Hz ArUco observations."""

    def __init__(
        self,
        wheel_radius: float = WHEEL_RADIUS,
        wheel_base: float = WHEEL_BASE,
    ):
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.size_estimator = MarkerSizeEstimator(default_size=0.18)
        self.T_base_cam = DEFAULT_CAM_IN_BASE.copy()
        self.reset()

    def reset(self) -> None:
        self.localized = False
        self.scan_ready = False
        self.scan_angle_accum = 0.0
        self.odom_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.map_to_odom: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.map_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.P = np.diag([1.0, 1.0, 1.0]).astype(np.float64)
        self.v_odom = 0.0
        self.w_odom = 0.0

        self._prev_wheel_pos: Optional[tuple[float, float]] = None
        self._prev_wheel_ns: Optional[int] = None
        self._odom_history: deque[tuple[int, tuple[float, float, float]]] = deque(maxlen=250)
        self._wheel_history: deque[tuple[int, float, float]] = deque(maxlen=50)
        self._init_samples: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        self._scan_frames: list[tuple[tuple[float, float, float], float, list[MarkerObservation], list[tuple[float, float, float]], dict[int, float]]] = []
        self._scan_distinct_ids: set[int] = set()
        self._last_scan_yaw: Optional[float] = None
        self._best_marker_odom_yaw: Optional[float] = None
        self._best_marker_h: float = 0.0
        self._mismatch_streak = 0
        self._gate_reject_streak = 0

    @property
    def has_wheel_odom(self) -> bool:
        return self._prev_wheel_pos is not None

    def set_camera_transform(self, T_base_cam: np.ndarray) -> None:
        self.T_base_cam = T_base_cam.copy()

    def _cam_xy_yaw_in_base(self) -> tuple[float, float, float]:
        tx = float(self.T_base_cam[0, 3])
        ty = float(self.T_base_cam[1, 3])
        # Optical +Z axis in base_footprint XY plane gives camera heading.
        zx = float(self.T_base_cam[0, 2])
        zy = float(self.T_base_cam[1, 2])
        yaw = math.atan2(zy, zx)
        return (tx, ty, yaw)

    def _cam_z_in_base(self) -> float:
        return float(self.T_base_cam[2, 3])

    def update_wheel_odom(self, stamp_ns: int, left_pos: float, right_pos: float) -> None:
        """Integrate differential-drive encoder increments into odom and EKF state."""
        if not (math.isfinite(left_pos) and math.isfinite(right_pos)):
            return
        if self._prev_wheel_pos is None or self._prev_wheel_ns is None:
            self._prev_wheel_pos = (left_pos, right_pos)
            self._prev_wheel_ns = stamp_ns
            self._odom_history.append((stamp_ns, self.odom_pose))
            return

        dt_ns = stamp_ns - self._prev_wheel_ns
        if dt_ns < 0:
            # Clock jumped backward (episode reset).
            self.reset()
            self._prev_wheel_pos = (left_pos, right_pos)
            self._prev_wheel_ns = stamp_ns
            self._odom_history.append((stamp_ns, self.odom_pose))
            return
        if dt_ns == 0:
            return

        dphi_l = left_pos - self._prev_wheel_pos[0]
        dphi_r = right_pos - self._prev_wheel_pos[1]
        if abs(dphi_l) > 1.5 or abs(dphi_r) > 1.5:
            # Discontinuous joint reset.
            self._prev_wheel_pos = (left_pos, right_pos)
            self._prev_wheel_ns = stamp_ns
            return

        self._prev_wheel_pos = (left_pos, right_pos)
        self._prev_wheel_ns = stamp_ns

        ds = 0.5 * self.wheel_radius * (dphi_r + dphi_l)
        dth = (self.wheel_radius / self.wheel_base) * (dphi_r - dphi_l)
        if not self.scan_ready:
            self.scan_angle_accum += abs(dth)

        # Compute velocity over a ~0.28 s window so 50 Hz encoder noise (sigma=0.005 rad)
        # does not trigger false velocity spikes while stopped.
        self._wheel_history.append((stamp_ns, left_pos, right_pos))
        ref_ns, ref_l, ref_r = self._wheel_history[0]
        for hist_ns, hist_l, hist_r in self._wheel_history:
            if stamp_ns - hist_ns >= 280_000_000:
                ref_ns, ref_l, ref_r = hist_ns, hist_l, hist_r
            else:
                break
        win_dt = (stamp_ns - ref_ns) / 1e9
        if win_dt >= 0.05:
            win_ds = 0.5 * self.wheel_radius * ((right_pos - ref_r) + (left_pos - ref_l))
            win_dth = (self.wheel_radius / self.wheel_base) * ((right_pos - ref_r) - (left_pos - ref_l))
            self.v_odom = win_ds / win_dt
            self.w_odom = win_dth / win_dt
        else:
            dt = dt_ns / 1e9
            self.v_odom = ds / dt
            self.w_odom = dth / dt

        # Pure wheel odometry propagation.
        ox, oy, oth = self.odom_pose
        oth_mid = oth + 0.5 * dth
        self.odom_pose = (
            ox + ds * math.cos(oth_mid),
            oy + ds * math.sin(oth_mid),
            wrap_angle(oth + dth),
        )
        self._odom_history.append((stamp_ns, self.odom_pose))

        # EKF prediction in map frame.
        mx, my, mth = self.map_pose
        mth_mid = mth + 0.5 * dth
        self.map_pose = (
            mx + ds * math.cos(mth_mid),
            my + ds * math.sin(mth_mid),
            wrap_angle(mth + dth),
        )
        if self.localized:
            F = np.array([
                [1.0, 0.0, -ds * math.sin(mth_mid)],
                [0.0, 1.0, ds * math.cos(mth_mid)],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            moving = abs(dphi_l) > 0.012 or abs(dphi_r) > 0.012
            sig_s = 0.025 * abs(ds) + (0.0005 if moving else 0.0)
            sig_th = 0.045 * abs(dth) + 0.008 * abs(ds) + (0.0004 if moving else 0.0)
            Q = np.diag([sig_s * sig_s, sig_s * sig_s, sig_th * sig_th])
            self.P = F @ self.P @ F.T + Q
            self.map_to_odom = pose2d_compose(self.map_pose, pose2d_inverse(self.odom_pose))

    def interpolate_odom(self, stamp_ns: int) -> tuple[float, float, float]:
        """Look up odom_pose at stamp_ns from ring buffer."""
        if not self._odom_history:
            return self.odom_pose
        if stamp_ns <= self._odom_history[0][0]:
            return self._odom_history[0][1]
        if stamp_ns >= self._odom_history[-1][0]:
            return self._odom_history[-1][1]
        prev_t, prev_p = self._odom_history[0]
        for curr_t, curr_p in self._odom_history:
            if curr_t >= stamp_ns:
                span = curr_t - prev_t
                if span <= 0:
                    return curr_p
                alpha = (stamp_ns - prev_t) / span
                return interpolate_pose2d(prev_p, curr_p, alpha)
            prev_t, prev_p = curr_t, curr_p
        return self.odom_pose

    def update_aruco(
        self,
        stamp_ns: int,
        observations: list[MarkerObservation],
        markers: dict[int, MarkerInfo],
        K: np.ndarray,
        D: np.ndarray,
        is_free_fn: Optional[Callable[[float, float], bool]] = None,
    ) -> bool:
        """Fuse ArUco observations at stamp_ns. Returns True if pose was updated."""
        valid_obs = [o for o in observations if o.marker_id in markers]
        if not valid_obs:
            return False

        odom_at_img = self.interpolate_odom(stamp_ns)
        z_cam = self._cam_z_in_base()

        # Vertical measurements (h_norm, y_center_norm) are unaffected by pure yaw spin,
        # so calibrate from elevation during initial stationary scan as well as low-spin driving.
        if (not self.scan_ready and abs(self.v_odom) < 0.05) or abs(self.w_odom) < 0.25:
            for obs in valid_obs:
                m = markers[obs.marker_id]
                self.size_estimator.update_from_elevation(
                    obs.h_norm, obs.y_center_norm, float(m.pos_map[2]), z_cam
                )

        marker_size = self.size_estimator.size
        cam_xy_yaw = self._cam_xy_yaw_in_base()

        # Collect diverse multiview scan keyframes ONLY while stationary/rotating in place (v_odom ~ 0).
        if not self.scan_ready and abs(self.v_odom) > 0.03 and self.localized:
            self.scan_ready = True
        if not self.scan_ready:
            for obs in valid_obs:
                if obs.h_norm > self._best_marker_h:
                    self._best_marker_h = obs.h_norm
                    self._best_marker_odom_yaw = wrap_angle(odom_at_img[2] + obs.bearing)

            new_ids = {obs.marker_id for obs in valid_obs} - self._scan_distinct_ids
            yaw_step = (
                1.0
                if self._last_scan_yaw is None
                else abs(wrap_angle(odom_at_img[2] - self._last_scan_yaw))
            )
            should_store = (
                len(self._scan_frames) < 48
                and (bool(new_ids) or len(self._scan_frames) < 6 or yaw_step >= 0.14)
            )
            if should_store:
                pnp_bases, r_hints = self._collect_pnp_seeds(
                    valid_obs, markers, marker_size, K, D, cam_xy_yaw, z_cam, is_free_fn
                )
                self._scan_frames.append((odom_at_img, self.w_odom, valid_obs, pnp_bases, r_hints))
                self._scan_distinct_ids.update(new_ids)
                self._last_scan_yaw = odom_at_img[2]

                if len(self._scan_distinct_ids) >= 3 and (
                    bool(new_ids) or len(self._scan_frames) % 3 == 0
                ):
                    mv = solve_multiview_bearings(
                        self._scan_frames, markers, cam_xy_yaw, is_free_fn, use_range_hints=False
                    )
                    if mv is not None:
                        m2o_mv, _, _, _ = mv
                        self.map_to_odom = m2o_mv
                        self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
                        self._calibrate_size_from_m2o(m2o_mv, markers, cam_xy_yaw)
                        self.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.04 ** 2]).astype(np.float64)
                        self.localized = True
                        self.scan_ready = True
                        return True

        if not self.localized:
            init_pose = self._estimate_initial_pose(
                valid_obs, markers, marker_size, K, D, cam_xy_yaw, z_cam, is_free_fn
            )
            if init_pose is None:
                return False
            self._init_samples.append((init_pose, odom_at_img))
            # Transform all samples to current odom frame and take robust average.
            mapped = []
            for p_s, o_s in self._init_samples:
                delta_o = pose2d_compose(pose2d_inverse(o_s), odom_at_img)
                mapped.append(pose2d_compose(p_s, delta_o))
            xs = [p[0] for p in mapped]
            ys = [p[1] for p in mapped]
            c_th = sum(math.cos(p[2]) for p in mapped)
            s_th = sum(math.sin(p[2]) for p in mapped)
            avg_pose = (
                float(np.median(xs)),
                float(np.median(ys)),
                math.atan2(s_th, c_th),
            )
            self.map_to_odom = pose2d_compose(avg_pose, pose2d_inverse(odom_at_img))
            self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
            if len(valid_obs) >= 2:
                self.P = np.diag([0.07 ** 2, 0.07 ** 2, 0.05 ** 2]).astype(np.float64)
            else:
                self.P = np.diag([0.25 ** 2, 0.25 ** 2, 0.12 ** 2]).astype(np.float64)
            self.localized = True
            return True

        # Already localized: run EKF update at image timestamp.
        state = np.array(pose2d_compose(self.map_to_odom, odom_at_img), dtype=np.float64)
        P = self.P.copy()

        # Pure-bearing triangulation when >= 2 markers are visible (size-independent!).
        if len(valid_obs) >= 2:
            tri = triangulate_from_bearings(valid_obs, markers, cam_xy_yaw, initial_guess=tuple(state))
            if tri is not None:
                # Calibrate physical marker size from triangulated depth (zero circular feedback!).
                if abs(self.w_odom) < 0.35:
                    xc_t = tri[0] + cam_xy_yaw[0] * math.cos(tri[2]) - cam_xy_yaw[1] * math.sin(tri[2])
                    yc_t = tri[1] + cam_xy_yaw[0] * math.sin(tri[2]) + cam_xy_yaw[1] * math.cos(tri[2])
                    cam_h = tri[2] + cam_xy_yaw[2]
                    for obs in valid_obs:
                        m_t = markers[obs.marker_id]
                        depth_t = (float(m_t.pos_map[0]) - xc_t) * math.cos(cam_h) + (
                            float(m_t.pos_map[1]) - yc_t
                        ) * math.sin(cam_h)
                        self.size_estimator.update_from_known_depth(obs.h_norm, depth_t)

                err_pos = math.hypot(tri[0] - float(state[0]), tri[1] - float(state[1]))
                err_th = abs(wrap_angle(tri[2] - float(state[2])))
                if err_pos > 0.45 or err_th > 0.45:
                    self._mismatch_streak += 1
                    if self._mismatch_streak >= 2:
                        self.map_to_odom = pose2d_compose(tri, pose2d_inverse(odom_at_img))
                        self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
                        self.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.05 ** 2]).astype(np.float64)
                        self._mismatch_streak = 0
                        self._gate_reject_streak = 0
                        return True
                    return False
                self._mismatch_streak = 0

        cx_b, cy_b, cth_b = cam_xy_yaw
        updated_any = False

        # Compute range hints and update marker size from current EKF depth when accurate.
        for obs in valid_obs:
            m = markers[obs.marker_id]
            x, y, th = float(state[0]), float(state[1]), float(state[2])
            cos_t, sin_t = math.cos(th), math.sin(th)
            xc = x + cx_b * cos_t - cy_b * sin_t
            yc = y + cx_b * sin_t + cy_b * cos_t
            dxc_dth = -cx_b * sin_t - cy_b * cos_t
            dyc_dth = cx_b * cos_t - cy_b * sin_t

            dx = float(m.pos_map[0]) - xc
            dy = float(m.pos_map[1]) - yc
            r2 = dx * dx + dy * dy
            if r2 < 0.04:
                continue
            r = math.sqrt(r2)

            # 1) Bearing update (very accurate even at long range).
            pred_b = wrap_angle(math.atan2(dy, dx) - (th + cth_b))
            innov_b = wrap_angle(obs.bearing - pred_b)
            H_b = np.array([[
                dy / r2,
                -dx / r2,
                (-dy * dxc_dth + dx * dyc_dth) / r2 - 1.0,
            ]], dtype=np.float64)
            sigma_b = 0.014 + 0.025 * abs(self.w_odom)
            R_b = np.array([[sigma_b * sigma_b]], dtype=np.float64)
            S_b = float((H_b @ P @ H_b.T + R_b)[0, 0])
            if (innov_b * innov_b) / max(1e-9, S_b) < 25.0:
                K_b = (P @ H_b.T) / S_b
                state = state + (K_b[:, 0] * innov_b)
                state[2] = wrap_angle(float(state[2]))
                I_KH = np.eye(3) - K_b @ H_b
                P = I_KH @ P @ I_KH.T + K_b @ R_b @ K_b.T
                updated_any = True

            # 2) Horizontal range update: vertical apparent span is unbiased even on noisy small markers.
            cands = solve_pnp_candidates(
                obs.corners_px, self.size_estimator.size, K, D, m.T_map_marker_cv, self.T_base_cam
            )
            d_meas = None
            if obs.h_norm > 0.025:
                d_meas = (self.size_estimator.size / obs.h_norm) / max(0.35, math.cos(obs.bearing))
            elif cands:
                d_meas = cands[0][2]

            if d_meas is not None and 0.15 < d_meas < 8.0:
                x, y, th = float(state[0]), float(state[1]), float(state[2])
                cos_t, sin_t = math.cos(th), math.sin(th)
                xc = x + cx_b * cos_t - cy_b * sin_t
                yc = y + cx_b * sin_t + cy_b * cos_t
                dxc_dth = -cx_b * sin_t - cy_b * cos_t
                dyc_dth = cx_b * cos_t - cy_b * sin_t
                dx = float(m.pos_map[0]) - xc
                dy = float(m.pos_map[1]) - yc
                r = max(0.05, math.hypot(dx, dy))

                innov_d = d_meas - r
                H_d = np.array([[
                    -dx / r,
                    -dy / r,
                    -(dx * dxc_dth + dy * dyc_dth) / r,
                ]], dtype=np.float64)
                sigma_d = max(0.05, 0.045 * d_meas * d_meas) + 0.05 * abs(self.v_odom)
                R_d = np.array([[sigma_d * sigma_d]], dtype=np.float64)
                S_d = float((H_d @ P @ H_d.T + R_d)[0, 0])
                if (innov_d * innov_d) / max(1e-9, S_d) < 25.0:
                    K_d = (P @ H_d.T) / S_d
                    state = state + (K_d[:, 0] * innov_d)
                    state[2] = wrap_angle(float(state[2]))
                    I_KH = np.eye(3) - K_d @ H_d
                    P = I_KH @ P @ I_KH.T + K_d @ R_d @ K_d.T
                    updated_any = True

            # 3) Direct PnP pose consistency update when close & size well calibrated.
            if cands and self.size_estimator.sample_count >= 3 and cands[0][2] < 2.2:
                # Choose candidate closest to current yaw with low tilt.
                best_item = min(
                    cands,
                    key=lambda item: abs(wrap_angle(item[0][2] - float(state[2]))) + 2.0 * item[1],
                )
                if best_item[1] < 0.35:
                    best_pose = best_item[0]
                    yaw_diff = wrap_angle(best_pose[2] - float(state[2]))
                    if abs(yaw_diff) < 0.45:
                        H_y = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
                        R_y = np.array([[0.10 ** 2]], dtype=np.float64)
                        S_y = float((H_y @ P @ H_y.T + R_y)[0, 0])
                        if (yaw_diff * yaw_diff) / max(1e-9, S_y) < 9.0:
                            K_y = (P @ H_y.T) / S_y
                            state = state + (K_y[:, 0] * yaw_diff)
                            state[2] = wrap_angle(float(state[2]))
                            I_KH = np.eye(3) - K_y @ H_y
                            P = I_KH @ P @ I_KH.T + K_y @ R_y @ K_y.T
                            updated_any = True

        if updated_any and np.all(np.isfinite(state)) and np.all(np.isfinite(P)):
            self._gate_reject_streak = 0
            self.P = 0.5 * (P + P.T)
            pose_img = (float(state[0]), float(state[1]), wrap_angle(float(state[2])))
            self.map_to_odom = pose2d_compose(pose_img, pose2d_inverse(odom_at_img))
            self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
        else:
            self._gate_reject_streak += 1
            if self._gate_reject_streak >= 4:
                self.P = self.P + np.diag([0.30 ** 2, 0.30 ** 2, 0.25 ** 2])
                self._gate_reject_streak = 0
        return updated_any

    def _calibrate_size_from_m2o(
        self,
        m2o: tuple[float, float, float],
        markers: dict[int, MarkerInfo],
        cam_xy_yaw: tuple[float, float, float],
    ) -> None:
        cx_b, cy_b, cth_b = cam_xy_yaw
        for odom_i, w_odom_i, obs_list, _, _ in self._scan_frames:
            if abs(w_odom_i) > 0.65:
                continue
            b_i = pose2d_compose(m2o, odom_i)
            xc = b_i[0] + cx_b * math.cos(b_i[2]) - cy_b * math.sin(b_i[2])
            yc = b_i[1] + cx_b * math.sin(b_i[2]) + cy_b * math.cos(b_i[2])
            cam_h = b_i[2] + cth_b
            for obs in obs_list:
                if obs.marker_id not in markers:
                    continue
                m = markers[obs.marker_id]
                depth = (float(m.pos_map[0]) - xc) * math.cos(cam_h) + (
                    float(m.pos_map[1]) - yc
                ) * math.sin(cam_h)
                self.size_estimator.update_from_known_depth(obs.h_norm, depth)

    def finalize_scan(
        self,
        markers: dict[int, MarkerInfo],
        K: Optional[np.ndarray] = None,
        D: Optional[np.ndarray] = None,
        is_free_fn: Optional[Callable[[float, float], bool]] = None,
    ) -> bool:
        """Finalize initial scan using all collected frames (and stationary calibrated PnP)."""
        if self.scan_ready:
            return True
        if callable(K) and D is None and is_free_fn is None:
            is_free_fn = K
            K = None
        cam_xy_yaw = self._cam_xy_yaw_in_base()
        z_cam = self._cam_z_in_base()
        marker_size = self.size_estimator.size

        if self._scan_frames:
            # Refresh PnP seeds and range hints using the latest calibrated marker_size.
            refreshed_frames = []
            distinct_ids: set[int] = set()
            for odom_i, w_odom_i, obs_list, pnp_bases, r_hints in self._scan_frames:
                for o in obs_list:
                    if o.marker_id in markers:
                        distinct_ids.add(o.marker_id)
                if K is not None and D is not None:
                    pnp_bases, r_hints = self._collect_pnp_seeds(
                        obs_list, markers, marker_size, K, D, cam_xy_yaw, z_cam, is_free_fn
                    )
                refreshed_frames.append((odom_i, w_odom_i, obs_list, pnp_bases, r_hints))

            if len(distinct_ids) >= 2:
                mv = solve_multiview_bearings(
                    refreshed_frames, markers, cam_xy_yaw, is_free_fn, use_range_hints=False
                )
                if mv is None:
                    mv = solve_multiview_bearings(
                        refreshed_frames, markers, cam_xy_yaw, is_free_fn, use_range_hints=True
                    )
                if mv is not None:
                    m2o_mv, min_eig_b, mv_ids, _ = mv
                    self.map_to_odom = m2o_mv
                    self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
                    if len(mv_ids) >= 3 and min_eig_b >= 50.0:
                        self._calibrate_size_from_m2o(m2o_mv, markers, cam_xy_yaw)
                        self.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.04 ** 2]).astype(np.float64)
                    else:
                        self.P = np.diag([0.16 ** 2, 0.16 ** 2, 0.08 ** 2]).astype(np.float64)
                    self.localized = True
                    self.scan_ready = True
                    return True

            # Single-marker (or fallback): use median of stationary (preferred) calibrated PnP poses.
            stat_m2o: list[tuple[float, float, float]] = []
            all_m2o: list[tuple[float, float, float]] = []
            for odom_i, w_odom_i, _, pnp_bases, _ in refreshed_frames:
                for pb in pnp_bases:
                    m2o_i = pose2d_compose(pb, pose2d_inverse(odom_i))
                    all_m2o.append(m2o_i)
                    if abs(w_odom_i) < 0.20:
                        stat_m2o.append(m2o_i)
            chosen = stat_m2o if stat_m2o else all_m2o
            if chosen:
                med_m2o = (
                    float(np.median([p[0] for p in chosen])),
                    float(np.median([p[1] for p in chosen])),
                    math.atan2(
                        sum(math.sin(p[2]) for p in chosen),
                        sum(math.cos(p[2]) for p in chosen),
                    ),
                )
                self.map_to_odom = med_m2o
                self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
                self.P = np.diag([0.18 ** 2, 0.18 ** 2, 0.08 ** 2]).astype(np.float64)
                self.localized = True

        self.scan_ready = True
        return self.localized

    def _collect_pnp_seeds(
        self,
        valid_obs: list[MarkerObservation],
        markers: dict[int, MarkerInfo],
        marker_size: float,
        K: np.ndarray,
        D: np.ndarray,
        cam_xy_yaw: tuple[float, float, float],
        z_cam: float,
        is_free_fn: Optional[Callable[[float, float], bool]],
    ) -> tuple[list[tuple[float, float, float]], dict[int, float]]:
        range_hints: dict[int, float] = {}
        pnp_seeds: list[tuple[float, float, float]] = []

        for obs in valid_obs:
            m = markers[obs.marker_id]
            cands = solve_pnp_candidates(
                obs.corners_px, marker_size, K, D, m.T_map_marker_cv, self.T_base_cam
            )
            valid_cands = []
            for p2d, tilt, d_horiz in cands:
                xc = p2d[0] + cam_xy_yaw[0] * math.cos(p2d[2]) - cam_xy_yaw[1] * math.sin(p2d[2])
                yc = p2d[1] + cam_xy_yaw[0] * math.sin(p2d[2]) + cam_xy_yaw[1] * math.cos(p2d[2])
                dot_front = (xc - float(m.pos_map[0])) * float(m.normal_map[0]) + (
                    yc - float(m.pos_map[1])
                ) * float(m.normal_map[1])
                if dot_front <= 0.05:
                    continue
                if is_free_fn is not None and not is_free_fn(p2d[0], p2d[1]):
                    continue
                valid_cands.append((p2d, tilt, d_horiz))

            if valid_cands:
                pnp_seeds.append(valid_cands[0][0])
                if obs.h_norm > 0.025:
                    range_hints[obs.marker_id] = (marker_size / obs.h_norm) / max(0.35, math.cos(obs.bearing))
                else:
                    range_hints[obs.marker_id] = valid_cands[0][2]
            elif cands:
                pnp_seeds.append(cands[0][0])
                if obs.h_norm > 0.025:
                    range_hints[obs.marker_id] = (marker_size / obs.h_norm) / max(0.35, math.cos(obs.bearing))
                else:
                    range_hints[obs.marker_id] = cands[0][2]
            elif obs.h_norm > 0.025:
                range_hints[obs.marker_id] = (marker_size / obs.h_norm) / max(0.35, math.cos(obs.bearing))
            else:
                dz = float(m.pos_map[2]) - z_cam
                if abs(dz) >= 0.03 and abs(obs.y_center_norm) >= 0.025:
                    range_hints[obs.marker_id] = abs(dz / obs.y_center_norm)
        return pnp_seeds, range_hints

    def _estimate_initial_pose(
        self,
        valid_obs: list[MarkerObservation],
        markers: dict[int, MarkerInfo],
        marker_size: float,
        K: np.ndarray,
        D: np.ndarray,
        cam_xy_yaw: tuple[float, float, float],
        z_cam: float,
        is_free_fn: Optional[Callable[[float, float], bool]],
    ) -> Optional[tuple[float, float, float]]:
        range_hints: dict[int, float] = {}
        pnp_seeds: list[tuple[float, float, float]] = []

        for obs in valid_obs:
            m = markers[obs.marker_id]
            cands = solve_pnp_candidates(
                obs.corners_px, marker_size, K, D, m.T_map_marker_cv, self.T_base_cam
            )
            valid_cands = []
            for p2d, tilt, d_horiz in cands:
                # Robot camera must be in front of the marker's outward normal.
                xc = p2d[0] + cam_xy_yaw[0] * math.cos(p2d[2]) - cam_xy_yaw[1] * math.sin(p2d[2])
                yc = p2d[1] + cam_xy_yaw[0] * math.sin(p2d[2]) + cam_xy_yaw[1] * math.cos(p2d[2])
                dot_front = (xc - float(m.pos_map[0])) * float(m.normal_map[0]) + (
                    yc - float(m.pos_map[1])
                ) * float(m.normal_map[1])
                if dot_front <= 0.05:
                    continue
                if is_free_fn is not None and not is_free_fn(p2d[0], p2d[1]):
                    continue
                valid_cands.append((p2d, tilt, d_horiz))

            if valid_cands:
                pnp_seeds.append(valid_cands[0][0])
                range_hints[obs.marker_id] = valid_cands[0][2]
            elif cands:
                pnp_seeds.append(cands[0][0])
                range_hints[obs.marker_id] = cands[0][2]
            else:
                # Fallback range from vertical elevation if PnP failed.
                dz = float(m.pos_map[2]) - z_cam
                if abs(dz) >= 0.03 and abs(obs.y_center_norm) >= 0.025:
                    range_hints[obs.marker_id] = abs(dz / obs.y_center_norm)

        if len(valid_obs) >= 2:
            seed = pnp_seeds[0] if pnp_seeds else None
            tri = triangulate_from_bearings(valid_obs, markers, cam_xy_yaw, seed, range_hints)
            if tri is not None:
                return tri

        if pnp_seeds:
            return pnp_seeds[0]
        return None
