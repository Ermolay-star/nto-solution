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
        in_offsets = (0.06, 0.14, 0.24)
        out_offsets = (0.04, 0.08, 0.14, 0.22)
        for cand in horiz_candidates:
            in_hits = sum(
                1 for off in in_offsets if is_free_fn(float(p[0] + off * cand[0]), float(p[1] + off * cand[1]))
            )
            out_wall_hits = sum(
                1
                for off in out_offsets
                if not is_free_fn(float(p[0] - off * cand[0]), float(p[1] - off * cand[1]))
            )
            in_free = (2.2 * in_hits) / len(in_offsets)
            out_wall = 1.2 if out_wall_hits > 0 else 0.0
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
            ('minMarkerPerimeterRate', 0.030),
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
            edges = [
                float(np.linalg.norm(pts_px[i] - pts_px[(i + 1) % 4]))
                for i in range(4)
            ]
            diag_px = max(
                float(np.linalg.norm(pts_px[0] - pts_px[2])),
                float(np.linalg.norm(pts_px[1] - pts_px[3])),
            )
            if min(edges) < 3.5 or diag_px < 6.0:
                continue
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
        # Prefer pure triangulation-calibrated sizes once enough samples exist.
        if len(self._tri_samples) >= 4:
            return float(np.median(np.asarray(self._tri_samples, dtype=np.float64)))
        if len(self._tri_samples) >= 2 and not self._elev_samples:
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
        if abs(dz) < 0.030 or abs(y_center_norm) < 0.030 or h_norm < 0.030:
            return
        # In optical frame (+Y down), marker above camera gives y_center_norm < 0.
        if dz * (-y_center_norm) <= 0.0:
            return
        s_est = abs(dz) * h_norm / abs(y_center_norm)
        if 0.05 <= s_est <= 0.40:
            self._elev_samples.append(s_est)

    def update_from_known_depth(
        self, h_norm: float, depth: float, bearing: float = 0.0
    ) -> None:
        if not (math.isfinite(h_norm) and math.isfinite(depth) and math.isfinite(bearing)):
            return
        if abs(bearing) > 0.55 or h_norm < 0.025 or depth < 0.25 or depth > 6.0:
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
    if diag_px < 7.0:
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
                    if reproj_err > max(4.5, 0.10 * diag_px):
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
        if abs(roll) > 0.50 or abs(pitch) > 0.50 or abs(z_base) > 0.30:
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


def _has_line_of_sight(
    xc: float,
    yc: float,
    marker_xy: tuple[float, float],
    is_free_fn: Optional[Callable[[float, float], bool]],
) -> bool:
    """Return True if segment from camera (xc, yc) to just before marker is wall-free."""
    if is_free_fn is None:
        return True
    if not is_free_fn(xc, yc):
        return False
    dx = marker_xy[0] - xc
    dy = marker_xy[1] - yc
    dist = math.hypot(dx, dy)
    stop_dist = max(0.0, dist - 0.14)
    if stop_dist <= 0.05:
        return True
    ux = dx / dist
    uy = dy / dist
    n_steps = max(1, int(math.ceil(stop_dist / 0.07)))
    for k in range(1, n_steps + 1):
        s = stop_dist * (k / n_steps)
        if not is_free_fn(xc + ux * s, yc + uy * s):
            return False
    return True


def _cast_map_ray(
    sx: float,
    sy: float,
    syaw: float,
    is_free_fn: Callable[[float, float], bool],
    max_dist: float = 2.0,
    step: float = 0.05,
) -> float:
    """Cast 2D ray from (sx, sy) along syaw until hitting non-free map cell."""
    if not is_free_fn(sx, sy):
        return 0.0
    ux = math.cos(syaw)
    uy = math.sin(syaw)
    d = step
    while d <= max_dist + 1e-6:
        if not is_free_fn(sx + ux * d, sy + uy * d):
            return d - 0.5 * step
        d += step
    return max_dist


def _range_consistency_penalty(
    m2o: tuple[float, float, float],
    scan_ranges: Optional[list[tuple[tuple[float, float, float], dict[str, float]]]],
    range_tfs: Optional[dict[str, tuple[float, float, float]]],
    is_free_fn: Optional[Callable[[float, float], bool]],
) -> float:
    """Compute average contradiction penalty between scan Range beams and /map obstacles."""
    if not scan_ranges or not range_tfs or is_free_fn is None:
        return 0.0
    n = len(scan_ranges)
    stride = max(1, n // 16)
    total_pen = 0.0
    count = 0
    for idx in range(0, n, stride):
        odom_i, r_dict = scan_ranges[idx]
        if not r_dict:
            continue
        bx, by, bth = pose2d_compose(m2o, odom_i)
        cos_b, sin_b = math.cos(bth), math.sin(bth)
        for name, r_meas in r_dict.items():
            tf_xy_yaw = range_tfs.get(name)
            if tf_xy_yaw is None or not math.isfinite(r_meas):
                continue
            rx_l, ry_l, rth_l = tf_xy_yaw
            sx = bx + rx_l * cos_b - ry_l * sin_b
            sy = by + rx_l * sin_b + ry_l * cos_b
            syaw = bth + rth_l
            d_map = _cast_map_ray(sx, sy, syaw, is_free_fn, max_dist=2.0, step=0.05)
            if 0.06 <= r_meas <= 1.45:
                diff = abs(d_map - r_meas)
                if diff > 0.45:
                    total_pen += min(2.5, (diff - 0.45) ** 2)
                count += 1
            elif r_meas > 1.60:
                if d_map < 1.10:
                    total_pen += min(2.5, 2.0 * (1.10 - d_map) ** 2)
                count += 1
    return total_pen / count if count > 0 else 0.0


def triangulate_from_bearings(
    observations: list[MarkerObservation],
    markers: dict[int, MarkerInfo],
    cam_offset_xy_yaw: tuple[float, float, float],
    initial_guess: Optional[tuple[float, float, float]] = None,
    range_hints: Optional[dict[int, float]] = None,
    is_free_fn: Optional[Callable[[float, float], bool]] = None,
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

    # Verify residual quality and map/line-of-sight consistency.
    x, y, th = float(state[0]), float(state[1]), float(state[2])
    if is_free_fn is not None and not is_free_fn(x, y):
        return None
    xc = x + cx_b * math.cos(th) - cy_b * math.sin(th)
    yc = y + cx_b * math.sin(th) + cy_b * math.cos(th)
    max_b_err = 0.0
    for obs in usable:
        m = markers[obs.marker_id]
        if not _has_line_of_sight(xc, yc, (float(m.pos_map[0]), float(m.pos_map[1])), is_free_fn):
            return None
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
    scan_ranges: Optional[list[tuple[tuple[float, float, float], dict[str, float]]]] = None,
    range_tfs: Optional[dict[str, tuple[float, float, float]]] = None,
) -> Optional[tuple[tuple[float, float, float], float, set[int], float]]:
    """Solve map->odom=(mx, my, mth) jointly from observations across multiple scan poses."""
    distinct_ids: set[int] = set()
    px_list: list[float] = []
    py_list: list[float] = []
    cam_th_list: list[float] = []
    mx_m_list: list[float] = []
    my_m_list: list[float] = []
    nx_m_list: list[float] = []
    ny_m_list: list[float] = []
    mid_list: list[int] = []
    b_meas_list: list[float] = []
    h_norm_list: list[float] = []
    wb_list: list[float] = []
    rh_list: list[float] = []
    wd_list: list[float] = []
    has_rh_list: list[bool] = []
    frame_odoms: list[tuple[float, float, float]] = []
    first_obs_odom: Optional[tuple[float, float, float]] = None

    # Collect per-marker best PnP candidates (highest h_norm) to generate diverse multi-scale seeds.
    best_per_id_seeds: dict[int, list[tuple[float, tuple[float, float, float], tuple[float, float, float]]]] = {}

    cx_b, cy_b, cth_b = cam_xy_yaw
    for odom_i, w_odom_i, obs_list, pnp_bases, r_hints in scan_frames:
        frame_odoms.append(odom_i)
        ox, oy, oth = odom_i
        cos_o, sin_o = math.cos(oth), math.sin(oth)
        px = ox + cx_b * cos_o - cy_b * sin_o
        py = oy + cx_b * sin_o + cy_b * cos_o
        cam_th_in_odom = oth + cth_b

        for obs in obs_list:
            if obs.marker_id not in markers:
                continue
            if first_obs_odom is None:
                first_obs_odom = odom_i
            m = markers[obs.marker_id]
            distinct_ids.add(obs.marker_id)
            sig_b = 0.018 + 0.025 * abs(w_odom_i)
            r_h = r_hints.get(obs.marker_id)
            valid_rh = r_h is not None and 0.20 < float(r_h) < 8.0

            px_list.append(px)
            py_list.append(py)
            cam_th_list.append(cam_th_in_odom)
            mx_m_list.append(float(m.pos_map[0]))
            my_m_list.append(float(m.pos_map[1]))
            nx_m_list.append(float(m.normal_map[0]))
            ny_m_list.append(float(m.normal_map[1]))
            mid_list.append(obs.marker_id)
            b_meas_list.append(obs.bearing)
            h_norm_list.append(obs.h_norm)
            wb_list.append(1.0 / (sig_b * sig_b))
            if valid_rh:
                rh_val = float(r_h)
                sig_d = max(0.08, 0.09 * rh_val) + 0.04 * abs(w_odom_i)
                rh_list.append(rh_val)
                wd_list.append(1.0 / (sig_d * sig_d))
                has_rh_list.append(True)
            else:
                rh_list.append(0.0)
                wd_list.append(0.0)
                has_rh_list.append(False)

        if pnp_bases:
            max_h = max((o.h_norm for o in obs_list if o.marker_id in markers), default=0.0)
            ref_m_ids = [o.marker_id for o in obs_list if o.marker_id in markers]
            ref_mid = ref_m_ids[0] if ref_m_ids else -1
            for pb in pnp_bases:
                m2o = pose2d_compose(pb, pose2d_inverse(odom_i))
                best_per_id_seeds.setdefault(ref_mid, []).append((max_h, m2o, pb))

    n_obs = len(px_list)
    if n_obs == 0:
        return None
    if not use_range_hints and len(distinct_ids) < 3:
        return None
    if use_range_hints and len(distinct_ids) < 2:
        return None

    # Build deduplicated multi-scale seed list (covers arbitrary unknown marker sizes).
    seed_m2o: list[tuple[float, float, float]] = []

    def _add_seed_dedup(cand: tuple[float, float, float]) -> None:
        for sx, sy, sth in seed_m2o:
            if (cand[0] - sx) ** 2 + (cand[1] - sy) ** 2 < 0.16 ** 2 and abs(wrap_angle(cand[2] - sth)) < 0.25:
                return
        seed_m2o.append(cand)

    sorted_id_groups = sorted(
        best_per_id_seeds.items(),
        key=lambda kv: max(item[0] for item in kv[1]),
        reverse=True,
    )
    for mid_s, items in sorted_id_groups:
        if len(seed_m2o) >= 18:
            break
        items_sorted = sorted(items, key=lambda it: it[0], reverse=True)
        _, m2o_top, pb_top = items_sorted[0]
        _add_seed_dedup(m2o_top)
        if len(items_sorted) > 1:
            _add_seed_dedup(items_sorted[len(items_sorted) // 2][1])
        # Generate scaled distance hypotheses around top marker (scaling PnP range by 0.65 & 1.45).
        if mid_s in markers and len(seed_m2o) < 16:
            m_pos = markers[mid_s].pos_map[:2]
            rel_o = pose2d_compose(pose2d_inverse(m2o_top), pb_top)
            for scale_k in (0.65, 1.45):
                pb_k = (
                    float(m_pos[0]) + scale_k * (pb_top[0] - float(m_pos[0])),
                    float(m_pos[1]) + scale_k * (pb_top[1] - float(m_pos[1])),
                    pb_top[2],
                )
                if is_free_fn is None or is_free_fn(pb_k[0], pb_k[1]):
                    _add_seed_dedup(pose2d_compose(pb_k, pose2d_inverse(rel_o)))

    # Geometric fallback seed if no PnP seeds were available.
    if not seed_m2o and first_obs_odom is not None:
        id_list = sorted(distinct_ids)
        pts = np.array([markers[mid].pos_map[:2] for mid in id_list], dtype=np.float64)
        nrms = np.array([markers[mid].normal_map[:2] for mid in id_list], dtype=np.float64)
        base_guess_xy = np.mean(pts, axis=0) + 1.5 * np.mean(nrms, axis=0)
        ref_m = markers[mid_list[0]]
        ref_b = b_meas_list[0]
        ref_th = wrap_angle(
            math.atan2(float(ref_m.pos_map[1] - base_guess_xy[1]), float(ref_m.pos_map[0] - base_guess_xy[0]))
            - ref_b
            - cth_b
        )
        guess_base = (float(base_guess_xy[0]), float(base_guess_xy[1]), ref_th)
        seed_m2o.append(pose2d_compose(guess_base, pose2d_inverse(first_obs_odom)))

    px_arr = np.asarray(px_list, dtype=np.float64)
    py_arr = np.asarray(py_list, dtype=np.float64)
    cth_arr = np.asarray(cam_th_list, dtype=np.float64)
    mx_arr = np.asarray(mx_m_list, dtype=np.float64)
    my_arr = np.asarray(my_m_list, dtype=np.float64)
    nx_arr = np.asarray(nx_m_list, dtype=np.float64)
    ny_arr = np.asarray(ny_m_list, dtype=np.float64)
    mid_arr = np.asarray(mid_list, dtype=np.int32)
    b_arr = np.asarray(b_meas_list, dtype=np.float64)
    h_arr = np.asarray(h_norm_list, dtype=np.float64)
    wb_arr = np.asarray(wb_list, dtype=np.float64)
    rh_arr = np.asarray(rh_list, dtype=np.float64)
    wd_arr = np.asarray(wd_list, dtype=np.float64)
    has_rh_arr = np.asarray(has_rh_list, dtype=bool)
    reg_eye = 1e-3 * np.eye(3, dtype=np.float64)

    def _run_gn(
        init_m2o: tuple[float, float, float],
        mask: np.ndarray,
        use_huber: bool,
        include_ranges: bool,
        max_iters: int,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        state = np.array(init_m2o, dtype=np.float64)
        px_m = px_arr[mask]
        py_m = py_arr[mask]
        cth_m = cth_arr[mask]
        m_xm = mx_arr[mask]
        m_ym = my_arr[mask]
        b_m = b_arr[mask]
        wb_m = wb_arr[mask]
        use_r = include_ranges and np.any(has_rh_arr[mask])
        if use_r:
            rmask = has_rh_arr[mask]
            rh_m = rh_arr[mask][rmask]
            wd_m = wd_arr[mask][rmask]

        info_b: Optional[np.ndarray] = None
        for _ in range(max_iters):
            mx, my, mth = float(state[0]), float(state[1]), float(state[2])
            c_m, s_m = math.cos(mth), math.sin(mth)
            rx = c_m * px_m - s_m * py_m
            ry = s_m * px_m + c_m * py_m
            xc = mx + rx
            yc = my + ry
            dx = m_xm - xc
            dy = m_ym - yc
            r2 = dx * dx + dy * dy
            valid = r2 >= 0.02
            if int(np.count_nonzero(valid)) < 2:
                break
            dx_v = dx[valid]
            dy_v = dy[valid]
            r2_v = r2[valid]
            rx_v = rx[valid]
            ry_v = ry[valid]

            pred_b = np.arctan2(dy_v, dx_v) - (mth + cth_m[valid])
            err_b = (b_m[valid] - pred_b + math.pi) % (2.0 * math.pi) - math.pi
            dth_num = (-dy_v * (-ry_v) + dx_v * rx_v) / r2_v - 1.0
            H_b = np.column_stack((dy_v / r2_v, -dx_v / r2_v, dth_num))
            w_b = wb_m[valid]
            if use_huber:
                w_b = w_b * np.minimum(1.0, 0.05 / np.maximum(1e-6, np.abs(err_b)))
            info_b = (H_b.T * w_b) @ H_b

            if use_r:
                r_all = np.sqrt(np.maximum(0.02, r2))
                dx_r = dx[rmask]
                dy_r = dy[rmask]
                r_r = r_all[rmask]
                rx_r = rx[rmask]
                ry_r = ry[rmask]
                err_d = rh_m - r_r
                H_d = np.column_stack((
                    -dx_r / r_r,
                    -dy_r / r_r,
                    -(dx_r * (-ry_r) + dy_r * rx_r) / r_r,
                ))
                w_d = wd_m
                if use_huber:
                    w_d = w_d * np.minimum(1.0, 0.25 / np.maximum(1e-6, np.abs(err_d)))
                H_tot = np.vstack((H_b, H_d))
                w_tot = np.concatenate((w_b, w_d))
                res_tot = np.concatenate((err_b, err_d))
                HTW = H_tot.T * w_tot
                A = HTW @ H_tot + reg_eye
                rhs = HTW @ res_tot
            else:
                HTW = H_b.T * w_b
                A = info_b + reg_eye
                rhs = HTW @ err_b

            try:
                delta = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(delta)):
                break
            step_pos = math.hypot(float(delta[0]), float(delta[1]))
            if step_pos > 1.0:
                delta = delta * (1.0 / step_pos)
            state[0] += float(delta[0])
            state[1] += float(delta[1])
            state[2] = wrap_angle(float(state[2] + delta[2]))
            if float(np.linalg.norm(delta)) < 1e-4:
                break
        return state, info_b

    all_mask = np.ones(n_obs, dtype=bool)
    best_sol = None
    best_rank_score = 1e18

    sampled_odoms = frame_odoms[::max(1, len(frame_odoms) // 10)]

    for init_m2o in seed_m2o:
        st1, _ = _run_gn(init_m2o, all_mask, use_huber=True, include_ranges=use_range_hints, max_iters=18)
        if not np.all(np.isfinite(st1)):
            continue
        mx1, my1, mth1 = float(st1[0]), float(st1[1]), float(st1[2])

        # Check robot poses are in free map space.
        if is_free_fn is not None:
            bad_free = sum(1 for o_i in sampled_odoms if not is_free_fn(*pose2d_compose((mx1, my1, mth1), o_i)[:2]))
            if bad_free > max(1, len(sampled_odoms) // 5):
                continue

        c1, s1 = math.cos(mth1), math.sin(mth1)
        xc1 = mx1 + c1 * px_arr - s1 * py_arr
        yc1 = my1 + s1 * px_arr + c1 * py_arr
        dot_front1 = (xc1 - mx_arr) * nx_arr + (yc1 - my_arr) * ny_arr
        err_b1 = np.abs((b_arr - (np.arctan2(my_arr - yc1, mx_arr - xc1) - (mth1 + cth_arr)) + math.pi) % (2.0 * math.pi) - math.pi)

        # Evaluate per-marker consensus (residual + facing + wall line-of-sight).
        inlier_ids: set[int] = set()
        for mid_val in distinct_ids:
            id_idx = np.flatnonzero(mid_arr == mid_val)
            if id_idx.size == 0:
                continue
            if float(np.median(err_b1[id_idx])) > 0.10:
                continue
            if float(np.median(dot_front1[id_idx])) <= 0.03:
                continue
            if is_free_fn is not None:
                rep_k = int(id_idx[id_idx.size // 2])
                if not _has_line_of_sight(
                    float(xc1[rep_k]),
                    float(yc1[rep_k]),
                    (float(mx_arr[rep_k]), float(my_arr[rep_k])),
                    is_free_fn,
                ):
                    continue
            inlier_ids.add(mid_val)

        if not use_range_hints and len(inlier_ids) < 3:
            continue
        if use_range_hints and len(inlier_ids) < 2:
            continue

        inlier_mask = np.isin(mid_arr, list(inlier_ids)) & (err_b1 <= 0.16)
        if int(np.count_nonzero(inlier_mask)) < 2:
            continue

        # Stage 2: Clean unweighted/variance-weighted refine on verified LOS inliers only.
        st2, info_b_final = _run_gn((mx1, my1, mth1), inlier_mask, use_huber=False, include_ranges=use_range_hints, max_iters=14)
        if info_b_final is None or not np.all(np.isfinite(info_b_final)) or not np.all(np.isfinite(st2)):
            continue
        mx, my, mth = float(st2[0]), float(st2[1]), float(st2[2])

        if is_free_fn is not None:
            ref_b_pose = pose2d_compose((mx, my, mth), frame_odoms[0])
            if not is_free_fn(ref_b_pose[0], ref_b_pose[1]):
                continue

        eigs_b = np.linalg.eigvalsh(info_b_final)
        min_eig_b = float(np.min(eigs_b))
        try:
            cov3 = np.linalg.inv(info_b_final + 1e-6 * np.eye(3))
            pos_std = math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(cov3[:2, :2])))))
        except np.linalg.LinAlgError:
            pos_std = 999.0
        if not use_range_hints and (pos_std > 0.075 or min_eig_b < 45.0):
            continue

        # Validate refined LOS, residual quality, and apparent physical marker scale.
        c_m, s_m = math.cos(mth), math.sin(mth)
        xc = mx + c_m * px_arr[inlier_mask] - s_m * py_arr[inlier_mask]
        yc = my + s_m * px_arr[inlier_mask] + c_m * py_arr[inlier_mask]
        cam_h = mth + cth_arr[inlier_mask]
        mx_i = mx_arr[inlier_mask]
        my_i = my_arr[inlier_mask]
        dot_front = (xc - mx_i) * nx_arr[inlier_mask] + (yc - my_i) * ny_arr[inlier_mask]
        if float(np.min(dot_front)) <= 0.0:
            continue

        if is_free_fn is not None:
            los_ok = True
            for mid_val in inlier_ids:
                sub_idx = np.flatnonzero(mid_arr[inlier_mask] == mid_val)
                if sub_idx.size > 0:
                    rep = int(sub_idx[sub_idx.size // 2])
                    if not _has_line_of_sight(float(xc[rep]), float(yc[rep]), (float(mx_i[rep]), float(my_i[rep])), is_free_fn):
                        los_ok = False
                        break
            if not los_ok:
                continue

        err_b_f = np.abs((b_arr[inlier_mask] - (np.arctan2(my_i - yc, mx_i - xc) - cam_h) + math.pi) % (2.0 * math.pi) - math.pi)
        max_b_err = float(np.max(err_b_f))
        rms_b = float(np.sqrt(np.mean(err_b_f * err_b_f)))
        if max_b_err > 0.16 or rms_b > 0.09:
            continue

        # Physical marker scale consistency (h_norm * depth_along_cam_axis must be plausible in [0.05, 0.42] m).
        h_i = h_arr[inlier_mask]
        b_i = b_arr[inlier_mask]
        scale_sel = (h_i >= 0.028) & (np.abs(b_i) <= 0.50)
        if int(np.count_nonzero(scale_sel)) >= 2:
            depths_s = (mx_i[scale_sel] - xc[scale_sel]) * np.cos(cam_h[scale_sel]) + (
                my_i[scale_sel] - yc[scale_sel]
            ) * np.sin(cam_h[scale_sel])
            s_vals = h_i[scale_sel] * depths_s
            s_pos = s_vals[(depths_s > 0.20) & (depths_s < 8.0)]
            if s_pos.size >= 2:
                med_s = float(np.median(s_pos))
                if not (0.05 <= med_s <= 0.42):
                    continue
                agree = np.mean((s_pos >= 0.45 * med_s) & (s_pos <= 2.20 * med_s))
                if float(agree) < 0.60:
                    continue

        range_pen = _range_consistency_penalty((mx, my, mth), scan_ranges, range_tfs, is_free_fn)
        rank_score = -0.25 * len(inlier_ids) - 0.002 * int(np.count_nonzero(inlier_mask)) + rms_b + 0.80 * range_pen
        if rank_score < best_rank_score:
            best_rank_score = rank_score
            best_sol = ((mx, my, mth), min_eig_b, set(inlier_ids), max_b_err)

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
        self.range_tfs: dict[str, tuple[float, float, float]] = {}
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
        self._scan_ranges: list[tuple[tuple[float, float, float], dict[str, float]]] = []
        self._scan_distinct_ids: set[int] = set()
        self._last_scan_yaw: Optional[float] = None
        self._best_marker_odom_yaw: Optional[float] = None
        self._best_marker_h: float = 0.0
        self._mismatch_streak = 0
        self._gate_reject_streak = 0
        self._last_stationary_single_ns: Optional[int] = None

    def start_stage_rescan(self) -> None:
        """Prepare a fresh 360-deg multiview scan for a new Task 3 stage while keeping TF alive."""
        self.scan_ready = False
        self.scan_angle_accum = 0.0
        self.P = np.maximum(
            self.P,
            np.diag([0.08 ** 2, 0.08 ** 2, 0.06 ** 2]).astype(np.float64),
        )
        self._scan_frames = []
        self._scan_ranges = []
        self._scan_distinct_ids = set()
        self._last_scan_yaw = self.odom_pose[2] if self.has_wheel_odom else None
        self._best_marker_odom_yaw = None
        self._best_marker_h = 0.0
        self._mismatch_streak = 0
        self._gate_reject_streak = 0
        self._last_stationary_single_ns = None

    def set_range_transforms(self, range_tfs: dict[str, tuple[float, float, float]]) -> None:
        self.range_tfs = dict(range_tfs)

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
        latest_ranges: Optional[dict[str, float]] = None,
    ) -> bool:
        """Fuse ArUco observations at stamp_ns. Returns True if pose was updated."""
        valid_obs = [o for o in observations if o.marker_id in markers]
        if not valid_obs:
            return False

        if (
            self.localized
            and len(valid_obs) == 1
            and abs(self.v_odom) < 0.015
            and abs(self.w_odom) < 0.030
            and self.scan_ready
        ):
            if (
                self._last_stationary_single_ns is not None
                and 0 <= stamp_ns - self._last_stationary_single_ns < 500_000_000
            ):
                return False
            self._last_stationary_single_ns = stamp_ns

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
                len(self._scan_frames) < 72
                and (bool(new_ids) or len(self._scan_frames) < 6 or yaw_step >= 0.12)
            )
            if should_store:
                pnp_bases, r_hints = self._collect_pnp_seeds(
                    valid_obs, markers, marker_size, K, D, cam_xy_yaw, z_cam, is_free_fn
                )
                self._scan_frames.append((odom_at_img, self.w_odom, valid_obs, pnp_bases, r_hints))
                if latest_ranges:
                    self._scan_ranges.append((odom_at_img, dict(latest_ranges)))
                self._scan_distinct_ids.update(new_ids)
                self._last_scan_yaw = odom_at_img[2]

                if len(self._scan_distinct_ids) >= 2 and (
                    bool(new_ids) or len(self._scan_frames) % 6 == 0
                ):
                    mv = solve_multiview_bearings(
                        self._scan_frames,
                        markers,
                        cam_xy_yaw,
                        is_free_fn,
                        use_range_hints=False,
                        scan_ranges=self._scan_ranges,
                        range_tfs=self.range_tfs,
                    )
                    if mv is None and len(self.size_estimator._elev_samples) >= 3:
                        mv = solve_multiview_bearings(
                            self._scan_frames,
                            markers,
                            cam_xy_yaw,
                            is_free_fn,
                            use_range_hints=True,
                            scan_ranges=self._scan_ranges,
                            range_tfs=self.range_tfs,
                        )
                    if mv is not None:
                        m2o_mv, min_eig_b, mv_ids, _ = mv
                        strong_mv = len(mv_ids) >= 3 and min_eig_b >= 45.0
                        if (not self.localized) or strong_mv:
                            self.map_to_odom = m2o_mv
                            self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
                            self._calibrate_size_from_m2o(m2o_mv, markers, cam_xy_yaw, allowed_ids=mv_ids)
                            self.P = np.diag([0.06 ** 2, 0.06 ** 2, 0.05 ** 2]).astype(np.float64)
                            self.localized = True
                            if self.scan_angle_accum >= 4.7 and len(mv_ids) >= 4 and min_eig_b >= 120.0:
                                # Verify >= 125 deg angular spread around robot before early-exiting 360 spin.
                                bx, by, _ = pose2d_compose(m2o_mv, odom_at_img)
                                angs = sorted(
                                    math.atan2(float(markers[mid].pos_map[1]) - by, float(markers[mid].pos_map[0]) - bx)
                                    for mid in mv_ids
                                )
                                gaps = [
                                    (angs[(i + 1) % len(angs)] - angs[i]) % (2.0 * math.pi)
                                    for i in range(len(angs))
                                ]
                                if 2.0 * math.pi - max(gaps) >= 2.2:
                                    self.scan_ready = True
                            return True
                        # During a stage rescan when already localized, wait for 3+ markers or let EKF update below.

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
            tri = triangulate_from_bearings(
                valid_obs, markers, cam_xy_yaw, initial_guess=tuple(state), is_free_fn=is_free_fn
            )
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
                        self.size_estimator.update_from_known_depth(obs.h_norm, depth_t, obs.bearing)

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
        stationary_single = (
            len(valid_obs) == 1
            and abs(self.v_odom) < 0.015
            and abs(self.w_odom) < 0.030
        )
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
            if stationary_single:
                sigma_b = max(sigma_b, 0.030)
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
                if stationary_single:
                    sigma_d = max(0.30, 0.30 * d_meas)
                elif len(self.size_estimator._tri_samples) >= 5:
                    sigma_d = max(0.10, 0.10 * d_meas + 0.04 * d_meas * d_meas) + 0.05 * abs(self.v_odom)
                else:
                    sigma_d = max(0.25, 0.25 * d_meas) + 0.06 * abs(self.v_odom)
                R_d = np.array([[sigma_d * sigma_d]], dtype=np.float64)
                S_d = float((H_d @ P @ H_d.T + R_d)[0, 0])
                if (innov_d * innov_d) / max(1e-9, S_d) < 25.0:
                    K_d = (P @ H_d.T) / S_d
                    state = state + (K_d[:, 0] * innov_d)
                    state[2] = wrap_angle(float(state[2]))
                    I_KH = np.eye(3) - K_d @ H_d
                    P = I_KH @ P @ I_KH.T + K_d @ R_d @ K_d.T
                    updated_any = True

            # 3) Direct PnP pose consistency update when close & size calibrated (note R_cm yaw is size-invariant).
            if cands and self.size_estimator.sample_count >= 3 and cands[0][2] < 2.2:
                # Choose candidate closest to current yaw with low tilt.
                best_item = min(
                    cands,
                    key=lambda item: abs(wrap_angle(item[0][2] - float(state[2]))) + 2.0 * item[1],
                )
                if best_item[1] < 0.32:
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
            P = 0.5 * (P + P.T)
            P[0, 0] = max(float(P[0, 0]), 0.015 ** 2)
            P[1, 1] = max(float(P[1, 1]), 0.015 ** 2)
            P[2, 2] = max(float(P[2, 2]), 0.012 ** 2)
            self.P = P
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
        allowed_ids: Optional[set[int]] = None,
    ) -> None:
        cx_b, cy_b, cth_b = cam_xy_yaw
        for odom_i, w_odom_i, obs_list, _, _ in self._scan_frames:
            if abs(w_odom_i) > 0.95:
                continue
            b_i = pose2d_compose(m2o, odom_i)
            xc = b_i[0] + cx_b * math.cos(b_i[2]) - cy_b * math.sin(b_i[2])
            yc = b_i[1] + cx_b * math.sin(b_i[2]) + cy_b * math.cos(b_i[2])
            cam_h = b_i[2] + cth_b
            for obs in obs_list:
                if obs.marker_id not in markers:
                    continue
                if allowed_ids is not None and obs.marker_id not in allowed_ids:
                    continue
                m = markers[obs.marker_id]
                depth = (float(m.pos_map[0]) - xc) * math.cos(cam_h) + (
                    float(m.pos_map[1]) - yc
                ) * math.sin(cam_h)
                self.size_estimator.update_from_known_depth(obs.h_norm, depth, obs.bearing)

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
                    refreshed_frames,
                    markers,
                    cam_xy_yaw,
                    is_free_fn,
                    use_range_hints=False,
                    scan_ranges=self._scan_ranges,
                    range_tfs=self.range_tfs,
                )
                if mv is None:
                    mv = solve_multiview_bearings(
                        refreshed_frames,
                        markers,
                        cam_xy_yaw,
                        is_free_fn,
                        use_range_hints=True,
                        scan_ranges=self._scan_ranges,
                        range_tfs=self.range_tfs,
                    )
                if mv is not None:
                    m2o_mv, min_eig_b, mv_ids, _ = mv
                    was_localized = self.localized
                    strong_enough = (len(mv_ids) >= 3 and min_eig_b >= 45.0) or (
                        len(mv_ids) >= 2 and min_eig_b >= 30.0
                    )
                    if (not was_localized) or strong_enough:
                        self.map_to_odom = m2o_mv
                        self.map_pose = pose2d_compose(self.map_to_odom, self.odom_pose)
                        if len(mv_ids) >= 3 and min_eig_b >= 45.0:
                            self._calibrate_size_from_m2o(m2o_mv, markers, cam_xy_yaw, allowed_ids=mv_ids)
                            self.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.04 ** 2]).astype(np.float64)
                        else:
                            self.P = np.diag([0.14 ** 2, 0.14 ** 2, 0.07 ** 2]).astype(np.float64)
                        self.localized = True
                    self.scan_ready = True
                    return True

            # Single-marker (or fallback): only initialize if not already localized.
            if not self.localized:
                stat_m2o: list[tuple[float, float, float]] = []
                all_m2o: list[tuple[float, float, float]] = []
                for odom_i, w_odom_i, _, pnp_bases, _ in refreshed_frames:
                    for pb in pnp_bases:
                        m2o_i = pose2d_compose(pb, pose2d_inverse(odom_i))
                        if _range_consistency_penalty(m2o_i, self._scan_ranges, self.range_tfs, is_free_fn) > 0.8:
                            continue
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
                    self.P = np.diag([0.16 ** 2, 0.16 ** 2, 0.08 ** 2]).astype(np.float64)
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
                if not _has_line_of_sight(xc, yc, (float(m.pos_map[0]), float(m.pos_map[1])), is_free_fn):
                    continue
                valid_cands.append((p2d, tilt, d_horiz))

            if valid_cands:
                pnp_seeds.append(valid_cands[0][0])
                if obs.h_norm > 0.025:
                    range_hints[obs.marker_id] = (marker_size / obs.h_norm) / max(0.35, math.cos(obs.bearing))
                else:
                    range_hints[obs.marker_id] = valid_cands[0][2]
            elif obs.h_norm > 0.025:
                range_hints[obs.marker_id] = (marker_size / obs.h_norm) / max(0.35, math.cos(obs.bearing))
            else:
                dz = float(m.pos_map[2]) - z_cam
                if abs(dz) >= 0.03 and abs(obs.y_center_norm) >= 0.03:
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
                # Robot camera must be in front of the marker's outward normal and free in /map.
                xc = p2d[0] + cam_xy_yaw[0] * math.cos(p2d[2]) - cam_xy_yaw[1] * math.sin(p2d[2])
                yc = p2d[1] + cam_xy_yaw[0] * math.sin(p2d[2]) + cam_xy_yaw[1] * math.cos(p2d[2])
                dot_front = (xc - float(m.pos_map[0])) * float(m.normal_map[0]) + (
                    yc - float(m.pos_map[1])
                ) * float(m.normal_map[1])
                if dot_front <= 0.05:
                    continue
                if is_free_fn is not None and not is_free_fn(p2d[0], p2d[1]):
                    continue
                if not _has_line_of_sight(xc, yc, (float(m.pos_map[0]), float(m.pos_map[1])), is_free_fn):
                    continue
                valid_cands.append((p2d, tilt, d_horiz))

            if valid_cands:
                pnp_seeds.append(valid_cands[0][0])
                range_hints[obs.marker_id] = valid_cands[0][2]
            else:
                # Fallback range from vertical elevation if PnP failed.
                dz = float(m.pos_map[2]) - z_cam
                if abs(dz) >= 0.03 and abs(obs.y_center_norm) >= 0.03:
                    range_hints[obs.marker_id] = abs(dz / obs.y_center_norm)

        if len(valid_obs) >= 2:
            seed = pnp_seeds[0] if pnp_seeds else None
            tri = triangulate_from_bearings(valid_obs, markers, cam_xy_yaw, seed, range_hints, is_free_fn=is_free_fn)
            if tri is not None:
                return tri

        if pnp_seeds:
            return pnp_seeds[0]
        return None
