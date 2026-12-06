"""Pure-NumPy 2D/3D geometry and quaternion utilities for ROS 2 navigation."""

import math
import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    """Return quaternion (x, y, z, w) for pure rotation around +Z."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract yaw (rotation around +Z) from quaternion (x, y, z, w)."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def rot_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Extract intrinsic ZYX (roll, pitch, yaw) from 3x3 rotation matrix."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def make_transform_matrix(
    tx: float, ty: float, tz: float, qx: float, qy: float, qz: float, qw: float
) -> np.ndarray:
    """Build 4x4 homogeneous transform matrix from translation and quaternion."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rot(qx, qy, qz, qw)
    T[:3, 3] = [tx, ty, tz]
    return T


def invert_transform_matrix(T: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 SE(3) homogeneous transform."""
    R_inv = T[:3, :3].T
    t_inv = -R_inv @ T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R_inv
    out[:3, 3] = t_inv
    return out


def pose2d_compose(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Compose two planar poses (x, y, theta): T_a * T_b."""
    ax, ay, ath = a
    bx, by, bth = b
    c = math.cos(ath)
    s = math.sin(ath)
    return (
        ax + c * bx - s * by,
        ay + s * bx + c * by,
        wrap_angle(ath + bth),
    )


def pose2d_inverse(p: tuple[float, float, float]) -> tuple[float, float, float]:
    """Invert a planar pose (x, y, theta)."""
    x, y, th = p
    c = math.cos(th)
    s = math.sin(th)
    return (
        -(c * x + s * y),
        -(-s * x + c * y),
        wrap_angle(-th),
    )


def pose2d_between(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Compute relative planar pose T_a^{-1} * T_b."""
    return pose2d_compose(pose2d_inverse(a), b)


def interpolate_pose2d(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    alpha: float,
) -> tuple[float, float, float]:
    """Linearly interpolate two planar poses with shortest-arc yaw."""
    alpha = max(0.0, min(1.0, alpha))
    x = p0[0] + alpha * (p1[0] - p0[0])
    y = p0[1] + alpha * (p1[1] - p0[1])
    dth = wrap_angle(p1[2] - p0[2])
    th = wrap_angle(p0[2] + alpha * dth)
    return (x, y, th)
