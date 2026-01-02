from __future__ import annotations
import numpy as np


def quat_to_rotmat_xyzw(q_xyzw: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix. PyBullet gives quaternion as (x,y,z,w)."""
    x, y, z, w = q_xyzw
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    R = np.array([
        [1 - 2*(yy + zz),     2*(xy - wz),       2*(xz + wy)],
        [2*(xy + wz),         1 - 2*(xx + zz),   2*(yz - wx)],
        [2*(xz - wy),         2*(yz + wx),       1 - 2*(xx + yy)],
    ], dtype=np.float64)
    return R


def projected_gravity_in_body(q_xyzw: np.ndarray) -> np.ndarray:
    """
    Equivalent to "rot.row(2)" style feature: world z-axis expressed in body frame.
    g_world = [0,0,1]; g_body = R^T * g_world
    """
    R = quat_to_rotmat_xyzw(q_xyzw)
    g_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    g_body = R.T @ g_world
    return g_body
