"""Right-handed task-frame conversion for KSP telemetry.

KSP/kRPC use a left-handed coordinate system.  The simulator uses a
right-handed target frame with ``x=east, y=north, z=up``.  A rotation cannot
change handedness, so the adapter explicitly reflects KSP vectors and body
axes before building the shared 14-wide observation.
"""

from __future__ import annotations

import math
from typing import Sequence

from .geometry import Quaternion, Vector3, normalize_quaternion

Matrix3 = tuple[tuple[float, float, float], ...]

# kRPC surface reference frame: x=up, y=north, z=east.
# Task target frame: x=east, y=north, z=up.
SURFACE_TO_TARGET: Matrix3 = (
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
)

# KSP vessel reference frame: +X right, +Y pointing, +Z down.
# Task body frame: KSP +X -> task +X, +Y -> task +Z, +Z -> task +Y.
DEFAULT_BODY_TO_TASK: Matrix3 = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
)


def matrix_vector(matrix: Matrix3, vector: Sequence[float]) -> Vector3:
    """Apply a 3x3 matrix to a vector."""

    if len(vector) != 3:
        raise ValueError("vector must contain three numbers")
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    )


def matrix_multiply(left: Matrix3, right: Matrix3) -> Matrix3:
    """Multiply two 3x3 matrices."""

    return tuple(
        tuple(
            sum(left[row][k] * right[k][col] for k in range(3))
            for col in range(3)
        )
        for row in range(3)
    )


def matrix_transpose(matrix: Matrix3) -> Matrix3:
    return tuple(tuple(matrix[col][row] for col in range(3)) for row in range(3))


def matrix_determinant(matrix: Matrix3) -> float:
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def quaternion_to_matrix(quaternion: Quaternion) -> Matrix3:
    """Return the active body-to-target rotation matrix for an xyzw quaternion."""

    x, y, z, w = normalize_quaternion(quaternion)
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def matrix_to_quaternion(matrix: Matrix3) -> Quaternion:
    """Convert a proper rotation matrix to an xyzw quaternion."""

    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2][1] - matrix[1][2]) / scale
        y = (matrix[0][2] - matrix[2][0]) / scale
        z = (matrix[1][0] - matrix[0][1]) / scale
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        w = (matrix[2][1] - matrix[1][2]) / scale
        x = 0.25 * scale
        y = (matrix[0][1] + matrix[1][0]) / scale
        z = (matrix[0][2] + matrix[2][0]) / scale
    elif matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        w = (matrix[0][2] - matrix[2][0]) / scale
        x = (matrix[0][1] + matrix[1][0]) / scale
        y = 0.25 * scale
        z = (matrix[1][2] + matrix[2][1]) / scale
    else:
        scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        w = (matrix[1][0] - matrix[0][1]) / scale
        x = (matrix[0][2] + matrix[2][0]) / scale
        y = (matrix[1][2] + matrix[2][1]) / scale
        z = 0.25 * scale
    return normalize_quaternion((x, y, z, w))


def transform_attitude(
    ksp_body_to_surface: Quaternion,
    *,
    surface_to_target: Matrix3 = SURFACE_TO_TARGET,
    body_to_task: Matrix3 = DEFAULT_BODY_TO_TASK,
) -> Quaternion:
    """Convert a KSP body-to-surface rotation to task body-to-target.

    Both reflections are needed: ``surface_to_target`` changes the target
    handedness and ``body_to_task`` changes the body handedness.  The two
    reflections multiply to a proper rotation, so the result is a valid unit
    quaternion.
    """

    rotation_surface = quaternion_to_matrix(ksp_body_to_surface)
    task_body_to_ksp_body = matrix_transpose(body_to_task)
    rotation_task = matrix_multiply(
        matrix_multiply(surface_to_target, rotation_surface),
        task_body_to_ksp_body,
    )
    return matrix_to_quaternion(rotation_task)


def transform_target_vector(vector: Sequence[float]) -> Vector3:
    """Convert a KSP surface-frame vector to the right-handed task frame."""

    return matrix_vector(SURFACE_TO_TARGET, vector)


def transform_body_angular_velocity(
    ksp_body_rate: Vector3,
    *,
    body_to_task: Matrix3 = DEFAULT_BODY_TO_TASK,
) -> Vector3:
    """Transform a body angular rate under the body reflection.

    Angular velocity is a pseudovector; an improper body mapping contributes
    ``det(body_to_task)`` in addition to the matrix multiplication.
    """

    determinant = matrix_determinant(body_to_task)
    transformed = matrix_vector(body_to_task, ksp_body_rate)
    return tuple(determinant * component for component in transformed)


def inverse_transform_body_angular_velocity(
    task_body_rate: Vector3,
    *,
    body_to_task: Matrix3 = DEFAULT_BODY_TO_TASK,
) -> Vector3:
    """Undo the axial-vector mapping using the transpose of the orthogonal basis."""
    return transform_body_angular_velocity(task_body_rate, body_to_task=matrix_transpose(body_to_task))


def transform_body_vector(
    vector: Sequence[float],
    *,
    body_to_task: Matrix3 = DEFAULT_BODY_TO_TASK,
) -> Vector3:
    """Convert a polar vector from the KSP body frame to the task body frame."""

    return matrix_vector(body_to_task, vector)
