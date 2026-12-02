"""Offline tests for the KSP left-handed to simulator right-handed mapping."""

from __future__ import annotations

import math
import unittest

from ksp_env.frames import (
    DEFAULT_BODY_TO_TASK,
    SURFACE_TO_TARGET,
    inverse_transform_body_angular_velocity,
    matrix_determinant,
    matrix_multiply,
    matrix_transpose,
    matrix_vector,
    quaternion_to_matrix,
    transform_attitude,
    transform_body_angular_velocity,
    transform_target_vector,
)


class FrameTests(unittest.TestCase):
    def test_surface_to_target_is_a_right_handed_reflection(self):
        self.assertAlmostEqual(matrix_determinant(SURFACE_TO_TARGET), -1.0)
        self.assertEqual(
            matrix_multiply(SURFACE_TO_TARGET, matrix_transpose(SURFACE_TO_TARGET)),
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        # kRPC surface axes: x=up, y=north, z=east.
        self.assertEqual(matrix_vector(SURFACE_TO_TARGET, (1.0, 0.0, 0.0)), (0.0, 0.0, 1.0))
        self.assertEqual(matrix_vector(SURFACE_TO_TARGET, (0.0, 1.0, 0.0)), (0.0, 1.0, 0.0))
        self.assertEqual(matrix_vector(SURFACE_TO_TARGET, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0))
        self.assertEqual(
            transform_target_vector((1.0, 2.0, 3.0)), (3.0, 2.0, 1.0)
        )

    def test_body_reflection_maps_ksp_axes_to_task_body(self):
        self.assertAlmostEqual(matrix_determinant(DEFAULT_BODY_TO_TASK), -1.0)
        self.assertEqual(
            matrix_vector(DEFAULT_BODY_TO_TASK, (1.0, 0.0, 0.0)),
            (1.0, 0.0, 0.0),
        )
        self.assertEqual(
            matrix_vector(DEFAULT_BODY_TO_TASK, (0.0, 1.0, 0.0)),
            (0.0, 0.0, 1.0),
        )
        self.assertEqual(
            matrix_vector(DEFAULT_BODY_TO_TASK, (0.0, 0.0, 1.0)),
            (0.0, 1.0, 0.0),
        )

    def test_upright_ksp_attitude_becomes_upright_task_attitude(self):
        # KSP body +Y points up: rotate body +Y onto surface +X (up).
        half = math.sqrt(0.5)
        ksp_body_to_surface = (0.0, 0.0, -half, half)
        task_body_to_target = transform_attitude(ksp_body_to_surface)
        rotation = quaternion_to_matrix(task_body_to_target)
        self.assertAlmostEqual(rotation[2][2], 1.0, places=6)
        self.assertAlmostEqual(matrix_determinant(rotation), 1.0, places=9)
        # The task body +Z (thrust) axis is target +Z (up).
        self.assertEqual(
            tuple(round(value, 6) for value in matrix_vector(rotation, (0.0, 0.0, 1.0))),
            (0.0, 0.0, 1.0),
        )

    def test_inverse_rate_under_nonsymmetric_body_reflection(self):
        mapping = ((0., -1., 0.), (0., 0., 1.), (1., 0., 0.))
        self.assertEqual(matrix_determinant(mapping), -1.)
        requested = (0.01, -0.02, 0.03)
        ksp_rate = inverse_transform_body_angular_velocity(requested, body_to_task=mapping)
        self.assertEqual(transform_body_angular_velocity(ksp_rate, body_to_task=mapping), requested)

    def test_body_angular_velocity_uses_pseudovector_sign(self):
        self.assertEqual(
            transform_body_angular_velocity((1.0, 2.0, 3.0)),
            (-1.0, -3.0, -2.0),
        )


if __name__ == "__main__":
    unittest.main()
