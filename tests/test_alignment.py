import numpy as np

from face_alignment.alignment import (
    TARGET_LANDMARKS,
    apply_transform,
    estimate_affine_transform,
    estimate_similarity_transform,
    invert_affine_transform,
)


def test_estimate_similarity_transform_maps_detected_points_to_target():
    theta = np.deg2rad(18.0)
    scale = 1.35
    rotation_scale = scale * np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ]
    )
    translation = np.array([34.0, -28.0])
    detected = TARGET_LANDMARKS @ rotation_scale.T + translation

    transform = estimate_similarity_transform(detected, TARGET_LANDMARKS)
    aligned = apply_transform(detected, transform)

    assert transform.shape == (2, 3)
    assert np.allclose(aligned, TARGET_LANDMARKS, atol=1e-6)


def test_identity_when_detected_points_already_match_target_template():
    transform = estimate_similarity_transform(TARGET_LANDMARKS, TARGET_LANDMARKS)

    assert np.allclose(transform, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def test_estimate_affine_transform_recovers_known_affine_mapping():
    affine = np.array([[1.15, 0.08, -21.0], [-0.06, 0.92, 34.0]])
    detected = apply_transform(TARGET_LANDMARKS, affine)

    transform = estimate_affine_transform(detected, TARGET_LANDMARKS)
    aligned = apply_transform(detected, transform)

    assert transform.shape == (2, 3)
    assert np.allclose(aligned, TARGET_LANDMARKS, atol=1e-6)


def test_affine_transform_can_fit_noisy_five_point_template_more_tightly():
    detected = np.array(
        [
            [89.0, 103.0],
            [135.0, 100.0],
            [111.0, 131.0],
            [91.0, 156.0],
            [135.0, 154.0],
        ]
    )

    similarity = estimate_similarity_transform(detected, TARGET_LANDMARKS)
    affine = estimate_affine_transform(detected, TARGET_LANDMARKS)

    similarity_error = np.linalg.norm(
        apply_transform(detected, similarity) - TARGET_LANDMARKS, axis=1
    ).mean()
    affine_error = np.linalg.norm(
        apply_transform(detected, affine) - TARGET_LANDMARKS, axis=1
    ).mean()

    assert affine_error < similarity_error


def test_invert_affine_transform_reverses_mapped_points():
    transform = np.array([[0.8, -0.2, 31.0], [0.2, 0.8, -17.0]])
    inverse = invert_affine_transform(transform)

    moved = apply_transform(TARGET_LANDMARKS, transform)
    restored = apply_transform(moved, inverse)

    assert inverse.shape == (2, 3)
    assert np.allclose(restored, TARGET_LANDMARKS)
