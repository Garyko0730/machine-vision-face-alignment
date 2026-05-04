from types import SimpleNamespace

import numpy as np
import pytest

from face_alignment.landmarks import (
    LandmarkDetectionError,
    MediaPipeFivePointDetector,
    extract_five_landmarks_from_mediapipe,
)


def _landmark(x, y):
    return SimpleNamespace(x=x, y=y)


def test_extract_five_landmarks_from_mediapipe_returns_pixel_coordinates():
    landmarks = [_landmark(0.5, 0.5) for _ in range(478)]
    landmarks[33] = _landmark(0.30, 0.40)
    landmarks[133] = _landmark(0.42, 0.40)
    landmarks[362] = _landmark(0.62, 0.39)
    landmarks[263] = _landmark(0.74, 0.39)
    landmarks[1] = _landmark(0.51, 0.56)
    landmarks[61] = _landmark(0.38, 0.72)
    landmarks[291] = _landmark(0.66, 0.72)

    five_points = extract_five_landmarks_from_mediapipe(
        landmarks, image_size=(200, 100)
    )

    assert five_points.shape == (5, 2)
    assert np.allclose(
        five_points,
        np.array(
            [
                [72.0, 40.0],
                [136.0, 39.0],
                [102.0, 56.0],
                [76.0, 72.0],
                [132.0, 72.0],
            ]
        ),
    )


def test_extract_five_landmarks_sorts_left_and_right_by_image_x_coordinate():
    landmarks = [_landmark(0.5, 0.5) for _ in range(478)]
    landmarks[33] = _landmark(0.72, 0.40)
    landmarks[133] = _landmark(0.60, 0.40)
    landmarks[362] = _landmark(0.40, 0.39)
    landmarks[263] = _landmark(0.28, 0.39)
    landmarks[1] = _landmark(0.50, 0.56)
    landmarks[61] = _landmark(0.70, 0.72)
    landmarks[291] = _landmark(0.35, 0.72)

    five_points = extract_five_landmarks_from_mediapipe(
        landmarks, image_size=(200, 100)
    )

    assert five_points[0, 0] < five_points[1, 0]
    assert five_points[3, 0] < five_points[4, 0]


def test_extract_five_landmarks_requires_enough_mediapipe_points():
    with pytest.raises(LandmarkDetectionError, match="at least 363"):
        extract_five_landmarks_from_mediapipe([], image_size=(200, 100))


def test_mediapipe_detector_requires_model_file(tmp_path):
    detector = MediaPipeFivePointDetector(model_path=tmp_path / "missing.task")

    with pytest.raises(LandmarkDetectionError, match="model not found"):
        detector.open()
