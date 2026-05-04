import os
from pathlib import Path

import numpy as np


class LandmarkDetectionError(RuntimeError):
    """Raised when automatic face landmark detection cannot produce 5 points."""


LEFT_EYE_CORNER_INDICES = (33, 133)
RIGHT_EYE_CORNER_INDICES = (362, 263)
NOSE_TIP_INDEX = 1
MOUTH_CORNER_INDICES = (61, 291)
MIN_MEDIAPIPE_LANDMARKS = max(
    *LEFT_EYE_CORNER_INDICES,
    *RIGHT_EYE_CORNER_INDICES,
    NOSE_TIP_INDEX,
    *MOUTH_CORNER_INDICES,
) + 1
DEFAULT_FACE_LANDMARKER_MODEL = (
    Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
)
MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def extract_five_landmarks_from_mediapipe(normalized_landmarks, image_size):
    if len(normalized_landmarks) < MIN_MEDIAPIPE_LANDMARKS:
        raise LandmarkDetectionError(
            f"MediaPipe returned {len(normalized_landmarks)} landmarks; "
            f"expected at least {MIN_MEDIAPIPE_LANDMARKS}"
        )

    width, height = image_size

    def point(index):
        landmark = normalized_landmarks[index]
        return np.array([landmark.x * width, landmark.y * height], dtype=float)

    eye_centers = [
        _mean_points(point(index) for index in LEFT_EYE_CORNER_INDICES),
        _mean_points(point(index) for index in RIGHT_EYE_CORNER_INDICES),
    ]
    left_eye, right_eye = sorted(eye_centers, key=lambda item: item[0])

    mouth_corners = [point(index) for index in MOUTH_CORNER_INDICES]
    left_mouth, right_mouth = sorted(mouth_corners, key=lambda item: item[0])

    return np.vstack(
        [
            left_eye,
            right_eye,
            point(NOSE_TIP_INDEX),
            left_mouth,
            right_mouth,
        ]
    )


def detect_five_landmarks(
    image,
    model_path=DEFAULT_FACE_LANDMARKER_MODEL,
    min_detection_confidence=0.5,
):
    with MediaPipeFivePointDetector(
        model_path=model_path,
        min_detection_confidence=min_detection_confidence,
    ) as detector:
        return detector.detect(image)


class MediaPipeFivePointDetector:
    def __init__(
        self,
        model_path=DEFAULT_FACE_LANDMARKER_MODEL,
        min_detection_confidence=0.5,
    ):
        self.model_path = Path(model_path)
        self.min_detection_confidence = min_detection_confidence
        self._mp = None
        self._landmarker = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def open(self):
        os.environ.setdefault("GLOG_minloglevel", "2")

        if not self.model_path.exists():
            raise LandmarkDetectionError(
                f"MediaPipe face landmarker model not found: {self.model_path}. "
                f"Download it from {MODEL_DOWNLOAD_URL}"
            )

        try:
            import mediapipe as mp
        except ImportError as error:
            raise LandmarkDetectionError(
                "MediaPipe is not installed. Run `python -m pip install mediapipe` "
                "or use the manual landmarks fallback."
            ) from error

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=self.min_detection_confidence,
        )
        self._mp = mp
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        return self

    def detect(self, image):
        if self._landmarker is None:
            self.open()

        rgb_image = image.convert("RGB")
        image_array = np.asarray(rgb_image)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=image_array,
        )

        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            raise LandmarkDetectionError("No face landmarks detected in image")

        return extract_five_landmarks_from_mediapipe(
            result.face_landmarks[0],
            image_size=rgb_image.size,
        )

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


def _mean_points(points):
    return np.mean(np.array(list(points), dtype=float), axis=0)
