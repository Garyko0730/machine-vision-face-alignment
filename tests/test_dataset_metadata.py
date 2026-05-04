import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data" / "lfw_sample" / "landmarks.json"


def test_every_gallery_sample_has_five_landmarks():
    metadata = json.loads(METADATA_PATH.read_text())
    expected_keys = metadata["landmark_order"]

    for filename in metadata["gallery_samples"]:
        landmarks = metadata["gallery_landmarks"][filename]
        assert list(landmarks) == expected_keys
        assert all(len(point) == 2 for point in landmarks.values())
