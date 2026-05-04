import numpy as np

TARGET_LANDMARKS = np.array(
    [
        [75.0, 125.0],
        [125.0, 125.0],
        [100.0, 160.0],
        [80.0, 180.0],
        [125.0, 180.0],
    ]
)


def estimate_similarity_transform(source_points, target_points=TARGET_LANDMARKS):
    source = _as_landmark_array(source_points, "source_points")
    target = _as_landmark_array(target_points, "target_points")
    if source.shape != target.shape:
        raise ValueError("source_points and target_points must have the same shape")

    rows = []
    values = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, -y, 1.0, 0.0])
        values.append(u)
        rows.append([y, x, 0.0, 1.0])
        values.append(v)

    a, b, tx, ty = np.linalg.lstsq(np.asarray(rows), np.asarray(values), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]], dtype=float)


def estimate_affine_transform(source_points, target_points=TARGET_LANDMARKS):
    source = _as_landmark_array(source_points, "source_points")
    target = _as_landmark_array(target_points, "target_points")
    if source.shape != target.shape:
        raise ValueError("source_points and target_points must have the same shape")

    rows = []
    values = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0])
        values.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0])
        values.append(v)

    a, b, tx, c, d, ty = np.linalg.lstsq(
        np.asarray(rows), np.asarray(values), rcond=None
    )[0]
    return np.array([[a, b, tx], [c, d, ty]], dtype=float)


def apply_transform(points, transform):
    pts = _as_landmark_array(points, "points")
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (2, 3):
        raise ValueError("transform must have shape (2, 3)")

    homogeneous = np.column_stack([pts, np.ones(len(pts))])
    return homogeneous @ matrix.T


def invert_affine_transform(transform):
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (2, 3):
        raise ValueError("transform must have shape (2, 3)")

    homogeneous = np.vstack([matrix, [0.0, 0.0, 1.0]])
    inverse = np.linalg.inv(homogeneous)
    return inverse[:2]


def _as_landmark_array(points, name):
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 2:
        raise ValueError(f"{name} must be an array with shape (N, 2)")
    return array
