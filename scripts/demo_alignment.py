from pathlib import Path
import json
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_alignment.alignment import (
    TARGET_LANDMARKS,
    apply_transform,
    estimate_affine_transform,
    estimate_similarity_transform,
    invert_affine_transform,
)
from face_alignment.landmarks import LandmarkDetectionError, MediaPipeFivePointDetector

OUTPUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data" / "lfw_sample"
GALLERY_DIR = DATA_DIR / "gallery"


def load_font(size):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_metadata():
    with (DATA_DIR / "landmarks.json").open() as file:
        return json.load(file)


def load_lfw_sample(detector):
    image_path = DATA_DIR / "George_W_Bush_0184.jpg"
    metadata = load_metadata()
    image = Image.open(image_path).convert("RGB")
    landmarks = detect_landmarks_or_raise(detector, image, image_path.name)
    return image, landmarks, metadata


def detect_landmarks_or_raise(detector, image, filename):
    try:
        return detector.detect(image)
    except LandmarkDetectionError as error:
        raise RuntimeError(f"Could not detect landmarks for {filename}: {error}") from error


def draw_landmarks(image, landmarks, color=(222, 59, 59)):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    labels = ["LE", "RE", "N", "LM", "RM"]
    font = load_font(12)
    for label, (x, y) in zip(labels, landmarks):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=(255, 255, 255), width=1)
        draw.text((x + 6, y - 10), label, fill=color, font=font)
    return marked


def save_dataset_gallery(metadata, output_path):
    title_font = load_font(18)
    label_font = load_font(11)
    cell_w, cell_h = 190, 215
    canvas = Image.new("RGB", (cell_w * 3 + 80, cell_h * 3 + 110), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 28), "LFW dataset samples", fill=(30, 36, 42), font=title_font)
    for index, filename in enumerate(metadata["gallery_samples"]):
        row, col = divmod(index, 3)
        x = 40 + col * cell_w
        y = 70 + row * cell_h
        image = Image.open(GALLERY_DIR / filename).convert("RGB").resize((150, 150), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y))
        label = filename.replace(".jpg", "").replace("_", " ")
        for offset, line in enumerate(textwrap.wrap(label, width=23)[:2]):
            draw.text((x, y + 158 + offset * 15), line, fill=(70, 78, 88), font=label_font)
    canvas.save(output_path)


def warp_image(image, transform, output_size):
    inverse = invert_affine_transform(transform)
    return image.transform(
        output_size,
        Image.Transform.AFFINE,
        tuple(inverse.reshape(-1)),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(244, 247, 250),
    )


def save_side_by_side(raw, detected, aligned, output_path):
    title_font = load_font(18)
    matrix_font = load_font(14)
    canvas = Image.new("RGB", (720, 410), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    raw_marked = draw_landmarks(raw, detected)
    aligned_marked = draw_landmarks(aligned, TARGET_LANDMARKS, color=(43, 128, 84))

    canvas.paste(raw_marked, (40, 58))
    canvas.paste(aligned_marked, (350, 58))
    draw.text((40, 24), "Before alignment", fill=(30, 36, 42), font=title_font)
    draw.text((350, 24), "After alignment", fill=(30, 36, 42), font=title_font)
    draw.text((40, 372), "Red: MediaPipe automatic 5-point landmarks", fill=(90, 98, 108), font=matrix_font)
    draw.text((350, 372), "Green: fixed 5-point target template", fill=(90, 98, 108), font=matrix_font)
    canvas.save(output_path)


def save_batch_alignment(metadata, detector, output_path):
    title_font = load_font(18)
    label_font = load_font(11)
    cell_w, cell_h = 285, 240
    canvas = Image.new("RGB", (cell_w * 3 + 80, cell_h * 3 + 110), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 28), "Automatic landmark detection and face alignment results", fill=(30, 36, 42), font=title_font)
    for index, filename in enumerate(metadata["gallery_samples"]):
        row, col = divmod(index, 3)
        x = 40 + col * cell_w
        y = 72 + row * cell_h
        raw = Image.open(GALLERY_DIR / filename).convert("RGB")
        landmarks = detect_landmarks_or_raise(detector, raw, filename)
        transform = estimate_affine_transform(landmarks, TARGET_LANDMARKS)
        mapped = apply_transform(landmarks, transform)
        mean_error = np.linalg.norm(mapped - TARGET_LANDMARKS, axis=1).mean()
        aligned = warp_image(raw, transform, (200, 240))
        raw_marked = draw_landmarks(raw, landmarks).resize((112, 112), Image.Resampling.LANCZOS)
        aligned_small = draw_landmarks(aligned, TARGET_LANDMARKS, color=(43, 128, 84)).resize(
            (94, 112),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(raw_marked, (x, y + 26))
        draw.text((x + 120, y + 70), "->", fill=(70, 78, 88), font=title_font)
        canvas.paste(aligned_small, (x + 158, y + 26))
        label = filename.replace(".jpg", "").replace("_", " ")
        for offset, line in enumerate(textwrap.wrap(label, width=29)[:2]):
            draw.text((x, y + 148 + offset * 15), line, fill=(70, 78, 88), font=label_font)
        draw.text((x, y + 181), f"mean error: {mean_error:.1f}px", fill=(90, 98, 108), font=label_font)
    canvas.save(output_path)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    with MediaPipeFivePointDetector() as detector:
        raw, detected, metadata = load_lfw_sample(detector)
        transform = estimate_affine_transform(detected, TARGET_LANDMARKS)
        aligned = warp_image(raw, transform, (200, 240))

        raw.save(OUTPUT_DIR / "lfw_original_face.png")
        aligned.save(OUTPUT_DIR / "aligned_face.png")
        save_dataset_gallery(metadata, OUTPUT_DIR / "lfw_dataset_gallery.png")
        save_side_by_side(raw, detected, aligned, OUTPUT_DIR / "alignment_comparison.png")
        save_batch_alignment(metadata, detector, OUTPUT_DIR / "batch_alignment_results.png")

    np.set_printoptions(precision=6, suppress=True)
    print("Target landmarks:")
    print(TARGET_LANDMARKS)
    print("MediaPipe automatic landmarks:")
    print(detected)
    print("Affine transform:")
    print(transform)
    print("Image source:")
    print(metadata["source_url"])


if __name__ == "__main__":
    main()
