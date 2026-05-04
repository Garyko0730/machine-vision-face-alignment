from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DEMO_SCRIPT = ROOT / "scripts" / "demo_alignment.py"
OUTPUTS = ROOT / "outputs"


def test_readme_describes_png_report_artifacts_without_pdf_submission():
    readme = README.read_text()

    assert "PDF" not in readme
    assert "generate_report.py" not in readme
    assert "报告配图" in readme
    assert "MediaPipe 自动检测" in readme


def test_demo_script_uses_automatic_landmarks_for_png_outputs():
    script = DEMO_SCRIPT.read_text()

    assert "MediaPipeFivePointDetector" in script
    assert "LandmarkDetectionError" in script
    assert "estimate_affine_transform" in script
    assert "gallery_landmarks" not in script


def test_outputs_folder_contains_png_artifacts_only():
    files = [path for path in OUTPUTS.iterdir() if path.is_file()]

    assert files
    assert all(path.suffix == ".png" for path in files)
