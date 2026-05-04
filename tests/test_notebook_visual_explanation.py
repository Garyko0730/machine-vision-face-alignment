import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "face_alignment_demo.ipynb"


def test_notebook_focuses_on_automatic_detection_alignment_flow():
    notebook = json.loads(NOTEBOOK_PATH.read_text())
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert "def transform_stats" in code
    assert "plot_landmark_graph" in code
    assert "为什么 before/after 看起来不明显" not in markdown
    assert "放大演示" not in markdown
    assert "known_demo_transform" not in code
    assert "disturbed_landmarks" not in code
    assert "## 5. 9 张样例的自动关键点检测与批量对齐结果" in markdown
    assert "## 6. 小结" in markdown
    assert "## 7." not in markdown
    assert "蓝色圆圈" in markdown
    assert "绿色叉号" in markdown
    assert "gallery_alignment_stats" in code
    assert "mapped_gallery_landmarks" in code
    assert "mean error" in code
    assert "estimate_affine_transform" in code
    assert "Affine after" in code
    assert "affine mean error" in code
    assert "import importlib" in code
    assert "importlib.reload" in code
    assert "detect_five_landmarks" in code
    assert "MediaPipeFivePointDetector" in code
    assert "LandmarkDetectionError" in code
    assert "manual fallback" in code
    assert "manual-auto diff" in code
