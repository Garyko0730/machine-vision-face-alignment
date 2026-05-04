# 机器视觉作业1：人脸对齐

本项目完成基于 5 个人脸关键点的人脸对齐实验。实验图像来自 LFW（Labeled Faces in the Wild）真实人脸样例，流程为：自动检测关键点、求解几何变换矩阵、将不同人脸统一映射到固定模板坐标。

## 实验目标

不同人脸图像中的人脸位置、尺度和姿态并不一致。人脸对齐的目标是把左眼中心、右眼中心、鼻尖、左嘴角、右嘴角这 5 个关键点映射到同一个标准模板上，使后续展示、比较和识别更加稳定。

本实验采用的目标模板坐标为：

| 关键点 | 目标坐标 |
| --- | --- |
| 左眼中心 | `(75, 125)` |
| 右眼中心 | `(125, 125)` |
| 鼻尖 | `(100, 160)` |
| 左嘴角 | `(80, 180)` |
| 右嘴角 | `(125, 180)` |

## 方法说明

实验使用 MediaPipe 自动检测人脸关键点，并从检测结果中提取 5 个对齐关键点。核心算法实现了最小二乘相似变换，用于说明旋转、缩放和平移的统一求解过程；批量效果展示中使用 6 自由度仿射变换，使自动检测到的 5 个点更贴近固定模板。

图像对齐不是单独先放大、再旋转、再平移，而是通过一个矩阵同时完成尺度、角度和位置调整。若自动检测失败，Notebook 中会回退到 `landmarks.json` 中的人工标注点。

## 文件说明

- `face_alignment/alignment.py`：几何变换算法，包括相似变换、仿射变换、点映射和逆变换。
- `face_alignment/landmarks.py`：MediaPipe 自动关键点检测，并整理为 5 点格式。
- `data/lfw_sample/`：LFW 样例图像及人工标注备用数据。
- `models/face_landmarker.task`：MediaPipe 人脸关键点检测模型。
- `notebooks/face_alignment_demo.ipynb`：实验过程、矩阵计算和可视化展示。
- `scripts/demo_alignment.py`：生成报告配图。
- `outputs/lfw_dataset_gallery.png`：LFW 样例图总览。
- `outputs/lfw_original_face.png`：单张原始人脸样例。
- `outputs/aligned_face.png`：单张对齐后人脸样例。
- `outputs/alignment_comparison.png`：单张人脸对齐前后对比。
- `outputs/batch_alignment_results.png`：9 张样例的自动关键点检测与批量对齐结果。
- `tests/`：关键算法、自动检测整理逻辑和 Notebook 结构检查。

## 运行方式

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name face-alignment --display-name "Python (.venv face-alignment)"

python -m pytest -q
python scripts/demo_alignment.py
```

Notebook 可直接在 Jupyter 或 VS Code 中打开：

```bash
jupyter notebook notebooks/face_alignment_demo.ipynb
```

打开后请选择内核 `Python (.venv face-alignment)`。
