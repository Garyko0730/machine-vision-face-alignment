from pathlib import Path
import json
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_alignment.alignment import TARGET_LANDMARKS, estimate_similarity_transform

OUTPUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data" / "lfw_sample"
REPORT_PATH = OUTPUT_DIR / "机器视觉作业1_人脸对齐_学号姓名.pdf"
IMAGE_PATH = OUTPUT_DIR / "alignment_comparison.png"
GALLERY_IMAGE_PATH = OUTPUT_DIR / "lfw_dataset_gallery.png"
BATCH_ALIGNMENT_IMAGE_PATH = OUTPUT_DIR / "batch_alignment_results.png"


def chinese_font(size=12):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return FontProperties(fname=path, size=size)
    return FontProperties(size=size)


FONT = chinese_font(12)
TITLE_FONT = chinese_font(24)
HEAD_FONT = chinese_font(16)
SMALL_FONT = chinese_font(10)


def add_text_page(pdf, title, blocks):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.93, title, fontproperties=TITLE_FONT, va="top")
    y = 0.86
    for heading, lines in blocks:
        ax.text(0.08, y, heading, fontproperties=HEAD_FONT, va="top", color="#1f2937")
        y -= 0.04
        for line in lines:
            for wrapped_line in textwrap.wrap(line, width=58, replace_whitespace=False) or [""]:
                ax.text(0.11, y, wrapped_line, fontproperties=FONT, va="top", color="#374151")
                y -= 0.032
        y -= 0.025
    pdf.savefig(fig)
    plt.close(fig)


def add_data_page(pdf, metadata, detected):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.93, "数据说明", fontproperties=TITLE_FONT, va="top")

    rows = [
        ("数据集名称", metadata["dataset"]),
        ("数据集用途", "无约束环境下的人脸识别/验证研究"),
        ("数据规模", f"{metadata['dataset_size']['images']} 张图片，{metadata['dataset_size']['identities']} 个身份标签"),
        ("样例图片", metadata["image"]),
        ("人物标签", metadata["person_label"]),
        ("图片尺寸", f"{metadata['image_size'][0]} x {metadata['image_size'][1]} 像素"),
        ("关键点来源", "对样例图人工标注 5 点；不使用需要登录或 API Key 的在线服务"),
    ]
    y = 0.84
    for name, value in rows:
        ax.text(0.10, y, name, fontproperties=FONT, va="top", color="#111827")
        for i, wrapped_line in enumerate(textwrap.wrap(value, width=46, replace_whitespace=False) or [""]):
            ax.text(0.30, y - i * 0.030, wrapped_line, fontproperties=FONT, va="top", color="#374151")
        y -= 0.060

    ax.text(0.08, y - 0.01, "5 个关键点坐标", fontproperties=HEAD_FONT, va="top", color="#1f2937")
    y -= 0.065
    landmark_names = [
        ("left_eye_center", "左眼中心"),
        ("right_eye_center", "右眼中心"),
        ("nose_tip", "鼻尖"),
        ("left_mouth_corner", "左嘴角"),
        ("right_mouth_corner", "右嘴角"),
    ]
    ax.text(0.10, y, "序号", fontproperties=FONT, va="top", color="#111827")
    ax.text(0.20, y, "关键点", fontproperties=FONT, va="top", color="#111827")
    ax.text(0.43, y, "英文名", fontproperties=FONT, va="top", color="#111827")
    ax.text(0.68, y, "坐标 (x, y)", fontproperties=FONT, va="top", color="#111827")
    y -= 0.040
    for index, ((key, cn_name), point) in enumerate(zip(landmark_names, detected), start=1):
        ax.text(0.10, y, str(index), fontproperties=FONT, va="top", color="#374151")
        ax.text(0.20, y, cn_name, fontproperties=FONT, va="top", color="#374151")
        ax.text(0.43, y, key, fontproperties=SMALL_FONT, va="top", color="#374151")
        ax.text(0.68, y, f"({int(point[0])}, {int(point[1])})", fontproperties=FONT, va="top", color="#374151")
        y -= 0.038

    y -= 0.025
    ax.text(0.08, y, "数据引用", fontproperties=HEAD_FONT, va="top", color="#1f2937")
    y -= 0.045
    references = [
        "LFW 论文：" + metadata["official_paper"],
        "样例图片：" + metadata["source_url"],
    ]
    for reference in references:
        for wrapped_line in textwrap.wrap(reference, width=70, replace_whitespace=False):
            ax.text(0.11, y, wrapped_line, fontproperties=SMALL_FONT, va="top", color="#374151")
            y -= 0.030

    pdf.savefig(fig)
    plt.close(fig)


def add_dataset_gallery_page(pdf, metadata):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.93, "数据集样例展示", fontproperties=TITLE_FONT, va="top")
    ax.text(
        0.08,
        0.875,
        f"下图展示本实验目录中选取的 {len(metadata['gallery_samples'])} 张 LFW 真实人脸样例。"
        "这些图片来自同一公开样例库，包含不同身份、姿态、光照和背景。",
        fontproperties=FONT,
        va="top",
        wrap=True,
        color="#374151",
    )
    image = plt.imread(GALLERY_IMAGE_PATH)
    image_ax = fig.add_axes([0.08, 0.14, 0.84, 0.68])
    image_ax.imshow(image)
    image_ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def add_matrix_page(pdf, transform, detected):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.93, "实验结果", fontproperties=TITLE_FONT, va="top")
    ax.text(0.08, 0.86, "目标 5 点模板", fontproperties=HEAD_FONT, va="top")
    ax.text(0.11, 0.81, np.array2string(TARGET_LANDMARKS, precision=1), fontproperties=FONT, va="top")
    ax.text(0.08, 0.64, "LFW 图像的 5 点关键点", fontproperties=HEAD_FONT, va="top")
    ax.text(0.11, 0.59, np.array2string(detected, precision=3), fontproperties=FONT, va="top")
    ax.text(0.08, 0.39, "求得的相似变换矩阵 T", fontproperties=HEAD_FONT, va="top")
    ax.text(0.11, 0.34, np.array2string(transform, precision=6, suppress_small=True), fontproperties=FONT, va="top")
    ax.text(
        0.08,
        0.20,
        "说明：T 将检测到的人脸关键点映射到模板坐标，从而使双眼水平、眼距为 50，"
        "眼睛到上边界距离为 125。",
        fontproperties=FONT,
        va="top",
        wrap=True,
    )
    pdf.savefig(fig)
    plt.close(fig)


def add_image_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.93, "对齐效果图", fontproperties=TITLE_FONT, va="top")
    image = plt.imread(IMAGE_PATH)
    image_ax = fig.add_axes([0.08, 0.36, 0.84, 0.42])
    image_ax.imshow(image)
    image_ax.axis("off")
    ax.text(
        0.08,
        0.28,
        "左图为 LFW 真实人脸图像及其 5 个关键点；右图为使用矩阵 T 映射后的标准人脸。"
        "绿色关键点与目标模板坐标重合，说明对齐有效。",
        fontproperties=FONT,
        va="top",
        wrap=True,
    )
    pdf.savefig(fig)
    plt.close(fig)


def add_batch_alignment_page(pdf, metadata):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.93, "多组对齐效果图", fontproperties=TITLE_FONT, va="top")
    ax.text(
        0.08,
        0.875,
        f"对 {len(metadata['gallery_samples'])} 张 LFW 样例分别标注 5 个关键点，并使用同一目标模板求解各自的相似变换矩阵。"
        "每组左侧为原图关键点，右侧为对齐后的标准人脸。",
        fontproperties=FONT,
        va="top",
        wrap=True,
        color="#374151",
    )
    image = plt.imread(BATCH_ALIGNMENT_IMAGE_PATH)
    image_ax = fig.add_axes([0.04, 0.10, 0.92, 0.73])
    image_ax.imshow(image)
    image_ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def load_lfw_sample_landmarks():
    with (DATA_DIR / "landmarks.json").open() as file:
        metadata = json.load(file)
    detected = np.array(list(metadata["landmarks"].values()), dtype=float)
    return detected, metadata


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    detected, metadata = load_lfw_sample_landmarks()
    transform = estimate_similarity_transform(detected, TARGET_LANDMARKS)

    with PdfPages(REPORT_PATH) as pdf:
        add_text_page(
            pdf,
            "机器视觉 作业1：人脸对齐算法",
            [
                (
                    "基本信息",
                    [
                        "姓名：__________",
                        "学号：__________",
                        "提交文件：PDF 附件",
                    ],
                ),
                (
                    "任务目标",
                    [
                        "检测或给定人脸的 5 个关键点：左右眼中心、鼻尖、左右嘴角。",
                        "根据关键点求解相似变换矩阵 T。",
                        "使用仿射映射将输入人脸对齐到统一模板。",
                    ],
                ),
                (
                    "数据来源",
                    [
                        "使用 LFW（Labeled Faces in the Wild）公开真实人脸数据样例。",
                        "LFW 共包含 13233 张人脸图片和 5749 个身份标签，适合无约束场景人脸研究。",
                        "本实验展示 9 张 LFW 样例的批量对齐效果，并选取 George_W_Bush_0184.jpg 给出详细矩阵。",
                    ],
                ),
                (
                    "目标模板",
                    [
                        "左眼：(75, 125)，右眼：(125, 125)，鼻尖：(100, 160)。",
                        "左嘴角：(80, 180)，右嘴角：(125, 180)。",
                        "模板满足两眼间距为 50，眼睛到图像上边界距离为 125。",
                    ],
                ),
            ],
        )
        add_data_page(pdf, metadata, detected)
        add_dataset_gallery_page(pdf, metadata)
        add_text_page(
            pdf,
            "算法推导",
            [
                (
                    "变换模型",
                    [
                        "采用 4 自由度相似变换，保留人脸比例，不产生剪切。",
                        "x' = a*x - b*y + tx",
                        "y' = b*x + a*y + ty",
                        "T = [[a, -b, tx], [b, a, ty]]",
                    ],
                ),
                (
                    "求解方法",
                    [
                        "每个关键点提供两个线性方程，5 个关键点共 10 个方程。",
                        "未知数为 a, b, tx, ty，可用最小二乘求解。",
                        "得到 T 后，对图像中每个像素执行逆向采样，生成标准大小的人脸图。",
                    ],
                ),
                (
                    "优点",
                    [
                        "双眼被映射到同一水平线，可消除头部倾斜。",
                        "统一眼距和眼睛到上边界距离，便于后续识别或特征提取。",
                        "使用所有 5 个关键点，比只用双眼更稳定。",
                    ],
                ),
            ],
        )
        add_batch_alignment_page(pdf, metadata)
        add_matrix_page(pdf, transform, detected)
        add_image_page(pdf)

    print(REPORT_PATH)


if __name__ == "__main__":
    main()
