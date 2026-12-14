"""在 VS Code 点击 Run Python File，比较两种模型的公开小球检测结果。"""

from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


IMAGE_SIZE = 1280
CONFIDENCE = 0.15
PREVIEW = Path("local/data/experiments/DEEPSPORT_MANUAL_PREVIEW_20260928")
MODELS = [
    ("coco_1280", Path(__file__).resolve().parents[1] / "yolo11n.pt", 32),
    (
        "arena_cv_1280",
        Path("local/data/experiments/DEEPSPORT_ARENA_CV_PILOT_20260923/"
             "training/yolo11n_1280_adamw_seed42/weights/best.pt"),
        0,
    ),
]


def check_inputs():
    images = list((PREVIEW / "images").glob("*.png"))
    images += list((PREVIEW / "images").glob("*.jpg"))
    assert len(images) == 47, f"需要47张公开原图，实际找到 {len(images)} 张"
    for _, model_path, _ in MODELS:
        assert model_path.is_file(), f"模型文件不存在：{model_path}"


def main():
    check_inputs()
    output = PREVIEW / "predictions" / datetime.now().strftime("vscode_%Y%m%d_%H%M%S_%f")
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"设备：{device}；两种模型均使用 imgsz={IMAGE_SIZE}, conf={CONFIDENCE}", flush=True)
    for name, model_path, class_id in MODELS:
        print(f"开始：{name}", flush=True)
        YOLO(str(model_path)).predict(
            source=str(PREVIEW / "images"), imgsz=IMAGE_SIZE,
            conf=CONFIDENCE, classes=[class_id], device=device,
            save=True, save_txt=True, save_conf=True,
            project=str(output), name=name, exist_ok=False,
        )
    print(f"\n完成！两种模型的带框图片在：\n{output}", flush=True)
    print(f"同名人工标注参考图在：\n{PREVIEW / 'gt_reference'}")


if __name__ == "__main__":
    main()
