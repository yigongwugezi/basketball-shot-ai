"""Stream public VNL event frames from ZIP and cache frozen ResNet-18 features."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from inspect_vnl_zip import RangeReader, URL

ROOT = Path(__file__).parent
OUT = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
SOURCES = ("csv_train", "train", "val", "test")
FRAME_ROOT = "vnl_1.5/frames_224p"


def frame_keys():
    keys = set()
    for source in SOURCES:
        rows = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
        for row in rows:
            for event in row["events"]:
                keys.add(f"{FRAME_ROOT}/{row['video']}/{event['frame']:06d}.jpg")
    return keys


def save(keys, features):
    np.savez_compressed(OUT, keys=np.array(keys), features=np.stack(features).astype(np.float32))


def main():
    expected = frame_keys()
    if OUT.exists():
        previous = np.load(OUT)
        keys = previous["keys"].tolist()
        features = [x for x in previous["features"]]
        assert len(keys) == len(features)
    else:
        keys, features = [], []
    completed = set(keys)
    print("needed", len(expected), "resumed", len(completed), flush=True)

    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    batch, batch_keys = [], []

    def flush():
        if not batch:
            return
        with torch.inference_mode():
            output = model(torch.stack(batch).to(device)).cpu().numpy()
        features.extend(output)
        keys.extend(batch_keys)
        batch.clear()
        batch_keys.clear()

    with zipfile.ZipFile(RangeReader(URL)) as archive:
        by_name = {item.filename: item for item in archive.infolist()}
        missing = expected - by_name.keys()
        if missing:
            raise FileNotFoundError(f"{len(missing)} frame paths absent; examples: {sorted(missing)[:5]}")
        ordered = sorted(expected - completed, key=lambda name: by_name[name].header_offset)
        for i, name in enumerate(ordered, 1):
            raw = archive.read(name)
            with Image.open(io.BytesIO(raw)) as image:
                batch.append(preprocess(image.convert("RGB")))
            batch_keys.append(name)
            if len(batch) == 64:
                flush()
            if i % 500 == 0:
                flush()
                save(keys, features)
                print("extracted", len(keys), "/", len(expected), flush=True)
    flush()
    save(keys, features)
    report = {
        "archive_url": URL,
        "frames": len(keys),
        "expected_frames": len(expected),
        "feature_dim": len(features[0]),
        "device": str(device),
        "feature_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "preprocessing": "398x224 JPEG -> bilinear 224x224 -> ImageNet mean/std; ResNet18 IMAGENET1K_V1 fc=Identity",
    }
    (ROOT / "vnl_event_frame_resnet18_features_2026-09-27.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
