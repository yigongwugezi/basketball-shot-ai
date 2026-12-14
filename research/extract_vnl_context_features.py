"""Extract frozen ResNet18 features at t-2 and t+2 around public VNL events."""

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
OUT = ROOT / "vnl_context_neighbor_features_2026-09-27.npz"
LOCAL_ZIP = Path(r"local/data/public_data/VNL-STES/vnl_1.5_official_2026_09_28.zip")
FRAME_ROOT = "vnl_1.5/frames_224p"
MAX_NEW_PER_RUN = 1000  # ponytail: bounded process; restart if native decoding grows memory.


def event_keys():
    keys = set()
    for source in ("csv_train", "train", "val", "test"):
        rows = json.loads((ROOT / f"vnl_public_{source}.json").read_text(encoding="utf-8"))
        for row in rows:
            for event in row["events"]:
                if source in ("csv_train", "train") and hashlib.sha256(
                    f"{row['video']}:{event['frame']}".encode()
                ).digest()[0] % 3:
                    continue
                for delta in (-2, 2):
                    frame = event["frame"] + delta
                    if frame >= 0:
                        keys.add(f"{FRAME_ROOT}/{row['video']}/{frame:06d}.jpg")
    return keys


def main():
    expected = event_keys()
    if OUT.exists():
        cache = np.load(OUT)
        keys = cache["keys"].tolist()
        features = [row for row in cache["features"]]
        assert len(keys) == len(features) == len(set(keys))
    else:
        keys, features = [], []
    done = set(keys)
    print("needed", len(expected), "resumed", len(done), flush=True)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    batch, names = [], []

    def flush():
        if batch:
            with torch.inference_mode():
                out = model(torch.stack(batch).to(device)).cpu().numpy()
            keys.extend(names)
            features.extend(out)
            batch.clear()
            names.clear()

    source = LOCAL_ZIP if LOCAL_ZIP.exists() and LOCAL_ZIP.stat().st_size == 13024307624 else RangeReader(URL)
    with zipfile.ZipFile(source) as archive:
        members = {item.filename: item for item in archive.infolist()}
        present = sorted((expected - done) & members.keys(), key=lambda name: members[name].header_offset)
        missing = expected - members.keys()
        print("in_archive", len(present), "absent", len(missing), flush=True)
        for index, name in enumerate(present, 1):
            with Image.open(io.BytesIO(archive.read(name))) as image:
                batch.append(preprocess(image.convert("RGB")))
            names.append(name)
            if len(batch) >= 64:
                flush()
            if index % 500 == 0:
                flush()
                np.savez_compressed(OUT, keys=np.array(keys), features=np.stack(features).astype(np.float32))
                print("extracted_required", len(expected & set(keys)), "/", len(expected) - len(missing), flush=True)
            if index >= MAX_NEW_PER_RUN:
                break
    flush()
    np.savez_compressed(OUT, keys=np.array(keys), features=np.stack(features).astype(np.float32))
    report = {
        "archive_url": URL,
        "expected_neighbors": len(expected),
        "missing_neighbors": len(missing),
        "extracted_neighbors": len(expected & set(keys)),
        "cached_extra_neighbors_from_interrupted_full_run": len(set(keys) - expected),
        "complete": expected <= set(keys),
        "feature_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "weights": "ResNet18 IMAGENET1K_V1, fc Identity, 224px bilinear, ImageNet normalization",
        "device": str(device),
    }
    (ROOT / "vnl_context_neighbor_features_2026-09-27.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
