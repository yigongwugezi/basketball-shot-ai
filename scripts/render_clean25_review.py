from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def frame_at(capture: cv2.VideoCapture, index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"Could not read frame {index}")
    return frame


def render_source(candidate_file: Path, output: Path) -> list[Path]:
    payload = json.loads(candidate_file.read_text(encoding="utf-8"))
    source, candidates = payload["source"], payload["candidates"][:8]
    capture = cv2.VideoCapture(source["absolute_path"])
    made = []
    for page_number, offset in enumerate(range(0, len(candidates), 4), 1):
        rows = []
        for item in candidates[offset : offset + 4]:
            start, peak, end = item["clip_start_frame"], item["proposal_peak_frame"], item["clip_end_frame"]
            indices = [round(value) for value in np.linspace(start, end, 7)]
            frames = [cv2.resize(frame_at(capture, index), (426, 240), interpolation=cv2.INTER_AREA) for index in indices]
            strip = np.hstack(frames)
            header = np.full((54, strip.shape[1], 3), 245, dtype=np.uint8)
            text = f'{source["source_id"]}  {item["candidate_id"]}  {item["clip_start_time"]:.2f}-{item["clip_end_time"]:.2f}s  peak {item["proposal_peak_time"]:.2f}s'
            cv2.putText(header, text, (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 20), 2, cv2.LINE_AA)
            rows.append(np.vstack((header, strip)))
        page = np.vstack(rows)
        path = output / f'{source["source_id"]}_FIRST8_REVIEW_PAGE{page_number:02d}.png'
        cv2.imwrite(str(path), page)
        made.append(path)
    capture.release()
    return made


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0"))
    args = parser.parse_args()
    output = args.root / "REVIEW_FIRST8"
    output.mkdir(parents=True, exist_ok=True)
    made = []
    for path in sorted((args.root / "MINING").glob("SRC_*/candidates.json"), key=lambda p: str(p).casefold()):
        made.extend(render_source(path, output))
    manifest = {"selection_rule": "EARLIEST_TEMPORALLY_ORDERED_PROPOSALS", "maximum_per_source": 8, "pages": [str(path) for path in made]}
    (output / "REVIEW_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
