"""Audit frozen public development clips without producing release ground truth."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path('local/reviews/paper_feasibility_20261105')
OUT = BASE / 'audit_20261109'


def adjacent_change(previous, frame):
    exact = np.array_equal(previous, frame)
    a = cv2.resize(previous, (64, 36), interpolation=cv2.INTER_AREA).astype(float)
    b = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(float)
    return exact, float(np.abs(a-b).mean())


def main():
    zero = np.zeros((8, 8, 3), np.uint8)
    assert adjacent_change(zero, zero) == (True, 0.0)
    assert adjacent_change(zero, zero+255) == (False, 255.0)
    records = json.loads((BASE/'annotation_pilot_downloads.json').read_text())
    assert len(records) == 24 and len({r['source'] for r in records}) == 24
    OUT.mkdir(exist_ok=True)
    results, strips = [], []
    for i, record in enumerate(records):
        path = Path(record['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened()
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = set(np.linspace(0, count-1, 8, dtype=int).tolist())
        previous, frames, duplicates, changes, tiles = None, 0, [], [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if previous is not None:
                exact, delta = adjacent_change(previous, frame)
                if exact:
                    duplicates.append(frames)
                changes.append(delta)
            if frames in indices:
                tile = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                header = np.zeros((24, 320, 3), np.uint8)
                cv2.putText(header, f'C{i+1:02d} f{frames}', (5, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
                tiles.append(np.concatenate((header, tile)))
            previous = frame
            frames += 1
        cap.release()
        assert frames == count == record['frames'] and len(tiles) == 8
        sheet = np.concatenate([np.concatenate(tiles[:4], axis=1),
                                np.concatenate(tiles[4:], axis=1)], axis=0)
        assert cv2.imwrite(str(OUT/f'C{i+1:02d}.jpg'), sheet)
        strips.append(sheet)
        results.append(dict(clip_id=f'C{i+1:02d}', source=record['source'],
            sha256=record['sha256'], frames=frames, fps_encoded=record['fps'],
            duration_s=record['duration_s'], exact_adjacent_duplicate_frames=duplicates,
            exact_duplicate_fraction=len(duplicates)/max(1, frames-1),
            frame_change_p50=float(np.median(changes)),
            frame_change_p95=float(np.quantile(changes,.95)),
            largest_changes=[int(x)+1 for x in np.argsort(changes)[-5:][::-1]],
            largest_changes_note='Navigation hints only; not verified camera cuts',
            release_ground_truth=None))
        print(f'C{i+1:02d}: {frames} frames, exact repeats {len(duplicates)}', flush=True)
    for i in range(0,24,4):
        assert cv2.imwrite(str(OUT/f'group_{i//4+1}.jpg'), np.concatenate(strips[i:i+4], axis=0))
    report=dict(status='TECHNICAL_AUDIT_ONLY', script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                clips=results, total_frames=sum(r['frames'] for r in results),
                human_annotation_status='PENDING', model_scores=None)
    (OUT/'technical_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
