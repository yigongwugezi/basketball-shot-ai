"""Export existing public arena-CV test images and separate GT reference overlays."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from evaluate_deepsport_arena_trained_holdout import sha256


OUT = Path(r'local/data/experiments/DEEPSPORT_MANUAL_PREVIEW_20260928')
SOURCE = Path(r'local/data/experiments/DEEPSPORT_ARENA_CV_PILOT_20260923')


def main():
    assert sha256(SOURCE / 'manifest.json') == '5f07a66743065e5e794f75423a7343ba23d77c818cfe16d1005c3256c0a6797b'
    if OUT.exists():
        raise FileExistsError(OUT)
    records = [r for r in json.loads((SOURCE / 'manifest.json').read_text())['rows']
               if r['pilot_split'] == 'test']
    assert len(records) == 47
    rows = []
    (OUT / 'images').mkdir(parents=True)
    (OUT / 'gt_reference').mkdir()
    for record in records:
        name = record['filename']
        src = SOURCE / 'dataset/images/test' / name
        assert sha256(src) == record['image_sha256']
        shutil.copyfile(src, OUT / 'images' / name)
        data = src.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        center = np.asarray(record['center_xy'])
        if record['visible']:
            xy = tuple(round(float(v)) for v in center)
            cv2.circle(image, xy, 10, (0, 255, 0), 2)
            cv2.drawMarker(image, xy, (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
        cv2.putText(image, 'VISIBLE GT: green center / 10px radius' if record['visible']
                    else 'GT: annotated ball invisible', (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
        assert cv2.imwrite(str(OUT / 'gt_reference' / name), image)
        rows.append({'filename': name, 'key': record['key'], 'visible': bool(record['visible']),
                     'center_xy': center.tolist(), 'image_sha256': hashlib.sha256(data).hexdigest()})
    assert sum(r['visible'] for r in rows) == 41
    (OUT / 'manifest.json').write_text(json.dumps({'source_manifest_sha256': sha256(SOURCE / 'manifest.json'),
        'note': 'Only images/ may be used for inference. gt_reference/ is marked visualization.',
        'rows': rows}, indent=2) + '\n', encoding='utf-8')
    print(f'Exported 47 public images, 41 visible; raw and GT references separate: {OUT}')


if __name__ == '__main__':
    main()
