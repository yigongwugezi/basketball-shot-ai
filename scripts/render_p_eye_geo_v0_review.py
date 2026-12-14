from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    parser = argparse.ArgumentParser(description='Render P-EYE-GEO V0.1 review video.')
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--geo', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    benchmark = args.benchmark.resolve()
    manifest = load(benchmark / 'canonical_manifest.json')
    source = Path(manifest['source_video'])
    geo_path = args.geo.resolve() if args.geo else benchmark / 'predictions' / 'p_eye_geo_v0_1.json'
    geo = load(geo_path)
    by_frame = {int(m['frame_index']): m for m in geo.get('measurements', [])}

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = args.output.resolve() if args.output else benchmark / 'predictions' / 'p_eye_geo_v0_1_review.mp4'
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('Could not open review VideoWriter')

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        m = by_frame.get(idx)
        if m is not None:
            ident = m.get('identity') or {}
            prior = ident.get('x4_center_px') or [None, None]
            if prior[0] is not None:
                cv2.drawMarker(frame, (int(round(prior[0])), int(round(prior[1]))), (160, 160, 160), cv2.MARKER_CROSS, 12, 1)
            center = m.get('center') or {}
            geom = m.get('apparent_geometry') or {}
            if center.get('status') == 'AVAILABLE':
                cx, cy = float(center['x_px']), float(center['y_px'])
                cv2.circle(frame, (int(round(cx)), int(round(cy))), 2, (0, 255, 0), -1)
                if geom.get('diameter_status') == 'AVAILABLE':
                    radius = max(1, int(round(float(geom['minor_axis_px']) / 2.0)))
                    cv2.circle(frame, (int(round(cx)), int(round(cy))), radius, (0, 255, 0), 1)
                    label = f"GEO OK d={float(geom['minor_axis_px']):.2f}px +/-{float(geom['minor_axis_uncertainty_px_1sigma_proxy']):.2f}"
                else:
                    label = 'GEO CENTER ONLY / DIAMETER ABSTAIN'
            else:
                label = 'GEO ABSTAIN'
            cv2.putText(frame, f'f{idx} {label}', (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if m.get('status') == 'AVAILABLE' else (0, 180, 255), 2, cv2.LINE_AA)
            flags = ','.join(m.get('quality_flags') or [])
            if flags:
                cv2.putText(frame, flags[:110], (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 180, 255), 1, cv2.LINE_AA)
        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    print(output)


if __name__ == '__main__':
    main()
