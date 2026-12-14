from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_geo_v0 import GeoConfig, run_geo_v0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    parser = argparse.ArgumentParser(description='Run P-EYE-GEO V0.1 original-pixel ROI geometry refinement.')
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--x1', type=Path)
    parser.add_argument('--x4', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    benchmark = args.benchmark.resolve()
    manifest_path = benchmark / 'canonical_manifest.json'
    manifest = load(manifest_path)
    x1_path = args.x1.resolve() if args.x1 else benchmark / 'predictions' / 'FIRST_PASS_X1.json'
    x4_path = args.x4.resolve() if args.x4 else benchmark / 'predictions' / 'FIRST_PASS_X4_X4_7.json'
    source = Path(manifest['source_video'])
    if not source.is_file():
        raise FileNotFoundError(source)
    actual_hash = sha256(source)
    expected_hash = str(manifest.get('source_video_sha256') or '')
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError('Source-video SHA256 mismatch')
    x1, x4 = load(x1_path), load(x4_path)
    for name, payload in [('X1', x1), ('X4', x4)]:
        if payload.get('benchmark_id') != manifest.get('benchmark_id'):
            raise RuntimeError(f'{name} benchmark mismatch')
        ph = str(payload.get('source_video_sha256') or '')
        if ph and ph != actual_hash:
            raise RuntimeError(f'{name} source hash mismatch')

    out = run_geo_v0(source, x1, x4, GeoConfig())
    destination = args.output.resolve() if args.output else benchmark / 'predictions' / 'p_eye_geo_v0_1.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'path': str(destination), **out['summary']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
