"""Unscored execution audit on the 24 frozen public development clips."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('local/reviews/paper_feasibility_20261105')
OUT = BASE / 'inference_20261109'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder):
    result = json.loads((folder/'P_EYE_PRODUCT_V3_RESULT.json').read_text(encoding='utf-8'))
    baseline = json.loads((folder/'a2/FIRST_PASS_X2_X2_2_BASELINE.json').read_text(encoding='utf-8'))
    return dict(method=result['method'], status=result['status'], qualification=result['qualification'],
                strict_release_frame=result['strict_release_frame'],
                baseline_summary=baseline['summary'], pose_summary=baseline['pose'])


def run_one(item):
    i, row = item
    folder = OUT/f'C{i+1:02d}'
    folder.mkdir(exist_ok=True)
    assert sha(Path(row['path'])) == row['sha256']
    record = dict(clip_id=folder.name, source=row['source'], source_sha256=row['sha256'],
                  ground_truth=None, accuracy=None)
    result_path = folder/'P_EYE_PRODUCT_V3_RESULT.json'
    if i == 0 and result_path.is_file():
        manifest = json.loads((folder/'benchmark/canonical_manifest.json').read_text())
        assert manifest['source_video_sha256'] == row['sha256']
        record.update(exit_code=0, reused_initial_smoke=True, wall_seconds=None, **summarize(folder))
    else:
        assert not result_path.exists(), f'Refusing to overwrite completed {folder.name}'
        command = [sys.executable, str(ROOT/'scripts/run_p_eye_product_v3.py'),
                   '--video', row['path'], '--output-dir', str(folder), '--source-sha256', row['sha256']]
        record['command'] = command
        start = time.monotonic()
        with (folder/'console.log').open('w',encoding='utf-8') as log:
            completed = subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        record.update(exit_code=completed.returncode,wall_seconds=time.monotonic()-start)
        if completed.returncode == 0:
            record.update(summarize(folder))
    (folder/'execution_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return record


def main():
    rows = json.loads((BASE/'annotation_pilot_downloads.json').read_text())
    assert len(rows) == 24 and len({r['sha256'] for r in rows}) == 24
    OUT.mkdir(exist_ok=True)
    code = [p for d in ['scripts','backend'] for p in (ROOT/d).rglob('*.py')]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in code}
    versions = {p:importlib.metadata.version(p) for p in ['torch','numpy','opencv-python','ultralytics']}
    metadata = dict(status='RUNNING_UNSCORED_DEVELOPMENT',workers=2,
                    python=sys.version,packages=versions,source_hashes=hashes,
                    external_pose_hints=False,labels_used_for_inference=False,
                    note='Two concurrent jobs: wall times are not a controlled latency benchmark.',clips=[])
    report = OUT/'execution_summary.json'
    def save():
        report.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    save()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_one,item) for item in enumerate(rows)]
        for future in as_completed(futures):
            record = future.result()
            metadata['clips'].append(record)
            metadata['clips'].sort(key=lambda r:r['clip_id'])
            save()
            print(json.dumps({k:record.get(k) for k in ['clip_id','exit_code','status','strict_release_frame','wall_seconds']}),flush=True)
    metadata['source_unchanged'] = hashes == {str(p.relative_to(ROOT)):sha(p) for p in code}
    assert metadata['source_unchanged']
    metadata['status'] = 'COMPLETED_UNSCORED_DEVELOPMENT'
    save()


if __name__ == '__main__':
    main()
