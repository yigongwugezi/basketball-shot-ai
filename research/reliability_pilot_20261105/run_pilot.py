"""Read-only current-gate replay on historical development caches; no inference."""
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('local/reviews/eye_ablation_20261012')
OUT = Path(__file__).resolve().parent / 'results'
NEGATIVES = {'NXT_004', 'NXT_005', 'P12_009', 'P12_012'}
BOUNDARIES = {'L01': [42, 44], 'L02': [38, 39], 'L03': [39, 41], 'L04': [63, 64]}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_cases(rows):
    assert len({r['case'] for r in rows}) == len(rows), 'duplicate case ID'


def metrics(rows, arm):
    unique_cases(rows)
    accepted = [r for r in rows if r['accepted'][arm]]
    wrong = sum(not r['positive'] for r in accepted)
    positives = sum(r['positive'] for r in rows)
    return dict(n=len(rows), positive_n=positives, negative_n=len(rows)-positives,
                accepted=len(accepted), positive_accepted=len(accepted)-wrong,
                negative_accepted=wrong, coverage=len(accepted)/len(rows),
                conditional_nonshot_error=wrong/len(accepted) if accepted else None,
                wrong_output_per_input=wrong/len(rows))


def timing(row, accepted):
    gt = BOUNDARIES.get(row['case'])
    if gt is None:
        return None
    epoch = row['epoch']
    passed = bool(accepted and epoch and min(epoch) <= gt[0]
                  and max(epoch) >= gt[1] and max(epoch)-min(epoch) <= 3)
    strict = row['strict']
    distance = max(gt[0]-strict, 0, strict-gt[1]) if accepted else None
    return dict(gt=gt, accepted=accepted, interval_pass=passed,
                strict_distance_frames=distance)


def self_check():
    rows = [dict(case='a', positive=True, accepted={'x': False}),
            dict(case='b', positive=False, accepted={'x': False})]
    assert metrics(rows, 'x')['conditional_nonshot_error'] is None
    rows[1]['accepted']['x'] = True
    m = metrics(rows, 'x')
    assert (m['coverage'], m['conditional_nonshot_error'], m['wrong_output_per_input']) == (.5, 1, .5)
    assert timing(dict(case='L02', epoch=[37, 39], strict=39), True)['interval_pass']
    assert not timing(dict(case='L02', epoch=[35, 39], strict=39), True)['interval_pass']
    assert timing(dict(case='L02', epoch=[], strict=None), False)['strict_distance_frames'] is None
    try:
        unique_cases(rows + rows)
    except AssertionError:
        pass
    else:
        raise AssertionError('duplicate check did not fail')


def main():
    self_check()
    sys.path.insert(0, str(ROOT))
    # Import the product entry point first: its torch import establishes Windows DLL order.
    from scripts.run_p_eye_product_v3 import shot_action_gate
    from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
    from backend.p_eye_release_bridge import PROVISIONAL_MINIMUM_SUPPORT_SECONDS

    cases = sorted(p for p in (BASE / 'runs').iterdir() if p.is_dir())
    assert len(cases) == 19 and NEGATIVES <= {p.name for p in cases}
    names = ('a2/FIRST_PASS_X2_3_A2_IDENTITY.json', 'a2/FIRST_PASS_X2_X2_2.json', 'P_EYE_PRODUCT_POSE.json')
    inputs = [p / 'full' / name for p in cases for name in names]
    inputs += [BASE / 'run_experiment.py', BASE / 'RESULTS.json', BASE / 'SUMMARY.json']
    code = list((ROOT / 'backend').rglob('*.py')) + list((ROOT / 'scripts').rglob('*.py'))
    code += [Path(__file__), Path(__file__).with_name('PROTOCOL.md')]
    before = {str(p): sha(p) for p in inputs + code}
    rows = []
    for folder in cases:
        identity, release, poses = [load(folder / 'full' / name) for name in names]
        hashes = [d['source_video_sha256'] for d in (identity, release, poses)]
        assert len(set(hashes)) == 1, f'{folder.name}: mismatched videos'
        strict = release['summary'].get('strict_release_frame')
        epoch = release['summary'].get('release_epoch_frames') or []
        fps = float(release['human_ball_release'].get('fps') or 30)
        post = sorted((p for p in identity['track'] if strict is not None and p['frame_index'] > strict), key=lambda p: p['frame_index'])
        stamp = lambda p: float(p.get('timestamp') or p['frame_index']/fps)
        early = [p for p in post if stamp(p)-stamp(post[0]) <= PROVISIONAL_MINIMUM_SUPPORT_SECONDS+1e-9
                 and str(p.get('observation_type', '')).startswith('OBSERVED')]
        confidence = mean(float(p.get('raw_confidence') or 0) for p in early) if early else None
        assert confidence is None or math.isfinite(confidence)
        flight = tf_gate(identity, release)
        body = shot_action_gate(identity, release, poses['frames'], flight)
        accepted = dict(raw_candidate=strict is not None,
                        confidence_0_50=strict is not None and confidence is not None and confidence >= .5,
                        flight_gate=flight['status'] == 'AVAILABLE',
                        flight_and_body_gate=body['status'] == 'AVAILABLE')
        row = dict(case=folder.name, positive=folder.name not in NEGATIVES,
                   video_sha256=hashes[0], strict=strict, epoch=epoch, confidence=confidence,
                   accepted=accepted, flight=flight, body=body)
        row['timing'] = {arm: timing(row, accept) for arm, accept in accepted.items()}
        rows.append(row)

    arms = {arm: metrics(rows, arm) for arm in rows[0]['accepted']}
    for arm, result in arms.items():
        subset = [r['timing'][arm] for r in rows if r['timing'][arm] is not None]
        distances = [r['strict_distance_frames'] for r in subset if r['accepted']]
        result['timing_subset'] = dict(n=len(subset), accepted=len(distances),
                                      interval_pass=sum(r['interval_pass'] for r in subset),
                                      mean_strict_distance_frames=mean(distances) if distances else None)
    curve = []
    thresholds = sorted({r['confidence'] for r in rows if r['confidence'] is not None}) + [None]
    for threshold in thresholds:
        temporary = [dict(r, accepted={'sweep': threshold is not None and r['strict'] is not None
                                     and r['confidence'] is not None and r['confidence'] >= threshold}) for r in rows]
        curve.append(dict(threshold=threshold, **metrics(temporary, 'sweep')))
    target = arms['flight_and_body_gate']['accepted']
    summary = dict(scope='EXPLORATORY_DEVELOPMENT_CACHE_REPLAY_NOT_CURRENT_END_TO_END',
                   arms=arms, confidence_sweep=curve,
                   same_coverage_confidence_points=[p for p in curve if p['accepted'] == target],
                   unique_video_hashes=len({r['video_sha256'] for r in rows}),
                   session_independence_verified=False)
    after = {p: sha(Path(p)) for p in before}
    assert before == after, 'source or input changed during replay'
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                    platform=platform.platform(), executable=sys.executable,
                    git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    hashes=before, inputs_and_code_unchanged=True, self_check='passed',
                    runtime_support_seconds=PROVISIONAL_MINIMUM_SUPPORT_SECONDS)
    OUT.mkdir(exist_ok=True)
    for name, value in [('records', rows), ('summary', summary), ('manifest', manifest)]:
        (OUT / f'{name}.json').write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (OUT / 'records.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['case','positive','strict','confidence',*arms,'flight_reason','body_reason'])
        for r in rows:
            writer.writerow([r['case'],r['positive'],r['strict'],r['confidence'],*r['accepted'].values(),r['flight']['reason'],r['body']['reason']])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
