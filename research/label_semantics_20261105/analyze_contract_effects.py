"""Describe label-induced hit changes; historical data, no new model claims."""

import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from run_paired_audit import MODELS, classify, self_check

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit_blurball_dual_labels import read_csv


def distance_group(distance):
    if distance <= 0.01:
        return 'nearly_same_le_0.01px'
    if distance < 4:
        return 'shift_lt_4px'
    return 'shift_4_to_lt_8px' if distance < 8 else 'shift_ge_8px'


def main():
    self_check()
    assert [distance_group(v) for v in (0, 0.01, 3.999, 4, 7.999, 8)] == [
        'nearly_same_le_0.01px', 'nearly_same_le_0.01px', 'shift_lt_4px',
        'shift_4_to_lt_8px', 'shift_4_to_lt_8px', 'shift_ge_8px']
    here = Path(__file__).resolve().parent
    summary = json.loads((here / 'results/summary.json').read_text())
    inputs = summary['input_and_script_sha256']
    source_paths = [Path(p) for p in inputs if p.endswith(('.json', '.zip'))]
    for path in source_paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == inputs[str(path)], path
    old_manifest = json.loads((here.parent / 'blurball_prediction_manifest_2026-09-28.json').read_text())
    hashes_by_name = {Path(p).name: h for p, h in inputs.items()}
    assert all(hashes_by_name[r['name']].lower() == r['sha256'].lower()
               for r in old_manifest['prediction_files'])
    label_paths = {k: next(p for p in source_paths if p.name == f'all_csv_{k}_annotations.zip')
                   for k in ('midpoint', 'endpoint')}
    rows = defaultdict(Counter)
    geometry, overall = Counter(), defaultdict(Counter)
    with zipfile.ZipFile(label_paths['midpoint']) as midzip, zipfile.ZipFile(label_paths['endpoint']) as endzip:
        for path in sorted(p for p in source_paths if p.suffix == '.json'):
            model = next(m for m in MODELS if path.name.startswith(m + '_'))
            game, clip = path.stem.removeprefix(model + '_').split('_')
            mid = read_csv(midzip, f'all_csv_annotations/{game}_csv_{clip}.csv')
            end = read_csv(endzip, f'all_csv_endpoint_annotations/{game}_endpoint_csv_{clip}.csv')
            assert set(mid) == set(end)
            pred = json.loads(path.read_text())
            for frame_text, prediction in pred.items():
                frame = int(frame_text)
                assert int(mid[frame]['Visibility']) == int(end[frame]['Visibility'])
                if not int(mid[frame]['Visibility']):
                    overall[model]['invisible_frames'] += 1
                    continue
                a, b = mid[frame], end[frame]
                distance = math.dist((float(a['X']), float(a['Y'])), (float(b['X']), float(b['Y'])))
                assert math.isfinite(distance)
                group = distance_group(distance)
                own, other = (b, a) if model == MODELS[0] else (a, b)
                own_hit = classify(prediction, own, 4) == 'tp'
                other_hit = classify(prediction, other, 4) == 'tp'
                state = ('both_hit' if other_hit else 'own_hit_lost') if own_hit else (
                    'other_hit_gained' if other_hit else 'neither_hit')
                if distance >= 8:
                    assert not (own_hit and other_hit), (path, frame)
                row = rows[game, model, group]
                row['visible_frames'] += 1
                row[state] += 1
                row['missing_prediction'] += int(not prediction['visi'])
                overall[model][state] += 1
                overall[model]['visible_frames'] += 1
                if model == MODELS[0]:
                    geometry[group] += 1
    fields = ['game', 'model', 'label_shift_group', 'visible_frames', 'both_hit',
              'own_hit_lost', 'other_hit_gained', 'neither_hit', 'missing_prediction']
    records = [dict(game=g, model=m, label_shift_group=b,
                    **{k: counts[k] for k in fields[3:]}) for (g, m, b), counts in sorted(rows.items())]
    for row in records:
        assert row['visible_frames'] == sum(row[k] for k in fields[4:8])
    baseline = list(csv.DictReader((here / 'results/by_game.csv').open()))
    legacy_cells = 0
    selection = []
    for model in MODELS:
        old = json.loads((here.parent / f'blurball_cross_convention_{model}_2026-09-28.json').read_text())
        for row in baseline:
            if row['model'] == model and row['tolerance_px'] == '4':
                before = old['by_game'][row['game']][row['label']]
                assert all(int(row[k]) == before[k.upper()] for k in ('tp', 'tn', 'fp1', 'fp2', 'fn'))
                assert abs(float(row['f1']) - before['F1']) < 1e-12
                legacy_cells += 1
    for label in label_paths:
        for tolerance in (4, 8, 12):
            subset = {r['model']: r for r in summary['aggregates']
                      if r['label'] == label and r['tolerance_px'] == tolerance}
            delta = {metric: subset[MODELS[1]][metric] - subset[MODELS[0]][metric]
                     for metric in ('macro_f1', 'pooled_f1')}
            selection.append(dict(label=label, tolerance_px=tolerance, **delta,
                                  aggregation_reverses=delta['macro_f1'] * delta['pooled_f1'] < 0))
    with (here / 'results/contract_effects_by_game.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    result = dict(status='exploratory diagnosis of historical predictions', geometry=geometry,
                  overall=dict(overall), aggregation_checks=selection,
                  historical_prediction_hash_matches=len(old_manifest['prediction_files']),
                  historical_score_cell_matches=legacy_cells, new_independent_predictions=0,
                  baseline_summary_sha256=hashlib.sha256((here / 'results/summary.json').read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (here / 'results/contract_effects.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
