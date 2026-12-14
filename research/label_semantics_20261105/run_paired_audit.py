"""Paired rescoring of historical WASB checkpoints; no model inference."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path


KINDS = ('tp', 'tn', 'fp1', 'fp2', 'fn')
MODELS = ('wasb_endpoint_best', 'wasb_midpoint_best')


def classify(pred, truth, tolerance):
    if not int(truth['Visibility']):
        return 'fp2' if pred['visi'] else 'tn'
    if not pred['visi']:
        return 'fn'
    distance = math.dist((pred['x'], pred['y']), (float(truth['X']), float(truth['Y'])))
    assert math.isfinite(distance)
    return 'tp' if distance < tolerance else 'fp1'


def f1(counts):
    # Author convention: localization FP1 enters precision, not recall.
    denominator = 2 * counts['tp'] + counts['fp1'] + counts['fp2'] + counts['fn']
    return 2 * counts['tp'] / denominator if denominator else 0.0


def self_check():
    truth = {'Visibility': '1', 'X': '0', 'Y': '0'}
    assert classify({'visi': 1, 'x': 4, 'y': 0}, truth, 4) == 'fp1'
    assert classify({'visi': 1, 'x': 3.99, 'y': 0}, truth, 4) == 'tp'
    assert classify({'visi': 0}, truth, 4) == 'fn'
    assert classify({'visi': 1}, {'Visibility': '0'}, 4) == 'fp2'
    assert classify({'visi': 0}, {'Visibility': '0'}, 4) == 'tn'
    assert f1(dict(tp=1, tn=0, fp1=1, fp2=0, fn=0)) == 2 / 3
    assert f1(dict.fromkeys(KINDS, 0)) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('labels', type=Path)
    args = parser.parse_args()
    self_check()
    hashes, labels, predictions = {}, {}, {}

    def read(path):
        data = path.read_bytes()
        hashes[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        return data

    for convention in ('midpoint', 'endpoint'):
        labels[convention] = {}
        with zipfile.ZipFile(io.BytesIO(read(args.labels / f'all_csv_{convention}_annotations.zip'))) as archive:
            for name in archive.namelist():
                if not name.endswith('.csv') or name.startswith('__MACOSX/'):
                    continue
                game, _, clip = Path(name).stem.replace('_endpoint_csv_', '_csv_').split('_')
                rows = list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
                indexed = {int(row['Frame']): row for row in rows}
                assert len(indexed) == len(rows), name
                assert (game, clip) not in labels[convention], name
                labels[convention][game, clip] = indexed
    for model in MODELS:
        predictions[model] = {}
        for path in sorted(args.predictions.glob(f'{model}_*.json')):
            game, clip = path.stem.removeprefix(model + '_').split('_')
            raw = json.loads(read(path))
            indexed = {int(frame): pred for frame, pred in raw.items()}
            assert len(indexed) == len(raw)
            predictions[model][game, clip] = indexed
    assert predictions[MODELS[0]] and set(predictions[MODELS[0]]) == set(predictions[MODELS[1]])
    counts = defaultdict(lambda: dict.fromkeys(KINDS, 0))
    frames = missing = 0
    for key, first in predictions[MODELS[0]].items():
        mid, end = (labels[label][key] for label in ('midpoint', 'endpoint'))
        assert set(mid) == set(end) and set(first) <= set(mid), key
        assert set(first) == set(predictions[MODELS[1]][key]), key
        assert all(int(mid[f]['Visibility']) == int(end[f]['Visibility']) for f in mid), key
        missing += len(mid) - len(first)
        frames += len(first)
        for model in MODELS:
            for label in labels:
                for tolerance in (4, 8, 12):
                    for frame, pred in predictions[model][key].items():
                        kind = classify(pred, labels[label][key][frame], tolerance)
                        counts[key[0], model, label, tolerance][kind] += 1
    rows = [dict(game=g, model=m, label=l, tolerance_px=t, **c, f1=f1(c))
            for (g, m, l, t), c in sorted(counts.items())]
    aggregates = []
    for model in MODELS:
        for label in labels:
            for tolerance in (4, 8, 12):
                subset = [r for r in rows if (r['model'], r['label'], r['tolerance_px']) == (model, label, tolerance)]
                pooled = {k: sum(r[k] for r in subset) for k in KINDS}
                aggregates.append(dict(model=model, label=label, tolerance_px=tolerance,
                                       macro_f1=statistics.mean(r['f1'] for r in subset),
                                       pooled_f1=f1(pooled), counts=pooled))
    output = Path(__file__).parent / 'results'
    output.mkdir(exist_ok=True)
    read(Path(__file__))
    result = dict(status='historical paired audit; not independent validation',
                  clips=len(predictions[MODELS[0]]), games=len({k[0] for k in predictions[MODELS[0]]}),
                  frames=frames, unpredicted_label_frames=missing, aggregates=aggregates,
                  input_and_script_sha256=hashes)
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    with (output / 'by_game.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in result.items() if k != 'input_and_script_sha256'}, indent=2))


if __name__ == '__main__':
    main()
