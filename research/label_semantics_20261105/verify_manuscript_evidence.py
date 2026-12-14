"""Recompute manuscript tables from saved per-match evidence, without retraining."""

import hashlib
import json
import math
import statistics
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    root = here.parent
    hashes = {}

    def read(name):
        data = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    results, splits = {}, {}
    for split, name in (
        ('test', 'racketvision_full_test_proxy_shift_2026-09-24.json'),
        ('val', 'racketvision_full_val_proxy_shift_2026-09-28.json'),
    ):
        data = read(name)
        matches = data['matches']
        splits[split] = {(r['sport'], r['match']) for r in matches}
        assert len(splits[split]) == len(matches)
        results[split] = []
        for sport in ('badminton', 'tabletennis', 'tennis'):
            rows = [r for r in matches if r['sport'] == sport]
            for row in rows:
                assert row['paired'] > 0
                for offset in ('0', '1'):
                    score = row['score'][offset]
                    assert math.isclose(score['rate'], score['hits_10px'] / row['paired'])
            results[split].append(dict(
                sport=sport, matches=len(rows), clips=sum(r['clips'] for r in rows),
                paired_points=sum(r['paired'] for r in rows),
                nominal_hit=statistics.mean(r['score']['0']['rate'] for r in rows),
                corrected_hit=statistics.mean(r['score']['1']['rate'] for r in rows),
                nominal_error_px=statistics.mean(r['score']['0']['mean_error_px'] for r in rows),
                corrected_error_px=statistics.mean(r['score']['1']['mean_error_px'] for r in rows),
                hit_improved_matches=sum(r['score']['1']['rate'] > r['score']['0']['rate'] for r in rows),
                distance_improved_matches=sum(r['score']['1']['mean_error_px'] < r['score']['0']['mean_error_px'] for r in rows),
            ))
    assert not splits['test'] & splits['val']
    assert sum(r['paired_points'] for r in results['test']) == 5104
    assert len(splits['test']) == 94 and len(splits['val']) == 124
    assert sum(r['paired_points'] for r in results['val']) == 4758
    transitions = read('racketvision_test_paired_hit_transitions_2026-09-28.json')
    assert sum(transitions['all'].values()) == 5104
    for key in transitions['all']:
        assert transitions['all'][key] == sum(transitions[s][key] for s in ('badminton', 'tabletennis', 'tennis'))
    seeds = []
    for seed, suffix in ((42, '_2026-09-24'), (43, '_seed43_2026-09-28'), (44, '_seed44_2026-09-28')):
        data = read(f'racketvision_cross_model_paired_time_tennis{suffix}.json')
        assert data['mapped_test_windows'] == 9183
        row = dict(seed=seed, models={})
        match_keys = None
        for model in ('crosslstm', 'ball_only'):
            human = data['models'][model]['human']
            row['models'][model] = {}
            for timing in ('nominal', 'corrected'):
                values = human[timing]
                keys = set(values['per_match'])
                if match_keys is None:
                    match_keys = keys
                assert keys == match_keys and len(keys) == 43
                assert sum(v['occurrences'] for v in values['per_match'].values()) == 5341
                score = statistics.mean(v['mean_px'] for v in values['per_match'].values())
                assert math.isclose(score, values['match_macro_px'], abs_tol=1e-10)
                row['models'][model][timing] = score
            a = human['nominal']['per_match']
            b = human['corrected']['per_match']
            assert all(a[k]['occurrences'] == b[k]['occurrences'] for k in a)
        gaps = {timing: row['models']['ball_only'][timing] - row['models']['crosslstm'][timing]
                for timing in ('nominal', 'corrected')}
        assert all(math.isclose(gaps[t], data['comparison']['match_macro_gap_px'][t], abs_tol=1e-10) for t in gaps)
        row['ball_only_minus_crosslstm'] = gaps
        row['aggregate_order_reversal'] = gaps['nominal'] * gaps['corrected'] < 0
        row['local_order_reversals'] = data['comparison']['match_sign_flips']
        seeds.append(row)
    out = dict(status='saved per-match evidence verified; no new inference or training',
               tables=results, transitions=transitions['all'], seed_comparison=seeds,
               test_val_match_overlap=0, evidence_sha256=hashes,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (here / 'results/manuscript_verification.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k not in ('evidence_sha256', 'script_sha256')}, indent=2))


if __name__ == '__main__':
    main()
