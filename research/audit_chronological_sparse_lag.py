"""Earlier public human anchors choose a lag; later anchors measure its consequence."""
import json
from collections import defaultdict
from pathlib import Path

from audit_sparse_lag_baseline import SHIFTS, anchors, spaced


def choose(rows, budget):
    scores = [sum(row[2][j] for row in rows[:budget]) for j in range(3)]
    winners = [j for j, value in enumerate(scores) if value == max(scores)]
    return winners[0] if len(winners) == 1 else None


def main():
    assert choose([(0, 0, (0, 0, 1))] * 2, 2) == 2
    assert choose([(0, 0, (1, 1, 0))] * 2, 2) is None
    selected = {}
    for key, rows in anchors().items():
        clips = defaultdict(list)
        for row in spaced(rows):
            clips[row[0]].append(row)
        eligible = [v for v in clips.values() if len(v) >= 9]
        if eligible:
            selected[key] = sorted(eligible, key=lambda v: (-len(v), str(v[0][0])))[0]
    results = {}
    for source in ('RacketVision', 'TrackNetV3'):
        expected = 1 if source == 'RacketVision' else 0
        results[source] = {}
        for budget in (2, 4, 8):
            records = []
            for (origin, sport, match), rows in sorted(selected.items()):
                if origin != source:
                    continue
                winner = choose(rows, budget)
                held = [r for r in rows if r[1] >= rows[budget - 1][1] + 8]
                assert held and all(r not in rows[:budget] for r in held)
                index = 1 if winner is None else winner
                delta = sum(r[2][index] - r[2][1] for r in held) / len(held)
                records.append({'sport': sport, 'match': match, 'clip': str(rows[0][0]),
                                'chosen_shift': None if winner is None else SHIFTS[winner],
                                'outcome': 'abstain' if winner is None else
                                           ('right' if SHIFTS[winner] == expected else 'wrong'),
                                'calibration_end_frame': rows[budget-1][1],
                                'heldout_points': len(held), 'heldout_hit_delta': delta})
            accepted = [r for r in records if r['outcome'] != 'abstain']
            results[source][str(budget)] = {
                'matches': len(records),
                **{k: sum(r['outcome'] == k for r in records) for k in ('right','wrong','abstain')},
                'match_mean_delta_all': sum(r['heldout_hit_delta'] for r in records)/len(records),
                'match_mean_delta_accepted': sum(r['heldout_hit_delta'] for r in accepted)/len(accepted)
                                             if accepted else None,
                'per_match': records}
    out = Path(__file__).with_name('chronological_sparse_lag_2026-09-28.json')
    out.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({s: {b: {k:v for k,v in d.items() if k != 'per_match'}
                         for b,d in ds.items()} for s,ds in results.items()}, indent=2))


if __name__ == '__main__':
    main()
