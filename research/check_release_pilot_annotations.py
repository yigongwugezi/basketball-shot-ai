"""Check independent reviewer files without converting missing labels to negatives."""
import argparse
import copy
import json
from pathlib import Path

BASE = Path('local/reviews/paper_feasibility_20261105')


def check(payload, expected):
    items = payload['items']
    assert len(items) == len(expected)
    assert {x['clip_id'] for x in items} == set(expected), 'Missing or duplicate clip IDs'
    counts = dict(unreviewed=0, reviewed=0, unobservable=0, positive=0, negative=0,
                  events=0, bounded_intervals=0)
    for item in items:
        spec = expected[item['clip_id']]
        assert item['frame_count'] == spec['frames']
        assert Path(item['video_path']).resolve() == Path(spec['path']).resolve()
        state, shot, events = item['review_status'], item['shot_present'], item['events']
        assert state in {'UNREVIEWED', 'REVIEWED', 'UNOBSERVABLE'}
        if state == 'UNREVIEWED':
            assert shot is None and events is None
            counts['unreviewed'] += 1
            continue
        if state == 'UNOBSERVABLE':
            assert shot is None and events is None and item['unobservable_reason']
            counts['unobservable'] += 1
            continue
        assert type(shot) is bool and isinstance(events, list)
        assert shot == bool(events), 'A reviewed negative must have an empty event list'
        seconds = item['annotation_seconds']
        assert seconds is None or (type(seconds) in (int, float) and seconds >= 0)
        counts['reviewed'] += 1
        counts['positive' if shot else 'negative'] += 1
        for event in events:
            counts['events'] += 1
            assert event['visibility'] in {'visible', 'ambiguous', 'occluded', 'cut', 'offscreen'}
            assert type(event['is_replay']) is bool or event['is_replay'] == 'unknown'
            assert isinstance(event['shooter_description'], str) and event['shooter_description'].strip()
            a, b = event['last_confirmed_contact_frame'], event['first_confirmed_separate_frame']
            for frame in (a, b):
                assert frame is None or (type(frame) is int and 0 <= frame < spec['frames'])
            if a is not None and b is not None:
                assert a < b, 'Last contact must precede first confirmed separation'
                counts['bounded_intervals'] += 1
    return counts


def self_check():
    spec = {'T': dict(frames=10,path='example.mp4')}
    blank = {'items': [dict(clip_id='T',frame_count=10,video_path='example.mp4',
                           review_status='UNREVIEWED',shot_present=None,events=None)]}
    assert check(blank,spec)['negative'] == 0
    negative = copy.deepcopy(blank)
    negative['items'][0].update(review_status='REVIEWED',shot_present=False,events=[],annotation_seconds=1)
    assert check(negative,spec)['negative'] == 1
    positive = copy.deepcopy(negative)
    positive['items'][0].update(shot_present=True,events=[dict(
        shooter_description='white jersey',visibility='visible',is_replay=False,
        last_confirmed_contact_frame=4,first_confirmed_separate_frame=6)])
    assert check(positive,spec)['bounded_intervals'] == 1
    for wrong_end in (4, 10):
        invalid_event = copy.deepcopy(positive)
        invalid_event['items'][0]['events'][0]['first_confirmed_separate_frame'] = wrong_end
        try:
            check(invalid_event,spec)
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid release interval was accepted')
    invalid = copy.deepcopy(blank)
    invalid['items'][0]['events'] = []
    try:
        check(invalid,spec)
    except AssertionError:
        pass
    else:
        raise AssertionError('Unreviewed empty list was silently accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reviewers',nargs='*',type=Path,
                        default=[BASE/'reviewer_a_blank.json',BASE/'reviewer_b_blank.json'])
    args = parser.parse_args()
    self_check()
    rows = json.loads((BASE/'annotation_pilot_downloads.json').read_text())
    expected = {f'C{i+1:02d}':row for i,row in enumerate(rows)}
    output = {str(p):check(json.loads(p.read_text(encoding='utf-8')),expected) for p in args.reviewers}
    print(json.dumps(dict(status='SCHEMA_AND_COMPLETENESS_ONLY',reviewers=output,
                         note='Schema validation does not establish human independence or label correctness. No event matching or model scoring.'),indent=2))


if __name__ == '__main__':
    main()
