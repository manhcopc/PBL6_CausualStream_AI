"""Chuẩn bị, kiểm tra cấu trúc và khóa phiên bản nhãn do con người duyệt."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import json
import math
from pathlib import Path
import shutil
import sys

from .extract_anet import sha256, step_grid

EVENT_FIELDS = ['video_id', 'event_id', 'start', 'end', 'description']
STEP_FIELDS = ['video_id', 'step_timestamp', 'action', 'reference_event_id', 'note']
ACTIONS = {'WAIT', 'EMIT'}
PACKAGE_FILES = ('events.csv', 'steps.csv', 'review.json', 'source_manifest.json', 'split_manifest.json', 'package.json')


def read_json(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f'Duplicate JSON key: {key}')
            value[key] = item
        return value
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def finite(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a timestamp')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Timestamp must be finite')
    return result


def checked_prior_version(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory/'manifest.json')
    if manifest.get('schema_version') not in (1, 2) or manifest.get('status') != 'FROZEN':
        raise ValueError('Expected frozen prior label version 1 or 2')
    for name in (*PACKAGE_FILES, 'report.json', 'report.md'):
        if sha256(directory/name) != manifest['files'].get(name):
            raise ValueError(f'Prior label hash mismatch: {name}')
    return manifest


def prepare(draft_dir, split_manifest, output_dir, from_version=None):
    draft_dir, output_dir = Path(draft_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    inputs = {name: (draft_dir/name).resolve() for name in ('events_draft.csv', 'steps_draft.csv', 'manifest.json')}
    inputs['split_manifest.json'] = Path(split_manifest).resolve()
    origins = {name: dict(path=str(path), sha256=sha256(path)) for name, path in inputs.items()}
    source, split = read_json(inputs['manifest.json']), read_json(inputs['split_manifest.json'])
    if not isinstance(source, dict) or not isinstance(split, dict):
        raise ValueError('Invalid source/split manifest')
    prior_review = {}
    prior = None
    if from_version is not None:
        prior = Path(from_version).resolve()
        checked_prior_version(prior)
        if (sha256(prior/'source_manifest.json') != sha256(inputs['manifest.json'])
                or sha256(prior/'split_manifest.json') != sha256(inputs['split_manifest.json'])):
            raise ValueError('Prior labels have different source/split provenance')
        prior_review = read_json(prior/'review.json')
        origins['prior_manifest'] = dict(path=str(prior/'manifest.json'), sha256=sha256(prior/'manifest.json'))
    output_dir.mkdir(parents=True)
    for source_name, target in [('events_draft.csv', 'events.csv'), ('steps_draft.csv', 'steps.csv'),
                                ('manifest.json', 'source_manifest.json'), ('split_manifest.json', 'split_manifest.json')]:
        shutil.copyfile(inputs[source_name], output_dir/target)
    if prior is not None:
        shutil.copyfile(prior/'events.csv', output_dir/'events.csv')
    with (output_dir/'steps.csv').open(encoding='utf-8-sig', newline='') as handle:
        steps = list(csv.DictReader(handle))
    with (output_dir/'steps.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=STEP_FIELDS)
        writer.writeheader()
        for row in steps:
            row.update(action='', reference_event_id='', note='DRAFT_UNVERIFIED')
            writer.writerow(row)
    write_json(output_dir/'package.json', dict(schema_version=2, origins=origins))
    write_json(output_dir/'review.json', dict(schema_version=2, label_version='', annotator='',
        annotated_on='', reviewer='', reviewed_on='', review_method='',
        event_decisions=prior_review.get('event_decisions', []),
        discarded_sources=prior_review.get('discarded_sources', []), excluded_steps=[]))
    report = validate(output_dir)
    write_report(output_dir, report)
    return report


def validate(work_dir):
    work = Path(work_dir)
    issues = []
    stats = {}

    def issue(code, file, line=None, video_id=None, message='', **extra):
        issues.append(dict(code=code, file=file, line=line, video_id=video_id, message=message, **extra))

    def load(name):
        try:
            value = read_json(work/name)
            if not isinstance(value, dict):
                raise ValueError('Expected JSON object')
            return value
        except (OSError, ValueError, TypeError) as exc:
            issue('json', name, message=str(exc))
            return {}

    source, split, package, review = (load(name) for name in
        ('source_manifest.json', 'split_manifest.json', 'package.json', 'review.json'))
    try:
        if package['schema_version'] != 2:
            raise ValueError('Unsupported package schema')
        for key in ('events_draft.csv', 'steps_draft.csv', 'manifest.json', 'split_manifest.json'):
            origin = package['origins'][key]
            if sha256(origin['path']) != origin['sha256']:
                raise ValueError(f'Original input hash changed: {key}')
        for filename, key in [('source_manifest.json', 'manifest.json'), ('split_manifest.json', 'split_manifest.json')]:
            if sha256(work/filename) != package['origins'][key]['sha256']:
                raise ValueError(f'Copied manifest hash changed: {filename}')
        if 'prior_manifest' in package['origins']:
            origin = package['origins']['prior_manifest']
            if sha256(origin['path']) != origin['sha256']:
                raise ValueError('Prior manifest hash changed')
            checked_prior_version(Path(origin['path']).parent)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        issue('provenance', 'package.json', message=str(exc))

    videos, source_events = {}, set()
    try:
        locked = {v['video_id']: v for v in split['videos']}
        if len(locked) != len(split['videos']) or not locked:
            raise ValueError('Empty/duplicate split video IDs')
        for v in source['videos']:
            vid = v['video_id']
            if not text(vid) or vid in videos or vid not in locked:
                raise ValueError('Unknown/duplicate source video ID')
            if v['split'] not in ('calibration', 'test') or any(v[k] != locked[vid][k] for k in ('sha256', 'split')):
                raise ValueError(f'Video hash/split mismatch: {vid}')
            if not isinstance(v['sha256'], str) or len(v['sha256']) != 64:
                raise ValueError('Invalid SHA-256')
            duration = finite(v['duration_seconds'])
            if duration <= 0:
                raise ValueError('Invalid video duration')
            videos[vid] = duration
            stats[vid] = dict(events=0, steps=0, unassigned_steps=0, excluded_steps=0, overlap_pairs=0)
        if set(videos) != set(locked):
            raise ValueError('Source and split video sets differ')
        for e in source['events']:
            key = (e['video_id'], e['event_id'])
            if key[0] not in videos or not text(key[1]) or key in source_events:
                raise ValueError('Invalid/duplicate source event')
            if (e['source_file'] not in source['source_sha256'] or type(e['source_index']) is not int
                    or e['source_index'] < 0):
                raise ValueError('Invalid annotation provenance')
            source_events.add(key)
    except (KeyError, TypeError, ValueError) as exc:
        issue('provenance', 'source_manifest.json', message=str(exc))

    def rows(name, fields):
        result = []
        try:
            with (work/name).open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != fields:
                    issue('header', name, 1, message=f'Expected columns: {fields}')
                    return []
                for row in reader:
                    line = reader.line_num
                    if None in row or any(v is None for v in row.values()):
                        issue('row', name, line, message='Missing/extra CSV cells')
                        continue
                    vid = row['video_id']
                    if vid not in videos:
                        issue('video', name, line, vid, 'Unknown video ID')
                        continue
                    result.append((line, row))
        except (OSError, csv.Error, UnicodeError) as exc:
            issue('csv', name, message=str(exc))
        return result

    event_keys, intervals = set(), defaultdict(list)
    for line, row in rows('events.csv', EVENT_FIELDS):
        vid, eid = row['video_id'], row['event_id']
        stats[vid]['events'] += 1
        key = (vid, eid)
        if not text(eid) or key in event_keys:
            issue('event_id', 'events.csv', line, vid, 'Empty/duplicate event ID')
        event_keys.add(key)
        if not text(row['description']) or len(row['description']) > 500:
            issue('description', 'events.csv', line, vid, 'Description must contain 1–500 characters')
        try:
            start, end = finite(row['start']), finite(row['end'])
            if start < end:
                intervals[vid].append((start, end, line, eid))
            if not 0 <= start < end <= videos[vid]:
                raise ValueError('Expected 0 <= start < end <= video duration')
        except (ValueError, TypeError) as exc:
            issue('interval', 'events.csv', line, vid, str(exc))
    for vid, items in intervals.items():
        ordered = sorted(items)
        for i, a in enumerate(ordered):
            for b in ordered[i+1:]:
                if b[0] >= a[1]:
                    break
                stats[vid]['overlap_pairs'] += 1
                issue('overlap', 'events.csv', a[2], vid, f'{a[3]} overlaps {b[3]}', other_line=b[2])

    def grid_key(row):
        vid = row['video_id']
        timestamp = finite(row['step_timestamp'])
        if vid not in videos or not 0 <= timestamp <= videos[vid] or timestamp * 2 != int(timestamp * 2):
            raise ValueError('Unknown video or timestamp outside 0.5s grid/video')
        return vid, timestamp

    step_counts = Counter()
    for line, row in rows('steps.csv', STEP_FIELDS):
        vid = row['video_id']
        stats[vid]['steps'] += 1
        if row['action'] not in ACTIONS:
            stats[vid]['unassigned_steps'] += 1
            issue('action', 'steps.csv', line, vid, 'Action is empty or invalid')
        if 'DRAFT_UNVERIFIED' in row['note']:
            issue('draft', 'steps.csv', line, vid, 'Step is still DRAFT_UNVERIFIED')
        try:
            key = grid_key(row)
            step_counts[key] += 1
            if step_counts[key] > 1:
                issue('step_duplicate', 'steps.csv', line, vid, 'Duplicate step timestamp')
        except (ValueError, TypeError) as exc:
            issue('step_timestamp', 'steps.csv', line, vid, str(exc))

    try:
        if review['schema_version'] != 2:
            raise ValueError('Unsupported review schema')
        if any(not text(review.get(k)) for k in ('label_version', 'annotator', 'reviewer', 'annotated_on', 'reviewed_on')):
            raise ValueError('Complete label version, author/reviewer and dates are required')
        if date.fromisoformat(review['reviewed_on']) < date.fromisoformat(review['annotated_on']):
            raise ValueError('Review date precedes annotation date')
        method = review['review_method']
        same_person = review['annotator'].strip().casefold() == review['reviewer'].strip().casefold()
        if method not in ('second_person', 'separate_pass') or (method == 'second_person' and same_person) or (method == 'separate_pass' and not same_person):
            raise ValueError('Review method must match reviewer identity')
    except (KeyError, ValueError, TypeError) as exc:
        issue('review', 'review.json', message=str(exc))

    def entries(name):
        value = review.get(name)
        if not isinstance(value, list) or any(not isinstance(e, dict) for e in value):
            issue('review', 'review.json', message=f'{name} must be an array of objects')
            return []
        return value

    traced, mapped = Counter(), Counter()
    for index, entry in enumerate(entries('event_decisions')):
        try:
            key = (entry['video_id'], entry['event_id'])
            sources, decision = entry['source_event_ids'], entry['decision']
            if key not in event_keys or not isinstance(sources, list) or any(not text(s) for s in sources):
                raise ValueError('Unknown target or invalid source IDs')
            if len(set(sources)) != len(sources) or not text(entry.get('reason')):
                raise ValueError('Duplicate source IDs or missing reason')
            if decision not in ('keep', 'edit', 'split', 'merge', 'new'):
                raise ValueError('Unknown decision')
            if ((decision == 'new' and sources) or (decision != 'new' and not sources)
                    or (decision == 'merge' and len(sources) < 2)
                    or (decision in ('keep', 'edit', 'split') and len(sources) != 1)):
                raise ValueError('Decision/source cardinality mismatch')
            for source_id in sources:
                if (key[0], source_id) not in source_events:
                    raise ValueError('Unknown source event in this video')
            traced[key] += 1
            for source_id in sources:
                mapped[(key[0], source_id)] += 1
        except (KeyError, TypeError, ValueError) as exc:
            issue('event_trace', 'review.json', video_id=entry.get('video_id'), message=str(exc), location=f'event_decisions[{index}]')
    for key in sorted(event_keys):
        if traced[key] != 1:
            issue('event_trace', 'review.json', video_id=key[0], message=f'{key[1]} requires exactly one valid decision')
    discarded = Counter()
    for index, entry in enumerate(entries('discarded_sources')):
        try:
            key = (entry['video_id'], entry['source_event_id'])
            if key not in source_events or not text(entry.get('reason')):
                raise ValueError('Unknown discarded source or missing reason')
            discarded[key] += 1
        except (KeyError, TypeError, ValueError) as exc:
            issue('event_trace', 'review.json', video_id=entry.get('video_id'), message=str(exc), location=f'discarded_sources[{index}]')
    for key in sorted(source_events):
        if not (mapped[key] > 0 and discarded[key] == 0 or mapped[key] == 0 and discarded[key] == 1):
            issue('event_trace', 'review.json', video_id=key[0], message=f'{key[1]} must be mapped or discarded, exclusively')

    excluded = Counter()
    for index, entry in enumerate(entries('excluded_steps')):
        try:
            key = grid_key(entry)
            if not text(entry.get('reason')):
                raise ValueError('Missing exclusion reason')
            excluded[key] += 1
            stats[key[0]]['excluded_steps'] += 1
        except (KeyError, TypeError, ValueError) as exc:
            issue('exclusion', 'review.json', video_id=entry.get('video_id'), message=str(exc), location=f'excluded_steps[{index}]')
    for vid, duration in videos.items():
        for timestamp in step_grid(duration):
            if step_counts[(vid, timestamp)] + excluded[(vid, timestamp)] != 1:
                issue('step_coverage', 'steps.csv', video_id=vid,
                      message=f'{timestamp}: require exactly one labeled step or exclusion', step_timestamp=timestamp)
    hashes = {name: sha256(work/name) for name in PACKAGE_FILES if (work/name).is_file()}
    return dict(valid=not issues, semantic_verification=False, issue_count=len(issues),
                videos=stats, issues=issues, input_sha256=hashes)


def write_report(directory, report):
    directory = Path(directory)
    if (directory/'report.json').exists() or (directory/'report.md').exists():
        raise FileExistsError('Report already exists; choose a new output directory')
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/'report.json', report)
    lines = ['# Báo cáo cấu trúc nhãn', '',
             'Báo cáo này không xác nhận tính đúng ngữ nghĩa hoặc thay thế duyệt của con người.', '',
             f"Số lỗi chặn khóa: {report['issue_count']}", '',
             '| Video | Events | Steps | Chưa gán | Loại | Cặp overlap |', '|---|---:|---:|---:|---:|---:|']
    for vid, s in report['videos'].items():
        lines.append(f"| {vid} | {s['events']} | {s['steps']} | {s['unassigned_steps']} | {s['excluded_steps']} | {s['overlap_pairs']} |")
    lines += ['', '| File | Dòng/vị trí | Video | Mã | Chi tiết |', '|---|---|---|---|---|']
    for i in report['issues']:
        cells = [i['file'], i['line'] or i.get('location', ''), i['video_id'] or '', i['code'], i['message']]
        lines.append('| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in cells) + ' |')
    with (directory/'report.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines)+'\n')


def freeze(work_dir, output_dir):
    work, output = Path(work_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    report = validate(work)
    if not report['valid']:
        raise ValueError(f"Cannot freeze: {report['issue_count']} blocking issues; run validate")
    review, source = read_json(work/'review.json'), read_json(work/'source_manifest.json')
    output.mkdir(parents=True)
    for name in PACKAGE_FILES:
        shutil.copyfile(work/name, output/name)
        if sha256(output/name) != report['input_sha256'][name]:
            raise ValueError('Input changed while freezing; incomplete output has no manifest')
    write_report(output, report)
    manifest = dict(schema_version=2, status='FROZEN', label_version=review['label_version'],
                    videos=source['videos'], source_sha256=source['source_sha256'],
                    files={name: sha256(output/name) for name in (*PACKAGE_FILES, 'report.json', 'report.md')},
                    semantic_verification='human_declared_not_machine_verified')
    # Ghi manifest cuối cùng: thư mục thiếu manifest không phải phiên bản khóa thành công.
    write_json(output/'manifest.json', manifest)
    return manifest


def verify_label_manifest(path, events, steps, label_version, video_id):
    manifest = read_json(path)
    if manifest.get('schema_version') != 2 or manifest.get('status') != 'FROZEN':
        raise ValueError('Expected a frozen label schema version 2 manifest (WAIT/EMIT); legacy labels require a new review')
    if manifest.get('label_version') != label_version:
        raise ValueError('Label version does not match frozen manifest')
    if video_id not in {v['video_id'] for v in manifest['videos']}:
        raise ValueError('Video is not in frozen label manifest')
    for name, file in [('events.csv', events), ('steps.csv', steps)]:
        if sha256(file) != manifest['files'].get(name):
            raise ValueError(f'Label hash mismatch: {name}')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--draft-dir', type=Path, default=Path('data/labels_draft'))
    prep.add_argument('--split-manifest', type=Path, default=Path('data/split-manifest.json'))
    prep.add_argument('--output-dir', type=Path, required=True)
    prep.add_argument('--from-version', type=Path, help='Copy prior frozen events/trace; reset all step labels and approval')
    for command in ('validate', 'freeze'):
        p = sub.add_parser(command)
        p.add_argument('--work-dir', type=Path, required=True)
        p.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            report = prepare(args.draft_dir, args.split_manifest, args.output_dir, args.from_version)
            print(f"Prepared: {len(report['videos'])} videos; {report['issue_count']} issues require review")
        elif args.command == 'validate':
            report = validate(args.work_dir)
            write_report(args.output_dir, report)
            print(f"Blocking issues: {report['issue_count']}")
            return 0 if report['valid'] else 1
        else:
            manifest = freeze(args.work_dir, args.output_dir)
            print(f"Frozen label version: {manifest['label_version']}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
