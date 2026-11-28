"""Chia tập xác định từ inventory đã kiểm kê, giữ split nguồn bị khóa."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def build_split(videos, locked, seed='binary-v3-001'):
    return _build_split(videos, locked, seed, verify_hashes=True)


def plan_split(videos, locked, seed='binary-v3-001'):
    """Chọn trước khi đọc video; không khẳng định hash hoặc split đã xác minh."""
    result = _build_split(videos, locked, seed, verify_hashes=False)
    result['status'] = 'PROVISIONAL_SELECTION_UNVERIFIED'
    return result


def _build_split(videos, locked, seed, verify_hashes):
    by_id = {}
    hash_groups = {}
    for video in videos:
        vid = video.get('video_id')
        if not isinstance(vid, str) or not vid:
            raise ValueError('Invalid video ID')
        if vid in by_id:
            raise ValueError(f'Duplicate video ID: {vid}')
        if not all(isinstance(video.get(k), str) and video[k] for k in ('source_group', 'path')):
            raise ValueError(f'{vid}: missing source_group/path')
        if verify_hashes and not re.fullmatch(r'[a-f0-9]{64}', video.get('sha256', '')):
            raise ValueError(f'{vid}: missing verified SHA-256')
        digest, group = video.get('sha256'), video['source_group']
        if verify_hashes and digest in hash_groups and hash_groups[digest] != group:
            raise ValueError(f'{vid}: identical content has different source groups')
        hash_groups[digest] = group
        by_id[vid] = dict(video)
    selected, reserved_groups, locked_ids = [], {}, set()
    for old in sorted(locked, key=lambda v: v['video_id']):
        vid = old['video_id']
        if vid not in by_id or vid in locked_ids:
            raise ValueError(f'Missing or duplicate locked video: {vid}')
        video = by_id[vid]
        if verify_hashes and old.get('sha256') != video['sha256']:
            raise ValueError(f'{vid}: locked video hash changed')
        split = old['split']
        if split not in {'test', 'calibration'}:
            raise ValueError(f'{vid}: unsupported locked split')
        group = video['source_group']
        if group in reserved_groups:
            raise ValueError(f'{vid}: locked source group is repeated')
        if old.get('source_group', group) != group:
            raise ValueError(f'{vid}: locked source group changed')
        reserved_groups[group] = split
        locked_ids.add(vid)
        selected.append(dict(video, split=split))
    # One representative per source group prevents related clips leaking across splits.
    representatives = {}
    for vid in sorted(by_id):
        video = by_id[vid]
        group = video['source_group']
        if group not in reserved_groups:
            representatives.setdefault(group, video)
    ranked = sorted(representatives.values(), key=lambda v: (
        hashlib.sha256((seed+'\0'+v['source_group']).encode()).hexdigest(), v['video_id']))
    locked_test = sum(v['split'] == 'test' for v in selected)
    if locked_test > 300:
        raise ValueError('Too many locked test videos')
    required = 1500 - locked_test
    if len(ranked) < required:
        raise ValueError(f'Insufficient independent videos: need {required}, have {len(ranked)}')
    offset = 0
    for split, count in [('test', 300-locked_test), ('validation', 200), ('train', 1000)]:
        selected.extend(dict(v, split=split) for v in ranked[offset:offset+count])
        offset += count
    return dict(version=1, contract_version=3, status='SPLIT_ONLY_LABELS_UNREVIEWED',
                seed=seed, method='sha256(seed + NUL + source_group); one representative per group',
                videos=sorted(selected, key=lambda v:v['video_id']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True, type=Path)
    parser.add_argument('--locked-split', type=Path, default=Path('data/split-manifest.json'))
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--seed', default='binary-v3-001')
    args = parser.parse_args(argv)
    inputs = [p.read_bytes() for p in (args.inventory, args.locked_split)]
    inventory, locked = [json.loads(raw.decode('utf-8-sig')) for raw in inputs]
    result = build_split(inventory['videos'], locked['videos'], args.seed)
    result['input_sha256'] = dict(zip(('inventory', 'locked_split'),
                                    (hashlib.sha256(raw).hexdigest() for raw in inputs)))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    (args.output_dir/'split-manifest.json').write_bytes(payload)
    (args.output_dir/'split-manifest.sha256').write_text(
        hashlib.sha256(payload).hexdigest()+'  split-manifest.json\n', encoding='ascii')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
