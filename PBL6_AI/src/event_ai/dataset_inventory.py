"""Kiểm kê video ActivityNet đã giải nén; không sửa split hoặc nhãn nguồn."""
import argparse
import hashlib
import json
import re
from pathlib import Path


VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.webm', '.avi'}


def file_hash(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def scan_inventory(roots, annotations, source_groups=None):
    """ID ActivityNet chuẩn là nhóm nguồn mặc định; mapping ghi đè nếu có."""
    sources, source_hashes = {}, {}
    for name in ('train.json', 'val_1.json', 'val_2.json'):
        path = Path(annotations) / name
        raw = path.read_bytes()
        data = json.loads(raw.decode('utf-8-sig'))
        if not isinstance(data, dict):
            raise ValueError(f'{name}: expected annotation object')
        sources[name] = data
        source_hashes[name] = hashlib.sha256(raw).hexdigest()
    paths, archives = set(), set()
    for root in roots:
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f'Not a video directory: {root}')
        for path in root.rglob('*'):
            if path.is_file():
                if path.suffix.lower() in VIDEO_EXTENSIONS:
                    paths.add(path.resolve())
                elif path.suffix.lower() in {'.zip', '.tar', '.gz', '.tgz'}:
                    archives.add(str(path.resolve()))
    groups = source_groups or {}
    videos, excluded, duplicates, by_id = [], [], [], {}
    for path in sorted(paths, key=str):
        vid = path.stem
        if not re.fullmatch(r'v_[A-Za-z0-9_-]{11}', vid):
            excluded.append(dict(path=str(path), reason='noncanonical_activitynet_id'))
            continue
        matches = [name for name, data in sources.items() if vid in data]
        if len(matches) != 1:
            excluded.append(dict(video_id=vid, path=str(path),
                                 reason='missing_or_ambiguous_annotation', sources=matches))
            continue
        group = groups.get(vid, vid)
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f'{vid}: invalid source group')
        digest = file_hash(path)
        if vid in by_id:
            if by_id[vid]['sha256'] != digest:
                raise ValueError(f'{vid}: duplicate ID with different file content')
            duplicates.append(dict(video_id=vid, path=str(path),
                                   kept_path=by_id[vid]['path']))
            continue
        row = dict(video_id=vid, source_group=group, path=str(path), sha256=digest,
                   size_bytes=path.stat().st_size, annotation_source=matches[0])
        by_id[vid] = row
        videos.append(row)
    return dict(version=1, status='INVENTORY_ONLY_LABELS_UNREVIEWED',
                source_group_policy='explicit mapping, otherwise canonical ActivityNet video ID',
                annotation_sha256=source_hashes, videos=videos,
                excluded=excluded, identical_id_copies=duplicates,
                archives_requiring_extraction=sorted(archives),
                limitations=['No decode or duration validation; no semantic label review',
                             'Different encodings of the same source require source-group mapping'])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Inventory extracted ActivityNet videos without changing locked splits.')
    parser.add_argument('--video-root', type=Path, action='append', required=True,
                        help='Repeat for multiple directories, including the five locked videos')
    parser.add_argument('--annotations', type=Path, default=Path('data/annotations'))
    parser.add_argument('--source-groups', type=Path, help='JSON object: video_id -> source_group')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f'Inventory already exists: {args.output}')
    groups = None
    if args.source_groups:
        groups = json.loads(args.source_groups.read_text(encoding='utf-8-sig'))
        if not isinstance(groups, dict):
            raise ValueError('Source groups must be a JSON object')
    result = scan_inventory(args.video_root, args.annotations, groups)
    if args.source_groups:
        result['source_groups_sha256'] = file_hash(args.source_groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Inventory: {len(result['videos'])} videos; {len(result['excluded'])} excluded; "
          f"{len(result['archives_requiring_extraction'])} archives require extraction")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
