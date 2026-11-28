"""Chọn video trên Drive rồi đóng ZIP từng phần; không đọc toàn kho video."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
import zipfile

from .dataset_inventory import VIDEO_EXTENSIONS, file_hash
from .dataset_split import build_split, plan_split


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_json(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f'Different existing output: {path}')
        return
    temporary = path.with_name(path.name + '.partial')
    temporary.write_bytes(payload)
    temporary.replace(path)


@contextmanager
def scan_archive(path, kind):
    print(f'Scanning {kind}: {path}', flush=True)
    try:
        opener = zipfile.ZipFile if kind == 'ZIP' else tarfile.open
        with opener(path, 'r') as archive:
            yield archive
    except (tarfile.TarError, zipfile.BadZipFile, OSError, EOFError) as error:
        raise ValueError(f'Cannot scan {kind} archive: {path}\n{error}') from error


def scan_locations(roots):
    """ZIP đọc directory; TAR.GZ phải đọc tuần tự để tìm header, không trích video."""
    found = []
    paths = set()
    for root in roots:
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f'Not a directory: {root}')
        print(f'Listing directory: {root}', flush=True)
        paths.update(p.resolve() for p in root.rglob('*') if p.is_file())
    for path in sorted(paths, key=str):
        suffix = path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            found.append(dict(container=str(path), member=None, size_bytes=path.stat().st_size))
        elif suffix == '.zip':
            with scan_archive(path, 'ZIP') as archive:
                names = set()
                for member in archive.infolist():
                    if not member.is_dir() and PurePosixPath(member.filename).suffix.lower() in VIDEO_EXTENSIONS:
                        if member.filename in names:
                            raise ValueError(f'Duplicate archive member: {path}: {member.filename}')
                        names.add(member.filename)
                        found.append(dict(container=str(path), member=member.filename,
                                          size_bytes=member.file_size, archive_type='zip'))
        elif path.name.lower().endswith(('.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.txz')):
            with scan_archive(path, 'TAR') as archive:
                names = set()
                for member in archive:
                    if member.isfile() and PurePosixPath(member.name).suffix.lower() in VIDEO_EXTENSIONS:
                        if member.name in names:
                            raise ValueError(f'Duplicate archive member: {path}: {member.name}')
                        names.add(member.name)
                        found.append(dict(container=str(path), member=member.name,
                                          size_bytes=member.size, archive_type='tar'))
        elif suffix == '.gz':
            print(f'Unsupported standalone GZIP (not scanned): {path}', flush=True)
    print(f'Found {len(found)} video locations', flush=True)
    return found


def make_plan(roots, annotations, locked_path, groups=None, seed='binary-v3-001'):
    sources, hashes = {}, {}
    for name in ('train.json', 'val_1.json', 'val_2.json'):
        path = Path(annotations) / name
        sources[name] = read_json(path)
        hashes[name] = file_hash(path)
    locked = read_json(locked_path)['videos']
    candidates, excluded, duplicates = {}, [], []
    for location in scan_locations(roots):
        filename = PurePosixPath(location['member'] or Path(location['container']).name)
        vid = filename.stem
        matches = [name for name, data in sources.items() if vid in data]
        if not re.fullmatch(r'v_[A-Za-z0-9_-]{11}', vid) or len(matches) != 1:
            excluded.append(dict(location, video_id=vid, annotation_sources=matches))
            continue
        if vid in candidates:
            duplicates.append(dict(location, video_id=vid))
            continue
        group = (groups or {}).get(vid, vid)
        candidates[vid] = dict(video_id=vid, source_group=group,
                              path='videos/' + vid + filename.suffix.lower(),
                              location=location, annotation_source=matches[0])
    plan = plan_split(list(candidates.values()), locked, seed)
    plan.update(locked_videos=locked, locked_split_sha256=file_hash(Path(locked_path)),
                annotation_sha256=hashes, excluded=excluded,
                duplicate_locations_not_selected=duplicates,
                source_group_policy='explicit mapping, otherwise canonical ActivityNet ID')
    return plan


@contextmanager
def open_video(location):
    path, member = location['container'], location['member']
    if member is None:
        with open(path, 'rb') as handle:
            yield handle
    elif location['archive_type'] == 'zip':
        with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
            yield handle
    else:
        with tarfile.open(path, 'r:*') as archive:
            info = archive.getmember(member)
            if not info.isfile():
                raise ValueError(f'Not a regular archive member: {member}')
            with archive.extractfile(info) as handle:
                yield handle


def partition(videos, limit):
    parts, batch, size = [], [], 0
    for row in videos:
        # ZIP_STORED, allow space for headers. A single oversized video gets its own ZIP.
        estimate = row['location']['size_bytes'] + 1024
        if batch and size + estimate > limit:
            parts.append(batch)
            batch, size = [], 0
        batch.append(row)
        size += estimate
    if batch:
        parts.append(batch)
    return parts


def package(plan_path, output, scratch, part_bytes=3 * 1024**3):
    if part_bytes <= 0:
        raise ValueError('Part size must be positive')
    plan = read_json(plan_path)
    if plan.get('status') != 'PROVISIONAL_SELECTION_UNVERIFIED':
        raise ValueError('Expected provisional selection plan')
    # Validate counts, locked membership, source groups and deterministic assignment again.
    expected = plan_split(plan['videos'], plan['locked_videos'], plan['seed'])
    if expected['videos'] != plan['videos']:
        raise ValueError('Plan assignment differs from deterministic selection')
    output, scratch = Path(output), Path(scratch)
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    binding = dict(plan_sha256=file_hash(Path(plan_path)), part_bytes=part_bytes)
    if not (output / 'package-input.json').exists() and any(output.iterdir()):
        raise FileExistsError('Output must be empty or belong to this package')
    save_json(output / 'package-input.json', binding)
    save_json(output / 'selection-plan.json', plan)
    rows, packages = [], []
    for index, batch in enumerate(partition(plan['videos'], part_bytes), 1):
        name = f'videos-{index:04d}.zip'
        destination, receipt_path = output / name, output / f'{name}.json'
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if file_hash(destination) != receipt['sha256']:
                raise ValueError(f'Package hash mismatch: {name}')
            expected_rows = [{k: v for k, v in row.items() if k != 'location'} for row in batch]
            actual_rows = [{k: v for k, v in row.items() if k != 'sha256'} for row in receipt['videos']]
            if actual_rows != expected_rows:
                raise ValueError(f'Package receipt differs from plan: {name}')
            print(f'Resume: verified {name}', flush=True)
        else:
            with tempfile.TemporaryDirectory(dir=scratch) as temporary:
                local_zip = Path(temporary) / name
                measured = []
                with zipfile.ZipFile(local_zip, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                    for row in batch:
                        # Output names derive only from canonical IDs, never source archive paths.
                        if not re.fullmatch(r'videos/v_[A-Za-z0-9_-]{11}\.(mp4|mkv|webm|avi)', row['path']):
                            raise ValueError('Unsafe output video path')
                        digest, count = hashlib.sha256(), 0
                        with open_video(row['location']) as source, archive.open(row['path'], 'w', force_zip64=True) as target:
                            while block := source.read(1024 * 1024):
                                digest.update(block)
                                count += len(block)
                                target.write(block)
                        if count != row['location']['size_bytes']:
                            raise ValueError(f"Source size changed: {row['video_id']}")
                        record = {k: v for k, v in row.items() if k != 'location'}
                        record['sha256'] = digest.hexdigest()
                        for old in plan['locked_videos']:
                            if old['video_id'] == row['video_id'] and old['sha256'] != record['sha256']:
                                raise ValueError(f"Locked video hash changed: {row['video_id']}")
                        measured.append(record)
                        print(f"Packed {row['video_id']}", flush=True)
                digest = file_hash(local_zip)
                if destination.exists():
                    if file_hash(destination) != digest:
                        raise FileExistsError(f'Unverified existing ZIP: {destination}')
                else:
                    partial = destination.with_suffix('.zip.partial')
                    shutil.copyfile(local_zip, partial)
                    if file_hash(partial) != digest:
                        raise ValueError(f'Upload hash mismatch: {name}')
                    partial.replace(destination)
                receipt = dict(file=name, sha256=digest, size_bytes=destination.stat().st_size, videos=measured)
                save_json(receipt_path, receipt)
        rows.extend(receipt['videos'])
        packages.append({k: v for k, v in receipt.items() if k != 'videos'})
    result = build_split(rows, plan['locked_videos'], plan['seed'])
    result.update(input_sha256=binding, locked_split_sha256=plan['locked_split_sha256'],
                  annotation_sha256=plan['annotation_sha256'], packages=packages,
                  media_validation='HASH_AND_SIZE_ONLY; decode and label review still required')
    save_json(output / 'split-manifest.json', result)
    manifest_hash = file_hash(output / 'split-manifest.json')
    checksum = output / 'split-manifest.sha256'
    checksum.write_text(manifest_hash + '  split-manifest.json\n', encoding='ascii')
    print(f"Complete: {len(rows)} videos, {len(packages)} ZIP files", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Select on mounted Drive, then package only selected videos.')
    commands = parser.add_subparsers(dest='command', required=True)
    scan = commands.add_parser('plan')
    scan.add_argument('--video-root', type=Path, action='append', required=True)
    scan.add_argument('--annotations', type=Path, default=Path('data/annotations'))
    scan.add_argument('--locked-split', type=Path, default=Path('data/split-manifest.json'))
    scan.add_argument('--source-groups', type=Path)
    scan.add_argument('--seed', default='binary-v3-001')
    scan.add_argument('--output', type=Path, required=True)
    pack = commands.add_parser('pack')
    pack.add_argument('--plan', type=Path, required=True)
    pack.add_argument('--output-dir', type=Path, required=True)
    pack.add_argument('--scratch', type=Path, required=True)
    pack.add_argument('--part-gib', type=float, default=3)
    args = parser.parse_args(argv)
    if args.command == 'plan':
        if args.output.exists():
            raise FileExistsError(args.output)
        groups = read_json(args.source_groups) if args.source_groups else None
        if groups is not None and not isinstance(groups, dict):
            raise ValueError('Source groups must be a JSON object')
        result = make_plan(args.video_root, args.annotations, args.locked_split, groups, args.seed)
        if args.source_groups:
            result['source_groups_sha256'] = file_hash(args.source_groups)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, result)
        print(f"Provisional selection: {len(result['videos'])} videos; excluded: {len(result['excluded'])}")
    else:
        package(args.plan, args.output_dir, args.scratch, int(args.part_gib * 1024**3))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
