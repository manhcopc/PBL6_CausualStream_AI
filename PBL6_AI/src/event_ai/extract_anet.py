"""Trích nhãn nguồn và khung bước; không suy diễn ground truth."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2


MVP_SPLITS = {
    'v___c8enCfzqw': 'calibration', 'v___mIAEE03bE': 'calibration',
    'v___wPHayoMgw': 'test', 'v__0IkiqDouX8': 'test', 'v__0sDAdyMtnk': 'test',
}


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def step_grid(duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Video duration must be finite and positive')
    return [i / 2 for i in range(math.floor(duration * 2) + 1)]


def video_duration(path):
    """Đối chiếu frame count bằng decode; thời lượng = số frame / FPS container."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        fps, expected = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(expected) or expected <= 0:
            raise ValueError(f'Unusable FPS/frame count: {path}')
        count = 0
        while cap.read()[0]:
            count += 1
        if count != round(expected):
            raise ValueError(f'Incomplete decode: {path}: {count}/{expected}')
        return count / fps, fps, count
    finally:
        cap.release()


def extract(annotation_dir, videos, output_dir):
    output_dir = Path(output_dir)
    names = ('events_draft.csv', 'steps_draft.csv', 'manifest.json')
    if any((output_dir/name).exists() for name in names):
        raise FileExistsError('Draft output already exists; choose a new directory to preserve human edits')
    sources = {}
    source_hashes = {}
    for name in ('train.json', 'val_1.json', 'val_2.json'):
        path = Path(annotation_dir)/name
        sources[name] = json.loads(path.read_text(encoding='utf-8-sig'))
        source_hashes[name] = sha256(path)
    events, steps = [], []
    manifest = dict(status='DRAFT_UNVERIFIED', source_sha256=source_hashes, videos=[], events=[])
    seen = set()
    for video in videos:
        vid = video['video_id']
        if vid in seen:
            raise ValueError(f'Duplicate video ID: {vid}')
        seen.add(vid)
        matches = [(name, data[vid]) for name, data in sources.items() if vid in data]
        if len(matches) != 1:
            raise ValueError(f'{vid}: expected exactly one source record, got {len(matches)}')
        name, annotation = matches[0]
        intervals, descriptions = annotation['timestamps'], annotation['sentences']
        if len(intervals) != len(descriptions) or not intervals:
            raise ValueError(f'{vid}: timestamps/sentences mismatch or empty')
        duration, fps, count = video_duration(video['path'])
        digest = sha256(video['path'])
        if video.get('sha256') and digest != video['sha256']:
            raise ValueError(f'{vid}: video hash differs from locked split')
        manifest['videos'].append(dict(video, sha256=digest, duration_seconds=duration,
                                       fps=fps, frame_count=count, source_duration=annotation['duration'],
                                       duration_method='decoded_frame_count/container_fps'))
        for index, (interval, description) in enumerate(zip(intervals, descriptions)):
            if (not isinstance(interval, list) or len(interval) != 2
                    or any(type(t) not in (int, float) or not math.isfinite(t) for t in interval)
                    or not 0 <= interval[0] <= interval[1] or not isinstance(description, str)
                    or not description.strip()):
                raise ValueError(f'{vid}: invalid source segment {index}')
            event_id = f'draft_{vid}_{index + 1:03d}'
            events.append(dict(video_id=vid, event_id=event_id, start=interval[0],
                               end=interval[1], description=description))
            manifest['events'].append(dict(video_id=vid, event_id=event_id, source_file=name,
                                           source_index=index, exceeds_video_duration=interval[1] > duration))
        steps.extend(dict(video_id=vid, step_timestamp=t, action='', reference_event_id='',
                          note='DRAFT_UNVERIFIED') for t in step_grid(duration))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows, fields in [
        (names[0], events, ['video_id', 'event_id', 'start', 'end', 'description']),
        (names[1], steps, ['video_id', 'step_timestamp', 'action', 'reference_event_id', 'note']),
    ]:
        with (output_dir/name).open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    with (output_dir/names[2]).open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, default=Path('data/annotations'))
    parser.add_argument('--split-manifest', type=Path, default=Path('data/split-manifest.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/labels_draft'))
    parser.add_argument('--expanded', action='store_true', help='Use an explicitly supplied expanded split')
    parser.add_argument('--video-root', type=Path, help='External directory containing video basenames')
    args = parser.parse_args(argv)
    videos = json.loads(args.split_manifest.read_text(encoding='utf-8-sig'))['videos']
    if args.expanded:
        validate_expanded_split(videos)
    elif len(videos) != 5 or {v['video_id']: v['split'] for v in videos} != MVP_SPLITS:
        raise ValueError('Manifest must preserve the five MVP IDs and locked 2/3 split')
    if args.video_root:
        videos = [dict(v, original_path=v['path'], path=str(args.video_root/Path(v['path']).name)) for v in videos]
    result = extract(args.annotations, videos, args.output_dir)
    print(f"DRAFT_UNVERIFIED: {len(result['videos'])} videos, {len(result['events'])} source events")
    return 0


def validate_expanded_split(videos):
    if not videos:
        raise ValueError('Expanded split must contain videos')
    seen, groups = set(), {}
    for video in videos:
        vid, split, group = (video.get(key) for key in ('video_id', 'split', 'source_group'))
        if not isinstance(vid, str) or not vid or vid in seen:
            raise ValueError('Invalid or duplicate video ID')
        if split not in {'train', 'validation', 'test', 'calibration'}:
            raise ValueError(f'{vid}: invalid split')
        if not isinstance(group, str) or not group:
            raise ValueError(f'{vid}: missing source_group')
        if vid in MVP_SPLITS and split != MVP_SPLITS[vid]:
            raise ValueError(f'{vid}: cannot change locked MVP split')
        if group in groups and groups[group] != split:
            raise ValueError(f'{vid}: source group crosses splits')
        seen.add(vid)
        groups[group] = split


if __name__ == '__main__':
    raise SystemExit(main())
