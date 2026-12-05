import hashlib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import av
import numpy as np
import requests
import torch
from PIL import Image

from .common import atomic_json, digest, file_hash, file_lock, read_json

DATA_URL = 'https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip'
SPLIT_COUNTS = {'train': 6513, 'validation': 497, 'test': 2990}
SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>']


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


class Vocabulary:
    pad, bos, eos, unk = range(4)

    def __init__(self, words):
        if words[:4] != SPECIAL or len(words) != len(set(words)):
            raise ValueError('Invalid vocabulary')
        self.words = words
        self.lookup = {word: i for i, word in enumerate(words)}

    @classmethod
    def build(cls, captions, min_frequency=3):
        counts = Counter(token for caption in captions for token in tokenize(caption))
        return cls(SPECIAL + sorted(w for w, n in counts.items() if n >= min_frequency and w not in SPECIAL))

    def encode(self, caption, max_tokens=40):
        # max_tokens includes EOS, but not the input BOS.
        words = [self.lookup.get(w, self.unk) for w in tokenize(caption)[:max_tokens - 1]]
        return [self.bos] + words + [self.eos]

    def decode(self, tokens):
        words = []
        for index in tokens:
            index = int(index)
            if index == self.eos:
                break
            if index not in (self.pad, self.bos):
                words.append(self.words[index])
        return ' '.join(words)


def stable_int(*parts):
    return int(hashlib.sha256(':'.join(map(str, parts)).encode()).hexdigest()[:16], 16)


def reference_index(video_id, epoch, seed, count):
    if count <= 0:
        raise ValueError('No captions')
    order = list(range(count))
    random.Random(stable_int(seed, video_id, 'captions')).shuffle(order)
    return order[epoch % count]


def download_archive(destination, url=DATA_URL):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with zipfile.ZipFile(destination) as archive:
            if 'MSRVTT/annotation/MSR_VTT.json' not in archive.namelist():
                raise ValueError('Not the expected MSRVTT archive')
        return destination
    partial = destination.with_suffix('.partial')
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        if offset and response.status_code == 206:
            if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                raise ValueError('Server resumed at the wrong byte')
            mode = 'ab'
        else:
            mode = 'wb'
            offset = 0
        received = 0
        expected = int(response.headers.get('Content-Length', 0))
        with partial.open(mode) as output:
            for chunk in response.iter_content(4 * 1024 * 1024):
                output.write(chunk)
                received += len(chunk)
        if expected and expected != received:
            raise IOError('Incomplete archive download; rerun to resume')
    with zipfile.ZipFile(partial) as archive:
        if 'MSRVTT/annotation/MSR_VTT.json' not in archive.namelist():
            raise ValueError('Unexpected archive layout')
    partial.replace(destination)
    atomic_json(destination.with_suffix('.source.json'),
                {'url': url, 'sha256': file_hash(destination), 'bytes': destination.stat().st_size})
    return destination


def normalize_id(value):
    value = str(value).strip()
    if value.endswith('.mp4'):
        value = value[:-4]
    if value.isdecimal():
        value = 'video' + value
    if not re.fullmatch(r'video\d+', value):
        raise ValueError(f'Invalid video ID {value!r}')
    return value


def read_archive_metadata(archive):
    annotation = json.loads(archive.read('MSRVTT/annotation/MSR_VTT.json'))
    captions = defaultdict(list)
    for row in annotation['annotations']:
        text = row['caption'].strip()
        if text:
            captions[normalize_id(row['image_id'])].append(text)
    splits, seen = {}, set()
    for split, prefix in [('train', 'train'), ('validation', 'val'), ('test', 'test')]:
        ids = [normalize_id(x) for x in archive.read(f'MSRVTT/structured-symlinks/{prefix}_list_full.txt').decode().splitlines() if x.strip()]
        if len(ids) != SPLIT_COUNTS[split] or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f'Invalid canonical captioning split: {split}')
        splits[split] = ids
        seen.update(ids)
    if set(captions) - seen:
        raise ValueError('Annotations include unknown clip IDs')
    return captions, splits, len(annotation['annotations'])


def decode_video(path, frames=16, size=192):
    """Full decode audit followed by bounded-memory uniform sampling. No learned features."""
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            count += 1
    if count == 0:
        raise ValueError('Video has no decodable frames')
    indices = np.linspace(0, count - 1, frames).round().astype(int)
    wanted = set(indices.tolist())
    chosen, timestamps = {}, {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                image = frame.to_image().convert('RGB')
                scale = size / min(image.size)
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BILINEAR)
                left, top = (image.width - size) // 2, (image.height - size) // 2
                chosen[i] = np.asarray(image.crop((left, top, left + size, top + size)))
                timestamps[i] = float(frame.time) if frame.time is not None else None
    if not wanted.issubset(chosen):
        raise ValueError('Video decode is inconsistent between passes')
    return np.stack([chosen[i] for i in indices]), [timestamps[i] for i in indices], count


def quarantine_duplicates(records):
    for field in ['video_sha256', 'pixels_sha256']:
        groups = defaultdict(list)
        for record in records:
            if record.get(field):
                groups[record[field]].append(record)
        for group in groups.values():
            if len({r['split'] for r in group}) > 1:
                for record in group:
                    record['eligible'] = False
                    record.setdefault('issues', []).append('cross_split_duplicate:' + field)


def prepare(data_root, config, archive_path=None, max_videos=None, workers=4):
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / '.prepare.lock'):
        if (root / 'manifest.json').exists():
            raise FileExistsError('Dataset is sealed. Use another data directory to prepare a new version.')
        archive_path = Path(archive_path) if archive_path else download_archive(root / 'MSRVTT.zip')
        records = []
        with zipfile.ZipFile(archive_path) as archive:
            captions, splits, source_caption_count = read_archive_metadata(archive)
            members = set(archive.namelist())
            def prepare_one(item):
                split, video_id = item
                record = {'video_id': video_id, 'split': split, 'captions': captions.get(video_id, []),
                          'eligible': False, 'issues': [], 'source_youtube_id': None}
                video = root / 'videos' / f'{video_id}.mp4'
                cache = root / 'pixels' / f'{video_id}.npz'
                audit = root / 'audit' / f'{video_id}.json'
                candidates = [f'MSRVTT/videos/all/{video_id}.mp4', f'MSRVTT/videos/{video_id}.mp4']
                available = [name for name in candidates if name in members]
                member = available[0] if available else ''
                try:
                    if not record['captions'] or member not in members:
                        raise ValueError('Missing video or captions')
                    video.parent.mkdir(parents=True, exist_ok=True)
                    if not video.exists():
                        # Write to a known filename; never extract arbitrary archive paths.
                        temporary = video.with_suffix('.partial')
                        with archive.open(member) as source, temporary.open('wb') as target:
                            import shutil
                            shutil.copyfileobj(source, target)
                        temporary.replace(video)
                    video_sha = file_hash(video)
                    old = read_json(audit) if audit.exists() else {}
                    if (old.get('video_sha256') == video_sha and old.get('frames') == config.frames
                            and old.get('cache_size') == config.cache_size and cache.exists()
                            and old.get('cache_sha256') == file_hash(cache)):
                            record.update({key: old[key] for key in ['video_sha256', 'cache_sha256', 'pixels_sha256',
                                           'timestamps', 'decoded_frames', 'frames', 'cache_size']})
                    else:
                        pixels, timestamps, count = decode_video(video, config.frames, config.cache_size)
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        temporary = cache.with_suffix('.writing')
                        with temporary.open('wb') as target:
                            np.savez_compressed(target, pixels=pixels)
                        temporary.replace(cache)
                        record.update({'video_sha256': video_sha, 'cache_sha256': file_hash(cache),
                                       'pixels_sha256': hashlib.sha256(pixels.tobytes()).hexdigest(),
                                       'timestamps': timestamps, 'decoded_frames': count,
                                       'frames': config.frames, 'cache_size': config.cache_size})
                    record.update({'cache': f'pixels/{video_id}.npz', 'video': f'videos/{video_id}.mp4', 'eligible': True})
                    atomic_json(audit, record)
                except (ValueError, OSError, av.error.FFmpegError, zipfile.BadZipFile) as error:
                    record['issues'].append(f'{type(error).__name__}: {error}')
                    atomic_json(audit, record)
                return record
            jobs = [(split, video_id) for split, ids in splits.items()
                    for video_id in (ids[:max_videos] if max_videos else ids)]
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for record in pool.map(prepare_one, jobs):
                    records.append(record)
                    if len(records) % 100 == 0:
                        print(f'Prepared {len(records)} clips', flush=True)
        quarantine_duplicates(records)
        valid = [r for r in records if r['eligible']]
        atomic_json(root / 'preparation_audit.json', {'records': records})
        for split in SPLIT_COUNTS:
            if not any(r['split'] == split for r in valid):
                raise ValueError(f'No valid clips in {split}; inspect audit records')
        vocab = Vocabulary.build((c for r in valid if r['split'] == 'train' for c in r['captions']), config.min_frequency)
        atomic_json(root / 'vocabulary.json', {'words': vocab.words, 'fit_split': 'train', 'min_frequency': config.min_frequency})
        manifest = {'format': 'scratch-msrvtt-v1', 'source_url': DATA_URL,
                    'archive_sha256': file_hash(archive_path), 'source_caption_count': source_caption_count,
                    'canonical_split_counts': SPLIT_COUNTS, 'development': bool(max_videos) or config.development,
                    'frames': config.frames, 'cache_size': config.cache_size, 'min_frequency': config.min_frequency,
                    'vocabulary_sha256': file_hash(root / 'vocabulary.json'),
                    'limitations': ['YouTube-source identity absent in mirror annotations; source independence unverified.',
                                    'Exact file and sampled-RGB duplicates checked; semantic near-duplicates not certified.'],
                    'records': records}
        manifest['fingerprint'] = digest(manifest)
        atomic_json(root / 'manifest.json', manifest)
        atomic_json(root / 'summary.json', {'valid_by_split': dict(Counter(r['split'] for r in valid)),
                                           'excluded': [r for r in records if not r['eligible']],
                                           'source_caption_count': source_caption_count,
                                           'vocabulary_size': len(vocab.words), 'fingerprint': manifest['fingerprint']})
        return manifest


def load_data(root, config):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    content = {k: v for k, v in manifest.items() if k != 'fingerprint'}
    if digest(content) != manifest['fingerprint'] or file_hash(root / 'vocabulary.json') != manifest['vocabulary_sha256']:
        raise ValueError('Dataset manifest or vocabulary changed after sealing')
    if manifest['development'] and not config.development:
        raise ValueError('Development subset cannot be used as a full benchmark')
    for field in ['frames', 'cache_size', 'min_frequency']:
        if manifest[field] != getattr(config, field):
            raise ValueError(f'Prepared data differs from config: {field}')
    vocab = Vocabulary(read_json(root / 'vocabulary.json')['words'])
    return manifest, vocab


class ClipDataset:
    def __init__(self, root, manifest, vocab, config, split, seed=42):
        self.root, self.vocab, self.config, self.seed = Path(root), vocab, config, seed
        self.records = [r for r in manifest['records'] if r['eligible'] and r['split'] == split]
        self.train = split == 'train'
        self.verified = set()

    def __len__(self):
        return len(self.records)

    def pixels(self, index, epoch=0, augment=None):
        record = self.records[index]
        path = self.root / record['cache']
        if index not in self.verified:
            if file_hash(path) != record['cache_sha256']:
                raise ValueError(f'Pixel cache changed: {record["video_id"]}')
            self.verified.add(index)
        with np.load(path, allow_pickle=False) as archive:
            pixels = archive['pixels'].copy()
        c = self.config.crop_size
        if pixels.shape != (self.config.frames, self.config.cache_size, self.config.cache_size, 3):
            raise ValueError('Unexpected pixel cache shape')
        span = pixels.shape[1] - c
        augment = self.train if augment is None else augment
        if augment:
            rng = random.Random(stable_int(self.seed, epoch, record['video_id'], 'crop'))
            y, x = rng.randint(0, span), rng.randint(0, span)
        else:
            y = x = span // 2
        pixels = pixels[:, y:y + c, x:x + c]
        return torch.from_numpy(pixels.copy()).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)

    def batch(self, indices, epoch=0, fixed_caption=False, augment=None):
        videos, captions = [], []
        for index in indices:
            record = self.records[index]
            ref = 0 if fixed_caption else reference_index(record['video_id'], epoch, self.seed, len(record['captions']))
            videos.append(self.pixels(index, epoch, augment))
            captions.append(torch.tensor(self.vocab.encode(record['captions'][ref], self.config.max_tokens)))
        return torch.stack(videos), torch.nn.utils.rnn.pad_sequence(captions, batch_first=True, padding_value=0)

    def epoch_order(self, epoch):
        order = list(range(len(self)))
        random.Random(stable_int(self.seed, epoch, 'order')).shuffle(order)
        return order

    def steps_per_epoch(self):
        return math.ceil(len(self) / self.config.effective_batch)
