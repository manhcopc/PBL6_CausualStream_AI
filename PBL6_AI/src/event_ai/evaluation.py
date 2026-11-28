"""Đánh giá một video/session từ JSONL và nhãn đã duyệt, không gọi model."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from .extract_anet import sha256

ACTIONS = ('WAIT', 'EMIT')
FINISH_REASONS = {'end_of_stream', 'user_stop', 'source_error'}
CSV_FIELDS = tuple(('run_id,video_id,config_id,mode,label_version,step_count,scored_steps,coverage,'
    'dropped_samples,emit_count,duplicate_emit_count,action_accuracy,macro_f1,redundancy_ratio,'
    'pred_event_count,gt_event_count,unmatched_pred,unmatched_gt,matched_mean_tiou,temporal_iou,'
    'vlm_success_count,vlm_error_count,vlm_timeout_count,mean_inference_latency_ms,'
    'mean_step_latency_ms,p50_step_latency_ms,p95_step_latency_ms,mean_queue_wait_ms,notes').split(','))


def number(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a timestamp/measurement')
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError('Expected finite nonnegative measurement')
    return result


def align_steps(outputs, labels):
    times = [number(label['step_timestamp']) for label in labels]
    if len(set(times)) != len(times) or any(t * 2 != int(t * 2) for t in times):
        raise ValueError('Labels require unique 0.5s grid timestamps')
    if any(label['action'] not in ACTIONS or 'DRAFT_UNVERIFIED' in label.get('note', '') for label in labels):
        raise ValueError('Unreviewed or invalid action labels')
    lookup = {t: i for i, t in enumerate(times)}
    selected = {}
    process = []
    for index, output in enumerate(outputs):
        if output['action'] not in ACTIONS:
            raise ValueError('Invalid output action for contract version 3')
        if output['reason'] in FINISH_REASONS:
            continue
        process.append(index)
        t = number(output['step_timestamp'])
        if output['action'] not in ACTIONS:
            raise ValueError('Invalid output action')
        # Hòa giữa hai mốc: chọn mốc sớm hơn, không ghép sang mốc khác khi collision.
        lower = math.floor(t * 2) / 2
        target = lower if t - lower <= .25 else lower + .5
        if target not in lookup:
            continue
        label_index = lookup[target]
        candidate = (abs(t - target), t, index)
        previous = selected.get(label_index)
        tied = previous is not None and math.isclose(candidate[0], previous[0], rel_tol=0, abs_tol=1e-12)
        if previous is None or (tied and candidate[1:] < previous[1:]) or (not tied and candidate < previous):
            selected[label_index] = candidate
    pairs = sorted((i, value[2]) for i, value in selected.items())
    matched = {j for _, j in pairs}
    return dict(pairs=pairs, unmatched_output_indices=[i for i in process if i not in matched],
                unmatched_label_indices=[i for i in range(len(labels)) if i not in selected])


def action_metrics(truth, predicted):
    if len(truth) != len(predicted):
        raise ValueError('Action vectors differ in length')
    matrix = [[0] * len(ACTIONS) for _ in ACTIONS]
    for actual, pred in zip(truth, predicted):
        matrix[ACTIONS.index(actual)][ACTIONS.index(pred)] += 1
    support = [sum(row) for row in matrix]
    f1 = []
    for i in range(len(ACTIONS)):
        denominator = support[i] + sum(row[i] for row in matrix)
        f1.append(2 * matrix[i][i] / denominator if denominator else 0.0)
    return dict(action_accuracy=sum(matrix[i][i] for i in range(len(ACTIONS)))/len(truth) if truth else None,
                macro_f1=mean(f1) if truth else None, classes=list(ACTIONS),
                confusion_matrix=matrix, support=support, per_class_f1=f1 if truth else [None]*len(ACTIONS))


def maximum_weight_matching(weights):
    """Hungarian O(n³), zero padding; quét hàng/cột theo ID đã sắp xếp."""
    rows = len(weights)
    cols = len(weights[0]) if rows else 0
    if any(len(row) != cols for row in weights):
        raise ValueError('Ragged weight matrix')
    if not rows or not cols:
        return []
    n = max(rows, cols)
    cost = [[-weights[i][j] if i < rows and j < cols else 0.0 for j in range(n)] for i in range(n)]
    u, v, p, way = [0.]*(n+1), [0.]*(n+1), [0]*(n+1), [0]*(n+1)
    for i in range(1, n+1):
        p[0], j0 = i, 0
        minimum, used = [math.inf]*(n+1), [False]*(n+1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, 0
            for j in range(1, n+1):
                if not used[j]:
                    cur = cost[i0-1][j-1] - u[i0] - v[j]
                    if cur < minimum[j]:
                        minimum[j], way[j] = cur, j0
                    if minimum[j] < delta:
                        delta, j1 = minimum[j], j
            for j in range(n+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return sorted((p[j]-1, j-1) for j in range(1, n+1) if p[j] <= rows and j <= cols)


def reconstruct_events(outputs):
    confirmed = {}
    for output in outputs:
        for event in output['active_memory']:
            if event['status'] in ('ONGOING', 'COMPLETED'):
                start, end = map(number, event['time_range'])
                if end < start:
                    raise ValueError('Reversed event interval')
                confirmed[event['event_id']] = dict(event_id=event['event_id'], start=start, end=end)
    return [confirmed[key] for key in sorted(confirmed)]


def temporal_metrics(predicted, truth):
    pred, gt = (sorted(items, key=lambda e: e['event_id']) for items in (predicted, truth))
    for items in (pred, gt):
        if len({e['event_id'] for e in items}) != len(items):
            raise ValueError('Duplicate event ID')
        for e in items:
            if number(e['end']) < number(e['start']):
                raise ValueError('Reversed event interval')
    def iou(a, b):
        a0, a1, b0, b1 = map(number, (a['start'], a['end'], b['start'], b['end']))
        intersection = max(0., min(a1, b1) - max(a0, b0))
        union = a1-a0 + b1-b0 - intersection
        return intersection/union if union else 0.
    weights = [[iou(a, b) for b in gt] for a in pred]
    pairs = [(i, j) for i, j in maximum_weight_matching(weights) if weights[i][j] > 0]
    total = sum(weights[i][j] for i, j in pairs)
    return dict(pred_event_count=len(pred), gt_event_count=len(gt), unmatched_pred=len(pred)-len(pairs),
                unmatched_gt=len(gt)-len(pairs), matched_mean_tiou=total/len(pairs) if pairs else None,
                temporal_iou=total/max(len(pred), len(gt)) if pred or gt else None,
                matches=[dict(pred_event_id=pred[i]['event_id'], gt_event_id=gt[j]['event_id'],
                              iou=weights[i][j]) for i, j in pairs])


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*fraction
    low = int(position)
    return ordered[low] + (ordered[math.ceil(position)]-ordered[low])*(position-low)


def evaluate(outputs, steps, events, metadata=None, telemetry=None):
    if (metadata or {}).get('contract_version', 3) != 3:
        raise ValueError('Expected run contract version 3')
    if not outputs or outputs[-1]['reason'] not in FINISH_REASONS:
        # Hàm fixture có thể tính dữ liệu thiếu finish nhưng phải công khai giới hạn.
        complete = False
    else:
        complete = True
    if any(o['reason'] in FINISH_REASONS for o in outputs[:-1]):
        raise ValueError('Expected one session with finish only at the end')
    aligned = align_steps(outputs, steps)
    actions = action_metrics([steps[i]['action'] for i, _ in aligned['pairs']],
                             [outputs[j]['action'] for _, j in aligned['pairs']])
    for e in events:
        if not e['description'].strip() or len(e['description']) > 500:
            raise ValueError('Invalid ground truth description')
    ordered = sorted(events, key=lambda e: number(e['start']))
    if any(number(a['end']) > number(b['start']) for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Overlapping ground truth events require human review')
    temporal = temporal_metrics(reconstruct_events(outputs), events)
    process = [o for o in outputs if o['reason'] not in FINISH_REASONS]
    latencies = [number(o['latency_ms']) for o in process]
    row = dict.fromkeys(CSV_FIELDS)
    row.update({key: value for key, value in (metadata or {}).items() if key in CSV_FIELDS[:5]})
    row.update(step_count=len(process), scored_steps=len(aligned['pairs']),
               coverage=len(aligned['pairs'])/len(steps) if steps else None,
               emit_count=sum(o['action'] == 'EMIT' for o in process),
               action_accuracy=actions['action_accuracy'], macro_f1=actions['macro_f1'],
               mean_step_latency_ms=mean(latencies) if latencies else None,
               p50_step_latency_ms=percentile(latencies, .5), p95_step_latency_ms=percentile(latencies, .95))
    row.update({key: value for key, value in temporal.items() if key in CSV_FIELDS})
    notes = ['redundancy_unmeasured: embedding smoke test TBD',
             f"unmatched_outputs={len(aligned['unmatched_output_indices'])}",
             f"unmatched_labels={len(aligned['unmatched_label_indices'])}"]
    if not complete:
        notes.append('incomplete_jsonl: final event times unverified')
    if telemetry is not None:
        measured = [t for t in telemetry if 'step_index' in t]
        if (len(measured) != len(process) or [t['step_index'] for t in measured] != list(range(len(process)))
                or any(number(t['step_timestamp']) != number(o['step_timestamp'])
                       or t['reason'] != o['reason'] for t, o in zip(measured, process))):
            raise ValueError('Telemetry must align exactly with the JSONL process records')
        requests = [t for t in measured if t.get('inference_ms') is not None]
        failures = {'invalid_vlm_output', 'invalid_relation', 'inference_unavailable'}
        success = [number(t['inference_ms']) for t in requests
                   if t['reason'] not in failures | {'inference_timeout'}]
        queue = [number(t['queue_wait_ms']) for t in measured]
        row.update(vlm_success_count=len(success),
                   vlm_error_count=sum(t['reason'] in failures for t in requests),
                   vlm_timeout_count=sum(t['reason'] == 'inference_timeout' for t in requests),
                   mean_inference_latency_ms=mean(success) if success else None,
                   mean_queue_wait_ms=mean(queue) if queue else None)
        summaries = [t for t in telemetry if 'finish_reason' in t]
        if len(summaries) == 1:
            row['dropped_samples'] = number(summaries[0]['dropped_samples']) + number(summaries[0].get('discarded_on_shutdown', 0))
    else:
        notes.append('telemetry_unavailable')
    notes.extend(f'{key}=undefined' for key in CSV_FIELDS[5:-1] if row[key] is None)
    row['notes'] = '; '.join(notes)
    return dict(row=row, actions=actions, alignment=aligned, temporal=temporal)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('jsonl', 'steps', 'events', 'manifest', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--telemetry', type=Path)
    parser.add_argument('--label-manifest', type=Path)
    args = parser.parse_args(argv)
    detail_path = args.output.with_suffix('.json')
    if args.output == detail_path or args.output.exists() or detail_path.exists():
        raise FileExistsError('Choose new CSV/artifact paths')
    def jsonl(path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    metadata = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    for key in CSV_FIELDS[:5]:
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f'Missing run manifest field: {key}')
    if metadata['mode'] not in ('realtime', 'offline'):
        raise ValueError('Invalid run mode')
    if args.label_manifest:
        if metadata.get('contract_version') != 3:
            raise ValueError('Frozen-label evaluation requires contract_version=3 in run manifest')
        from .label_audit import verify_label_manifest
        verify_label_manifest(args.label_manifest, args.events, args.steps,
                              metadata['label_version'], metadata['video_id'])
    def labels(path):
        with path.open(encoding='utf-8-sig', newline='') as handle:
            return [r for r in csv.DictReader(handle) if r['video_id'] == metadata['video_id']]
    steps, events, outputs = labels(args.steps), labels(args.events), jsonl(args.jsonl)
    if not steps:
        raise ValueError('No reviewed action labels for this video')
    if not outputs or outputs[-1]['reason'] not in FINISH_REASONS:
        raise ValueError('CLI requires a complete JSONL session including finish')
    result = evaluate(outputs, steps, events, metadata, jsonl(args.telemetry) if args.telemetry else None)
    metadata['contract_version'] = 3
    result['manifest'] = metadata
    result['input_sha256'] = {name: sha256(getattr(args, name))
                              for name in ('jsonl', 'steps', 'events', 'manifest', 'telemetry', 'label_manifest')
                              if getattr(args, name) is not None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(result['row'])
    with detail_path.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
