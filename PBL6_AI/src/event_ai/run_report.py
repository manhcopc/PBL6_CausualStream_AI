"""Kiểm tra giới hạn memory và tổng hợp telemetry, không chấm chất lượng mock."""
import argparse
import json
from pathlib import Path
from .memory import MAX_EVENTS, MAX_MEMORY_BYTES, snapshot_bytes
from .models import validate_step_output

FINISH_REASONS = {'end_of_stream', 'source_error', 'user_stop'}


def summarize(outputs, telemetry):
    schema_violations = []
    for index, output in enumerate(outputs):
        try:
            validate_step_output(output)
        except (ValueError, TypeError):
            schema_violations.append(index)
    steps = [row for row in outputs if row['reason'] not in FINISH_REASONS]
    traces = [row for row in telemetry if 'step_index' in row]
    if len(steps) != len(traces):
        raise ValueError('Telemetry must cover every processed step')
    skipped = 0
    for index, (step, trace) in enumerate(zip(steps, traces)):
        if (trace['step_index'] != index or trace['step_timestamp'] != step['step_timestamp']
                or trace['reason'] != step['reason']):
            raise ValueError('Telemetry does not match output')
        if step['reason'] == 'static_scene' and trace.get('inference_ms') is None:
            skipped += 1
    counts = [len(row['active_memory']) for row in outputs]
    sizes = [snapshot_bytes(row['active_memory']) for row in outputs]
    violations = [i for i, (count, size) in enumerate(zip(counts, sizes))
                  if count > MAX_EVENTS or size > MAX_MEMORY_BYTES]
    vram = [row['peak_vram_bytes'] for row in traces if row.get('peak_vram_bytes') is not None]
    return dict(
        contract_version=3, step_count=len(steps),
        schema_valid=not schema_violations, schema_violation_rows=schema_violations,
        wait_percent=100 * sum(row['action'] == 'WAIT' for row in steps) / len(steps) if steps else None,
        llm_skipped_by_gate_percent=100 * skipped / len(steps) if steps else None,
        gate_skipped_steps=skipped,
        mean_step_latency_ms=sum(row['latency_ms'] for row in steps) / len(steps) if steps else None,
        peak_vram_bytes=max(vram) if vram else None,
        max_memory_events=max(counts, default=0), max_memory_bytes=max(sizes, default=0),
        memory_limits_passed=not violations, memory_violation_rows=violations,
        notes=['Tỷ lệ gate dùng tất cả bước process làm mẫu số; không gồm finish.',
               'Không suy tỷ lệ tiết kiệm LLM từ action WAIT.',
               'Thiếu phép đo VRAM được giữ null; báo cáo này không tính metric caption.'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-jsonl', required=True, type=Path)
    parser.add_argument('--telemetry', required=True, type=Path)
    parser.add_argument('--report-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    outputs, traces = [[json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
                       for path in (args.output_jsonl, args.telemetry)]
    result = summarize(outputs, traces)
    args.report_dir.mkdir(parents=True, exist_ok=False)
    for name in ('pipeline-check.json', 'verification.json'):
        (args.report_dir/name).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return 0 if result['memory_limits_passed'] and result['schema_valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
