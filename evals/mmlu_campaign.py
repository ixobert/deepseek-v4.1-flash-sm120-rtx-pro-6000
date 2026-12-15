#!/usr/bin/env python3
"""Full pinned MMLU-Pro, four questions per independently capped cycle."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import httpx

ROOT = Path(__file__).resolve().parents[1]
CYCLE = ROOT / 'scripts/run_test_cycle.sh'


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def code_hashes() -> dict:
    return {name: hashlib.sha256((ROOT / 'evals' / name).read_bytes()).hexdigest()
            for name in ('custom_tasks.py', 'run.py', 'mmlu_campaign.py')}


def prepare(directory: Path, base_url: str, total: int = 12032) -> None:
    from custom_tasks import MMLU_PRO_REPO, MMLU_PRO_REV, load_dataset, _build_stratified_mmlu_pro_samples
    if total == 200:
        samples = _build_stratified_mmlu_pro_samples(total=200, seed=42)
        questions = [{'id': s.id, 'category': s.metadata['category']} for s in samples]
    else:
        ds = load_dataset(MMLU_PRO_REPO, 'default', split='test', revision=MMLU_PRO_REV)
        questions = [{'id': f"mmlu_pro_{r['question_id']}", 'category': r['category']} for r in ds]
    if len(questions) != total or len({q['id'] for q in questions}) != len(questions):
        raise ValueError(f'Expected {total} unique pinned test questions')
    save(directory / 'plan.json', {
        'dataset': MMLU_PRO_REPO, 'revision': MMLU_PRO_REV, 'split': 'test',
        'task': 'ds_mmlu_pro_200' if total == 200 else 'ds_mmlu_pro_full',
        'selection': 'subject-balanced seed-42 sample' if total == 200 else 'entire test split',
        'protocol': 'zero-shot Inspect multiple_choice / choice, identical to existing 200-question task',
        'question_count': len(questions), 'categories': dict(Counter(q['category'] for q in questions)),
        'concurrency': 4, 'batch_size': 4, 'request_timeout_seconds': 240, 'provider_retries': 0,
        'reasoning_effort': 'low', 'base_url': base_url, 'explicit_token_cap': False,
        'code_sha256': code_hashes(), 'questions': questions,
    })
    print(f"Prepared MMLU-Pro: {len(questions)} questions, {len(set(q['category'] for q in questions))} categories", flush=True)


def collect(batch: Path, expected: list[dict]) -> list[dict]:
    from inspect_ai.log import read_eval_log
    found = {}
    for path in sorted(batch.glob('*.eval')):
        log = read_eval_log(str(path))
        for sample in log.samples or []:
            score = next(iter(sample.scores.values())).value if sample.scores else None
            found[str(sample.id)] = {
                'reward': score, 'error': sample.error.message if sample.error else None,
                'log': str(path), 'recorded': True,
            }
    result = []
    for question in expected:
        row = dict(question, **found.get(question['id'], {
            'reward': None, 'error': 'No completed sample recorded', 'recorded': False,
        }))
        result.append(row)
    return result


def summarize(directory: Path, plan: dict, records: list[dict], status: str, blocker=None) -> None:
    scored = [r for r in records if r['recorded'] and r['reward'] is not None and not r['error']]
    correct = sum(r['reward'] == 'C' for r in scored)
    subjects = {}
    for category, total in plan['categories'].items():
        rows = [r for r in scored if r['category'] == category]
        ncorrect = sum(r['reward'] == 'C' for r in rows)
        subjects[category] = {'total': total, 'scored': len(rows), 'correct': ncorrect,
                              'accuracy': ncorrect / len(rows) if rows else None}
    if status == 'completed' and len(scored) != plan['question_count']:
        status = 'completed_with_errors'
    save(directory / 'summary.json', {
        'status': status, 'blocker': blocker, 'protocol': plan['protocol'],
        'total_questions': plan['question_count'], 'scheduled_questions': len(records),
        'recorded_questions': sum(r['recorded'] for r in records),
        'scored_questions': len(scored), 'correct': correct,
        'accuracy_on_scored': correct / len(scored) if scored else None,
        'errored_or_unscored': len(records) - len(scored),
        'not_scheduled': plan['question_count'] - len(records),
        'concurrency': plan['concurrency'], 'categories': subjects,
    })
    print(f"{status}: {len(scored)}/{plan['question_count']} scored, {correct} correct, {len(records) - len(scored)} errored/unscored", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--base-url', default='http://127.0.0.1:8002/v1')
    p.add_argument('--questions', type=int, choices=(200, 12032), default=12032)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    directory = (a.run_dir or ROOT / 'evals/logs' / datetime.now(timezone.utc).strftime('mmlu-pro-full-%Y%m%d-%H%M%S')).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if a.prepare_only:
        prepare(directory, a.base_url, a.questions)
        return 0
    print(f'MMLU-Pro artifacts: {directory}', flush=True)
    if not (directory / 'plan.json').exists():
        if subprocess.run([str(CYCLE), '--command', sys.executable, __file__, '--prepare-only', '--run-dir', str(directory), '--base-url', a.base_url, '--questions', str(a.questions)], cwd=ROOT).returncode:
            return 1
    plan = json.loads((directory / 'plan.json').read_text())
    records = []
    for start in range(0, plan['question_count'], plan['batch_size']):
        batch = directory / f'batch-{start:05d}'
        receipt = batch / 'result.json'
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            records.extend(previous['questions'])
            if previous['exit_code']:
                summarize(directory, plan, records, 'blocked', f'Batch {start} needs review; receipts retained')
                return 1
    if plan['code_sha256'] != code_hashes():
        summarize(directory, plan, records, 'blocked', 'Runner/task code changed since preparation; review before resuming')
        return 1
    for start in range(0, plan['question_count'], plan['batch_size']):
        batch = directory / f'batch-{start:05d}'
        if (batch / 'result.json').exists():
            continue
        if (directory / 'pause.request').exists():
            summarize(directory, plan, records, 'paused', 'pause.request found at batch boundary')
            return 0
        if plan['code_sha256'] != code_hashes():
            summarize(directory, plan, records, 'blocked', 'Runner/task code changed during campaign')
            return 1
        try:
            health = httpx.get(plan['base_url'].removesuffix('/v1') + '/health', timeout=10)
            health.raise_for_status()
            if health.json().get('status') != 'ok':
                raise RuntimeError('Endpoint unhealthy')
        except Exception as exc:
            summarize(directory, plan, records, 'blocked', f'Endpoint unavailable: {exc}')
            return 1
        batch.mkdir(exist_ok=True)
        if list(batch.glob('*.eval')):
            summarize(directory, plan, records, 'blocked', f'Interrupted logs in {batch.name}; no automatic overwrite')
            return 1
        end = min(start + plan['batch_size'], plan['question_count'])
        command = [str(CYCLE), '--command', sys.executable, str(ROOT / 'evals/run.py'),
                   '--tasks', plan.get('task', 'ds_mmlu_pro_full'), '--slice', f'{start}:{end}',
                   '--base-url', plan['base_url'], '--max-connections', '4',
                   '--timeout', '240', '--max-retries', '0', '--reasoning-effort', plan['reasoning_effort'],
                   '--log-dir', str(batch)]
        print(f'Starting questions {start + 1}–{end}/{plan["question_count"]}', flush=True)
        with (batch / 'run.log').open('w') as output:
            code = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
        rows = collect(batch, plan['questions'][start:end])
        save(batch / 'result.json', {'exit_code': code, 'questions': rows})
        records.extend(rows)
        if code or not any(r['reward'] is not None and not r['error'] for r in rows):
            summarize(directory, plan, records, 'blocked', f'Batch {start} failed or produced no scores; review preserved logs')
            return 1
        summarize(directory, plan, records, 'running')
    summarize(directory, plan, records, 'completed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
