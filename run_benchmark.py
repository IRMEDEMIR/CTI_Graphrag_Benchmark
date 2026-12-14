"""Independent, sequential benchmark with atomic per-question checkpoints."""
import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

from src.config import get_settings
from src.dataset_config import get_dataset_config
from src.data_loader import load_reports
from src.evaluator import Evaluator, load_questions
from src.classic_rag import ClassicRAG, ANSWER_PROMPT
from src.graph_rag import GraphRAG
from src.graph_rag_v2 import GraphRAGV2

SYSTEMS = ('classic', 'graph_v1', 'graph_v2')


def utc():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate(reports, questions, k):
    ids = {r.id for r in reports}
    if not 0 < k <= len(ids):
        raise ValueError('k must be between 1 and report count')
    for q in questions:
        if not q.id.strip() or not q.question.strip():
            raise ValueError('Empty question ID or text')
        if set(q.relevant_report_ids) - ids:
            raise ValueError(f'{q.id}: unknown report IDs')
        if q.answerable != bool(q.relevant_report_ids):
            raise ValueError(f'{q.id}: inconsistent answerability')


def make_system(name, reports, config, k, depth):
    if name == 'classic':
        return ClassicRAG(reports, k=k, collection_name='cti_' + uuid4().hex)
    if name == 'graph_v1':
        return GraphRAG(reports, k=k, max_depth=depth, graph_path=config.graph_v1_path)
    return GraphRAGV2(reports, k=k, max_depth=depth, graph_path=config.graph_v2_path,
                      graph_weight=.7, lexical_weight=.3, coverage_weight=0.)


def evaluate_checkpoint(path, manifest, questions, factory, delay=5):
    """Caller owns run lock. Completed questions are never regenerated."""
    if path.exists():
        state = read_json(path)
        if state['manifest'] != manifest:
            raise ValueError('Checkpoint configuration mismatch')
    else:
        state = {'manifest': manifest, 'results': [], 'sessions': [], 'summary': None}
        atomic_json(path, state)
    results = state['results']
    if len(results) > len(questions):
        raise ValueError('Invalid checkpoint length')
    for result, q in zip(results, questions):
        if result['question_id'] != q.id or result['question'] != q.question:
            raise ValueError('Checkpoint question mismatch')
    evaluator = Evaluator(questions, k=manifest['k'])
    if len(results) < len(questions):
        rag = factory()
        session = {'started_at_utc': utc(), 'indexing_time_seconds': getattr(rag, 'indexing_time', None), 'completed_questions': 0, 'elapsed_seconds': 0.0}
        state['sessions'].append(session)
        atomic_json(path, state)
        for q in questions[len(results):]:
            print(f'[{len(results)+1}/{len(questions)}] {q.id}', flush=True)
            start = perf_counter()
            sleep(delay)
            result = evaluator.evaluate_question(rag, q)
            results.append(result)
            session['completed_questions'] += 1
            session['elapsed_seconds'] += perf_counter() - start
            atomic_json(path, state)
    state['summary'] = evaluator.summarize(results)
    state['summary']['evaluation_time_seconds'] = sum(s['elapsed_seconds'] for s in state['sessions'])
    state['summary']['session_count'] = len(state['sessions'])
    atomic_json(path, state)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['pilot','benchmark','benchmark_v2'], default='benchmark')
    parser.add_argument('--system', choices=[*SYSTEMS,'all'], default='all')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--depth', type=int, default=3)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run_id) or args.depth <= 0:
        parser.error('Invalid run ID or depth')
    config = get_dataset_config(args.dataset)
    reports = load_reports(config.reports_path)
    questions = load_questions(config.questions_path)
    validate(reports, questions, args.k)
    names = list(SYSTEMS) if args.system == 'all' else [args.system]
    files = {'reports': config.reports_path, 'questions': config.questions_path}
    if 'graph_v1' in names: files['graph_v1'] = config.graph_v1_path
    if 'graph_v2' in names: files['graph_v2'] = config.graph_v2_path
    hashes = {key: fingerprint(path) for key, path in files.items()}
    print(f'{config.name}: {len(reports)} reports, {len(questions)} questions, {len(names)} systems')
    if args.dry_run:
        print(json.dumps(hashes, indent=2)); print('DRY RUN PASSED (no API calls)'); return
    settings = get_settings()
    manifest = {'dataset': config.name, 'dataset_role': config.role, 'systems': names,
                'k': args.k, 'depth': args.depth, 'weights': [.7,.3,0.],
                'model': settings.gemini_model, 'embedding_model': settings.embedding_model,
                'fingerprints': hashes, 'prompt_sha256': hashlib.sha256(ANSWER_PROMPT.messages[0].prompt.template.encode()).hexdigest(),
                'question_count': len(questions), 'report_count': len(reports), 'runner_version': 1}
    root = config.results_dir / 'runs' / args.run_id
    if args.resume:
        if read_json(root / 'manifest.json') != manifest:
            raise ValueError('Run manifest mismatch; use original arguments or a new run ID')
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(root / 'manifest.json', manifest)
    lock = root / 'run.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        summaries = {}
        for name in names:
            state = evaluate_checkpoint(root / f'{name}.json', {**manifest, 'system': name}, questions,
                lambda: make_system(name, reports, config, args.k, args.depth))
            summaries[name] = state['summary']
        atomic_json(root / 'comparison_summary.json', {'manifest': manifest, 'completed_at_utc': utc(), 'systems': summaries})
        print('BENCHMARK COMPLETE:', root)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
