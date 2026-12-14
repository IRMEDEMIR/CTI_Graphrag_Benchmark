import argparse
import json
import re
from pathlib import Path
from src.answer_evaluator_v2 import AnswerEvaluatorV2
from src.dataset_config import get_dataset_config

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['benchmark', 'benchmark_v2'], default='benchmark')
    parser.add_argument('--run-id')
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--classic', type=Path)
    parser.add_argument('--graph-v1', type=Path)
    parser.add_argument('--graph-v2', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = get_dataset_config(args.dataset)
    run_id = args.run_id or ('benchmark_v2' if args.dataset == 'benchmark_v2' else 'benchmark_v1')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', run_id):
        parser.error('Invalid run ID')
    run_dir = config.results_dir / 'runs' / run_id
    args.classic = args.classic or run_dir / 'classic.json'
    args.graph_v1 = args.graph_v1 or run_dir / 'graph_v1.json'
    args.graph_v2 = args.graph_v2 or run_dir / 'graph_v2.json'
    args.output = args.output or (config.results_dir / 'answer_quality' if args.dataset == 'benchmark' and run_id == 'benchmark_v1' else config.results_dir / 'answer_quality' / run_id)
    annotations = args.annotations or config.reports_path.parent / 'answer_annotations.json'
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output}')
    for path in (args.classic, args.graph_v1, args.graph_v2):
        state = json.loads(path.read_text(encoding='utf-8'))
        manifest = state.get('manifest', {})
        if manifest.get('dataset') != args.dataset or len(state.get('results', [])) != manifest.get('question_count') or state.get('summary') is None:
            raise ValueError(f'Incomplete or wrong dataset: {path}')
    evaluator = AnswerEvaluatorV2(annotations)
    experiments = {name:evaluator.evaluate_file(path) for name,path in [('classic',args.classic),('graph_v1',args.graph_v1),('graph_v2',args.graph_v2)]}
    fields = ['question_id','question','ground_truth','required_facts','answerable','category','relevant_report_ids']
    signatures = [{r['question_id']:{k:r[k] for k in fields} for r in e['results']} for e in experiments.values()]
    if any(s != signatures[0] for s in signatures[1:]):
        raise ValueError('Experiments do not use identical question labels')
    args.output.mkdir(parents=True,exist_ok=False)
    comparison = {}
    for name,e in experiments.items():
        (args.output/f'{name}_answer_quality.json').write_text(json.dumps(e,indent=2,ensure_ascii=False),encoding='utf-8')
        comparison[name] = e['answer_quality_summary']
    (args.output/'comparison_summary.json').write_text(json.dumps(comparison,indent=2,ensure_ascii=False),encoding='utf-8')
    for name,s in comparison.items():
        print(name, {k:s[k] for k in ('answer_accuracy','overall_accuracy','mean_fact_coverage','false_abstention_rate','mean_citation_accuracy')})
    print('Saved:',args.output)

if __name__=='__main__':
    main()
