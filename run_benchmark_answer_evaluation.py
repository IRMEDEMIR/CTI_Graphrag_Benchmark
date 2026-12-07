import argparse
import json
from pathlib import Path
from src.answer_evaluator_v2 import AnswerEvaluatorV2

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--classic', type=Path, default=ROOT/'results/experiments/benchmark/runs/benchmark_v1/classic.json')
    parser.add_argument('--graph-v1', type=Path, default=ROOT/'results/experiments/benchmark/runs/benchmark_v1/graph_v1.json')
    parser.add_argument('--graph-v2', type=Path, default=ROOT/'results/experiments/benchmark/runs/benchmark_v1/graph_v2.json')
    parser.add_argument('--output', type=Path, default=ROOT/'results/experiments/benchmark/answer_quality')
    args = parser.parse_args()
    evaluator = AnswerEvaluatorV2(ROOT/'data/benchmark/answer_annotations.json')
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
