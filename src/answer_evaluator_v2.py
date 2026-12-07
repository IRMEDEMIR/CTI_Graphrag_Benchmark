import hashlib
import json
import re
from collections import Counter
from statistics import mean
from pathlib import Path

FIELDS = ['system','question_id','question','answer','context','retrieved_report_ids','ground_truth','required_facts','answerable','category']

def average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None

class AnswerEvaluatorV2:
    def __init__(self, annotation_path):
        self.metadata = json.loads(Path(annotation_path).read_text(encoding='utf-8'))
        rows = self.metadata['annotations']
        self.annotations = {(a['system'], a['question_id']): a for a in rows}
        if len(rows) != len(self.annotations):
            raise ValueError('Duplicate annotations')

    def evaluate_result(self, r):
        key = (r['system'], r['question_id'])
        a = self.annotations[key]
        digest = hashlib.sha256(r['answer'].encode()).hexdigest()
        record = hashlib.sha256(json.dumps({k:r[k] for k in FIELDS}, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        if digest != a['answer_sha256'] or record != a['record_sha256']:
            raise ValueError(f'Annotation mismatch: {key}')
        status = a['status']
        allowed = {'correct','partial','incorrect','false_abstention'} if r['answerable'] else {'correct_abstention','incorrect'}
        if status not in allowed:
            raise ValueError(f'Invalid status: {key}')
        facts = set(r['required_facts'])
        covered = set(a['covered_facts'])
        if not covered <= facts:
            raise ValueError(f'Invalid covered facts: {key}')
        citations = sorted(set(re.findall(r'\bCTI-\d+\b', r['answer'].upper())))
        if set(citations) != set(a['citation_support']):
            raise ValueError(f'Citation annotation mismatch: {key}')
        correct = int(status in {'correct','correct_abstention'})
        quality = dict(status=status, answer_correctness=correct if r['answerable'] else None,
            overall_correctness=correct, abstention_correctness=correct if not r['answerable'] else None,
            abstained=status in {'correct_abstention','false_abstention'},
            partial=int(status=='partial') if r['answerable'] else None,
            false_abstention=int(status=='false_abstention') if r['answerable'] else None,
            fact_coverage=len(covered)/len(facts) if facts else None,
            faithfulness=a['faithfulness'], hallucination=a['hallucination'],
            citations=citations, citation_count=len(citations),
            citation_validity=average([int(c in r['retrieved_report_ids']) for c in citations]),
            citation_accuracy=average(a['citation_support'].values()),
            covered_facts=a['covered_facts'], notes=a['notes'])
        return {**r, 'answer_quality':quality}

    @staticmethod
    def summarize(rows):
        q = [r['answer_quality'] for r in rows]
        mapping = {'answer_accuracy':'answer_correctness','overall_accuracy':'overall_correctness','abstention_accuracy':'abstention_correctness','false_abstention_rate':'false_abstention','partial_answer_rate':'partial','mean_fact_coverage':'fact_coverage','mean_faithfulness':'faithfulness','mean_citation_validity':'citation_validity','mean_citation_accuracy':'citation_accuracy','hallucination_rate':'hallucination'}
        result = {'question_count':len(rows),'answerable_count':sum(r['answerable'] for r in rows),'status_counts':dict(Counter(a['status'] for a in q))}
        for name, field in mapping.items():
            result[name] = average(a[field] for a in q)
            result[name+'_evaluated_count'] = sum(a[field] is not None for a in q)
        result['citation_presence_rate'] = average(int(a['citation_count']>0) for a in q)
        return result

    def evaluate_file(self, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        rows = [self.evaluate_result(r) for r in data['results']]
        keys = [(r['system'],r['question_id']) for r in rows]
        if not rows or len(set(keys)) != len(keys) or len({k[0] for k in keys}) != 1:
            raise ValueError('Empty, duplicate or mixed-system results')
        summary = self.summarize(rows)
        summary['system'] = rows[0]['system']
        summary['category_metrics'] = {c:self.summarize([r for r in rows if r['category']==c]) for c in sorted({r['category'] for r in rows})}
        return {'annotation_method':self.metadata['annotation_method'],'independent_validation':self.metadata['independent_validation'],'retrieval_summary':data['summary'],'answer_quality_summary':summary,'results':rows}
