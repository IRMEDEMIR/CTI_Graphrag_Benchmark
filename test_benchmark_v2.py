import json
from pathlib import Path
from collections import Counter
import hashlib
root=Path(__file__).resolve().parent
data=root/'data'/'benchmark_v2' if (root/'data'/'benchmark_v2').exists() else root
r=json.loads((data/'cti_reports.json').read_text(encoding='utf-8'))
q=json.loads((data/'questions.json').read_text(encoding='utf-8'))
assert len(r)==50 and {x['id'] for x in r}=={f'CTI-{i}' for i in range(201,251)}
assert len(q)==125 and {x['id'] for x in q}=={f'Q{i}' for i in range(201,326)}
assert len({x['question'].strip().casefold() for x in q})==125
assert Counter(x['category'] for x in q)==dict.fromkeys(['single_hop','multi_hop','comparative','mitigation','unanswerable'],25)
ids={x['id'] for x in r}
for x in r:
    assert hashlib.sha256(x['text'].encode()).hexdigest()==x['content_sha256'],x['id']
for x in q:
    assert set(x['relevant_report_ids'])<=ids
    assert len(set(x['relevant_report_ids']))==len(x['relevant_report_ids'])
    assert x['question'].strip() and x['ground_truth'].strip()
    assert x['answerable']==(x['category']!='unanswerable')
    assert bool(x['required_facts'])==x['answerable']
    assert bool(x['relevant_report_ids'])==x['answerable']
    if x['category']=='multi_hop': assert len(x['relevant_report_ids'])>=2
print('STRUCTURAL TESTS PASSED: 50 reports, 125 questions, 100 answerable, 25 unanswerable')
print('Semantic validation: PENDING; structural checks do not establish source support.')
