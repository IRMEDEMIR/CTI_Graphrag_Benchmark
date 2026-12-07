from pathlib import Path
from tempfile import TemporaryDirectory
from src.evaluator import EvaluationQuestion
from run_benchmark import evaluate_checkpoint, read_json

class FakeRAG:
    indexing_time = 0.0
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail
    def answer(self, question):
        self.calls.append(question)
        if self.fail and len(self.calls) == 2:
            raise RuntimeError('simulated interruption')
        return dict(system='Fake', question=question, answer='test', retrieved_report_ids=['CTI-001'], total_time_seconds=0.1)


def main():
    questions = [EvaluationQuestion(id=f'Q{i}', category='single_hop', question=f'Question {i}', ground_truth='test', relevant_report_ids=['CTI-001'], answerable=True, required_facts=['test']) for i in range(3)]
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'checkpoint.json'
        manifest = {'k': 2}
        first = FakeRAG(True)
        try:
            evaluate_checkpoint(path, manifest, questions, lambda: first, delay=0)
        except RuntimeError as e:
            assert str(e) == 'simulated interruption'
        else:
            raise AssertionError('Expected interruption')
        assert len(read_json(path)['results']) == 1
        print('Checkpoint persistence: PASSED')
        second = FakeRAG()
        result = evaluate_checkpoint(path, manifest, questions, lambda: second, delay=0)
        assert second.calls == ['Question 1', 'Question 2']
        assert result['summary']['mean_recall_at_k'] == 1
        assert result['summary']['mean_precision_at_k'] == .5
        print('Resume and metrics: PASSED')
        evaluate_checkpoint(path, manifest, questions, lambda: (_ for _ in ()).throw(AssertionError('Unexpected factory call')), delay=0)
        try:
            evaluate_checkpoint(path, {'k': 1}, questions, lambda: second, delay=0)
        except ValueError:
            pass
        else:
            raise AssertionError('Expected mismatch rejection')
        print('Completed run and manifest protection: PASSED')
    print('ALL TESTS PASSED')

if __name__ == '__main__':
    main()
